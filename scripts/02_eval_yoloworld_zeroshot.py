import json
import time
import contextlib
import io
from pathlib import Path
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from ultralytics import YOLOWorld

PROJ_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJ_DIR / "data" / "VisDrone2019-DET-val"
FIG_DIR = PROJ_DIR / "figures"
RES_DIR = PROJ_DIR / "results"
COCO_GT_PATH = RES_DIR / "visdrone_val_coco.json"

CLASSES = [
    "pedestrian",
    "people",
    "bicycle",
    "car",
    "van",
    "truck",
    "tricycle",
    "awning-tricycle",
    "bus",
    "motor",
]

# Aerial-aware natural-language descriptive prompts for testing prompt engineering effect
AERIAL_PROMPTS = [
    "standing or walking pedestrian from aerial view",
    "group of people from top-down drone view",
    "bicycle from aerial view",
    "car on road from aerial view",
    "van vehicle from aerial view",
    "truck from aerial view",
    "three-wheeled tricycle from aerial view",
    "covered canopy tricycle from aerial view",
    "bus from aerial view",
    "motorcycle or scooter from aerial view",
]

NOVEL_INDICES = [2, 6, 7]  # bicycle, tricycle, awning-tricycle
BASE_INDICES = [i for i in range(len(CLASSES)) if i not in NOVEL_INDICES]


def evaluate_config(model_name, prompts, imgsz, conf=0.001, tag=""):
    print(f"\n=== Running [{tag}]: model={model_name}, imgsz={imgsz} ===")
    model = YOLOWorld(model_name)
    model.set_classes(prompts)

    device = 0 if torch.cuda.is_available() else "cpu"

    # Model complexity stats
    n_params = sum(p.numel() for p in model.model.parameters()) / 1e6

    coco_gt = COCO(str(COCO_GT_PATH))
    img_infos = coco_gt.loadImgs(coco_gt.getImgIds())

    # Warmup on first 5 images for accurate FPS
    warmup_paths = [str(DATA_DIR / "images" / info["file_name"]) for info in img_infos[:5]]
    for wp in warmup_paths:
        model.predict(wp, imgsz=imgsz, conf=0.01, device=device, half=(device == 0), verbose=False)
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    detections = []
    per_img_preds = {}  # image_id -> list of (x1, y1, x2, y2, cls, score)

    t0 = time.perf_counter()
    for idx, info in enumerate(img_infos):
        img_path = str(DATA_DIR / "images" / info["file_name"])
        res = model.predict(
            img_path,
            imgsz=imgsz,
            conf=conf,
            iou=0.6,
            max_det=300,
            device=device,
            half=(device == 0),
            verbose=False,
        )[0]
        boxes = res.boxes
        img_pred_vis = []
        if boxes is not None and len(boxes) > 0:
            xyxy = boxes.xyxy.cpu().numpy()
            scores = boxes.conf.cpu().numpy()
            clss = boxes.cls.cpu().numpy().astype(int)
            for (x1, y1, x2, y2), sc, c in zip(xyxy, scores, clss):
                w = float(x2 - x1)
                h = float(y2 - y1)
                if w <= 0 or h <= 0:
                    continue
                detections.append({
                    "image_id": info["id"],
                    "category_id": int(c),
                    "bbox": [float(x1), float(y1), w, h],
                    "score": float(sc),
                })
                if sc >= 0.15:
                    img_pred_vis.append((float(x1), float(y1), float(x2), float(y2), int(c), float(sc)))
        per_img_preds[info["id"]] = img_pred_vis
        if (idx + 1) % 150 == 0:
            print(f"  Processed {idx + 1}/{len(img_infos)} images...")

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    fps = len(img_infos) / elapsed

    # Run COCO evaluation
    if len(detections) == 0:
        return None, per_img_preds

    with contextlib.redirect_stdout(io.StringIO()):
        coco_dt = coco_gt.loadRes(detections)
        coco_eval = COCOeval(coco_gt, coco_dt, iouType="bbox")
        coco_eval.evaluate()
        coco_eval.accumulate()
        coco_eval.summarize()

    stats = coco_eval.stats  # 12 COCO metrics
    # Extract per-class AP@0.5 (iouThr index 0 = 0.50, areaRng index 0 = all, maxDets index 2 = 100)
    precision = coco_eval.eval["precision"]  # shape [T, R, K, A, M]
    per_class_ap50 = {}
    per_class_ap = {}
    for k, cname in enumerate(CLASSES):
        p50 = precision[0, :, k, 0, 2]
        p50_valid = p50[p50 > -1]
        per_class_ap50[cname] = float(np.mean(p50_valid) * 100) if len(p50_valid) > 0 else 0.0

        pall = precision[:, :, k, 0, 2]
        pall_valid = pall[pall > -1]
        per_class_ap[cname] = float(np.mean(pall_valid) * 100) if len(pall_valid) > 0 else 0.0

    base_ap50 = float(np.mean([per_class_ap50[CLASSES[i]] for i in BASE_INDICES]))
    novel_ap50 = float(np.mean([per_class_ap50[CLASSES[i]] for i in NOVEL_INDICES]))
    base_ap = float(np.mean([per_class_ap[CLASSES[i]] for i in BASE_INDICES]))
    novel_ap = float(np.mean([per_class_ap[CLASSES[i]] for i in NOVEL_INDICES]))

    result = {
        "tag": tag,
        "model": model_name,
        "imgsz": imgsz,
        "params_M": round(n_params, 2),
        "fps": round(fps, 1),
        "latency_ms": round(1000.0 / fps, 1),
        "mAP_50_95": round(float(stats[0]) * 100, 2),
        "mAP_50": round(float(stats[1]) * 100, 2),
        "mAP_75": round(float(stats[2]) * 100, 2),
        "AP_small": round(float(stats[3]) * 100, 2),
        "AP_medium": round(float(stats[4]) * 100, 2),
        "AP_large": round(float(stats[5]) * 100, 2),
        "mAP50_base": round(base_ap50, 2),
        "mAP50_novel": round(novel_ap50, 2),
        "mAP_base": round(base_ap, 2),
        "mAP_novel": round(novel_ap, 2),
        "per_class_ap50": {k: round(v, 2) for k, v in per_class_ap50.items()},
        "per_class_ap": {k: round(v, 2) for k, v in per_class_ap.items()},
        "total_detections": len(detections),
    }
    print(json.dumps({k: v for k, v in result.items() if not k.startswith("per_class")}, indent=2))
    return result, per_img_preds


def plot_per_class_ap(results_list):
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })
    fig, ax = plt.subplots(figsize=(12.5, 4.8), dpi=220)
    fig.patch.set_facecolor("white")

    x = np.arange(len(CLASSES))
    n_cfg = len(results_list)
    width = 0.78 / n_cfg
    palette = ["#4C78A8", "#F58518", "#54A24B", "#E45756"]

    for i, r in enumerate(results_list):
        vals = [r["per_class_ap50"][c] for c in CLASSES]
        offset = (i - (n_cfg - 1) / 2) * width
        bars = ax.bar(x + offset, vals, width=width * 0.92, label=r["tag"], color=palette[i % len(palette)], alpha=0.9)
        for b, v in zip(bars, vals):
            if v >= 1.0:
                ax.text(b.get_x() + b.get_width() / 2, v + 0.6, f"{v:.1f}", ha="center", va="bottom", fontsize=7.2, rotation=90)

    # Shade Novel class columns
    for ni in NOVEL_INDICES:
        ax.axvspan(ni - 0.45, ni + 0.45, color="#FCEAEA", alpha=0.55, zorder=0)

    xlabels = [f"{c}\n[Novel]" if i in NOVEL_INDICES else c for i, c in enumerate(CLASSES)]
    ax.set_xticks(x)
    ax.set_xticklabels(xlabels, rotation=15, ha="right", fontsize=9)
    ax.set_ylabel("Zero-Shot AP@0.5 (%)", fontweight="bold")
    ax.set_title("Per-Class Zero-Shot Detection Performance on VisDrone2019-DET-val (Base vs. Novel Highlighted)", fontweight="bold", pad=12)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)
    max_val = max(max(r["per_class_ap50"].values()) for r in results_list)
    ax.set_ylim(0, max_val * 1.25 + 5)
    ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#dddddd", fontsize=8.8)

    plt.tight_layout()
    out_path = FIG_DIR / "fig2_per_class_zeroshot_ap.png"
    plt.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close()
    print(f"Saved per-class AP figure to {out_path}")


def draw_boxes(img_pil, boxes, is_gt=True):
    im = img_pil.copy()
    draw = ImageDraw.Draw(im)
    color_map = {
        0: (46, 204, 113),   # pedestrian
        1: (39, 174, 96),    # people
        2: (231, 76, 60),    # bicycle (Novel)
        3: (52, 152, 219),   # car
        4: (41, 128, 185),   # van
        5: (155, 89, 182),   # truck
        6: (230, 126, 34),   # tricycle (Novel)
        7: (211, 84, 0),     # awning-tricycle (Novel)
        8: (241, 196, 15),   # bus
        9: (26, 188, 156),   # motor
    }
    w_img, h_img = im.size
    lw = max(2, int(round(min(w_img, h_img) / 360)))
    for b in boxes:
        if is_gt:
            x, y, w, h, c = b
            x1, y1, x2, y2 = x, y, x + w, y + h
        else:
            x1, y1, x2, y2, c, sc = b
        col = color_map.get(c, (255, 255, 255))
        draw.rectangle([x1, y1, x2, y2], outline=col, width=lw)
    return im


def generate_failure_case_grid(preds_640, preds_1280):
    coco_gt = COCO(str(COCO_GT_PATH))
    img_ids = coco_gt.getImgIds()

    # Pick 3 diverse & visually striking scenes:
    # 1) Dense small pedestrians/vehicles with huge recall gap
    # 2) Scene containing Novel classes (bicycle / tricycle / awning-tricycle)
    # 3) High-altitude wide-FOV traffic scene
    candidates = []
    for iid in img_ids:
        anns = coco_gt.loadAnns(coco_gt.getAnnIds(imgIds=[iid]))
        n_gt = len(anns)
        n_small = sum(1 for a in anns if a["area"] < 32 * 32)
        n_novel = sum(1 for a in anns if a["category_id"] in NOVEL_INDICES)
        n_pred_640 = len(preds_640.get(iid, []))
        n_pred_1280 = len(preds_1280.get(iid, []))
        info = coco_gt.loadImgs([iid])[0]
        candidates.append({
            "id": iid,
            "file_name": info["file_name"],
            "w": info["width"],
            "h": info["height"],
            "n_gt": n_gt,
            "n_small": n_small,
            "n_novel": n_novel,
            "n_pred_640": n_pred_640,
            "n_pred_1280": n_pred_1280,
            "recall_gap": n_gt - n_pred_640,
        })

    # Filter landscape images for clean uniform aspect ratio
    land = [c for c in candidates if c["w"] >= 1200 and c["w"] > c["h"] * 1.3]
    if len(land) < 3:
        land = candidates

    # Scene 1: Dense tiny crowd/traffic (many small objects, severe missed detections at 640, improved at 1280)
    s1 = sorted([c for c in land if 60 <= c["n_gt"] <= 160 and c["n_pred_640"] >= 3],
                key=lambda c: (c["n_small"] / max(1, c["n_gt"]), c["n_pred_1280"] - c["n_pred_640"]),
                reverse=True)[0]

    # Scene 2: Rich Novel categories (bicycle / tricycle / awning-tricycle)
    s2 = sorted([c for c in land if c["id"] != s1["id"] and 25 <= c["n_gt"] <= 90 and c["n_novel"] >= 5],
                key=lambda c: c["n_novel"], reverse=True)[0]

    # Scene 3: Wide-FOV multi-scale highway/intersection
    s3 = sorted([c for c in land if c["id"] not in {s1["id"], s2["id"]} and 30 <= c["n_gt"] <= 85 and c["n_pred_640"] >= 5],
                key=lambda c: c["recall_gap"], reverse=True)[0]

    selected = [
        (s1, "Case 1:\nDense Tiny Targets"),
        (s2, "Case 2:\nNovel Categories\n(Bicycle / Tricycle)"),
        (s3, "Case 3:\nWide-FOV Scale\n& Illumination Shift"),
    ]

    fig, axes = plt.subplots(3, 3, figsize=(15, 9.4), dpi=200)
    fig.patch.set_facecolor("white")

    col_titles = [
        "Ground Truth Annotations",
        "YOLO-Worldv2-S @ 640px (Zero-Shot)",
        "YOLO-Worldv2-S @ 1280px (Zero-Shot)",
    ]

    for row, (sc, row_label) in enumerate(selected):
        iid = sc["id"]
        img_path = DATA_DIR / "images" / sc["file_name"]
        img = Image.open(img_path).convert("RGB")
        anns = coco_gt.loadAnns(coco_gt.getAnnIds(imgIds=[iid]))
        gt_boxes = [(*a["bbox"], a["category_id"]) for a in anns]
        p640 = preds_640.get(iid, [])
        p1280 = preds_1280.get(iid, [])

        im_gt = draw_boxes(img, gt_boxes, is_gt=True)
        im_640 = draw_boxes(img, p640, is_gt=False)
        im_1280 = draw_boxes(img, p1280, is_gt=False)

        imgs_row = [
            (im_gt, f"GT: {sc['n_gt']} objs ({sc['n_small']} small, {sc['n_novel']} novel)"),
            (im_640, f"Detected (conf>=0.15): {len(p640)} / {sc['n_gt']}"),
            (im_1280, f"Detected (conf>=0.15): {len(p1280)} / {sc['n_gt']}"),
        ]

        for col, (im_show, sub_cap) in enumerate(imgs_row):
            ax = axes[row, col]
            ax.imshow(im_show)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor("#CCCCCC")
                sp.set_linewidth(0.8)
            if row == 0:
                ax.set_title(col_titles[col], fontsize=11, fontweight="bold", pad=8)
            ax.set_xlabel(sub_cap, fontsize=8.8, labelpad=4, color="#333333")
            if col == 0:
                ax.set_ylabel(row_label, fontsize=9.5, fontweight="bold", labelpad=6, color="#1F3A5F")

    plt.tight_layout(pad=1.0)
    out_path = FIG_DIR / "fig3_qualitative_failure_cases.png"
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Saved qualitative failure cases to {out_path}")


def main():
    print(f"PyTorch {torch.__version__}, CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    all_results = []

    # 1. Baseline: YOLO-Worldv2-S @ 640 (Standard Prompts)
    r1, preds_s640 = evaluate_config("yolov8s-worldv2.pt", CLASSES, imgsz=640, tag="YOLO-Worldv2-S (640, Std Prompt)")
    all_results.append(r1)

    # 2. Prompt Ablation: YOLO-Worldv2-S @ 640 (Aerial-Context Prompts)
    r2, _ = evaluate_config("yolov8s-worldv2.pt", AERIAL_PROMPTS, imgsz=640, tag="YOLO-Worldv2-S (640, Aerial Prompt)")
    all_results.append(r2)

    # 3. Resolution Scaling: YOLO-Worldv2-S @ 1280 (Standard Prompts)
    r3, preds_s1280 = evaluate_config("yolov8s-worldv2.pt", CLASSES, imgsz=1280, tag="YOLO-Worldv2-S (1280, Std Prompt)")
    all_results.append(r3)

    # 4. Capacity Scaling: YOLO-Worldv2-M @ 640 (Standard Prompts)
    r4, _ = evaluate_config("yolov8m-worldv2.pt", CLASSES, imgsz=640, tag="YOLO-Worldv2-M (640, Std Prompt)")
    all_results.append(r4)

    summary = {
        "hardware": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "dataset": "VisDrone2019-DET-val (548 images)",
        "base_classes": [CLASSES[i] for i in BASE_INDICES],
        "novel_classes": [CLASSES[i] for i in NOVEL_INDICES],
        "experiments": all_results,
    }
    out_json = RES_DIR / "zeroshot_metrics.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved all metrics to {out_json}")

    plot_per_class_ap(all_results)
    generate_failure_case_grid(preds_s640, preds_s1280)


if __name__ == "__main__":
    main()
