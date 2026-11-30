import json
import os
from pathlib import Path
from collections import Counter
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

PROJ_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJ_DIR / "data" / "VisDrone2019-DET-val"
FIG_DIR = PROJ_DIR / "figures"
RES_DIR = PROJ_DIR / "results"
FIG_DIR.mkdir(parents=True, exist_ok=True)
RES_DIR.mkdir(parents=True, exist_ok=True)

# Official VisDrone2019-DET classes (raw category_id 1..10 -> 0..9)
CLASSES = [
    "pedestrian",       # 0 (Base)
    "people",           # 1 (Base)
    "bicycle",          # 2 (Novel)
    "car",              # 3 (Base)
    "van",              # 4 (Base)
    "truck",            # 5 (Base)
    "tricycle",         # 6 (Novel)
    "awning-tricycle",  # 7 (Novel)
    "bus",              # 8 (Base)
    "motor",            # 9 (Base)
]

# Proposed OVD Split: 7 Base + 3 Novel
# Novel classes chosen to cover micro-scale, fine-grained, and visually distinct UAV targets
NOVEL_CLASSES = {"bicycle", "tricycle", "awning-tricycle"}
BASE_CLASSES = [c for c in CLASSES if c not in NOVEL_CLASSES]


def parse_and_export():
    img_dir = DATA_DIR / "images"
    ann_dir = DATA_DIR / "annotations"

    coco = {
        "info": {"description": "VisDrone2019-DET-val COCO format"},
        "images": [],
        "annotations": [],
        "categories": [{"id": i, "name": name} for i, name in enumerate(CLASSES)],
    }

    class_counts = Counter()
    areas = []
    rel_areas = []  # box_area / img_area
    widths = []
    heights = []
    boxes_per_img = []
    img_resolutions = Counter()

    ann_id = 1
    img_files = sorted(img_dir.glob("*.jpg"))
    for img_id, img_path in enumerate(img_files, start=1):
        with Image.open(img_path) as im:
            w_img, h_img = im.size
        img_resolutions[(w_img, h_img)] += 1
        coco["images"].append({
            "id": img_id,
            "file_name": img_path.name,
            "width": w_img,
            "height": h_img,
        })

        ann_path = ann_dir / f"{img_path.stem}.txt"
        n_valid = 0
        if ann_path.exists():
            with open(ann_path, "r", encoding="utf-8") as f:
                for line in f:
                    parts = line.strip().split(",")
                    if len(parts) < 6:
                        continue
                    x, y, w, h, score, cat = map(int, parts[:6])
                    # VisDrone official: cat==0 (ignored) or cat==11 (others) skipped; score==0 skipped
                    if cat < 1 or cat > 10 or w <= 0 or h <= 0 or score == 0:
                        continue
                    cat_idx = cat - 1
                    area = w * h
                    class_counts[CLASSES[cat_idx]] += 1
                    areas.append(area)
                    rel_areas.append(area / (w_img * h_img))
                    widths.append(w)
                    heights.append(h)
                    n_valid += 1

                    coco["annotations"].append({
                        "id": ann_id,
                        "image_id": img_id,
                        "category_id": cat_idx,
                        "bbox": [float(x), float(y), float(w), float(h)],
                        "area": float(area),
                        "iscrowd": 0,
                    })
                    ann_id += 1
        boxes_per_img.append(n_valid)

    coco_path = RES_DIR / "visdrone_val_coco.json"
    with open(coco_path, "w", encoding="utf-8") as f:
        json.dump(coco, f)

    areas_np = np.array(areas, dtype=np.float64)
    small_mask = areas_np < 32 * 32
    med_mask = (areas_np >= 32 * 32) & (areas_np < 96 * 96)
    large_mask = areas_np >= 96 * 96
    tiny_mask = areas_np < 16 * 16

    stats = {
        "num_images": len(img_files),
        "num_instances": int(len(areas_np)),
        "avg_instances_per_image": float(np.mean(boxes_per_img)),
        "max_instances_per_image": int(np.max(boxes_per_img)),
        "median_box_area_px2": float(np.median(areas_np)),
        "median_box_side_px": float(np.sqrt(np.median(areas_np))),
        "tiny_lt_16x16_pct": float(np.mean(tiny_mask) * 100),
        "small_lt_32x32_pct": float(np.mean(small_mask) * 100),
        "medium_32_96_pct": float(np.mean(med_mask) * 100),
        "large_gt_96x96_pct": float(np.mean(large_mask) * 100),
        "class_counts": {c: int(class_counts[c]) for c in CLASSES},
        "base_classes": BASE_CLASSES,
        "novel_classes": sorted(list(NOVEL_CLASSES)),
        "top_resolutions": [
            {"width": k[0], "height": k[1], "count": v}
            for k, v in img_resolutions.most_common(5)
        ],
    }

    with open(RES_DIR / "visdrone_eda_stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    # Plotting publication-style 2-panel EDA figure
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=220)
    fig.patch.set_facecolor("white")

    # Panel A: Class distribution (sorted descending) with Base vs Novel color coding
    sorted_items = sorted(stats["class_counts"].items(), key=lambda kv: kv[1], reverse=True)
    names = [k for k, _ in sorted_items]
    counts = [v for _, v in sorted_items]
    colors = ["#E05A47" if n in NOVEL_CLASSES else "#2B5C8F" for n in names]

    bars = ax1.barh(names[::-1], counts[::-1], color=colors[::-1], height=0.68, edgecolor="none")
    ax1.set_xlabel("Number of Annotated Instances", fontweight="bold")
    ax1.set_title("(a) Class Imbalance & Proposed Base/Novel OVD Split", fontweight="bold", pad=10)
    ax1.grid(axis="x", linestyle="--", alpha=0.35)
    ax1.set_axisbelow(True)
    max_c = max(counts)
    ax1.set_xlim(0, max_c * 1.18)

    for bar in bars:
        val = int(bar.get_width())
        pct = val / stats["num_instances"] * 100
        ax1.text(val + max_c * 0.015, bar.get_y() + bar.get_height() / 2,
                 f"{val:,} ({pct:.1f}%)", va="center", fontsize=8.5, color="#222222")

    p_base = mpatches.Patch(color="#2B5C8F", label="Base Classes (7, Training Seen)")
    p_novel = mpatches.Patch(color="#E05A47", label="Novel Classes (3, Unseen Eval)")
    ax1.legend(handles=[p_base, p_novel], loc="lower right", frameon=True, facecolor="white", edgecolor="#dddddd", fontsize=8.8)

    # Panel B: Equivalent side length (sqrt(area)) distribution with COCO scale thresholds
    eq_side = np.sqrt(areas_np)
    bins = np.linspace(0, 140, 45)
    ax2.hist(np.clip(eq_side, 0, 140), bins=bins, color="#3B8EA5", alpha=0.82, edgecolor="white", linewidth=0.5)
    ax2.axvline(16, color="#D9534F", linestyle="--", linewidth=1.6, label=f"Tiny (<16 px): {stats['tiny_lt_16x16_pct']:.1f}%")
    ax2.axvline(32, color="#E67E22", linestyle="--", linewidth=1.8, label=f"COCO Small (<32 px): {stats['small_lt_32x32_pct']:.1f}%")
    ax2.axvline(96, color="#2E7D32", linestyle="--", linewidth=1.6, label=f"COCO Medium (32-96 px): {stats['medium_32_96_pct']:.1f}%")

    ax2.set_xlabel("Object Equivalent Side Length $\\sqrt{w \\times h}$ (pixels, clipped at 140)", fontweight="bold")
    ax2.set_ylabel("Number of Instances", fontweight="bold")
    ax2.set_title("(b) Severe Small-Object Dominance in VisDrone2019-DET-val", fontweight="bold", pad=10)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.set_axisbelow(True)

    # Highlight summary box
    summary_text = (
        f"Total Images: {stats['num_images']}\n"
        f"Total Objects: {stats['num_instances']:,}\n"
        f"Avg / Img: {stats['avg_instances_per_image']:.1f} (Max: {stats['max_instances_per_image']})\n"
        f"Median Size: {stats['median_box_side_px']:.1f} × {stats['median_box_side_px']:.1f} px\n"
        f"Large (>96 px): {stats['large_gt_96x96_pct']:.1f}%"
    )
    ax2.text(
        0.97, 0.52, summary_text, transform=ax2.transAxes,
        fontsize=8.8, va="top", ha="right",
        bbox=dict(boxstyle="round,pad=0.5", facecolor="#F8F9FA", edgecolor="#CCCCCC")
    )
    ax2.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#dddddd", fontsize=8.5)

    plt.tight_layout(pad=1.8)
    out_fig = FIG_DIR / "fig1_visdrone_eda.png"
    plt.savefig(out_fig, dpi=220, bbox_inches="tight")
    plt.close()

    print(json.dumps(stats, indent=2))
    print(f"Saved COCO json to {coco_path} and figure to {out_fig}")


if __name__ == "__main__":
    parse_and_export()
