# Lightweight Open-vocabulary Small-object Detection for UAV Aerial Imagery

HKU 2026-27 MSc Individual Project (`2026-27-_CXCAI-01`).

## Repository Structure

```text
uav-ovd-visdrone/
├── scripts/
│   ├── 01_eda_visdrone.py             # VisDrone2019-DET-val statistics, COCO export & EDA figure
│   └── 02_eval_yoloworld_zeroshot.py  # YOLO-Worldv2 zero-shot evaluation & qualitative comparisons
├── figures/                           # Generated EDA and zero-shot benchmark figures
├── results/                           # Summary JSON metrics (visdrone_eda_stats.json, zeroshot_metrics.json)
└── requirements.txt                   # Python dependencies
```

## Setup

```bash
# Create Python 3.11 virtual environment and install PyTorch with CUDA
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

## Usage

Download `VisDrone2019-DET-val` into `data/VisDrone2019-DET-val/` (containing `images/` and `annotations/`), then run:

```bash
# 1. Parse annotations, export COCO GT, and generate EDA statistics/figure
python scripts/01_eda_visdrone.py

# 2. Run YOLO-Worldv2 zero-shot benchmarks and generate qualitative comparisons
python scripts/02_eval_yoloworld_zeroshot.py
```
