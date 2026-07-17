# Watermark-YOLO26: Content-Adaptive Image Watermarking via YOLO26 Instance Segmentation

**MMM 2027 Submission**

## Overview
This project proposes a content-adaptive image watermarking framework that leverages YOLO26-seg (ultralytics) instance segmentation to guide DCT-domain Quantization Index Modulation (QIM) watermark embedding. Semantic instances detected by YOLO26 receive higher embedding strength, while background regions receive lower strength — enabling graceful degradation under localized tampering.

## Core Innovation
- **YOLO26-seg → Instance-aware strength map** → Content-adaptive watermark embedding
- **DCT-QIM** → Classic robust watermarking with 99.5% bit accuracy
- **Blind extraction** → No original image required at detection

## Quick Start
```bash
pip install ultralytics opencv-python pywavelets numpy pillow tqdm
python run_experiments.py
```

## Results (100 COCO images, delta=15)
| Experiment | Bit Accuracy |
|:-----------|:------------:|
| Uniform embedding | **99.5%** |
| JPEG q=75 | **99.0%** |
| JPEG q=50 | 73.9% |
| Gaussian noise σ=0.01 | **99.1%** |
| Gaussian noise σ=0.05 | 84.1% |

## Repository Structure
```
watermark-yolo26/
├── README.md
├── requirements.txt
├── code/
│   ├── dct_watermark.py      ← DCT-QIM embedder/extractor
│   ├── strength_map.py       ← YOLO26-seg strength map generator
│   ├── run_experiments.py    ← One-click experiment suite
│   └── utils.py              ← Helper functions
├── data/                     ← ✅ Already prepared (symlinks to existing)
├── results/
└── figures/
```
