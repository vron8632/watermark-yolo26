# Watermark-YOLO26: Content-Adaptive DCT-QIM Watermarking

**MMM 2027 Submission** — YOLO26-seg guided content-adaptive DCT-QIM watermarking.

## Innovation
YOLO26-seg detects semantic instances → generates strength map → DCT-QIM embeds 64-bit message with instance-aware strength → weighted voting extraction.

## Results (200 COCO images, delta=15)

| Experiment | Bit Accuracy |
|:-----------|:------------:|
| Uniform embedding | **99.6%** |
| JPEG q=95 | **99.4%** |
| JPEG q=75 | **99.2%** |
| JPEG q=50 | 74.4% |
| Noise σ=0.01 | **99.2%** |
| Noise σ=0.02 | **98.8%** |
| Noise σ=0.05 | 84.0% |
| Capacity 256 bits | **98.4%** |
| PSNR | **45.9 dB** |

## Quick Start
```bash
pip install -r requirements.txt
python code/run_experiments.py
```

## Structure
```
watermark-yolo26/
├── code/
│   ├── dct_watermark.py    ← DCT-QIM embedder/extractor
│   ├── strength_map.py     ← YOLO26-seg strength map
│   └── run_experiments.py  ← Full experiment suite
├── prompts/                ← Figure prompts for GPT Image2
├── latex/                  ← LNCS template (cls + bst)
├── results/
├── README.md
└── requirements.txt
```

## Citation
```
@inproceedings{ouyang2027watermark,
  title={Content-Adaptive Image Watermarking via YOLO Instance Segmentation},
  author={Ouyang, Pan and Ouyang, Junlin},
  booktitle={MMM},
  year={2027}
}
```
