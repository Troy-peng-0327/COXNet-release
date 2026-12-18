# COXNet: Cross-Layer Fusion With Adaptive Alignment and Scale Integration for RGBT Tiny Object Detection

**IEEE Transactions on Circuits and Systems for Video Technology**, Vol. 36, No. 1, pp. 596–608, January 2026

[![Project Page](https://img.shields.io/badge/Project-Page-00674F)](https://troy-peng-0327.github.io/COXNet-release/)
[![GitHub Repository](https://img.shields.io/badge/GitHub-Repository-181717?logo=github)](https://github.com/Troy-peng-0327/COXNet-release)
[![paper](https://img.shields.io/badge/IEEE%20TCSVT-2026-blue)](https://doi.org/10.1109/TCSVT.2025.3595147)
[![arXiv](https://img.shields.io/badge/arXiv-2508.09533-b31b1b)](https://arxiv.org/pdf/2508.09533)

**Authors:** Peiran Peng, Tingfa Xu, Liqiang Song, Mengqi Zhu, Yuqiang Fang, Jianan Li

---

## Introduction

COXNet is an RGBT tiny object detection framework that jointly addresses cross-modal fusion, misalignment, and scale variation in drone-based multi-spectral imagery. The core innovations are: **(1) CLFM** (Cross-Layer Fusion Module), which leverages wavelet decomposition to align and fuse complementary RGB and thermal features across pyramid levels; **(2) DASR** (Dynamic Alignment and Scale Refinement), which recalibrates spatial correspondences and integrates multi-scale contextual cues for robust tiny object localization; and **(3) a GeoShape-based label assignment strategy** that better fits the irregular geometry of tiny aerial targets, improving recall under severe scale imbalance.

![Visible and thermal inputs with magnified misalignment examples and detection comparisons](resources/coxnet/tiny-object-challenges.webp)

*Paper Fig. 1. Cross-modal misalignment and its effect on tiny-object detection.*

![COXNet architecture with separate visible and thermal backbones and details of CLFM and DASR](resources/coxnet/architecture.png)

*Paper Fig. 3. COXNet architecture, including the CLFM and DASR modules.*

---

## Main Results

### RGBTDronePerson

[[Dataset Link](https://nnnnerd.github.io/RGBTDronePerson/)]

![Bubble chart comparing detection accuracy, inference speed, and FLOPs on RGBTDronePerson](resources/coxnet/performance-efficiency.png)

*Paper Fig. 2. Accuracy and inference speed on RGBTDronePerson. Bubble size indicates FLOPs.*

| Method | mAP25 | mAP50 (all) | mAP50 (tiny) | mAP50 (tiny1) | mAP50 (tiny2) | mAP50 (tiny3) | mAP50 (small) | FLOPs (G) | FPS |
|--------|-------|-------------|--------------|---------------|---------------|---------------|---------------|-----------|-----|
| Cascade R-CNN | 42.47 | 31.55 | 31.99 | 0.00 | 29.43 | 37.77 | 33.61 | 76.23 | 11.8 |
| RetinaNet | 38.92 | 22.87 | 23.34 | 4.69 | 13.57 | 32.66 | 15.77 | 49.48 | 19.4 |
| FCOS | 45.21 | 29.89 | 30.71 | 9.40 | 22.73 | 34.87 | 26.00 | 78.32 | 19.2 |
| ATSS | 53.14 | 36.24 | 37.47 | 16.92 | 24.16 | 43.59 | 24.62 | 48.73 | 19.0 |
| GFL | 56.91 | 39.74 | 41.67 | 12.47 | 30.23 | 47.68 | 26.72 | 49.22 | 18.7 |
| FCOS w/ RFLA | 51.41 | 38.20 | 39.45 | 25.87 | 30.93 | 44.31 | 25.32 | 110.62 | 13.9 |
| QueryDet | 55.16 | 37.07 | 37.75 | 17.89 | 24.90 | 44.05 | 25.52 | 121.67 | 12.8 |
| TINet | 40.34 | 28.30 | 28.60 | 0.00 | 24.12 | 34.99 | 34.97 | 92.80 | 13.0 |
| CFT | 37.32 | 22.69 | 22.83 | 16.72 | 18.14 | 27.52 | 8.14 | 112.02 | 10.8 |
| HRFuser | 33.24 | 22.23 | 22.50 | 0.00 | 26.73 | 26.26 | 23.85 | 54.17 | 4.5 |
| QFDet | 57.34 | 42.08 | 44.04 | 20.27 | 30.09 | 50.36 | 26.78 | 81.43 | 14.2 |
| QFDet* | 61.62 | 46.72 | 48.75 | 22.15 | 37.91 | 53.71 | 28.41 | 242.82 | 5.7 |
| **COXNet (Ours)** | **59.01** | **45.57** | **47.18** | **27.37** | **35.55** | **52.56** | **29.74** | **51.27** | **17.6** |
| **COXNet* (Ours)** | **62.76** | **50.04** | **51.82** | **23.08** | **40.10** | **56.76** | **30.89** | **123.59** | **12.9** |

† indicates methods adapted for the RGBT baseline detector. * denotes models utilizing detection heads with P2-P6 feature maps.

![Qualitative detection comparison of GFL, QFDet, and COXNet on RGBTDronePerson](resources/coxnet/rgbtdroneperson-detections.webp)

*Paper Fig. 5. RGBTDronePerson detection examples under low light, occlusion, and background clutter.*

### VTUAV-det

[[Dataset Link](https://nnnnerd.github.io/RGBTDronePerson/)]

| Method | mAP | mAP50 | mAP75 | mAPs | mAPm | mAPl | FPS |
|--------|-----|-------|-------|------|------|------|-----|
| ATSS | 21.4 | 52.7 | 13.9 | 5.9 | 20.8 | 45.2 | 25.1 |
| GFL | 29.8 | 67.8 | 22.2 | 10.3 | 27.9 | 55.7 | 23.6 |
| QueryDet | 29.5 | 68.9 | 20.2 | 7.8 | 29.9 | 53.5 | 14.6 |
| CFT | 8.7 | 29.3 | 2.4 | 3.9 | 8.5 | 23.4 | 8.3 |
| HRFuser | 25.9 | 55.9 | 20.1 | 2.7 | 27.9 | 51.9 | 5.6 |
| TINet | 26.8 | 59.4 | 20.1 | 1.2 | 29.0 | 53.7 | 14.5 |
| QFDet | 31.1 | 70.4 | 22.9 | 12.5 | 20.4 | 56.8 | 15.3 |
| QFDet* | 33.3 | 75.5 | 24.2 | 18.1 | 32.4 | 57.2 | 9.4 |
| **COXNet (Ours)** | **31.5** | **71.8** | **23.1** | **15.3** | **30.6** | **56.0** | **21.2** |
| **COXNet* (Ours)** | **33.5** | **76.1** | **25.1** | **18.6** | **32.6** | **56.8** | **15.0** |

![Qualitative detection comparison on VTUAV-det in cluttered and occluded scenes](resources/coxnet/vtuav-det-detections.webp)

*Paper Fig. 6. VTUAV-det detection examples in cluttered scenes with occlusion.*

### NII-CU

[[Dataset Link](https://www.okutama-segmentation.org/)]

| Method | mAP | mAP50 | mAP75 | FPS |
|--------|-----|-------|-------|-----|
| ATSS | 54.6 | 95.5 | 55.0 | 24.1 |
| GFL | 61.0 | 96.7 | 71.2 | 19.6 |
| CFT | 51.2 | 95.1 | 58.7 | 9.2 |
| QFDet | 58.3 | 96.7 | 65.3 | 17.3 |
| QFDet* | 63.7 | 97.6 | 76.4 | 10.3 |
| **COXNet (Ours)** | **61.4** | **98.2** | **70.5** | **17.9** |
| **COXNet* (Ours)** | **65.4** | **97.9** | **79.6** | **13.1** |

![Qualitative detection comparison on NII-CU under low light and occlusion](resources/coxnet/nii-cu-detections.webp)

*Paper Fig. 7. NII-CU detection examples under low light and occlusion.*

---

## Installation

**Requirements:** CUDA 11.3 · Python 3.9.18

**Step 1 — Clone the repository**

```bash
git clone https://github.com/your-username/COXNet-release.git
cd COXNet-release
```

**Step 2 — Install PyTorch**

```bash
pip install torch==1.10.0+cu113 torchvision==0.11.1+cu113 \
    -f https://download.pytorch.org/whl/torch_stable.html
```

**Step 3 — Install mmcv-full**

```bash
pip install mmcv-full==1.7.0 \
    -f https://download.openmmlab.com/mmcv/dist/cu113/torch1.10/index.html
```

**Step 4 — Install remaining dependencies**

```bash
pip install -r requirements.txt
pip install setuptools==59.5.0 --force-reinstall
python setup.py develop
```

---

## Dataset Preparation

COXNet is evaluated on three RGBT benchmarks:

| Dataset | Description | Link |
|---------|-------------|------|
| **RGBTDronePerson** | Drone-based RGB-thermal person detection | [Project page](https://nnnnerd.github.io/RGBTDronePerson/) |
| **VTUAV-det** | Aerial vehicle and UAV detection | [Project page](https://nnnnerd.github.io/RGBTDronePerson/) |
| **NII-CU** | 6,000 RGBT image pairs with 19,000 annotated instances (pedestrian, vehicle, cyclist) | [Dataset](https://www.okutama-segmentation.org/) |

Organize datasets under `data/` as follows:

```
data/
├── RGBTDronePerson/
│   ├── train/
│   │   ├── visible/
│   │   └── infrared/
│   └── val/
│       ├── visible/
│       └── infrared/
└── VTUAV/
    ├── train/
    └── val/
```

Update the `data_root` paths in the corresponding config files under `configs/_base_/datasets/` before training.

---

## Training

The standard RGBTDronePerson configuration uses GeoShape for label
assignment. It scores the anchor and decoded prediction against each ground-truth
box and uses the higher similarity. To run the earlier SimDW variant, add
`--cfg-options model.train_cfg.assigner.iou_mode=simdw` to the training command.

**Single GPU**

```bash
python tools/train.py --config configs/coxnet/coxnet_r50_fpn_1x_rgbtdroneperson.py
```

**Multi-GPU (e.g., 4 GPUs)**

```bash
bash tools/dist_train.sh configs/coxnet/coxnet_r50_fpn_1x_rgbtdroneperson.py 4
```

Available configs:

```
configs/coxnet/
├── coxnet_r50_fpn_1x_rgbtdroneperson.py
├── coxnet_star_r50_fpn_1x_rgbtdroneperson.py
├── coxnet_r50_fpn_1x_vtuav.py
└── coxnet_star_r50_fpn_1x_vtuav.py
```

---

## Evaluation

The GeoShape RGBTDronePerson rerun reached **46.55% mAP50 (all)** and
**47.89% mAP50 (tiny)** at epoch 9. The checkpoint and the corresponding
12-epoch training log are available in the
[GeoShape release](https://github.com/Troy-peng-0327/COXNet-release/releases/tag/geoshape-rgbtdroneperson).

```bash
python tools/test.py \
    --config configs/coxnet/coxnet_r50_fpn_1x_rgbtdroneperson.py \
    --checkpoint coxnet-r50-rgbtdroneperson-geoshape-epoch9.pth \
    --eval bbox
```

---

## Citation

If you find this work useful, please cite:

```bibtex
@ARTICLE{11108306,
  author={Peng, Peiran and Xu, Tingfa and Song, Liqiang and Zhu, Mengqi and Fang, Yuqiang and Li, Jianan},
  journal={IEEE Transactions on Circuits and Systems for Video Technology},
  title={COXNet: Cross-Layer Fusion With Adaptive Alignment and Scale Integration for RGBT Tiny Object Detection},
  year={2026},
  volume={36},
  number={1},
  pages={596-608},
  keywords={Object detection;Cross layer design;Feature extraction;Accuracy;Semantics;Location awareness;Discrete wavelet transforms;Fuses;Videos;Transformers;RGBT imagery;tiny object detection;multimodal fusion;spatial misalignment correction},
  doi={10.1109/TCSVT.2025.3595147}
}
```

---

## Acknowledgement

This work was supported by the Natural Science Foundation of Chongqing, China, under Grant cstc2021jcyj-msxmX1130.

This codebase is built upon [MMDetection](https://github.com/open-mmlab/mmdetection). We thank the OpenMMLab team for their excellent open-source framework.
