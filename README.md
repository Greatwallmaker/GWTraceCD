<div align="center">

# GWTraceCD (WallTopoCD): Shift-Tolerant and Orientation-Aware Change Detection of the Ming Great Wall from Multi-Era Satellite Imagery

[![PyTorch](https://img.shields.io/badge/PyTorch-%3E%3D2.2-EE4C2C.svg)](https://pytorch.org/)
[![Code License: MIT](https://img.shields.io/badge/Code%20License-MIT-green.svg)](LICENSE)
[![Dataset: Hugging Face Gated](https://img.shields.io/badge/Dataset-HF%20Gated%20Access-yellow.svg)](https://huggingface.co/datasets/TanWeiJie123/GW3633-KH23)
[![DOI](https://img.shields.io/badge/DOI-10.57967%2Fhf%2F12488-blue.svg)](https://doi.org/10.57967/hf/12488)
[![Data License: CC BY-NC-SA 4.0](https://img.shields.io/badge/Data%20License-CC%20BY--NC--SA%204.0-blue.svg)](docs/DATA_USE_AGREEMENT.md)

Official PyTorch implementation, unified evaluation suite, cross-era 1970s KH-9 screening pipeline, and benchmark documentation for **GWTraceCD** (codebase package `walltopocd` / class `WallTopoCD`), **GW3633**, and **KH23**.

</div>

> **Naming correspondence (Paper ↔ Codebase):** The manuscript refers to this framework as **GWTraceCD** (and its binary-change-only variant as **Change-only**), while the Python package retains the original repository namespace `walltopocd` / `WallTopoCD` for checkpoint compatibility (`BSD` ↔ `BiLocalMatchBlock` / `bsc`, `AOPF` ↔ `OrientStripBlock` / `oacp`, `TSFF` ↔ `dad` / `dis`+`app` branches, `TAL` ↔ `WallTopoCriterion`, `Change-only` ↔ `BCD-only` / `use_ab_labels=False`).

![WallTopoCD Overall Architecture](assets/fig2_architecture.jpg)

---

## News

- **[2026-12]** Released the complete PyTorch codebase of **WallTopoCD** (dual-stream DINOv3 ViT-L/16 + high-resolution convolutional detail pyramid, single-date wall & tangent priors, null-state **BSD**, four-axis **AOPF**, parallel **TSFF**, Topology-Aware Loss **TAL**, unified 4-family linear evaluation, and 50-year **KH23** cross-era fine-tuning & Dual-View screening pipeline, plus 3 anonymized GW3633 sample pairs for zero-download smoke verification).
- **[2026-12]** Archived the standardized **GW3633 & KH23 (v1.0)** benchmarks on **Hugging Face Gated Access (Manual Approval)** at <https://huggingface.co/datasets/TanWeiJie123/GW3633-KH23> (DOI: [`10.57967/hf/12488`](https://doi.org/10.57967/hf/12488); `CC BY-NC-SA 4.0` + Bilingual Data Use Agreement; see [docs/DATASET_CARD.md](docs/DATASET_CARD.md) and [docs/DATA_USE_AGREEMENT.md](docs/DATA_USE_AGREEMENT.md)). **Note:** Access requests will be approved **only after the associated paper is formally published** (requests submitted before publication will not be approved).
- **[Upcoming]** Pretrained WallTopoCD checkpoints and formal paper BibTeX will be linked here upon manuscript publication.

---

## Method Overview

Monitoring narrow `3–12 px` Ming Great Wall ramparts across multi-temporal sub-meter RGB imagery (`2005–2025`) and declassified `1972–1974` **KH-9 Hexagon** reconnaissance film faces four coupled challenges: (i) extreme linear sparsity (`<0.5%` changed pixels) where repeated downsampling blurs narrow wall traces; (ii) residual `2–4 px` off-nadir mountain relief shifts that trigger double-edge false alarms under direct feature differencing; (iii) strong seasonal appearance shifts and temporal boundary asymmetry between disappearing and newly exposed segments; and (iv) a five-decade panchromatic-film-to-RGB sensor gap with `~3 m` residual non-rigid alignment error.

![Study Area and Spatiotemporal Coverage](assets/fig1_study_area.png)

**WallTopoCD** addresses these challenges through four coupled components trained under **Topology-Aware Loss (TAL)**:

1. **Dual-Stream Encoder & Single-Date Geometric Priors**: Fuses a satellite-pretrained **DINOv3 ViT-L/16 (SAT-493M)** semantic stream (last six blocks fine-tuned) with a six-channel high-resolution convolutional detail stream (normalized RGB + `11×11` local relative luminance + `11×11` local relative ExG + Sobel gradient magnitude) through an FPN, supervised by single-date wall probability maps $P_t$ and $180^\circ$-invariant double-angle tangent fields $O^t = (\cos 2\theta_t, \sin 2\theta_t)$.
2. **Bidirectional Shift Difference (`BSD`)**: Performs bidirectional local $5\times 5$ (`r=2`) cosine-similarity matching at scales $64\times 64$ and $128\times 128$ with a shared learnable scalar **null-match logit** ($z_0$), suppressing bounded relief offsets on intact walls while preserving genuine change residuals and signed wall-probability discrepancies.
3. **Adaptive Orientation Prior Fusion (`AOPF`)**: Projects the composite wall-tangent field $\bar{O}$ onto four directional axes ($0^\circ, 90^\circ, 45^\circ, 135^\circ$) and combines the analytical directional prior with learned change features to route anisotropic strip convolutions along curved mountain corridors.
4. **Temporal-Specific Feature Fusion (`TSFF`) & `TAL`**: Two parallel high-resolution decoding branches ($256\times 256, 512\times 512$) anchor disappearing segments to $T_1$ features ($P_c^1$) and newly exposed or restored segments to $T_2$ features ($P_c^2$), trained jointly with spatially weighted BCE+Dice, average-pooled unbiased **Soft-clDice**, and auxiliary single-date / directional / orientation supervision.

| BSD Module | AOPF Module | Change Refinement Head |
| :---: | :---: | :---: |
| ![BSD](assets/fig3_bsd.jpg) | ![AOPF](assets/fig4_aopf.jpg) | ![Refinement](assets/fig5_refinement.jpg) |

---

## Main Benchmark Results

### 1. Modern Great Wall Benchmark (`GW3633`, 727 Test Pairs, Threshold 0.5)

| Method | F1 $\uparrow$ | IoU$_1$ $\uparrow$ | CL\_F1 $\uparrow$ | CL\_IoU $\uparrow$ | Relax-F1 $\uparrow$ | $N_{\mathrm{cc}}^\star$ (GT: 379) | $L_{\max}^\star$ (GT: 563) | UT-FAR (\%) $\downarrow$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| SNUNet | 0.4188 | 0.2649 | 0.5742 | 0.4027 | 0.6039 | 3338 | 663 | **3.87** |
| BIT-CD | 0.4762 | 0.3125 | 0.6710 | 0.5048 | 0.6714 | 1369 | 502 | 18.06 |
| SLAFormer | 0.5254 | 0.3563 | 0.7118 | 0.5525 | 0.7319 | 2465 | 994 | 4.52 |
| ChangeRD | 0.5308 | 0.3613 | 0.7399 | 0.5871 | 0.7323 | 497 | 697 | 6.02 |
| SEIFNet | 0.5372 | 0.3672 | 0.7434 | 0.5916 | 0.7358 | 485 | 517 | 4.09 |
| ChangeMamba | 0.5608 | 0.3896 | 0.7649 | 0.6193 | 0.7595 | 451 | **580** | 7.31 |
| **WallTopoCD (BCD-only)** | 0.6005 | 0.4291 | 0.8131 | 0.6851 | 0.8016 | 387 | 604 | 5.38 |
| **WallTopoCD** | **0.6138** | **0.4428** | **0.8285** | **0.7073** | **0.8162** | **379** | 585 | 4.30 |

### 2. External Public Urban Road Benchmark (`WRCD`, 980 Test Pairs, Threshold 0.5)

| Method | F1 $\uparrow$ | IoU$_1$ $\uparrow$ | CL\_F1 $\uparrow$ | CL\_IoU $\uparrow$ | Relax-F1 $\uparrow$ | $N_{\mathrm{cc}}^\star$ (GT: 277) | $L_{\max}^\star$ (GT: 1492) | UT-FAR (\%) $\downarrow$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| STANet | 0.5446 | 0.3742 | 0.6267 | 0.4564 | 0.6306 | 248 | 960 | **3.57** |
| BIT-CD | 0.5764 | 0.4049 | 0.6384 | 0.4688 | 0.6721 | 686 | 1126 | 15.81 |
| SLAFormer | 0.5795 | 0.4080 | 0.5498 | 0.3792 | 0.6677 | 4822 | 3710 | 15.70 |
| ChangeRD | 0.5905 | 0.4190 | 0.6123 | 0.4412 | 0.6791 | 543 | 1429 | 18.19 |
| ChangeMamba | 0.6423 | 0.4730 | 0.6769 | 0.5115 | 0.7294 | 542 | 1541 | 13.20 |
| **WallTopoCD (BCD-only)** | 0.6439 | 0.4748 | 0.6722 | 0.5062 | 0.7324 | 519 | 1470 | 19.14 |
| **WallTopoCD** | **0.7221** | **0.5651** | **0.7390** | **0.5861** | **0.8080** | **274** | **1492** | 6.06 |

### 3. Five-Decade Cross-Era Transfer (`KH-Eval14`, 14 Unseen Corridors, 46 Segments, 7.27 km)

| Regime & Method ($\theta = 0.15$) | Event Rec. (Exact) $\uparrow$ | Len.-Wt. Event Rec. $\uparrow$ | CL\_Comp $\uparrow$ | Relax-F1 $\uparrow$ | Relax-F$_2$ $\uparrow$ | Flagged Area $\downarrow$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| *Zero-Shot:* ChangeMamba (Dual-View) | 11/46 (23.9\%) | 35.9\% | 0.1579 | 0.0773 | 0.1090 | 0.56\% |
| *Zero-Shot:* WallTopoCD (Dual-View) | 31/46 (67.4\%) | 81.5\% | 0.4349 | 0.0822 | 0.1597 | 2.00\% |
| *Fine-Tuned:* SEIFNet (Dual-View, best baseline) | 33/46 (71.7\%) | 85.6\% | 0.3549 | 0.0962 | 0.1710 | 1.20\% |
| *Fine-Tuned:* WallTopoCD (Direct) | 35/46 (76.1\%) | 87.6\% | 0.4374 | **0.1563** | 0.2523 | 0.82\% |
| *Fine-Tuned:* WallTopoCD (Pan) | 36/46 (78.3\%) | 89.9\% | 0.4647 | 0.1558 | **0.2567** | 0.86\% |
| ***Fine-Tuned:* WallTopoCD (Dual-View)** | **37/46 (80.4\%)** | **91.0\%** | **0.5189** | 0.1476 | 0.2564 | 1.09\% |
| *Fine-Tuned:* WallTopoCD (Dual-View, $\theta=0.25$) | 36/46 (78.3\%) | 89.9\% | 0.4704 | 0.1529 | 0.2553 | 0.90\% |

- Under a $\le 10\text{ m}$ operational screening tolerance (direct overlap or $\ge 12$ predicted pixels within a 10 m buffer) on the same $\theta=0.15$ prediction map (`1.09%` flagged valid area), fine-tuned Dual-View WallTopoCD detects **39/46 (84.8%)** reference segments and **93.6%** length-weighted event recall.

---

## Repository Structure

```text
WallTopoCD/
├── README.md
├── LICENSE
├── requirements.txt
├── assets/                                   # Architecture, BSD, AOPF, TSFF, and study-area figures
├── configs/
│   ├── gw3633.yaml                           # GW3633 modern benchmark hyperparameters
│   ├── wrcd.yaml                             # WRCD external road benchmark hyperparameters
│   └── kh23_cross_era.yaml                   # KH23 50-year cross-era fine-tuning & screening config
├── docs/
│   ├── DATASET_CARD.md                       # GW3633, KH23 (KH-Train9 / KH-Eval14), WRCD & metric specs
│   └── DATA_USE_AGREEMENT.md                 # Bilingual Cultural Heritage Data Use Agreement & HF Gated Access guide
├── walltopocd/
│   ├── models/
│   │   ├── walltopocd.py                     # WallTopoCD (Dual-Stream Encoder, BSD, AOPF, TSFF, SAM 3 / DINOv3 backbones)
│   │   └── losses.py                         # Topology-Aware Loss (TAL: weighted BCE+Dice, unbiased Soft-clDice, aux/ori)
│   └── utils/
│       ├── eval_metrics.py                   # Unified 4-family evaluator (Pixel, Wiedemann CL_F1/CL_IoU, N_cc/L_max, UT-FAR)
│       ├── kh_infer.py                       # KH-9 Direct/Pan/Dual-View preprocessing & Hann-windowed sliding inference
│       └── kh_cross_sensor.py                # Cross-sensor KH-9 film simulation & EMA utilities
├── tools/
│   ├── verify_sample.py                      # Instant zero-download smoke test & quick-look preview renderer
│   ├── build_caches.py                       # Compact tensor cache builder for GW3633 / WRCD
│   ├── train_walltopocd.py                   # Full model, BCD-only, progressive & BSD/AOPF/backbone ablation trainer
│   ├── evaluate_unified.py                   # Unified metric evaluator CLI
│   ├── train_eval_kh23.py                    # KH23 zero-shot & KH-Train9 fine-tuning + KH-Eval14 evaluation pipeline
│   └── infer_full_scene.py                   # Streaming 2D Hann-windowed inference on unseen multi-kilometer corridors
├── sample_data/                              # 3 anonymized 512x512 GW3633 pairs for instant verification
└── outputs/previews/                         # Quick-look visualizations generated by verify_sample.py
```

---

## Getting Started

### 1. Installation

```bash
git clone https://github.com/Greatwallmaker/WallTopoCD.git
cd WallTopoCD

conda create -n walltopocd python=3.10 -y
conda activate walltopocd
pip install -r requirements.txt
```

### 2. Zero-Download Quick Verification on Bundled Sample Pairs

Verify package imports, run end-to-end forward + **TAL** loss computation for both full WallTopoCD (with single-date wall/orientation priors) and the BCD-only variant using a lightweight dummy semantic stub, verify the unified 4-family Wiedemann centerline evaluator, and render quick-look visualizations for all three bundled anonymized GW3633 sample pairs in `sample_data/`:

```bash
python tools/verify_sample.py
```

Rendered preview sheets are saved to `outputs/previews/`.

### 3. Pretrained Semantic Backbone & Dataset Paths

Download satellite-pretrained **DINOv3 ViT-L/16 (SAT-493M)** (and optionally **DINOv3-LVD** or **SAM 3** for backbone ablations) from Meta / Hugging Face, extract the **GW3633 & KH23 (v1.0)** archives into `./data/GW3633_KH23_v1.0/`, and export environment variables:

```bash
export WALLTOPOCD_DINOV3_SAT_DIR=/path/to/dinov3-vitl16-pretrain-sat493m
export WALLTOPOCD_GW3633_ROOT=./data/GW3633_KH23_v1.0/GW3633
export WALLTOPOCD_KH23_ROOT=./data/GW3633_KH23_v1.0/KH23
export WALLTOPOCD_WRCD_ROOT=./data/WRCD/data
```

### 4. Training, Ablations, Evaluation & Cross-Era Screening

```bash
# (a) Build compact training/validation caches (GW3633 and optional WRCD)
python tools/build_caches.py --dataset gw3633 --data_dir "$WALLTOPOCD_GW3633_ROOT" --cache_dir ./caches/gw3633
python tools/build_caches.py --dataset wrcd   --data_dir "$WALLTOPOCD_WRCD_ROOT"   --cache_dir ./caches/wrcd

# (b) Train full WallTopoCD on GW3633 (or omit --use_ab_labels for Change-only; add --disable_bsc/--disable_oacp/--disable_dad for ablations)
python tools/train_walltopocd.py \
    --run_name gw3633_walltopocd \
    --gt_mode gw3633 \
    --use_ab_labels \
    --backbone_type dinov3_sat \
    --backbone_dir "$WALLTOPOCD_DINOV3_SAT_DIR" \
    --cache_dir ./caches/gw3633 \
    --dataset_root "$WALLTOPOCD_GW3633_ROOT" \
    --out_dir ./outputs/gw3633_walltopocd \
    --epochs 30 --micro_batch 2 --eff_batch 16 \
    --epoch_samples 2096 --micro_shift_px 2.5 --seed 3407 \
    --val_interval 3 --val_dense_from 12 --ema_val_from 12

# (c) Train WallTopoCD on external WRCD public road benchmark
python tools/train_walltopocd.py \
    --run_name wrcd_walltopocd \
    --gt_mode binary255 \
    --use_ab_labels \
    --backbone_type dinov3_sat \
    --backbone_dir "$WALLTOPOCD_DINOV3_SAT_DIR" \
    --cache_dir ./caches/wrcd \
    --dataset_root "$WALLTOPOCD_WRCD_ROOT" \
    --out_dir ./outputs/wrcd_walltopocd \
    --epochs 30 --micro_batch 2 --eff_batch 16 \
    --epoch_samples 1100 --micro_shift_px 2.0 --seed 42

# (d) Unified 4-family evaluation (Pixel F1/IoU1/Relax-F1, Wiedemann CL_F1/CL_IoU, N_cc/L_max, UT-FAR)
python tools/evaluate_unified.py \
    --dataset_root "$WALLTOPOCD_GW3633_ROOT" \
    --gt_mode gw3633 \
    --pred_dir ./outputs/gw3633_walltopocd/preds/gw3633_walltopocd \
    --method_name WallTopoCD

# (e) Five-decade KH23 cross-era zero-shot & KH-Train9 fine-tuning + Direct/Pan/Dual-View evaluation on KH-Eval14
python tools/train_eval_kh23.py \
    --data_root "$WALLTOPOCD_KH23_ROOT" \
    --cache_dir ./caches/gw3633 \
    --init_ckpt ./outputs/gw3633_walltopocd/runs/gw3633_walltopocd/best.pt \
    --backbone_dir "$WALLTOPOCD_DINOV3_SAT_DIR" \
    --out_dir ./outputs/kh23_stage3 \
    --epochs 12 --micro_batch 2 --eff_batch 16 \
    --seed 42 --eval_only_sites

# (f) Streaming 2D Hann-windowed full-scene inference on unseen modern corridors (add --gt_mask for 256x256 block-level evaluation)
python tools/infer_full_scene.py \
    --img_t1 /path/to/t1.tif \
    --img_t2 /path/to/t2.tif \
    --ckpt ./outputs/gw3633_walltopocd/runs/gw3633_walltopocd/best.pt \
    --backbone_dir "$WALLTOPOCD_DINOV3_SAT_DIR" \
    --out_dir ./outputs/corridor_pred
```

> **Reproducibility notes:** (i) The files in `configs/*.yaml` are human-readable hyperparameter summaries; all scripts are driven directly by CLI flags. (ii) Always use a fresh `--run_name` or `--out_dir` when changing ablation settings because `train_walltopocd.py` auto-resumes existing `last.pt` checkpoints and `train_eval_kh23.py` skips existing `.npz` probability maps. (iii) For ablation variants on GW3633 and WRCD, Change-only (`omit --use_ab_labels`), BSD/AOPF sensitivity runs (`--bsc_radius 1/3`, `--disable_bsc_null`, `--oacp_2axis_only`, `--oacp_diag_only`, `--disable_oacp_ori_route`), and frozen-backbone ablations (`--unfreeze_last_n 0`, with `--backbone_type sam3 --backbone_img_size 1008` for SAM 3 ViT trunk weights) used `--seed 42`, whereas progressive ablation ID 3 used `--seed 3407` on both datasets. Standard ablations used `--val_interval 1 --val_dense_from 1 --ema_val_from 6`, while progressive ablations ID 1--3 and the supplementary queue (`--oacp_diag_only`, `dinov3_lvd`, `sam3`) used `--val_interval 3 --val_dense_from 18 --ema_val_from 15`. (iv) `requirements.txt` pins `transformers>=4.56.0,<5.0.0` to match the DINOv3 layer naming (`backbone.layer.*`) used during training and ensure checkpoint compatibility.

---

## GW3633 & KH23 Benchmarks (Hugging Face Gated Access)

| Benchmark | Spatial Resolution | Scale & Splits | Annotations |
| :--- | :---: | :--- | :--- |
| **GW3633** | `~0.26 m/px` (`512×512`) | `3,633` co-registered pairs across `244` sites (`2,906` train / `189` sites; `727` test / `55` sites; `0.431%–0.439%` changed pixels) | Three-state change masks (`0`: bg, `127`: change, `255`: ignore) + single-date 9-px wall masks (`label_A`, `label_B`) |
| **KH23** (**KH-Train9** / **KH-Eval14**) | `0.26 m/px` grid (KH-9 `0.6–1.2 m`) | `23` corridors (`88.73 km` 1970s baseline; `9` `KH-Train9` / `52` segments / `3.94 km`; `14` `KH-Eval14` / `46` segments / `7.27 km`) | Co-registered 1972–1974 KH-9 & modern RGB coordinate-free TIFFs, valid overlap & dual-epoch wall masks, `98` expert-verified pixel-space change polygons (`11.21 km`) with 6 driver labels (all geographic/projected XY coordinates stripped) |

To safeguard sensitive cultural heritage locations while supporting reproducible academic research, the complete **GW3633 & KH23 (v1.0)** archives (modular split `.zip` archives with SHA-256 verification and `verify_dataset.py`) are distributed via **Hugging Face Gated Access (Manual Approval)** under `CC BY-NC-SA 4.0` and our bilingual Data Use Agreement:

> **Access Approval Policy / 审批获取说明：** Access requests for **GW3633 & KH23 (v1.0)** will be reviewed and approved **only after the associated WallTopoCD manuscript is formally published**. Requests submitted prior to formal publication will **not** be approved. （本数据集将在关联论文正式发表后开放审批获取，论文发表前的访问申请将不予审批通过。）

- **Hugging Face Gated Dataset Portal:** <https://huggingface.co/datasets/TanWeiJie123/GW3633-KH23>
- **Permanent DataCite DOI:** [`10.57967/hf/12488`](https://doi.org/10.57967/hf/12488)
- **Dataset Specification:** [docs/DATASET_CARD.md](docs/DATASET_CARD.md)
- **Bilingual Data Use Agreement & Access Guide (中英双语使用协议及申请指南):** [docs/DATA_USE_AGREEMENT.md](docs/DATA_USE_AGREEMENT.md)

After your institutional access request is approved on Hugging Face, download and verify all archives with:

```bash
pip install -U huggingface_hub
hf auth login
hf download TanWeiJie123/GW3633-KH23 --repo-type dataset --local-dir ./GW3633_KH23_v1.0_archives
cd GW3633_KH23_v1.0_archives && sha256sum -c SHA256SUMS.txt
mkdir -p ../data/GW3633_KH23_v1.0
for z in *.zip; do unzip -q "$z" -d ../data/GW3633_KH23_v1.0; done
python ../data/GW3633_KH23_v1.0/verify_dataset.py
```

---

## Citation

If you use **WallTopoCD**, **GW3633**, or **KH23** in your research, please cite the dataset archive (and the associated manuscript upon publication):

```bibtex
@misc{tiancheng_liu_2026,
	author       = { Tiancheng Liu },
	title        = { GW3633-KH23 (Revision 46e6677) },
	year         = 2026,
	url          = { https://huggingface.co/datasets/TanWeiJie123/GW3633-KH23 },
	doi          = { 10.57967/hf/12488 },
	publisher    = { Hugging Face }
}
```

---

## License & Acknowledgements

- **Source Code:** Released under the [MIT License](LICENSE).
- **Datasets & Annotations:** Released strictly for non-commercial academic research and cultural heritage conservation under `CC BY-NC-SA 4.0` and the bilingual [Data Use Agreement](docs/DATA_USE_AGREEMENT.md) via Hugging Face Gated Access (Manual Approval).
- **Acknowledgements:** Our implementation builds upon [DINOv3](https://github.com/facebookresearch/dinov3) and [RoMa v2](https://github.com/Parskatt/RoMaV2), and evaluates public remote sensing data including [WRCD](https://github.com/fightingMinty/Road-Change-Detection-Dataset) and declassified USGS KH-9 Hexagon reconnaissance imagery.
