# Dataset Card: GW3633, KH23, and External WRCD Benchmark

This document specifies the data provenance, co-registration workflow, site-level partitioning, directory schema, and unified evaluation metrics for **GW3633** and **KH23** (**KH-Train9** / **KH-Eval14**), alongside the external public urban road benchmark (**WRCD**) evaluated in **WallTopoCD**.

- **Official Code Repository:** <https://github.com/Greatwallmaker/WallTopoCD>
- **Hugging Face Gated Dataset Portal:** <https://huggingface.co/datasets/TanWeiJie123/GW3633-KH23>
- **Permanent DataCite DOI:** [`10.57967/hf/12488`](https://doi.org/10.57967/hf/12488)
- **Access Policy:** Controlled non-commercial academic and cultural heritage conservation access via **Hugging Face Gated Access (Manual Approval)** (`CC BY-NC-SA 4.0` + bilingual [DATA_USE_AGREEMENT.md](DATA_USE_AGREEMENT.md)). Access requests will be approved **only after the associated paper is formally published** (requests submitted before publication will not be approved).

---

## 1. GW3633 (Modern Co-Registered Ming Great Wall Benchmark)

### 1.1 Acquisition & Co-Registration

| Property | Specification |
| :--- | :--- |
| **Geographic Region** | Surveyed Ming Great Wall corridors across Beijing and northern Hebei Province, China (`39.1°N–41.5°N`, `114.2°E–119.9°E`; `1,077` official NCHA segments consolidated into `423` corridor-indexed spatial observation units) |
| **Temporal Coverage** | Multi-season commercial sub-meter RGB optical imagery (`2005–2025`, `2,837` archived scenes, `2,616` cloud-free annotated scenes across spring, summer, autumn, and winter) |
| **Spatial Resolution & Tiling** | Nominal `~0.26 m/px` co-registered via multi-scale RoMa v2 dense feature matching + local refinement; partitioned into coordinate-free `512 × 512` PNG tiles (all georeferencing stripped) |
| **Residual Parallax** | `2–4 px` differential terrain relief shift persisting over steep mountain ridges after global alignment |
| **Target Definition** | Visible wall centerlines buffered by `4 px` per side into `9 px` (`~2.3 m`) single-date wall masks; bidirectional pixel-level change masks capture both physical structural alterations (road cutting, collapse, encroachment, farmland leveling, restoration) and visibility-to-occlusion transitions, visually audited on every pair |
| **Linear Sparsity** | Changed pixels occupy `0.431%–0.439%` of valid pixels across train and test splits |

### 1.2 Site-Level Partitioning (`3,633` Pairs across `244` Sites)

| Split | Total Pairs | Changed Pairs | Unchanged Pairs | Sites | List File |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Train** | `2,906` | `1,048` | `1,858` | `189` | `list/train.txt` |
| **Test** | `727` | `262` | `465` (`64.0%`) | `55` | `list/test.txt` (alias `list/val.txt`) |
| **Total** | **`3,633`** | **`1,310`** | **`2,323`** | **`244`** | Zero site overlap between Train and Test |

### 1.3 Directory Schema (Release v1.0)

```text
GW3633_KH23_v1.0/GW3633/
├── metadata/
│   ├── splits.csv                     # Master manifest for all 3,633 pairs (pair_id, filename, split, scene_anchor, has_change, change_px, ignore_px, valid_px, wall_t1_px, wall_t2_px; 278 scene anchors across 244 sites)
│   ├── dataset_summary.json           # Machine-readable summary statistics and split integrity checks
│   └── sha256_manifest.txt            # SHA-256 checksums for metadata and split files
├── list/
│   ├── train.txt                      # 2,906 training pair filenames
│   ├── test.txt                       # 727 held-out test pair filenames
│   └── val.txt                        # Identical 727-pair alias for direct script compatibility
├── A/                                 # 3,633 co-registered 512x512 T1 RGBA PNG tiles (RGB + alpha border NoData mask; loaders read RGB)
├── B/                                 # 3,633 co-registered 512x512 T2 RGBA PNG tiles (RGB + alpha border NoData mask; loaders read RGB)
├── label/                             # 3,633 3-state change masks (0: bg, 127: change, 255: ignore/NoData)
├── label_A/                           # 3,633 single-date T1 9-px wall masks (0: bg, 127: wall, 255: ignore/NoData)
└── label_B/                           # 3,633 single-date T2 9-px wall masks (0: bg, 127: wall, 255: ignore/NoData)
```

---

## 2. KH23 (Five-Decade KH-9 Historical Cross-Era Benchmark)

**KH23** pairs declassified `1972–1974` **KH-9 Hexagon** panchromatic reconnaissance film scans (`0.6–1.2 m` nominal GSD from USGS Declass 3) with co-registered `2010–2024` modern sub-meter RGB orthophotos on a unified `0.26 m/px` grid across `23` priority Beijing–Hebei corridors (`7` Beijing, `16` Hebei; `88.73 km` digitized 1970s wall baseline).

| Property | Specification |
| :--- | :--- |
| **Co-Registration** | Automatic elastic alignment (LoRetta + RoMa v2 with positive Jacobian determinant constraint; median checkpoint error reduced from `23.40 m` to `5.45 m` on 5 validation corridors / 14 held-out checkpoints with zero folds), followed across KH23 by `744` manually digitized homologous GCPs interpolated via a multi-scale Matérn-3/2 Gaussian Process, achieving a `2.97 m` median dual-epoch wall alignment error across the 22 corridors with continuous historical wall traces (`4.00 m` LOO median GCP residual across all 23 corridors; zero topological folds) |
| **Mapped Change Inventory** | `98` expert-verified mapped change segments totaling `11,206.6 m` (`11.21 km`) and `35,277.7 m²` across six categories: Road Cutting (`29` / `2,331.1 m`), Village Encroachment (`27` / `3,073.3 m`), Natural Collapse & Gully Erosion (`26` / `4,251.1 m`), Farmland Leveling (`11` / `1,132.8 m`), Canopy Occlusion (`3` / `342.3 m`), and Reservoir Inundation (`2` / `76.0 m`) |
| **Spatial Splits** | **`KH-Train9`**: `9` corridors (`2` Beijing, `7` Hebei; `52` segments, `3.94 km`, reserved for cross-era fine-tuning); **`KH-Eval14`**: `14` corridors (`5` Beijing, `9` Hebei; `46` segments, `7.27 km`, spatially disjoint from `KH-Train9` and held out at the site level from GW3633 training sites) |
| **Geolocation Stripping** | All exact WGS84 / projected XY coordinates, GeoTIFF spatial headers (`CRS`/`GeoTransform`), GeoJSON vectors, and instance lat/lon centroids are completely removed for cultural heritage site security; all KH23 imagery and annotations use local image pixel space (`[col, row]`) with scalar metric GSD (`px_m`) |
| **Evaluation Protocol** | `0.5×` physical scale (`~0.52 m/px`), `512 × 512` sliding windows (stride `256`, 2D Hann blending), evaluated under `Direct`, `Pan`, and `Dual-View` inputs at $\theta = 0.15$ (plus $\theta = 0.25$) |

```text
GW3633_KH23_v1.0/KH23/
├── metadata/
│   ├── kh23_master_manifest.csv       # Per-corridor metadata, baseline length, and split assignment (zero coordinates)
│   ├── kh23_change_instances.csv      # 98 expert-verified change instances with driver labels & lengths (zero coordinates)
│   ├── kh23_driver_summary.csv        # Stratified driver & province summary table
│   ├── kh_train9.txt                  # 9 KH-Train9 fine-tuning corridor IDs
│   ├── kh_eval14.txt                  # 14 KH-Eval14 held-out evaluation corridor IDs
│   └── sha256_manifest.txt            # SHA-256 checksums for metadata and annotations
└── sites/<corridor_id>/               # Coordinate-free kh_registered_manual.tif & modern_image.tif, masks, pixel-space *_px.json, meta.json
```

---

## 3. External Public Benchmark (`WRCD`)

We independently train and evaluate all models on the public **Wuhan Road Change Detection (WRCD / UGRoadUpd)** dataset (`1,960` sub-meter `512 × 512` Google Earth RGB pairs: `980` train, `980` test with `85.8%` unchanged test tiles, paired with binary road-change masks and single-date road masks). Users should obtain WRCD directly from its official release (<https://github.com/fightingMinty/Road-Change-Detection-Dataset>).

---

## 4. Unified Evaluation Metrics (`walltopocd/utils/eval_metrics.py`)

1. **Pixel-Wise Detection Accuracy:** Foreground `F1`, change-class $\mathrm{IoU}_1$, and 4-pixel boundary-relaxed `Relax-F1`.
2. **Buffered Centerline Agreement (ISPRS Linear-Feature Protocol):** 1-pixel morphological skeletons matched within a 4-pixel buffer yielding `CL_Comp`, `CL_Corr`, `CL_F1`, and the standard symmetric Wiedemann centerline quality `CL_IoU` $= \frac{\mathrm{CL\_Comp}\cdot\mathrm{CL\_Corr}}{\mathrm{CL\_Comp}+\mathrm{CL\_Corr}-\mathrm{CL\_Comp}\cdot\mathrm{CL\_Corr}}$.
3. **Topological Connectivity:** 8-connected skeleton component count $N_{\mathrm{cc}}$ (GT: `379` on GW3633, `277` on WRCD) and longest connected component length $L_{\max}$ (GT: `563 px` on GW3633, `1,492 px` on WRCD).
4. **Unchanged-Tile False-Alarm Rate (`UT-FAR`):** Proportion of completely unchanged test tiles (`465` in GW3633, `841` in WRCD) containing at least one predicted change pixel.
5. **Cross-Era Screening (`KH-Eval14`):** Exact Event Recall ($\ge 8\text{ px}$ or $\ge 8\%$ polygon overlap), Length-Weighted Event Recall, $\le 10\text{ m}$ operational tolerance recall (direct overlap or $\ge 12$ predicted pixels within 10 m), `CL_Comp`, `Relax-F1`, `Relax-F2` ($\beta=2$), and `Flagged Area` (%).
