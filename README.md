# fvcStructureRangeland3D

[![PyPI](https://img.shields.io/pypi/v/fvc3d)](https://pypi.org/project/fvc3d/)
[![Python](https://img.shields.io/pypi/pyversions/fvc3d)](https://pypi.org/project/fvc3d/)
[![License: MIT](https://img.shields.io/pypi/l/fvc3d)](LICENSE)

Code for transferring 2D vegetation growth-form labels from UAS imagery onto
UAS LiDAR point clouds, and for benchmarking 3D deep learning models
(ForestFormer3D and SegmentAnyTree) on the labelled tiles, in semi-arid
rangelands.

**Where to start**

| If you want to… | Go to |
|---|---|
| Label your own point cloud from a 2D label raster | [Python API (`fvc3d`)](#python-api-fvc3d): `pip install fvc3d` |
| Reproduce the paper's data preparation | [Pipeline phases](#pipeline-phases), Phases 1–5 |
| Run or evaluate the 3D models | [3D deep learning models](#3d-deep-learning-models) |
| Follow step-by-step instructions | The [research workflow guide](https://lnsotom.github.io/fvc_structure/) |

## Citation

If you use this code, please cite the paper that describes it:

> Sotomayor, L.N., Lucieer, A., Turner, D., Barthelemy, J., Kattenborn, T. (2026).
> From 2D labels to 3D structure: Scalable label transfer and benchmarking of 3D
> vegetation models in rangeland ecosystems. *EarthArXiv* (preprint).
> https://doi.org/10.31223/X5948M

GitHub's **Cite this repository** button gives the same reference (see [CITATION.cff](CITATION.cff)).

## Data and pre-trained models

| Record | Contents |
|---|---|
| [doi:10.5281/zenodo.24431573](https://doi.org/10.5281/zenodo.24431573) | Labelled 3D tiles, label-transfer data, split lists, the six pre-trained ForestFormer3D models and their test predictions |
| [doi:10.5281/zenodo.15036860](https://doi.org/10.5281/zenodo.15036860) | UAS imagery and fractional vegetation cover (FVC) labels |

## Environments

| Environment | For | Set up |
|---|---|---|
| `uv` (locked) | `fvc3d`, Phases 1–2, notebooks | `uv sync --locked` (Python 3.10, from `.python-version`) |
| micromamba (conda-compatible, locked) | Phases 3–5 (GDAL, GeoPandas, PDAL) | See below |
| Docker | ForestFormer3D and SegmentAnyTree | See [3D deep learning models](#3d-deep-learning-models) |

Rebuild the conda environment with its dependencies:

```bash
# 1. Install Miniconda (not Anaconda): https://docs.anaconda.com/miniconda/
# 2. Install micromamba, a standalone CLI tool to manage conda-compatible
#    environments and packages: https://mamba.readthedocs.io/en/latest/installation/micromamba-installation.html
micromamba create -f envs/environment.linux-64.lock -n fvc_structure   # exact versions (linux-64)
micromamba activate fvc_structure
```

The lock file pins every package to the tested version. On other platforms,
`micromamba create -f envs/environment.yml` resolves the same direct
dependencies afresh.

## Python API (`fvc3d`)

The `fvc3d` package turns a label raster and a LiDAR point cloud into a
labelled 3D point cloud in one call. It runs the Phase 4 label-transfer method.

```bash
pip install fvc3d   # Python 3.10 or newer
```

In a clone of this repository, `uv sync` installs it too.

```python
from fvc3d import transfer_labels

result = transfer_labels(
    labels="growth_forms.tif",        # codes 64–68; class_map="paper" for the published 0–4 rasters
    point_cloud="lidar.laz",          # same CRS, already co-registered to the imagery
    output="labelled_vegetation.laz",
    validate_alignment=True,          # raises AlignmentError if CRS, overlap or offset fail
)
print(result.summary())
```

**The paper's classes** are the five growth forms (paper Tables 2 and 4), the
defaults:

| Growth form | Raster ID | LAS code | Name in `fvc3d` | Height range |
|---|---|---|---|---|
| Forb (FO) | 0 | 64 | `forb` | 0.00–0.40 m |
| Woody debris (WD) | 1 | 65 | `woody_debris` | 0.05–5.00 m |
| Grass hummock (GH) | 2 | 66 | `hummock` | 0.00–0.80 m |
| Shrub (SH) | 3 | 67 | `shrub` | 0.40–3.00 m |
| Mallee (MA) | 4 | 68 | `mallee` | 1.50–8.00 m |

**Inputs.** The raster uses the LAS codes 64–68. For the published rasters on
Zenodo, which use the raster IDs 0–4, pass `class_map="paper"`; for other codes
pass a dict such as `{1: "shrub", 2: "mallee"}`. The point cloud needs height
above ground: a `Z_norm` dimension, ground points classified as 2, or a
ground-only file passed as `ground=`.

**Your own classes.** The paper's five growth forms are the default. For
other classes, copy [configs/classes.yaml](configs/classes.yaml), edit the
codes, names, height ranges and crown class, and pass
`classes="my_classes.yaml"`. `class_map` maps your raster values to those
class names.

**Growth form vs FOR-instanceV2.** For the model experiments only, the paper
aligned the growth forms to the classes of FOR-instanceV2, the forest dataset
ForestFormer3D is trained on. `classes="FOR-instanceV2"` runs the method on
the growth forms and writes these classes instead:

| Growth form (paper class) | FOR-instanceV2 class | LAS code | ForestFormer3D model ID |
|---|---|---|---|
| Forb, grass hummock | ground | 1 | 0 |
| Shrub | wood | 2 | 1 |
| Mallee | leaf | 3 | 2 |
| Woody debris | none: merged into mallee above 0.5 m, otherwise dropped | | |

**Output.** The LAS/LAZ file holds the labelled points, with `classification`,
`Z_norm` and a `treeID` for each mallee crown. Pass `keep="all"` to keep
every point.

**Alignment check.** `fvc3d` does not co-register data; see Phase 2 for that.
The check needs the same projected CRS in metres and overlapping data. It also
measures the horizontal offset between the LiDAR canopy (Z_norm ≥ 1 m) and
the mallee labels, and fails above `max_shift` (default 0.50 m, i.e. 10 pixels at 5 cm).

**Settings.** Pass a `config` dict or a YAML file
([configs/transfer_labels.yaml](configs/transfer_labels.yaml)). The defaults
are the paper's, including `"auto"` crown detection, the setting behind the
published outputs.

| Module | What it does |
|---|---|
| `fvc3d.io` | Read label rasters and LAS/LAZ; write labelled LAS/LAZ |
| `fvc3d.registration` | `check_alignment()`: CRS, overlap and canopy offset |
| `fvc3d.label_transfer` | Label points from the raster, compute `Z_norm`, voxel majority vote |
| `fvc3d.refinement` | Class height ranges, watershed crowns, polar refinement, consolidation |
| `fvc3d.quality_control` | The paper's diagnostics: voxel-level label agreement, height plausibility of refined classes, crown-instance retention |
| `fvc3d.pipeline` | `transfer_labels()` for files; `fuse_labels()` for arrays in memory |
| `fvc3d.plot` | Quick-look figures: `summary`, `labels`, `points`, `crowns`, `heights`, `alignment` (needs `pip install "fvc3d[plot]"`) |

See [examples/transfer_labels.py](examples/transfer_labels.py) for one tile or
a folder of tiles.

`fvc3d` gives the same labels as `fvc3dstruct` (the code behind the paper),
with one fix. In `fvc3dstruct`, points beyond the crown-detection grid can
take an edge crown's ID, and the crown vote can then turn them into mallee.
`fvc3d` gives them no crown. On tile 109 this affects 274 ground points. Set
`config={"legacy_crown_clamp": True}` to reproduce `fvc3dstruct` exactly.

## Repository layout

Start with `src/fvc3d/` if you only need label transfer. Use the `phase_*`
folders to rerun the full pipeline, in order. Each phase folder has a
`README_*.md` (method) and a `REPRODUCIBILITY.md` (commands and handoff).

```
fvc_structure/
├── src/fvc3d/                       # Python API: transfer_labels() and its stages
├── configs/                         # fvc3d settings (classes.yaml, transfer_labels.yaml)
├── examples/                        # fvc3d usage example
│
├── phase_1_image_processing/        # DSM generation from LAS (PDAL)
├── phase_2_lidar_coregistration/    # step_0_checks/ (CRS), gefolki/ (optical flow)
├── phase_3_2D_imagery_prep/         # step_1 tiling, step_2 2D structure labels, step_3 label quality
├── phase_4_3D_lidar_prep/           # step_1 clipping, step_2 csf_znorm, step_3 structure_class
├── phase_5_3d_cnn_training/         # lidar_preprocessing/, forestformer_preprocessing/
│
├── ForestFormer3D/                  # Third-party model (vendored) + ForAINetV2 experiment docs
├── SegmentAnyTree/                  # Third-party model (vendored) + inference docs
│
├── docs/                            # Project website (GitHub Pages)
│
├── envs/                            # Phases 3–5 environment (.yml + linux-64 lock), requirements-viewer.txt
├── pyproject.toml, uv.lock          # fvc3d package metadata and locked uv environment
├── CITATION.cff, LICENSE, THIRD_PARTY_NOTICES.md
└── .github/workflows/               # Publish fvc3d to PyPI on each GitHub release
```

## Pipeline phases

```
LiDAR + UAS imagery → DSM → co-registration → 2D tiles + labels
                          → structure-classified LAS → model inputs → instance + semantic predictions
```

Follow the phase links for methods and the handoffs for reproducible commands.
Phase 4 requires an ICP-registered tile; Phase 2 GeFolki is not ICP.

| Phase | Output | Handoff |
|---|---|---|
| [1 — DSM generation](phase_1_image_processing/README_phase1.md) | Maximum-elevation DSM GeoTIFF | [Phase 1](phase_1_image_processing/REPRODUCIBILITY.md) |
| [2 — Co-registration](phase_2_lidar_coregistration/README_phase2.md) | GeFolki-aligned LiDAR | [Phase 2](phase_2_lidar_coregistration/REPRODUCIBILITY.md) |
| [3 — 2D imagery prep](phase_3_2D_imagery_prep/README_phase3.md) | Imagery tiles and label rasters | [Phase 3](phase_3_2D_imagery_prep/REPRODUCIBILITY.md) |
| [4 — 3D LiDAR prep](phase_4_3D_lidar_prep/README_phase4.md) | Structure-classified LAS with `Z_norm` and `treeID` | [Phase 4](phase_4_3D_lidar_prep/REPRODUCIBILITY.md) |
| [5 — Model input prep](phase_5_3d_cnn_training/README.md) | Labelled PLY and coordinate offset | [Phase 5](phase_5_3d_cnn_training/REPRODUCIBILITY.md) |

Step and package docs:

- Phase 2 — [GeFolki library and citations](phase_2_lidar_coregistration/gefolki/README.md)
- Phase 3 — [structure classification of 2D labels](phase_3_2D_imagery_prep/step_2_structure_2D_labels/README.md)
- Phase 4 — [step 1 clipping](phase_4_3D_lidar_prep/step_1_clipping/README_phase4_step1.md) · [step 2 CSF + `Z_norm`](phase_4_3D_lidar_prep/step_2_csf_znorm/README_phase4_step2.md) · [step 3 workflow](phase_4_3D_lidar_prep/step_3_structure_class/README_phase4_step3.md) · [`fvc3dstruct` API](phase_4_3D_lidar_prep/step_3_structure_class/fvc3dstruct/README.md)
- Phase 5 — [`lidar_preprocessing` package](phase_5_3d_cnn_training/lidar_preprocessing/README.md)


## 3D deep learning models

Both models run in Docker on the Phase 5 outputs. They are third-party code,
included here with the changes needed for the experiments; see [Licence](#licence).

| Model | Task | Experiments in the paper |
|---|---|---|
| **ForestFormer3D** | Semantic and individual-tree instance segmentation (unified, end-to-end) | 1A zero-shot transfer · 2A/2B few-shot fine-tuning · 3A–3C training from scratch |
| **SegmentAnyTree** | Class-agnostic tree instance segmentation | 1B zero-shot transfer only (instance metrics) |

Experiment 1 applies the forest-trained models (FOR-instanceV2) unchanged.
Experiment 2 fine-tunes ForestFormer3D's forest-pretrained checkpoint on the
rangeland L1 tiles, and Experiment 3 trains the same configuration from random
weights, so the only difference between them is the initialisation.

**ForestFormer3D**

- [Environment setup / Docker](ForestFormer3D/readme.md)
- [Quick setup](ForestFormer3D/README_quick_setup.md): enter container → data prep → train → test
- [Experiment runbook](ForestFormer3D/README_ForAINetV2_experiments.md): every command for Experiments 1–3, with stable step IDs (`E1.2`, `E2A.3`, …)

**SegmentAnyTree**

- [Environment setup / Docker](SegmentAnyTree/README.md)
- [Multi-GPU Docker inference and metrics](SegmentAnyTree/README_ForAINetV2_multi_gpu_inference.md)

## Licence

The original code in this repository is released under the [MIT License](LICENSE).
Third-party code keeps its own licence: [ForestFormer3D](ForestFormer3D/LICENSE)
(CC BY-NC 4.0), [SegmentAnyTree](SegmentAnyTree/LICENSE) (MIT, with BSD-licensed
parts) and [GeFolki](phase_2_lidar_coregistration/gefolki/LICENSE) (GPL-3.0).
Data and models are licensed separately in their Zenodo records. See
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for details.
