[![fvcStructureRangeland3D — Transfer vegetation labels from drone imagery to LiDAR point clouds and benchmark 3D models in rangelands. The medium and low sites are shown by absolute elevation, growth form class, and final mallee crown instance.](https://raw.githubusercontent.com/LNSOTOM/fvc_structure/40bf2872170a2e8fd480104c25c164ce9d3c0c67/docs/figures/fvc-structure-header.png)](https://lnsotom.github.io/fvc_structure/#top)

[![PyPI](https://img.shields.io/pypi/v/fvc3d)](https://pypi.org/project/fvc3d/)
[![Python](https://img.shields.io/pypi/pyversions/fvc3d)](https://pypi.org/project/fvc3d/)
[![License: MIT](https://img.shields.io/pypi/l/fvc3d)](LICENSE)

**Where to start**

| If you want to… | Go to |
|---|---|
| Follow step-by-step instructions | The [research workflow guide](https://lnsotom.github.io/fvc_structure/) |
| Get the study data and pre-trained models | [Data and pre-trained models](#data-and-pre-trained-models) |
| Reproduce the paper's data preparation | [Pipeline phases](#pipeline-phases), Phases 1–5 |
| Run or evaluate the 3D models | [3D deep learning models](#3d-deep-learning-models) |
| Label your own point cloud from a 2D label raster | [Python API (`fvc3d`)](#python-api-fvc3d): `pip install fvc3d` |

## Repository layout

Use the `phase_*` folders to rerun the full pipeline, in order. Each phase
folder has a `README_*.md` (method) and a `REPRODUCIBILITY.md` (commands and
handoff).

```
fvc_structure/
├── envs/                            # Phases 1–5 environment (.yml + linux-64 lock), requirements-viewer.txt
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
├── src/fvc3d/                       # Python API: transfer_labels() and its stages
├── configs/                         # fvc3d settings (classes.yaml, transfer_labels.yaml)
├── examples/                        # fvc3d usage example
├── pyproject.toml, uv.lock          # fvc3d package metadata and locked uv environment
│
├── docs/                            # Project website (GitHub Pages)
├── CITATION.cff, LICENSE, THIRD_PARTY_NOTICES.md
└── .github/workflows/               # Publish fvc3d to PyPI on each GitHub release
```

## Data and pre-trained models

| Record | Contents |
|---|---|
| [doi:10.5281/zenodo.15036860](https://doi.org/10.5281/zenodo.15036860) | UAS imagery and fractional vegetation cover (FVC) labels, released with [Sotomayor et al. (2025)](https://doi.org/10.1007/s10980-025-02193-y). These 2D labels are the input to the label transfer. |
| [doi:10.5281/zenodo.24431573](https://doi.org/10.5281/zenodo.24431573) | Labelled 3D tiles produced by transferring those 2D labels to LiDAR, plus label-transfer data, split lists, the six pre-trained ForestFormer3D models and their test predictions |

The released data start at tile level. Phases 1–2 need full-site inputs (the
georeferenced LiDAR point cloud and an imagery DSM), so use your own data for
those phases.

## Environments

| Environment | For | Set up |
|---|---|---|
| micromamba (conda-compatible, locked) | Phases 1–5 and their notebooks (GDAL, GeoPandas, PDAL) | See below |
| `uv` (locked) | `fvc3d`; also an alternative for Phases 1–2 | `uv sync --locked` (Python 3.10, from `.python-version`) |
| Docker | ForestFormer3D and SegmentAnyTree | See [3D deep learning models](#3d-deep-learning-models) |

Create the Phases 1–5 environment with its dependencies:

```bash
# Install micromamba, a standalone CLI tool to manage conda-compatible environments
# and packages (no Miniconda or Anaconda needed):
# https://mamba.readthedocs.io/en/latest/installation/micromamba-installation.html
micromamba create -f envs/environment.linux-64.lock -n fvc_structure   # exact versions (linux-64)
micromamba activate fvc_structure
```

The lock file pins every package to the tested version. On other platforms,
`micromamba create -f envs/environment.yml` resolves the same direct
dependencies afresh.

## Pipeline phases

```
LiDAR + UAS imagery → DSM → co-registration → 2D tiles + labels
                    → ICP tile registration (CloudCompare, outside this repo)
                    → structure-classified LAS → model inputs → instance + semantic predictions
```

Follow the phase links for methods and the handoffs for reproducible commands.
Between Phases 2 and 4, each LiDAR tile is also registered to the matching
RGB dense point-cloud tile with Iterative Closest Point (ICP). In the paper
this was done in CloudCompare, outside this repository; Phase 4 needs these
ICP-registered tiles, and Phase 2's GeFolki co-registration alone is not enough.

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

## Python API (`fvc3d`)

`fvc3d` turns a 2D label raster and a LiDAR point cloud into a labelled 3D
point cloud in one call, using the paper's Phase 4 label-transfer method.

```bash
pip install fvc3d   # Python 3.10 or newer; in a clone, uv sync --locked
```

```python
from fvc3d import transfer_labels

result = transfer_labels(
    labels="growth_forms.tif",        # LAS codes 64–68; class_map="paper" for the published 0–4 rasters
    point_cloud="lidar.laz",          # same CRS, already co-registered to the imagery
    output="labelled_vegetation.laz",
    validate_alignment=True,          # raises AlignmentError if CRS, overlap or offset fail
)
print(result.summary())
```

- **Classes:** the paper's five growth forms by default (forb, woody debris,
  grass hummock, shrub, mallee). Use your own with
  `classes="my_classes.yaml"` (copy [configs/classes.yaml](configs/classes.yaml)),
  or `classes="FOR-instanceV2"` for the ground/wood/leaf classes used in the
  model experiments.
- **Point cloud:** needs height above ground: a `Z_norm` dimension, ground
  points classified as 2, or a ground-only file passed as `ground=`.
- **Output:** LAS/LAZ with `classification`, `Z_norm` and a `treeID` per
  mallee crown.
- **Settings:** the defaults are the paper's; override them with a `config`
  dict or [configs/transfer_labels.yaml](configs/transfer_labels.yaml).
- **Examples:** [examples/transfer_labels.py](examples/transfer_labels.py) for
  one tile or a folder of tiles.

Full documentation, including the class tables, the alignment check, every
module and function, and how `fvc3d` differs from `fvc3dstruct` (the paper's
code; `config={"legacy_crown_clamp": True}` reproduces it exactly), is in the
[API guide](https://lnsotom.github.io/fvc_structure/#python-api) and [API reference](https://lnsotom.github.io/fvc_structure/#api-reference).

## Citation

If you use this code, please cite the paper that describes it:

> Sotomayor, L.N., Lucieer, A., Turner, D., Barthelemy, J., Kattenborn, T. (2026).
> From 2D labels to 3D structure: Scalable label transfer and benchmarking of 3D
> vegetation models in rangeland ecosystems. *ISPRS Open Journal of Photogrammetry and Remote Sensing*, 100169.
> https://doi.org/10.1016/j.ophoto.2026.100169
>
> Part of special issue: <a href="https://www.sciencedirect.com/special-issue/324110/advanced-uncrewed-vehicles-solutions-at-the-crossroad-of-remote-sensing-computer-vision-and-robotics" target="_blank" rel="noopener noreferrer"><em>Advanced Uncrewed Vehicles solutions: at the crossroad of Remote Sensing, Computer Vision and Robotics</em></a>.

GitHub's **Cite this repository** button gives the same reference (see [CITATION.cff](CITATION.cff)).

## Acknowledgements

We gratefully acknowledge Prof. Megan Lewis for her valuable guidance in helping
us understand semi-arid ecosystems through an integrated ecological and remote
sensing perspective, and for reference labelling. We thank TERN's Ecosystem
Surveillance and Landscapes teams, Ben Sparrow, Poornima Sivanandam and Juan
Carlos Montes-Herrera for drone operations and data processing, and the
Australian Landscape Trust for site access.

**Models used in the experiments**: we acknowledge their developers.

- [ForestFormer3D](https://bxiang233.github.io/FF3D/) (Xiang et al., 2025)
- [SegmentAnyTree](https://github.com/SmartForest-no/SegmentAnyTree) ([Wielgosz et al., 2024](https://doi.org/10.1016/j.rse.2024.114367))

## Licence

The original code in this repository is released under the [MIT License](LICENSE).
Third-party code keeps its own licence: [ForestFormer3D](ForestFormer3D/LICENSE)
(CC BY-NC 4.0), [SegmentAnyTree](SegmentAnyTree/LICENSE) (MIT, with BSD-licensed
parts) and [GeFolki](phase_2_lidar_coregistration/gefolki/LICENSE) (GPL-3.0).
Data and models are licensed separately in their Zenodo records. See
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for details.
