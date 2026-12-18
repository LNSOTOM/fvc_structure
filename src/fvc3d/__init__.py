"""fvc3d — transfer 2D vegetation-structure labels onto LiDAR point clouds.

Quick start::

    from fvc3d import transfer_labels

    result = transfer_labels(
        labels="growth_forms.tif",
        point_cloud="lidar.laz",
        output="labelled_vegetation.laz",
        validate_alignment=True,
    )
    print(result.summary())

Method: Sotomayor et al. (2026), "From 2D labels to 3D structure",
ISPRS Open Journal of Photogrammetry and Remote Sensing, 100169,
https://doi.org/10.1016/j.ophoto.2026.100169
Part of special issue: "Advanced Uncrewed Vehicles solutions: at the crossroad of Remote Sensing, Computer Vision and Robotics".
"""

from .classes import FORINSTANCEV2_CLASSES, PAPER_CLASSES, ClassScheme
from .io import CLASS_CODES, CLASS_NAMES, PAPER_CLASS_MAP, LabelRaster, PointCloud, read_labels, read_point_cloud, write_point_cloud
from .label_transfer import drape_labels, height_above_ground, voxel_transfer
from .pipeline import FusionResult, TransferConfig, TransferResult, fuse_labels, transfer_labels
from .quality_control import QualityReport, crown_retention, height_plausibility, label_agreement, voxel_label_agreement
from .refinement import DEFAULT_HEIGHT_RANGES, consolidate, detect_crowns, polar_refine
from .registration import AlignmentError, AlignmentReport, check_alignment

__version__ = "0.1.2"


def __getattr__(name):
    # fvc3d.plot needs matplotlib (pip install "fvc3d[plot]"), so load it on first use.
    if name == "plot":
        import importlib

        return importlib.import_module(".plot", __name__)
    raise AttributeError(f"module 'fvc3d' has no attribute {name!r}")

__all__ = [
    "transfer_labels",
    "ClassScheme",
    "PAPER_CLASSES",
    "FORINSTANCEV2_CLASSES",
    "TransferConfig",
    "TransferResult",
    "fuse_labels",
    "FusionResult",
    "read_labels",
    "read_point_cloud",
    "write_point_cloud",
    "LabelRaster",
    "PointCloud",
    "check_alignment",
    "AlignmentReport",
    "AlignmentError",
    "drape_labels",
    "height_above_ground",
    "voxel_transfer",
    "detect_crowns",
    "polar_refine",
    "consolidate",
    "voxel_label_agreement",
    "crown_retention",
    "label_agreement",
    "height_plausibility",
    "QualityReport",
    "DEFAULT_HEIGHT_RANGES",
    "CLASS_NAMES",
    "CLASS_CODES",
    "PAPER_CLASS_MAP",
]
