"""Optical-flow backend selection for the Phase 2 processing scripts."""

from pathlib import Path

import numpy as np

MATLAB_DIR = Path(__file__).resolve().parents[1] / "matlab"


def calculate_flow(
    base_image: np.ndarray,
    moving_image: np.ndarray,
    flow_cfg: dict,
    default_radius: list[int],
) -> tuple[np.ndarray, np.ndarray]:
    """Calculate flow with the configured Python or MATLAB implementation."""
    backend = str(flow_cfg.get("backend", "python")).lower()
    iteration = int(flow_cfg.get("iteration", 8))
    radius = list(flow_cfg.get("radius", default_radius))
    rank = int(flow_cfg.get("rank", 4))
    levels = int(flow_cfg.get("levels", 6))

    if backend == "python":
        from python.algorithm import EFolki

        return EFolki(
            base_image,
            moving_image,
            iteration=iteration,
            radius=radius,
            rank=rank,
            levels=levels,
        )
    if backend == "matlab":
        return _calculate_matlab_flow(
            base_image,
            moving_image,
            iteration=iteration,
            radius=radius,
            rank=rank,
            levels=levels,
            contrast_adapt=bool(flow_cfg.get("matlab_contrast_adapt", False)),
        )
    raise ValueError(
        f"Unsupported flow backend {backend!r}; expected 'python' or 'matlab'."
    )


def _calculate_matlab_flow(
    base_image: np.ndarray,
    moving_image: np.ndarray,
    *,
    iteration: int,
    radius: list[int],
    rank: int,
    levels: int,
    contrast_adapt: bool,
) -> tuple[np.ndarray, np.ndarray]:
    try:
        import matlab
        import matlab.engine
    except ImportError as exc:
        raise RuntimeError(
            "The MATLAB flow backend requires MATLAB and the MATLAB Engine API "
            "for Python. Install the Engine API from your MATLAB installation, "
            "or set flow.backend to 'python'."
        ) from exc

    engine = matlab.engine.start_matlab()
    try:
        engine.addpath(str(MATLAB_DIR), nargout=0)
        engine.workspace["fvc_base_image"] = matlab.single(base_image.tolist())
        engine.workspace["fvc_moving_image"] = matlab.single(moving_image.tolist())
        engine.workspace["fvc_radius"] = matlab.double(
            [[float(value) for value in radius]]
        )
        engine.workspace["fvc_levels"] = float(levels)
        engine.workspace["fvc_iteration"] = float(iteration)
        engine.workspace["fvc_rank"] = float(rank)
        engine.workspace["fvc_contrast_adapt"] = contrast_adapt
        engine.eval(
            "fvc_para = struct('radius', fvc_radius, 'levels', fvc_levels, "
            "'iter', fvc_iteration, 'contrast_adapt', fvc_contrast_adapt, "
            "'rank', fvc_rank);",
            nargout=0,
        )
        flow = np.asarray(
            engine.eval(
                "GeFolki(fvc_base_image, fvc_moving_image, fvc_para)",
                nargout=1,
            ),
            dtype=np.float32,
        )
    finally:
        engine.quit()

    expected_shape = (*base_image.shape, 2)
    if flow.shape != expected_shape:
        raise ValueError(
            f"MATLAB GeFolki returned flow with shape {flow.shape}; "
            f"expected {expected_shape}."
        )
    return flow[:, :, 0], flow[:, :, 1]
