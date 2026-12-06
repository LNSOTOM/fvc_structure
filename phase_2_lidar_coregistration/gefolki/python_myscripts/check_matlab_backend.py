"""Compare the MATLAB and Python GeFolki flow backends on a known shift.

Builds a smooth synthetic DSM, shifts it by a known (dx, dy), runs the chosen
backends with the L1 flow settings, and reports the median shift each one
recovers. Run it on a machine with MATLAB, Image Processing Toolbox, and the
MATLAB Engine API for Python installed in the same Python environment:

    python check_matlab_backend.py                 # both backends
    python check_matlab_backend.py python          # Python only
"""

import sys
import time

import numpy as np
from scipy.ndimage import gaussian_filter, shift as nd_shift

from phase2_config import add_gefolki_to_path

add_gefolki_to_path()

from gefolki_backend import calculate_flow  # noqa: E402

DX, DY = 3.0, -2.0  # true shift in pixels (columns, rows)
CFG = {"iteration": 8, "radius": [16, 8, 4], "rank": 4, "levels": 4}
INNER = (slice(32, -32), slice(32, -32))  # ignore border effects


def main(backends: list[str]) -> None:
    rng = np.random.default_rng(0)
    base = gaussian_filter(rng.random((256, 256)), 4).astype(np.float32)
    base = (base - base.min()) / (base.max() - base.min())
    moving = nd_shift(base, (DY, DX), order=1, mode="nearest").astype(np.float32)

    results = {}
    for backend in backends:
        t0 = time.perf_counter()
        u, v = calculate_flow(base, moving, {**CFG, "backend": backend}, [16, 8, 4])
        dt = time.perf_counter() - t0
        results[backend] = (u, v)
        finite = bool(np.isfinite(u).all() and np.isfinite(v).all())
        print(
            f"{backend:>6}: median u={np.median(u[INNER]):+.3f} "
            f"v={np.median(v[INNER]):+.3f} (true {DX:+.1f}, {DY:+.1f}) "
            f"shape={u.shape} finite={finite} time={dt:.1f}s"
        )

    if {"python", "matlab"} <= results.keys():
        (pu, pv), (mu, mv) = results["python"], results["matlab"]
        print(
            "python vs matlab, inner region: "
            f"max |du|={np.abs(pu - mu)[INNER].max():.3f} "
            f"max |dv|={np.abs(pv - mv)[INNER].max():.3f}"
        )


if __name__ == "__main__":
    main(sys.argv[1:] or ["python", "matlab"])
