# Marcelo D. Polêto - mdpoleto[at]ufv.br
# Dec 2026

"""Optional numba engine for GRID mode.

numba is not required. If it cannot be imported, ``AVAILABLE`` is False,
``UNAVAILABLE_REASON`` says why, and GRID mode uses the NumPy engine
(:func:`engines.math_numpy.compute_field_on_grid`). Both engines use the
same equations, constants and r = 0 handling; results agree to ~1e-14
relative (summation order only).

The kernel runs the grid points in parallel over the X axis. The number
of threads is set with :func:`set_threads` (``-ncpus``); by default
numba uses every core (or ``NUMBA_NUM_THREADS`` if set).
"""

import numpy as np

from tupa2.lib.constants import K_COULOMB, V_PER_M_TO_MV_PER_CM

try:
    import numba
    from numba import njit, prange
    AVAILABLE = True
    UNAVAILABLE_REASON = ""
except Exception as exc:  # ImportError, or numba incompatible with NumPy
    numba = None
    AVAILABLE = False
    UNAVAILABLE_REASON = str(exc) or exc.__class__.__name__


def max_threads():
    """Largest thread count numba can use (cores, or NUMBA_NUM_THREADS)."""
    return numba.config.NUMBA_NUM_THREADS


def set_threads(n):
    """Use ``n`` threads in the GRID kernel; returns the number in use."""
    numba.set_num_threads(n)
    return numba.get_num_threads()


def get_threads():
    return numba.get_num_threads()


if AVAILABLE:

    @njit(parallel=True, cache=False)
    def _grid_kernel(xs_m, ys_m, zs_m, positions_m, charges_C, out):
        scale = K_COULOMB * V_PER_M_TO_MV_PER_CM
        n_atoms = charges_C.shape[0]
        for i in prange(xs_m.shape[0]):
            for j in range(ys_m.shape[0]):
                for k in range(zs_m.shape[0]):
                    ex = 0.0
                    ey = 0.0
                    ez = 0.0
                    for a in range(n_atoms):
                        rx = xs_m[i] - positions_m[a, 0]
                        ry = ys_m[j] - positions_m[a, 1]
                        rz = zs_m[k] - positions_m[a, 2]
                        r = np.sqrt(rx * rx + ry * ry + rz * rz)
                        if r == 0.0:          # same guard as the NumPy engine
                            r = 1e-10
                        f = charges_C[a] / (r * r * r)
                        ex += rx * f
                        ey += ry * f
                        ez += rz * f
                    out[0, i, j, k] = ex * scale
                    out[1, i, j, k] = ey * scale
                    out[2, i, j, k] = ez * scale


def compute_field_on_grid(xs_m, ys_m, zs_m, atom_positions_m, atom_charges_C):
    """Field (MV/cm) at every point of the grid xs × ys × zs (axes in m).

    Returns an array of shape ``(3, Mx, My, Mz)``, like the NumPy engine
    applied slab by slab.
    """
    xs = np.ascontiguousarray(xs_m, dtype=np.float64)
    ys = np.ascontiguousarray(ys_m, dtype=np.float64)
    zs = np.ascontiguousarray(zs_m, dtype=np.float64)
    pos = np.ascontiguousarray(atom_positions_m, dtype=np.float64)
    q = np.ascontiguousarray(atom_charges_C, dtype=np.float64)
    out = np.empty((3, xs.size, ys.size, zs.size), dtype=np.float64)
    _grid_kernel(xs, ys, zs, pos, q, out)
    return out
