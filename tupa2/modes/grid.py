#Marcelo D. Polêto - mdpoleto[at]ufv.br
#Dec 2026

"""
GRID mode for TUPÃ.

In this mode, the probe is a three-dimensional Cartesian grid instead of
a single point. The electric field is computed at every grid point from
every atom in the environment selection, once per frame, and written to
a single timeseries file: one line per frame, with the triplet
``(Ex, Ey, Ez)`` for each grid point in raster order (``i`` slowest,
``k`` fastest).

The grid is defined by three parameters, all in Angstroms:

- ``grid_size``       : ``[sx, sy, sz]`` extents along each axis
- ``grid_center``     : ``[cx, cy, cz]`` Cartesian center
- ``grid_resolution`` : uniform spacing between grid points

The number of grid points per axis is
``2 * floor(size / (2 * resolution)) + 1``, so the grid is always
symmetric around ``grid_center``.

Two engines compute the field; both give the same results (to ~1e-14
relative):

- numba (optional, used when numba can be imported):
  :func:`engines.math_numba.compute_field_on_grid` loops over grid points
  and atoms in compiled code, in parallel over the X axis (``-ncpus``
  threads; default all cores). Several times faster, and it allocates
  only the ``(3, Mx, My, Mz)`` result.
- NumPy (fallback): :func:`engines.math_numpy.compute_field_on_grid`
  works on one Z-slab at a time, broadcasting the grid axes against
  batches of atoms; temporary arrays are ``(Mx, My, chunk, batch)``.

The environment selection is recomputed once per frame. With
``include_solvent``, solvent residues are added if they have atoms within
``solvent_cutoff`` of ``grid_center`` (a single point), not of every grid
point: solvent farther than ``solvent_cutoff`` from the centre is left
out even when it lies inside the grid. Choose ``solvent_cutoff`` to cover
the region of interest, or select the solvent you want directly in
``sele_environment``.

The ``context.profiler`` dictionary is updated with timings for the
MDAnalysis, math, and I/O phases; ``tupa2/cli.py`` reads it after ``run()``
returns to emit the profiling JSON.
"""

import timeit

import numpy as np

from tupa2.engines import math_numba
from tupa2.engines.math_numpy import compute_field_on_grid
from tupa2.lib import format
from tupa2.lib.constants import ANGSTROM_TO_M, ELEMENTARY_CHARGE
from tupa2.lib.utils import (
    make_axis,
    update_environment,
    dump_coordinates,
    dump_grid_as_xyz,
    frame_time,
    frame_progress,
)



# NumPy engine: number of Z-planes processed per slab. Limits the intermediate arrays
# to (Mx, My, CHUNK_SIZE) instead of (Mx, My, Mz). Adjust upward for
# small grids and downward for large ones.
DEFAULT_CHUNK_SIZE = 10


def run(context):
    """Execute the full GRID mode pipeline.

    Parameters
    ----------
    context : TupaContext
        Object holding ``universe``, ``config``, ``env_raw_selection``,
        ``outdir``, ``dumptime``, and ``profiler``.

    """
    u = context.universe
    config = context.config
    env_raw_selection = context.env_raw_selection
    outdir = context.outdir
    dumptime = context.dumptime
    profiler = context.profiler

    #####################################
    # Grid parameters from the configuration
    grid_size = list(config.grid_size)
    grid_center = list(config.grid_center)
    grid_resolution = float(config.grid_resolution)

    # Build the 1D axes in Angstroms
    xs = make_axis(grid_size[0], grid_center[0], grid_resolution)
    ys = make_axis(grid_size[1], grid_center[1], grid_resolution)
    zs = make_axis(grid_size[2], grid_center[2], grid_resolution)
    Mx, My, Mz = len(xs), len(ys), len(zs)

    # SI versions of the axes, used inside the compute loop
    xs_m = xs * ANGSTROM_TO_M
    ys_m = ys * ANGSTROM_TO_M
    zs_m = zs * ANGSTROM_TO_M

    frames = context.frames  # selected by -begin / -end / -skip
    n_frames = len(frames)
    # A full-trajectory selection is a FrameIteratorAll, which has no
    # start/step attributes (it always starts at frame 0, step 1)
    first_frame = getattr(frames, "start", 0)
    frame_step = getattr(frames, "step", 1)

    #####################################
    # Open the timeseries file (writes the header)
    t0_io = timeit.default_timer()
    outgrid = format.open_grid_timeseries(
        outdir, n_frames, Mx, My, Mz, config.dt,
        grid_size, grid_center, grid_resolution,
        first_frame=first_frame,
        skip=frame_step,
    )
    format.write_grid_postprocess_script(outdir)
    profiler["t_io"] += timeit.default_timer() - t0_io

    #####################################
    # Loop over the trajectory
    print("\n>>> Calculating Electric Field (GRID mode):")

    # Environment update is only required if the selection can change
    # from frame to frame: solvent inclusion (cutoff around the probe)
    # or self-contribution removal (atoms near the probe get excluded).
    # When both are off, the environment is the raw selection, which is
    # frame-independent. In that case we precompute the charges once.
    env_update_required = config.include_solvent or config.remove_self

    # Precompute the charges if the environment is static
    if not env_update_required:
        env_raw_charges_C = (
            np.round(env_raw_selection.charges, 6) * ELEMENTARY_CHARGE
        )

    for ts in frame_progress(frames, context.verbose, "GRID mode"):
        time = frame_time(config.dt, ts.frame)

        if context.verbose:
            print(
                f"Time (ps) = {time:<12} -> "
                f"(Grid: {Mx} x {My} x {Mz} - {Mx * My * Mz} grid points)"
            )

        #####################################
        # Update the environment. For GRID mode the reference position
        # for the solvent cutoff and self-contribution removal is the
        # grid center (a single point). See the module docstring.

        if env_update_required:
            t0_mda = timeit.default_timer()
            enviroment_selection = update_environment(
                u, config, env_raw_selection, grid_center,
                warning_log=context.warnings, time=time,
            )
            atom_positions_m = enviroment_selection.positions * ANGSTROM_TO_M
            atom_charges_C = (
                np.round(enviroment_selection.charges, 6) * ELEMENTARY_CHARGE
            )
            profiler["t_mda"] += timeit.default_timer() - t0_mda

        else:
            enviroment_selection = env_raw_selection
            t0_mda = timeit.default_timer()
            atom_positions_m = enviroment_selection.positions * ANGSTROM_TO_M
            atom_charges_C = env_raw_charges_C
            profiler["t_mda"] += timeit.default_timer() - t0_mda

        # Dump a specific frame if requested
        if float(time) in dumptime:
            dump_coordinates(u, time, enviroment_selection, outdir)
            dump_grid_as_xyz(outdir, xs, ys, zs)

        #####################################
        # Compute the field on the grid in Z-slabs
        t0_math = timeit.default_timer()
        if math_numba.AVAILABLE:
            E_grid = math_numba.compute_field_on_grid(
                xs_m, ys_m, zs_m, atom_positions_m, atom_charges_C,
            )
        else:
            E_grid = np.zeros((3, Mx, My, Mz), dtype=np.float64)
            for slab_start in range(0, Mz, DEFAULT_CHUNK_SIZE):
                slab_end = min(slab_start + DEFAULT_CHUNK_SIZE, Mz)
                E_slab = compute_field_on_grid(
                    xs_m, ys_m, zs_m[slab_start:slab_end],
                    atom_positions_m, atom_charges_C,
                )
                E_grid[:, :, :, slab_start:slab_end] = E_slab
        profiler["t_math"] += timeit.default_timer() - t0_math

        #####################################
        # Write one line: (Ex, Ey, Ez) triplet per point in raster order
        t0_io = timeit.default_timer()
        outgrid.write(format.fmt_grid_frame_line(E_grid))
        profiler["t_io"] += timeit.default_timer() - t0_io

    #####################################
    # Close output
    t0_io = timeit.default_timer()
    outgrid.close()
    profiler["t_io"] += timeit.default_timer() - t0_io

