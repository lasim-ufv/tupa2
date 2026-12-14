#Marcelo D. Polêto - mdpoleto[at]ufv.br
#Dec 2026

"""
COORDINATE mode for TUPÃ.

In this mode, the probe position is a fixed Cartesian coordinate
``[X, Y, Z]`` supplied in the configuration file, used unchanged across
every frame of the trajectory. Unlike ATOM and BOND modes, the probe is
not attached to any atom and does not move with the system; it remains at
the same point in the simulation box throughout the analysis. This is
useful for monitoring the evolution of the electric field at a specific
point in space (e.g. a solvent cavity, a channel interior, a fixed position
inside an active site) independently of the thermal motion of the atoms
that produce the field.

This module is invoked by the orchestrator (tupa2/cli.py) when config.mode ==
"coordinate". It receives a ``TupaContext`` object with the artifacts
already prepared by the orchestrator (MDAnalysis Universe, parsed
configuration, selections, and CLI options) and is
responsible for the entire pipeline of the mode: frame loop, field
calculation, per-residue aggregation, result writing, and post-processing
of averages.

The mode-specific handling of the probe position is entirely encapsulated
in ``update_probe_position`` (from ``lib.utils``), which is mode-aware
and returns the fixed coordinate when ``config.mode == "coordinate"``.
The pipeline below is therefore identical in structure to the ATOM mode
handler, differing only in the informational print and the module
docstring.

Per-residue statistics are accumulated frame by frame (``RunningStats``,
columns ``[|E_i|, align_to_total]``), so memory does not grow with the
number of frames. Every residue is updated in every frame; a residue with
no atoms in a frame contributes zero.

The ``context.profiler`` dictionary is mutable and is updated throughout
execution with the time spent in MDAnalysis, the math core, aggregation,
and I/O; the orchestrator consumes it at the end to emit the profiling
report in the original JSON format.
"""

import timeit

import numpy as np

from tupa2.engines.math_numpy import compute_field
from tupa2.lib import format
from tupa2.lib.constants import ANGSTROM_TO_M, ELEMENTARY_CHARGE
from tupa2.lib.utils import (
    RunningStats,
    update_probe_position,
    update_environment,
    dump_coordinates,
    mag,
    residue_alignment,
    residue_index,
    spatial_deviation,
    frame_time,
    frame_progress,
)


# Physical constants (CODATA 2022 / SI 2019)


def run(context):
    """Execute the full COORDINATE mode pipeline.

    Parameters
    ----------
    context : TupaContext
        Object holding ``universe``, ``config``, ``env_raw_selection``,
        ``probe_selection``, ``outdir``, ``dumptime``, and ``profiler``.

    """
    u = context.universe
    config = context.config
    env_raw_selection = context.env_raw_selection
    probe_selection = context.probe_selection
    outdir = context.outdir
    dumptime = context.dumptime
    profiler = context.profiler

    #####################################
    # Open the COORDINATE mode output files
    out, outres, outangle, outprobe = format.open_outputs(outdir)

    efield_timeseries = {}     # time -> [|E|, Ex, Ey, Ez]
    buffer_probe = []
    buffer_efield = []

    #####################################
    # Residue bookkeeping: integer residue id ("segid_resid", in order
    # of first appearance) for every environment atom, indexed by global
    # atom index; atoms outside the environment map to -1.
    unique_residues, global_atom_idx_to_res_id = residue_index(
        env_raw_selection, u.atoms.n_atoms
    )
    id_to_res = dict(enumerate(unique_residues))

    #####################################
    # Per-residue running statistics (constant memory).
    # Columns: [|E_i|, alignment of E_i with the total field (%)].
    frames = context.frames  # selected by -begin / -end / -skip
    n_res = len(unique_residues)
    res_stats = RunningStats((n_res, 2))

    #####################################
    # Loop over the trajectory
    print("\n>>> Calculating Electric Field (COORDINATE mode):")

    for frame_idx, ts in enumerate(
        frame_progress(frames, context.verbose, "COORDINATE mode")
    ):

        #####################################
        # Probe is fixed in this mode; update_probe_position returns the
        # configured coordinate on every frame, but the environment is
        # still rebuilt around that point (e.g., for solvent cutoff).
        t0_mda = timeit.default_timer()
        refposition = update_probe_position(u, config, probe_selection)
        enviroment_selection = update_environment(
            u, config, env_raw_selection, refposition,
            warning_log=context.warnings,
            time=frame_time(config.dt, ts.frame),
        )
        time = frame_time(config.dt, ts.frame)
        profiler["t_mda"] += timeit.default_timer() - t0_mda

        if context.verbose:
            print(
                "Time (ps) = {0:<12} -> (Probe position: {1})".format(
                    time, refposition
                )
            )

        #####################################
        # Write the probe position (constant in this mode, but written
        # per frame to keep the output format uniform across modes)
        t0_io = timeit.default_timer()
        buffer_probe.append(format.fmt_probe_position(time, refposition))
        profiler["t_io"] += timeit.default_timer() - t0_io

        # Dump a specific frame if requested
        if float(time) in dumptime:
            dump_coordinates(u, time, enviroment_selection, outdir)

        #####################################
        # Calculate the electric field at the probe point
        
        t0_math = timeit.default_timer()

        # Convert atomic positions from Angstrom to Meters
        positions = enviroment_selection.positions * ANGSTROM_TO_M
        ref_pos = refposition * ANGSTROM_TO_M

        # Convert partial charges to Coulomb
        charges = np.round(enviroment_selection.charges, 6) * ELEMENTARY_CHARGE
        
        # Compute electric fields in a vectorized fashion
        per_atom_Ef = compute_field(positions, charges, ref_pos)

        totalEf = np.sum(per_atom_Ef, axis=0)
        totalEfmag = mag(totalEf)
        efield_timeseries[time] = np.append(totalEfmag, totalEf)
        
        profiler["t_math"] += timeit.default_timer() - t0_math

        t0_io = timeit.default_timer()
        buffer_efield.append(
            format.fmt_efield_out_line(
                efield_timeseries[time], t=time
            )
        )
        profiler["t_io"] += timeit.default_timer() - t0_io

        #####################################
        # Aggregate the per-residue contribution and write it directly
        # into the pre-allocated array.
        t0_agg = timeit.default_timer()

        global_indices = enviroment_selection.indices
        res_ids = global_atom_idx_to_res_id[global_indices]

        #sum per-atom fields by residue -> (n_res, 3).
        n_res = len(unique_residues)

        # Any atom added by include_solvent has res_ids == -1; bincount
        # rejects negative indices, so they must be filtered out.
        valid_mask = res_ids >= 0

        # Fast path: no solvent added -> no copy needed.
        if valid_mask.all():
            rids = res_ids
            vals = per_atom_Ef
        else:
            rids = res_ids[valid_mask]
            vals = per_atom_Ef[valid_mask]

        # Zero-filled so residues with no atoms this frame stay at 0.0.
        agg_efs = np.zeros((n_res, 3))

        # bincount accepts 1D weights only; loop over x, y, z.
        # minlength=n_res keeps the output shape fixed when top residues are absent.
        for d in range(3):
            agg_efs[:, d] = np.bincount(
                rids, weights=vals[:, d], minlength=n_res
            )

        # |E_i| and alignment of each residue field with the total
        # field (paper Eq. 3), added to the running statistics.
        res_stats.update(np.column_stack([
            np.linalg.norm(agg_efs, axis=1),
            residue_alignment(agg_efs, totalEf),
        ]))

        profiler["t_agg"] += timeit.default_timer() - t0_agg

    #####################################
    # Flush buffers to solid storage
    t0_io = timeit.default_timer()
    outprobe.writelines(buffer_probe)
    out.writelines(buffer_efield)
    profiler["t_io"] += timeit.default_timer() - t0_io

    #####################################
    # Post-processing: mean contribution per residue over the analysed
    # frames: |E_i| and alignment of E_i with the total field (Eq. 3).
    t0_agg = timeit.default_timer()

    res_mag_avg, res_alig_avg = res_stats.mean.T
    res_mag_std, res_alig_std = res_stats.std.T

    outres.writelines(
        format.fmt_res_out_line(
            [id_to_res[rid], res_mag_avg[rid], res_mag_std[rid],
             res_alig_avg[rid], res_alig_std[rid]]
        )
        for rid in range(n_res)
    )

    profiler["t_agg"] += timeit.default_timer() - t0_agg

    #####################################
    # Post-processing: spatial deviation from the mean field
    t0_agg = timeit.default_timer()

    field_arr = np.array(list(efield_timeseries.values()))
    times = list(efield_timeseries.keys())
    spatialdev, avgfield, stdfield = spatial_deviation(field_arr)
    format.write_spatial_deviation(outangle, times, spatialdev)

    # Mean and standard deviation of the total field
    avgmag, avgx, avgy, avgz = avgfield
    stdmag, stdx, stdy, stdz = stdfield

    out.write("#---#\n")
    out.write(
        "#AVG:       "
        + format.fmt_efield_out_line(
            [avgmag, avgx, avgy, avgz], lastline=True
        )
    )
    out.write(
        "#STDEV:     "
        + format.fmt_efield_out_line(
            [stdmag, stdx, stdy, stdz], lastline=True
        )
    )

    profiler["t_agg"] += timeit.default_timer() - t0_agg

    #####################################
    # Close output files
    t0_io = timeit.default_timer()
    outres.close()
    out.close()
    outangle.close()
    profiler["t_io"] += timeit.default_timer() - t0_io

