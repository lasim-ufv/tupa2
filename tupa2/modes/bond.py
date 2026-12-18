# Marcelo D. Polêto - mdpoleto[at]ufv.br
# Dec 2026

"""
BOND mode for TUPÃ.

In this mode, the probe position is the midpoint between two selected
atoms, tracked along the trajectory. The electric field is calculated at
this point in each frame and, in addition to the raw field vector, the
component projected onto the bond axis and two per-residue alignments
are computed.

This module is invoked by the orchestrator (tupa2/cli.py) when config.mode ==
"bond". It receives a ``TupaContext`` object with the artifacts already
prepared by the orchestrator (MDAnalysis Universe, parsed configuration,
selections, and CLI options) and is responsible for the
entire pipeline of the mode: frame loop, field calculation, projection
onto the bond axis, per-residue aggregation, result writing, and
post-processing of averages.

The bond selections are constructed once before the frame loop (as
``UpdatingAtomGroup`` objects, which re-evaluate against the current
frame automatically). The probe position and the bond vector are then
computed inline from those selections.

Per-residue statistics are accumulated frame by frame (``RunningStats``),
so memory does not grow with the number of frames. Columns:

- ``|E_i|``: magnitude of the residue field.
- ``align_to_total``: alignment of E_i with the total field (paper
  Eq. 3), ``|proj(E_i → E_total)| · 100 / |E_total|``. Same definition
  as in the other modes.
- ``scalar_proj``: signed projection of E_i onto the bond axis
  (E_i · u_hat). Positive when the residue's field points along the
  selbond1 → selbond2 direction.
- ``align_to_bond``: alignment of E_i with the bond axis,
  ``|E_i · u_hat| · 100 / |E_total|``.

The spatial-deviation angles are computed from the 3D field vectors.

Two per-residue output files are produced:

- ``elecfield_per_residue.dat``: magnitude of E_i plus alignment to
  the total field (same columns as in the other modes).
- ``residue_alignment_to_bond.dat``: signed projection of E_i onto
  the bond axis plus alignment to the bond axis.

``context.profiler`` (lib/utils.Profiler, on with ``--dev``) times the
stages of the run: reading frames, updating probe and environment, the
field calculation, per-residue statistics and output. ``tupa2/cli.py``
appends the resulting table to run_info.log. With ``--dev`` off, the
``with profiler.section(...)`` blocks cost practically nothing.
"""

import numpy as np

from tupa2.engines.math_numpy import compute_field
from tupa2.lib import format
from tupa2.lib.constants import ANGSTROM_TO_M, ELEMENTARY_CHARGE
from tupa2.lib.utils import (
    RunningStats,
    update_environment,
    dump_coordinates,
    mag,
    projection,
    alignment,
    angle_between,
    unit_vector,
    residue_index,
    spatial_deviation,
    residue_alignment,
    residue_bond_projection,
    frame_time,
    frame_progress,
    nan_mean,
    nan_std,
)


# Physical constants (CODATA 2022 / SI 2019)


def run(context):
    """Execute the full BOND mode pipeline.

    Parameters
    ----------
    context : TupaContext
        Object holding ``universe``, ``config``, ``env_raw_selection``,
        ``probe_selection``, ``outdir``, ``dumptime``, and ``profiler``.

    """
    u = context.universe
    config = context.config
    env_raw_selection = context.env_raw_selection
    outdir = context.outdir
    dumptime = context.dumptime
    profiler = context.profiler

    #####################################
    # Open the BOND mode output files
    out, outres, outangle, outprobe = format.open_outputs(outdir)
    outproj, outalig, outrbond, outresproj = format.open_outputs_bond(outdir)

    efield_timeseries = {}     # time -> [|E|, Ex, Ey, Ez]
    projection_timeseries = {}  # time -> [signed |E_proj|, x, y, z]
    projalignment = {}         # time -> [angle (deg), alignment %]
    buffer_probe = []
    buffer_efield = []
    buffer_proj = []
    buffer_alig = []
    buffer_rbond = []

    #####################################
    # BOND-specific: hoist the bond selections out of the frame loop.
    # ``updating=True`` makes the AtomGroups re-evaluate against the
    # current frame automatically, so ``bond1.atoms[0].position`` inside
    # the loop already reflects the current time step.
    bond1 = u.select_atoms(config.selbond1, updating=True)
    bond2 = u.select_atoms(config.selbond2, updating=True)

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
    # Columns: [|E_i|, align_to_total, scalar_proj, align_to_bond].
    frames = context.frames  # selected by -begin / -end / -skip
    n_res = len(unique_residues)
    res_stats = RunningStats((n_res, 4))

    #####################################
    # Loop over the trajectory
    print("\n>>> Calculating Electric Field (BOND mode):")
    n_zero_field = 0  # frames where the total field is exactly zero

    for frame_idx, ts in enumerate(
        profiler.iterate(
            frame_progress(frames, context.verbose, "BOND mode"), "read"
        )
    ):
        #####################################
        # Probe position (midpoint of the bond) and environment update.
        with profiler.section("mda"):
            refposition = (
                bond1.atoms[0].position + bond2.atoms[0].position
            ) / 2
            enviroment_selection = update_environment(
                u, config, env_raw_selection, refposition,
                warning_log=context.warnings,
                time=frame_time(config.dt, ts.frame),
            )
            time = frame_time(config.dt, ts.frame)

        if context.verbose:
            print(
                "Time (ps) = {0:<12} -> (Probe position: {1})".format(
                    time, refposition
                )
            )

        #####################################
        # Write the probe position
        with profiler.section("io"):
            buffer_probe.append(format.fmt_probe_position(time, refposition))

        # Dump a specific frame if requested
        if float(time) in dumptime:
            dump_coordinates(u, time, enviroment_selection, outdir)

        #####################################
        # Calculate the electric field at the probe point
        with profiler.section("math"):
            # Convert atomic positions from Angstrom to Meters
            positions = enviroment_selection.positions * ANGSTROM_TO_M
            ref_pos = refposition * ANGSTROM_TO_M

            # Convert partial charges to Coulomb
            charges = np.round(enviroment_selection.charges, 6) * ELEMENTARY_CHARGE

            # Compute electric fields in a vectorized fashion (MV/cm)
            per_atom_Ef = compute_field(positions, charges, ref_pos)

            totalEf = np.sum(per_atom_Ef, axis=0)
            totalEfmag = mag(totalEf)
            efield_timeseries[time] = np.append(totalEfmag, totalEf)

        with profiler.section("io"):
            buffer_efield.append(
                format.fmt_efield_out_line(
                    efield_timeseries[time], t=time
                )
            )

        #####################################
        # BOND-specific: project the total field onto the bond axis.
        with profiler.section("math"):
            rbond_vec = (
                bond2.atoms[0].position - bond1.atoms[0].position
            ) * ANGSTROM_TO_M  # Angstrom -> meter

            # Compute field projection
            Efproj = projection(totalEf, rbond_vec)
            if totalEfmag > 0:
                # Angle between field and bond axis
                angle_deg = angle_between(totalEf, rbond_vec)
                # Projection direction regarding the bond axis (+1 or -1)
                proj_direction = np.sign(np.cos(np.radians(angle_deg)))
                Efprojmag = mag(Efproj) * proj_direction
                aligned = alignment(Efprojmag, totalEfmag) * proj_direction
            else:
                # No field at the probe: the projection is zero and the angle
                # is undefined (written as nan, left out of the averages).
                angle_deg = np.nan
                proj_direction = 0.0
                Efprojmag = 0.0
                aligned = 0.0
                n_zero_field += 1

            projection_timeseries[time] = np.append(Efprojmag, Efproj)
            projalignment[time] = [angle_deg, aligned]

        with profiler.section("io"):
            buffer_proj.append(
                format.fmt_proj_out_line(
                    projection_timeseries[time],
                    t=time,
                    optarr=[proj_direction],
                )
            )
            buffer_alig.append(
                format.fmt_align_out_line([time, aligned, angle_deg])
            )
            buffer_rbond.append(
                format.fmt_rbond_info(
                    [time, rbond_vec, unit_vector(rbond_vec), mag(rbond_vec)]
                )
            )

        #####################################
        # Aggregate the per-residue contribution and compute per-residue
        # projections and alignments.
        with profiler.section("agg"):
            global_indices = enviroment_selection.indices
            res_ids = global_atom_idx_to_res_id[global_indices]

            # sum per-atom fields by residue -> (n_res, 3).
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

            # Bond unit vector for this frame
            rbond_mag = mag(rbond_vec)
            if rbond_mag > 1e-12:
                bond_unit = rbond_vec / rbond_mag
            else:
                bond_unit = np.zeros(3)

            # Signed projection of each residue field onto the bond axis
            # (E_i . u_hat) and its alignment |E_i . u_hat| * 100 / |E_total|.
            scalar_proj, align_to_bond = residue_bond_projection(
                agg_efs, bond_unit, totalEfmag
            )

            # Alignment of each residue field with the total field (Eq. 3).
            align_to_total = residue_alignment(agg_efs, totalEf)

            res_stats.update(np.column_stack([
                np.linalg.norm(agg_efs, axis=1),
                align_to_total,
                scalar_proj,
                align_to_bond,
            ]))

    if n_zero_field:
        print(
            f">>> WARNING: the total field is zero in {n_zero_field} frame(s);"
            " the angle to the bond axis is written as nan there and left "
            "out of the averages."
        )

    #####################################
    # Flush buffers to solid storage
    with profiler.section("io"):
        outprobe.writelines(buffer_probe)
        out.writelines(buffer_efield)
        outproj.writelines(buffer_proj)
        outalig.writelines(buffer_alig)
        outrbond.writelines(buffer_rbond)

    #####################################
    # Post-processing.
    with profiler.section("agg"):
        # --- ElecField_per_residue.dat ---
        # Columns: residue, |E_i|_avg, |E_i|_std, align_to_total_avg,
        #          align_to_total_std.
        res_mag_avg, res_alig_total_avg, res_proj_avg, res_alig_bond_avg = (
            res_stats.mean.T
        )
        res_mag_std, res_alig_total_std, res_proj_std, res_alig_bond_std = (
            res_stats.std.T
        )

        outres.writelines(
            format.fmt_res_out_line(
                [id_to_res[rid], res_mag_avg[rid], res_mag_std[rid],
                 res_alig_total_avg[rid], res_alig_total_std[rid]]
            )
            for rid in range(n_res)
        )

        # --- residue_alignment_to_bond.dat ---
        # Columns: residue, scalar_proj_avg, scalar_proj_std,
        #          align_to_bond_avg, align_to_bond_std.
        outresproj.writelines(
            format.fmt_res_out_line(
                [id_to_res[rid], res_proj_avg[rid], res_proj_std[rid],
                 res_alig_bond_avg[rid], res_alig_bond_std[rid]]
            )
            for rid in range(n_res)
        )

        #####################################
        # Post-processing: spatial deviation (orientation of E(t)
        # relative to the time-averaged field).
        field_arr = np.array(list(efield_timeseries.values()))
        times = list(efield_timeseries.keys())
        spatialdev, avgfield, stdfield = spatial_deviation(field_arr)
        format.write_spatial_deviation(outangle, times, spatialdev)

        # --- Total-field averages (out file) ---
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

        # --- Projected-field averages (outproj file) ---
        proj_arr = np.array(
            list(projection_timeseries.values()), dtype=np.float32
        )
        avgproj = np.mean(proj_arr, axis=0)
        stdproj = np.std(proj_arr, axis=0)
        avgmag, avgx, avgy, avgz = avgproj
        stdmag, stdx, stdy, stdz = stdproj

        outproj.write("#---#\n")
        outproj.write(
            "#AVG:       "
            + format.fmt_proj_out_line(
                [avgmag, avgx, avgy, avgz], lastline=True
            )
        )
        outproj.write(
            "#STDEV:     "
            + format.fmt_proj_out_line(
                [stdmag, stdx, stdy, stdz], lastline=True
            )
        )

        # --- Alignment averages (outalig file) ---
        alig_arr = np.array(
            list(projalignment.values()), dtype=np.float32
        )
        # nan angles (frames with zero field) are left out of the averages
        avgangle, avgalign = nan_mean(alig_arr)
        stdevangle, stdevalign = nan_std(alig_arr)

        outalig.write("#---#\n")
        outalig.write(
            "#AVG:       "
            + format.fmt_align_out_line(
                [avgalign, avgangle], lastline=True
            )
        )
        outalig.write(
            "#STDEV:     "
            + format.fmt_align_out_line(
                [stdevalign, stdevangle], lastline=True
            )
        )

    #####################################
    # Close output files
    with profiler.section("io"):
        outres.close()
        outresproj.close()
        out.close()
        outproj.close()
        outalig.close()
        outrbond.close()
        outangle.close()
