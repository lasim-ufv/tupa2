#!/usr/bin/env python3
# -*- coding:utf-8 -*-
# Marcelo D. Polêto - mdpoleto[at]ufv.br
# Dec 2026

"""Output file handling and line formatting for TUPÃ.

Public functions
----------------
- :func:`print_run_info` — write and print the run configuration log.
- :func:`open_outputs` — open the common output files (ElecField,
  per-residue field, spatial deviation, probe info) and write headers.
- :func:`open_outputs_bond` — open the BOND-mode-specific output files
  (projection, alignment, bond axis info, per-residue projection) and
  write their headers.
- ``fmt_*_out_line`` — format individual output lines with the column
  layout expected by Gnuplot.

Callers (the handlers in ``modes/``) are responsible for closing the
file handles returned by the ``open_*`` functions.
"""

import os
import io
import numpy as np

from tupa2.lib.utils import nan_mean, nan_std


##############################################################
# Run info
##############################################################

def print_run_info(parsed_configuration, top_file, traj_file, outdir,
                   begin=None, end=None, skip=1):
    """Write and print the run configuration to ``run_info.log``.

    Parameters
    ----------
    parsed_configuration : Configuration
        Parsed configuration object.
    top_file : str
        Path to the topology file.
    traj_file : str
        Path to the trajectory file.
    outdir : str
        Output directory. Created (with parents) if it does not exist.
    begin, end : float or None
        Time window requested on the command line (ps); None = not set.
    skip : int
        Frame stride requested on the command line.
    """
    config = parsed_configuration
    mode = config.mode

    # Mode-specific probe description
    if mode == "atom":
        probestr = f"selatom             = {config.selatom}"
    elif mode == "bond":
        probestr = (
            f"selbond1            = {config.selbond1}\n"
            f"selbond2            = {config.selbond2}"
        )
    elif mode == "coordinate":
        probestr = f"probecoordinate     = {config.probecoordinate}"
        if config.remove_self:
            probestr += (
                f"\nremove_self         = {config.remove_self}"
                f"\nremove_cutoff       = {config.remove_cutoff}"
            )
    elif mode == "list":
        probestr = f"file_of_coordinates = {config.file_of_coordinates}"
        if config.remove_self:
            probestr += (
                f"\nremove_self         = {config.remove_self}"
                f"\nremove_cutoff       = {config.remove_cutoff}"
            )
    elif mode == "grid":
        probestr = (
            f"grid_size           = {config.grid_size}\n"
            f"grid_center         = {config.grid_center}\n"
            f"grid_resolution     = {config.grid_resolution}"
        )
    else:
        raise ValueError(f"Unknown calculation mode: {mode!r}")

    # Solvent description
    if config.include_solvent:
        solvstr = (
            f"solvent_selection   = {config.solvent_selection}\n"
            f"solvent_cutoff      = {config.solvent_cutoff}"
        )
    else:
        solvstr = ""

    # Box description
    if config.redefine_box:
        boxstr = f"boxdimensions       = {config.boxdimensions}"
    else:
        boxstr = ""

    runinfo = f"""########################################################
>>> Parameters used to run TUPÃ:

Topology file       = {top_file}
Trajectory file     = {traj_file}
Begin / End         = {"start" if begin is None else f"{begin} ps"} / {"end" if end is None else f"{end} ps"}
Skip                = {skip}

[Environment Selection]
sele_environment    = {config.sele_elecfield}

[Probe Selection]
mode                = {mode}
{probestr}

[Solvent]
include_solvent     = {config.include_solvent}
{solvstr}

[Time]
dt                  = {config.dt}

[Box Info]
redefine_box        = {config.redefine_box}
{boxstr}
########################################################
"""

    os.makedirs(outdir, exist_ok=True)
    outpath = os.path.join(outdir, "run_info.log")
    with open(outpath, "w", encoding="utf-8") as out:
        out.write(runinfo)

    print(runinfo)


##############################################################
# Output file handling
##############################################################

def open_outputs(outdir):
    """Open the common output files and write their Gnuplot headers.

    Files opened:

    - ``elecfield.dat``
    - ``elecfield_per_residue.dat``
    - ``spatial_deviation.dat``
    - ``probe_info.dat``

    Returns
    -------
    tuple
        ``(out, outres, outangle, outprobe)`` file handles. The caller
        is responsible for closing them.
    """
    out = open(os.path.join(outdir, "elecfield.dat"), "w", encoding="utf-8")
    out.write(
        '@    title "Electric Field"\n'
        '@    xaxis  label "Time (ps)"\n'
        '@    yaxis  label "MV/cm"\n'
    )
    out.write(
        "#time             Magnitude      Efield_X       "
        "Efield_Y       Efield_Z\n"
    )
    out.write("@type xy\n")

    outres = open(os.path.join(outdir, "elecfield_per_residue.dat"), "w", encoding="utf-8")
    outres.write(
        '@    title "Magnitude of Electric Field"\n'
        '@    xaxis  label "Residues"\n'
        '@    yaxis  label "MV/cm"\n'
    )
    outres.write(
        "#residue           Ef_per_res     Std.Dev        "
        "Align_total%   Align_total_Std\n"
    )
    outres.write("@type xydy\n")

    outangle = open(os.path.join(outdir, "spatial_deviation.dat"), "w", encoding="utf-8")
    outangle.write(
        "#time   Angle(Efield(t), avg_field)   "
        "Projection(Efield(t), avg_field)   "
        "Alignment(Efield(t), avg_field)\n"
    )

    outprobe = open(os.path.join(outdir, "probe_info.dat"), "w", encoding="utf-8")
    outprobe.write("#time     probe_coordinates\n")

    return out, outres, outangle, outprobe


def open_outputs_bond(outdir):
    """Open the BOND-mode-specific output files and write their headers.

    Files opened:

    - ``elecfield_proj_onto_bond.dat``
    - ``elecfield_alignment.dat``
    - ``bond_axis_info.dat``
    - ``residue_alignment_to_bond.dat``

    Returns
    -------
    tuple
        ``(outproj, outalig, outrbond, outresbond)`` file handles. The
        caller is responsible for closing them.
    """
    outproj = open(
        os.path.join(outdir, "elecfield_proj_onto_bond.dat"), "w", encoding="utf-8"
    )
    outproj.write(
        '@    title "Efield_Projection"\n'
        '@    xaxis  label "Time (ps)"\n'
        '@    yaxis  label "MV/cm"\n'
    )
    outproj.write(
        "#time             Magnitude       Efield_X       "
        "Efield_Y      Efield_Z        Direction\n"
    )
    outproj.write("@type xy\n")

    outalig = open(os.path.join(outdir, "elecfield_alignment.dat"), "w", encoding="utf-8")
    outalig.write(
        '@    title "Efield_Projection"\n'
        '@    xaxis  label "Time (ps)"\n'
        '@    yaxis  label "Alignment_percentage"\n'
    )
    outalig.write("#time             Alignment%             Angle\n")
    outalig.write("@type xy\n")

    outresbond = open(
        os.path.join(outdir, "residue_alignment_to_bond.dat"), "w", encoding="utf-8"
    )
    outresbond.write(
        '@    title "Residue field projected onto the bond axis"\n'
        '@    xaxis  label "Residues"\n'
        '@    yaxis  label "MV/cm"\n'
    )
    outresbond.write(
        "#residue           Efproj_bond    Std.Dev        "
        "Align_bond%    Align_bond_Std\n"
    )
    outresbond.write("@type xydy\n")

    outrbond = open(os.path.join(outdir, "bond_axis_info.dat"), "w", encoding="utf-8")
    outrbond.write(
        "#time       rbondvec_in_meters                                   "
        "rbond_magnitude             rbond_unit_vector\n"
    )

    return outproj, outalig, outrbond, outresbond


def open_grid_timeseries(
    outdir, n_frames, Mx, My, Mz, dt, grid_size, grid_center, grid_resolution,
    first_frame=0, skip=1,
):
    """Open the GRID-mode timeseries file and write its header.

    The file has one line per frame. Each line contains ``3 * Mx * My * Mz``
    values: for every grid point in raster order (``i`` slowest, ``k``
    fastest), the triplet ``(Ex, Ey, Ez)`` in MV/cm.

    Parameters
    ----------
    outdir : str
        Output directory.
    n_frames : int
        Number of frames in the trajectory (informational; used in the
        header only).
    Mx, My, Mz : int
        Number of grid points along each axis.
    dt : int
        Time step in picoseconds.
    grid_size, grid_center : sequence of 3 floats
        Grid geometry, in Angstroms.
    grid_resolution : float
        Grid spacing, in Angstroms.
    first_frame, skip : int
        Index of the first analysed trajectory frame and the frame stride
        (from -begin / -skip); used to state the time of each line.

    Returns
    -------
    file object
        Open file handle. The caller is responsible for closing it.
    """
    path = os.path.join(outdir, "elecfield_grid.dat")
    fh = open(path, "w", encoding="utf-8")
    fh.write(
        "# GRID mode timeseries\n"
        f"# n_frames={n_frames} Mx={Mx} My={My} Mz={Mz} dt={dt}ps "
        f"first_frame={first_frame} skip={skip}\n"
        f"# size={list(grid_size)} center={list(grid_center)} "
        f"resolution={grid_resolution} A\n"
        "# One line per frame. For each (i,j,k) in raster order "
        "(i slowest, k fastest), the triplet Ex Ey Ez in MV/cm, "
        "separated by spaces.\n"
        "# time(line_i, 0-based) = dt * (first_frame + i * skip + 1) ps\n"
    )
    return fh


_GRID_POSTPROCESS_SCRIPT = r'''#!/usr/bin/env python3
"""Post-process TUPÃ GRID-mode output.

Parses metadata from elecfield_grid.dat, reshapes the data to
(n_frames, Mx, My, Mz, 3), and writes per-point statistics to
grid_field_avg.dat and grid_field_std.dat in the same directory.

Run with: python postprocess_grid.py
"""
import os
import re
import numpy as np


def parse_header(path):
    """Extract ``key=value`` pairs from the comment lines of ``path``."""
    meta = {}
    with open(path, encoding="utf-8-sig") as fh:
        for line in fh:
            if not line.startswith("#"):
                break
            for key, val in re.findall(r"(\w+)=(\[[^\]]*\]|\S+)", line):
                meta[key] = val
    return meta


def load(path):
    """Load and reshape to (n_frames, Mx, My, Mz, 3)."""
    meta = parse_header(path)
    n_frames = int(meta["n_frames"])
    Mx, My, Mz = int(meta["Mx"]), int(meta["My"]), int(meta["Mz"])
    print(f"Loading {path} ({n_frames} frames, {Mx}x{My}x{Mz} points) ...")
    data = np.loadtxt(path, comments="#", encoding="utf-8-sig")
    return data.reshape(n_frames, Mx, My, Mz, 3), meta


def write_stats(E, meta, avg_path, std_path):
    """Write per-point mean and std of magnitude and vector components."""
    n_frames, Mx, My, Mz, _ = E.shape
    res = float(meta["resolution"].rstrip("A"))
    center = [float(x) for x in meta["center"].strip("[]").split(",")]

    Emag = np.linalg.norm(E, axis=-1)
    mag_avg = Emag.mean(axis=0)
    mag_std = Emag.std(axis=0)
    vec_avg = E.mean(axis=0)
    vec_std = E.std(axis=0)

    xs = center[0] + (np.arange(Mx) - (Mx - 1) / 2) * res
    ys = center[1] + (np.arange(My) - (My - 1) / 2) * res
    zs = center[2] + (np.arange(Mz) - (Mz - 1) / 2) * res
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")

    fmt = "%11.4f %11.4f %11.4f %14.6f %14.6f %14.6f %14.6f"

    table_avg = np.column_stack([
        X.ravel(), Y.ravel(), Z.ravel(), mag_avg.ravel(),
        vec_avg[..., 0].ravel(), vec_avg[..., 1].ravel(),
        vec_avg[..., 2].ravel(),
    ])
    np.savetxt(avg_path, table_avg, fmt=fmt, comments="", encoding="utf-8",
               header=(f"# GRID mode: time-averaged field over {n_frames} frames\n"
                       "# x(A) y(A) z(A) |E|_avg Ex_avg Ey_avg Ez_avg (MV/cm)"))
    print(f"Wrote {avg_path}")

    table_std = np.column_stack([
        X.ravel(), Y.ravel(), Z.ravel(), mag_std.ravel(),
        vec_std[..., 0].ravel(), vec_std[..., 1].ravel(),
        vec_std[..., 2].ravel(),
    ])
    np.savetxt(std_path, table_std, fmt=fmt, comments="", encoding="utf-8",
               header=(f"# GRID mode: std dev over {n_frames} frames\n"
                       "# x(A) y(A) z(A) |E|_std Ex_std Ey_std Ez_std (MV/cm)"))
    print(f"Wrote {std_path}")


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    E, meta = load(os.path.join(here, "elecfield_grid.dat"))
    write_stats(
        E, meta,
        os.path.join(here, "grid_field_avg.dat"),
        os.path.join(here, "grid_field_std.dat"),
    )


if __name__ == "__main__":
    main()
'''


def write_spatial_deviation(fh, times, spatialdev):
    """Write ``spatial_deviation.dat`` rows plus AVG/STDEV footer.

    Parameters
    ----------
    fh : file object
        Open ``spatial_deviation.dat`` handle (header already written).
    times : sequence
        Time of each frame (ps).
    spatialdev : ndarray, shape (n_frames, 3)
        ``[theta, proj, align]`` per frame, from
        :func:`lib.utils.spatial_deviation`.
    """
    fh.writelines(
        fmt_spatialdev_out_line(row, t=t) for t, row in zip(times, spatialdev)
    )
    # nan angles (zero field) are left out of the averages
    fh.write("#---#\n")
    fh.write(
        "#AVG:       "
        + fmt_spatialdev_out_line(nan_mean(spatialdev), lastline=True)
    )
    fh.write(
        "#STDEV:     "
        + fmt_spatialdev_out_line(nan_std(spatialdev), lastline=True)
    )


def write_grid_postprocess_script(outdir):
    """Write the companion post-processing script for GRID-mode output.

    The script parses metadata from ``elecfield_grid.dat``,
    reshapes the data to ``(n_frames, Mx, My, Mz, 3)``, and writes
    per-point statistics to ``grid_field_avg.dat`` and
    ``grid_field_std.dat`` in the same directory.

    Parameters
    ----------
    outdir : str
        Output directory. The script is written as
        ``postprocess_grid.py`` and made executable.
    """
    path = os.path.join(outdir, "postprocess_grid.py")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(_GRID_POSTPROCESS_SCRIPT)
    os.chmod(path, 0o755)
    # print(f">>> Wrote post-processing script to {path}")

##############################################################
# Line formatting
##############################################################


def fmt_efield_out_line(field_array, t=None, lastline=False):
    """Format a line for ``elecfield.dat``.

    Columns: time (only when ``lastline=False``), magnitude, field_X,
    field_Y, field_Z.
    """
    if lastline:
        return (
            f"{field_array[0]: 15.6f}"
            f"{field_array[1]: 15.6f}"
            f"{field_array[2]: 15.6f}"
            f"{field_array[3]: 15.6f}\n"
        )
    return (
        f"{t:<12}"
        f"{field_array[0]: 15.6f}"
        f"{field_array[1]: 15.6f}"
        f"{field_array[2]: 15.6f}"
        f"{field_array[3]: 15.6f}\n"
    )


def fmt_res_out_line(field_array):
    """Format a line for ``elecfield_per_residue.dat``.

    Columns: residue identifier, mean field, std. dev., alignment,
    alignment std. dev.
    """
    return (
        f"{field_array[0]:<12}"
        f"{field_array[1]: 15.6f}"
        f"{field_array[2]: 15.6f}"
        f"{field_array[3]: 15.6f}"
        f"{field_array[4]: 15.6f}\n"
    )


def fmt_spatialdev_out_line(field_array, t=None, lastline=False):
    """Format a line for ``spatial_deviation.dat``.

    Columns: time (only when ``lastline=False``), angle, projection
    magnitude, alignment.
    """
    if lastline:
        return (
            f"{field_array[0]: 15.6f}"
            f"{field_array[1]: 30.6f}"
            f"{field_array[2]: 33.6f}\n"
        )
    return (
        f"{t:<12}"
        f"{field_array[0]: 15.6f}"
        f"{field_array[1]: 30.6f}"
        f"{field_array[2]: 33.6f}\n"
    )


def fmt_proj_out_line(field_array, t=None, lastline=False, optarr=None):
    """Format a line for ``elecfield_proj_onto_bond.dat``.

    Columns: time (only when ``lastline=False``), magnitude, field_X,
    field_Y, field_Z, direction (only when ``lastline=False``).

    Parameters
    ----------
    field_array : sequence
        Values to format.
    t : float, optional
        Time value; used only when ``lastline=False``.
    lastline : bool, optional
        If ``True``, omit the time and direction columns (used for
        AVG/STDEV lines).
    optarr : sequence, optional
        Must be provided when ``lastline=False``; ``optarr[0]`` is the
        projection direction (+1 or -1).
    """
    if lastline:
        return (
            f"{field_array[0]: 15.6f}"
            f"{field_array[1]: 15.6f}"
            f"{field_array[2]: 15.6f}"
            f"{field_array[3]: 15.6f}\n"
        )
    if optarr is None:
        raise ValueError(
            "fmt_proj_out_line: optarr must be provided when "
            "lastline=False."
        )
    return (
        f"{t:<12}"
        f"{field_array[0]: 15.6f}"
        f"{field_array[1]: 15.6f}"
        f"{field_array[2]: 15.6f}"
        f"{field_array[3]: 15.6f}"
        f"{optarr[0]: 15.6f}\n"
    )


def fmt_align_out_line(field_array, lastline=False):
    """Format a line for ``elecfield_alignment.dat``.

    Columns: time and alignment/angle (when ``lastline=False``);
    alignment/angle only (when ``lastline=True``).
    """
    if lastline:
        return (
            f"{field_array[0]: 15.6f}"
            f"{field_array[1]: 15.6f}\n"
        )
    return (
        f"{field_array[0]:<12}"
        f"{field_array[1]: 15.6f}"
        f"{field_array[2]: 15.6f}\n"
    )


def fmt_rbond_info(field_array):
    """Format a line for ``bond_axis_info.dat``.

    Columns: time, bond vector (as ``[x,y,z]``), bond magnitude, bond
    unit vector (as ``[x,y,z]``).
    """
    rvx, rvy, rvz = field_array[1]
    rhx, rhy, rhz = field_array[2]
    list1 = f"[{rvx},{rvy},{rvz}]"
    list2 = f"[{rhx},{rhy},{rhz}]"
    return (
        f"{field_array[0]:<12}"
        f"{list1:50s}"
        f"{field_array[3]: 11.6f}"
        f"                    {list2:<50s}\n"
    )


def fmt_probe_position(time, array):
    """Format a line for ``probe_info.dat``.

    Columns: time, probe coordinates as ``[x, y, z]``.
    """
    return (
        f"{str(time):<10}"
        f"[{array[0]: 6.4f}, {array[1]: 6.4f}, {array[2]: 6.4f}]\n"
    )


def fmt_grid_frame_line(E_grid):
    """Format one frame's field grid as a single line.

    Parameters
    ----------
    E_grid : ndarray of shape (3, Mx, My, Mz)
        Electric field components (Ex, Ey, Ez) at every grid point,
        in MV/cm.

    Returns
    -------
    str
        One line of space-separated values ending with a newline, in
        the order ``Ex(0,0,0) Ey(0,0,0) Ez(0,0,0) Ex(0,0,1) ...``.
    """
    flat = E_grid.transpose(1, 2, 3, 0).ravel()
    buf = io.StringIO()
    np.savetxt(buf, flat[np.newaxis, :], fmt="%15.6f")
    return buf.getvalue()
