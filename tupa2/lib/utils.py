# Marcelo D. Polêto - mdpoleto[at]ufv.br
# Dec 2026

"""Analytical and utility functions for TUPÃ.

This module provides:

- Vector algebra helpers: :func:`mag`, :func:`unit_vector`,
  :func:`alignment`, :func:`projection`, :func:`angle_between`.
- Mode-specific helpers: :func:`calculate_Efprojection`,
  :func:`create_probe_selection`, :func:`update_probe_position`,
  :func:`update_environment`.
- I/O and PBC helpers: :func:`repack_into_box`, :func:`dump_coordinates`,
  :func:`check_box_vectors`.
- Data structures: :class:`RunningStats`.
"""

import os
import re
import sys
from time import perf_counter
import warnings

import numpy as np
from MDAnalysis.lib import mdamath
from MDAnalysis.lib.distances import apply_PBC, minimize_vectors

from tupa2.lib.errors import TupaError


##############################################################
# Vector algebra helpers
##############################################################

def mag(vector):
    """Return the magnitude (Euclidean norm) of a vector."""
    return np.linalg.norm(vector)


def unit_vector(vector):
    """Return the unit vector of the given vector.

    Raises
    ------
    ValueError
        If ``vector`` has zero length, since the unit vector is
        undefined in that case.
    """
    norm = np.linalg.norm(vector)
    if norm == 0:
        raise ValueError("Cannot normalize a zero-length vector.")
    return vector / norm


def alignment(value1, value2):
    """Return the percent alignment between two scalar values.

    The reference value ``value2`` must be non-zero; otherwise the
    alignment is undefined.
    """
    if value2 == 0:
        raise ValueError(
            "Cannot compute alignment: reference value is zero."
        )
    return abs(value1 / value2) * 100


def projection(v1, v2):
    """Return the vector projection of ``v1`` onto ``v2``.

    Raises
    ------
    ValueError
        If ``v2`` has zero length, since the projection is undefined in
        that case.
    """
    v2_sq = np.dot(v2, v2)
    if v2_sq == 0:
        raise ValueError("Cannot project onto a zero-length vector.")
    return v2 * (np.dot(v1, v2) / v2_sq)


def angle_between(v1, v2):
    """Return the angle (in degrees) between vectors ``v1`` and ``v2``."""
    v1_u = unit_vector(v1)
    v2_u = unit_vector(v2)
    return np.degrees(np.arccos(np.clip(np.dot(v1_u, v2_u), -1.0, 1.0)))


##############################################################
# Per-residue alignment (vectorized over residues)
##############################################################

def residue_alignment(res_fields, total_field):
    """Percent alignment of each residue's field with the total field.

    Follows Eq. 3 of the TUPÃ paper (Polêto & Lemkul, J Comput Chem
    2022): the residue field ``E_i`` is projected onto the total field
    ``E_total`` and the magnitude of that projection is expressed as a
    percentage of ``|E_total|``::

        align_i = |proj(E_i -> E_total)| * 100 / |E_total|
                = |E_i . E_total| * 100 / |E_total|**2

    Values can exceed 100% when a residue alone produces a field larger
    than the total (other residues partially cancel it).

    Parameters
    ----------
    res_fields : ndarray, shape (n_res, 3)
        Field exerted by each residue at the probe.
    total_field : ndarray, shape (3,)
        Total field at the probe.

    Returns
    -------
    ndarray, shape (n_res,)
        Alignment in percent. All zeros if ``|E_total| == 0``.
    """
    total_sq = float(np.dot(total_field, total_field))
    if total_sq == 0.0:
        return np.zeros(res_fields.shape[0])
    return np.abs(res_fields @ total_field) * 100.0 / total_sq


def residue_bond_projection(res_fields, bond_unit, total_field_mag):
    """Projection of each residue's field onto the bond axis (BOND mode).

    Returns the signed scalar projection ``E_i . u_hat`` (positive when
    the residue field points along selbond1 -> selbond2) and its
    alignment ``|E_i . u_hat| * 100 / |E_total|``, the per-residue
    analogue of Eq. 3 with the bond axis as reference direction.

    Parameters
    ----------
    res_fields : ndarray, shape (n_res, 3)
        Field exerted by each residue at the probe.
    bond_unit : ndarray, shape (3,)
        Unit vector of the bond axis (selbond1 -> selbond2).
    total_field_mag : float
        Magnitude of the total field at the probe.

    Returns
    -------
    scalar_proj : ndarray, shape (n_res,)
        Signed projection onto the bond axis, in MV/cm.
    align_to_bond : ndarray, shape (n_res,)
        Alignment in percent. All zeros if ``|E_total| == 0``.
    """
    scalar_proj = res_fields @ bond_unit
    if total_field_mag == 0.0:
        return scalar_proj, np.zeros_like(scalar_proj)
    return scalar_proj, np.abs(scalar_proj) * 100.0 / total_field_mag


##############################################################
# Residue bookkeeping and spatial deviation (shared by all modes)
##############################################################

def residue_index(env_selection, n_universe_atoms):
    """Map every environment atom to an integer residue id.

    Residues are identified as ``"<segid>_<resid>"`` and numbered in
    order of first appearance in ``env_selection``. Atoms outside the
    environment (e.g. solvent added per frame) get id ``-1``.

    Parameters
    ----------
    env_selection : AtomGroup
        The environment selection (``sele_environment``).
    n_universe_atoms : int
        Number of atoms in the Universe; sets the size of the lookup
        array, which is indexed by global atom index.

    Returns
    -------
    unique_residues : list of str
        Residue labels; position ``i`` is residue id ``i``.
    atom_to_res : ndarray of int32, shape (n_universe_atoms,)
        Residue id of each atom, by global atom index (``-1`` if the
        atom is not in ``env_selection``).
    """
    labels = np.char.add(
        np.char.add(env_selection.segids.astype(str), "_"),
        env_selection.resids.astype(str),
    )
    # np.unique sorts; reorder ids to follow first appearance.
    uniq, first, inverse = np.unique(
        labels, return_index=True, return_inverse=True
    )
    order = np.argsort(first)
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order))

    atom_to_res = np.full(n_universe_atoms, -1, dtype=np.int32)
    atom_to_res[env_selection.indices] = rank[inverse.ravel()]
    return uniq[order].tolist(), atom_to_res


def spatial_deviation(field_series):
    """Fluctuation of the field orientation around its time average.

    For every frame ``t`` the field vector ``E(t)`` is compared with the
    time-averaged vector ``<E>``:

    - ``theta(t)``: angle between ``E(t)`` and ``<E>``, in degrees
      (``nan`` when either vector is zero, so the angle is undefined);
    - ``proj(t)``: magnitude of the projection of ``E(t)`` onto ``<E>``,
      ``|E(t) . <E>| / |<E>|``, in MV/cm;
    - ``align(t)``: ``proj(t) * 100 / <|E|>``, in percent.

    Parameters
    ----------
    field_series : array_like, shape (n_frames, 4)
        Per-frame ``[|E|, Ex, Ey, Ez]``.

    Returns
    -------
    spatialdev : ndarray, shape (n_frames, 3)
        Columns ``[theta, proj, align]``.
    avgfield, stdfield : ndarray, shape (4,)
        Mean and standard deviation over frames of ``[|E|, Ex, Ey, Ez]``.
    """
    field = np.asarray(field_series, dtype=np.float64)
    avgfield = field.mean(axis=0)
    stdfield = field.std(axis=0)

    vecs = field[:, 1:]
    avg_vec = avgfield[1:]
    avg_vec_norm = float(np.linalg.norm(avg_vec))
    avg_mag = float(avgfield[0])          # <|E|>

    dots = vecs @ avg_vec
    norms = np.linalg.norm(vecs, axis=1)

    if avg_vec_norm > 0:
        proj = np.abs(dots) / avg_vec_norm
    else:
        proj = np.zeros(len(vecs))
    align = proj * 100.0 / avg_mag if avg_mag != 0 else np.zeros(len(vecs))

    theta = np.full(len(vecs), np.nan)
    ok = (norms > 0) & (avg_vec_norm > 0)
    if ok.any():
        cos = np.clip(dots[ok] / (norms[ok] * avg_vec_norm), -1.0, 1.0)
        theta[ok] = np.degrees(np.arccos(cos))

    return np.column_stack([theta, proj, align]), avgfield, stdfield


##############################################################
# Console output: progress bar and repeated warnings
##############################################################

def frame_progress(frames, verbose=False, label=""):
    """Iterate over ``frames`` with a progress bar (or plainly if verbose).

    Without ``-verbose`` a ``tqdm`` progress bar (installed with
    MDAnalysis) shows frames done, elapsed and remaining time on stderr.
    When the output goes to a file instead of a terminal, the bar is
    redrawn at most every 30 s to keep log files small. With ``-verbose``
    the frames are returned unchanged and the modes print one line per
    frame instead.
    """
    if verbose:
        return frames
    try:
        from tqdm import tqdm
    except ImportError:      # tqdm comes with MDAnalysis; fall back quietly
        return frames
    interactive = sys.stderr.isatty()
    # Some consoles report a size of 0 x 0. tqdm hides bars that do not fit
    # in the reported height, so it would draw nothing there: fall back to
    # 80 columns and 24 rows when the console reports zero.
    try:
        size = os.get_terminal_size(sys.stderr.fileno())
        cols, rows = size.columns, size.lines
    except (OSError, ValueError, AttributeError):
        cols, rows = 0, 0
    return tqdm(
        frames, total=len(frames), desc=f">>> {label}".rstrip(),
        unit="frame", file=sys.stderr,
        # follow window resizes only when the console reports its size
        dynamic_ncols=interactive and cols > 0 and rows > 0,
        ncols=None if not interactive else (cols if cols > 0 else 80),
        nrows=rows if rows > 0 else 24,
        mininterval=0.2 if interactive else 30.0, ascii=not interactive,
    )

class RepeatedWarnings:
    """Warnings that can repeat in every frame.

    Each kind of warning is printed the first time it occurs (every time
    with ``-verbose``). All occurrences are kept; :meth:`report` prints
    how many frames were affected and writes the per-frame details to
    ``run_info.log``.
    """

    def __init__(self, verbose=False):
        self.verbose = verbose
        self._entries = {}   # kind -> list of (time, message)

    def warn(self, kind, message, time=None):
        entries = self._entries.setdefault(kind, [])
        if self.verbose or not entries:
            print(message)
            if not entries and not self.verbose:
                print("    (shown once; a summary follows at the end of the run)")
        entries.append((time, message))

    def report(self, n_frames, logfile=None):
        """Print one summary line per kind; append details to ``logfile``."""
        if not self._entries:
            return
        where = f"; per-frame details in {logfile}" if logfile else ""
        for kind, entries in self._entries.items():
            print(f">>> WARNING summary: {kind} in {len(entries)} of "
                  f"{n_frames} analysed frames{where}")
        if logfile:
            with open(logfile, "a", encoding="utf-8") as fh:
                fh.write("\n# Warnings repeated during the run "
                         "(time in ps, message)\n")
                for kind, entries in self._entries.items():
                    fh.write(f"## {kind}: {len(entries)} frame(s)\n")
                    for time, message in entries:
                        fh.write(f"{time}\t{message.strip()}\n")

##############################################################
# Dev option: wall-clock time per stage of a run
##############################################################

class _NoTimer:
    """Context manager that does nothing (profiling off)."""

    __slots__ = ()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


_NO_TIMER = _NoTimer()


class _SectionTimer:
    """Adds the time spent inside one profiler category.

    One instance per category, created once and reused, so timing a block
    costs two clock reads and an addition. Not reentrant: do not nest a
    category inside itself.
    """

    __slots__ = ("totals", "name", "t0")

    def __init__(self, totals, name):
        self.totals = totals
        self.name = name
        self.t0 = 0.0

    def __enter__(self):
        self.t0 = perf_counter()
        return self

    def __exit__(self, *exc):
        self.totals[self.name] += perf_counter() - self.t0
        return False


class Profiler:
    """Wall-clock time per stage of a run (``--dev``).

    Usage in a mode::

        for ts in profiler.iterate(frames, "read"):   # time to read frames
            with profiler.section("math"):
                ...

    When disabled (the default), ``section`` returns a shared object that
    does nothing and ``iterate`` returns the iterable unchanged, so a
    normal run pays practically nothing.
    """

    # Category -> label in the report, in report order
    LABELS = {
        "setup": "Setup (topology, trajectory, selections)",
        "read": "Reading trajectory frames",
        "mda": "Updating probe and environment",
        "math": "Electric field calculation",
        "agg": "Per-residue statistics and averages",
        "io": "Writing output files",
    }

    def __init__(self, enabled=False):
        self.enabled = enabled
        self.totals = dict.fromkeys(self.LABELS, 0.0)
        self._timers = {}

    def section(self, name):
        """Context manager adding the time of its block to ``name``."""
        if not self.enabled:
            return _NO_TIMER
        timer = self._timers.get(name)
        if timer is None:
            self.totals.setdefault(name, 0.0)
            timer = self._timers[name] = _SectionTimer(self.totals, name)
        return timer

    def add(self, name, seconds):
        """Add a time measured elsewhere (e.g. the setup) to ``name``."""
        if self.enabled:
            self.totals[name] = self.totals.get(name, 0.0) + seconds

    def iterate(self, iterable, name):
        """Yield from ``iterable``, adding the time of each step to ``name``."""
        if not self.enabled:
            return iterable
        return self._timed(iterable, name)

    def _timed(self, iterable, name):
        totals = self.totals
        totals.setdefault(name, 0.0)
        it = iter(iterable)
        clock = perf_counter
        while True:
            t0 = clock()
            try:
                item = next(it)
            except StopIteration:
                totals[name] += clock() - t0
                return
            totals[name] += clock() - t0
            yield item

    def table(self, total):
        """Readable report: seconds and share of ``total`` per category."""
        width = max(len(label) for label in self.LABELS.values())
        rows = [(self.LABELS.get(name, name), seconds)
                for name, seconds in self.totals.items()]
        other = max(total - sum(seconds for _, seconds in rows), 0.0)
        rows.append(("Other (progress bar, Python overhead)", other))
        width = max(width, max(len(label) for label, _ in rows))
        lines = [f"# Time profile (--dev): total {total:.2f} s"]
        for label, seconds in rows:
            share = 100.0 * seconds / total if total > 0 else 0.0
            lines.append(f"#   {label:<{width}}  {seconds:9.2f} s  {share:5.1f} %")
        return "\n".join(lines) + "\n"

    def report(self, total, logfile):
        """Append the table to ``logfile`` (run_info.log)."""
        if not self.enabled:
            return
        with open(logfile, "a", encoding="utf-8") as fh:
            fh.write("\n" + self.table(total))
        print(f">>> Time profile written to {logfile}")


##############################################################
# Frame selection (-begin / -end / -skip)
##############################################################

def nan_mean(values, axis=0):
    """Mean over ``axis`` ignoring nan; nan (without a warning) if all are nan."""
    values = np.asarray(values, dtype=np.float64)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(values, axis=axis)


def nan_std(values, axis=0):
    """Standard deviation over ``axis`` ignoring nan (see :func:`nan_mean`)."""
    values = np.asarray(values, dtype=np.float64)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanstd(values, axis=axis)


def frame_time(dt, frame):
    """Time (ps) that TUPÃ assigns to trajectory frame ``frame`` (0-based).

    ``time = dt * (frame + 1)``. Returned as an ``int`` when ``dt`` is an
    ``int``; otherwise rounded to 6 decimals so that e.g. ``0.1 * 3`` is
    written as ``0.3`` rather than ``0.30000000000000004``.
    """
    t = dt * (int(frame) + 1)
    return t if isinstance(t, (int, np.integer)) else round(float(t), 6)


def select_frames(n_frames, dt, begin=None, end=None, skip=1):
    """Translate a time window and a stride into trajectory frame indices.

    TUPÃ labels frame ``i`` (0-based) with time ``dt * (i + 1)`` ps, the
    same value written in the time column of every output file. A frame
    is analysed when ``begin <= time <= end`` and it is one of every
    ``skip`` frames counted from the first frame in the window.

    Parameters
    ----------
    n_frames : int
        Number of frames in the trajectory.
    dt : int or float
        Time between frames, in ps (``[Time] dt`` in the configuration).
    begin, end : float or None
        First and last time to analyse, in ps (inclusive). ``None``
        means the start / end of the trajectory.
    skip : int
        Analyse every ``skip``-th frame (``1`` = every frame).

    Returns
    -------
    tuple of int
        ``(start, stop, step)`` for ``universe.trajectory[start:stop:step]``.

    Raises
    ------
    ValueError
        If ``skip < 1``, ``begin > end``, or no frame falls in the window.
    """
    if skip is None:
        skip = 1
    if int(skip) != skip or skip < 1:
        raise TupaError(">>> ERROR: -skip must be an integer >= 1!\n")
    if begin is not None and end is not None and begin > end:
        raise TupaError(
            f">>> ERROR: -begin ({begin} ps) is larger than -end ({end} ps)!\n"
        )

    eps = 1e-9  # tolerate floating-point noise in time / dt
    # time(i) = dt * (i + 1)  ->  i = time / dt - 1
    start = 0 if begin is None else max(0, int(np.ceil(begin / dt - 1 - eps)))
    stop = n_frames if end is None else min(
        n_frames, int(np.floor(end / dt - 1 + eps)) + 1
    )
    if start >= stop:
        first, last = frame_time(dt, 0), frame_time(dt, n_frames - 1)
        raise TupaError(
            ">>> ERROR: no frames between -begin and -end! The trajectory "
            f"spans {first} to {last} ps (dt = {dt} ps).\n"
        )
    return start, stop, int(skip)


##############################################################
# Mode-specific helpers
##############################################################

def select_or_explain(universe, expression, role, option, updating=False):
    """``universe.select_atoms(expression)``, or a TupaError that says why not.

    ``role`` ("PROBE", "ENVIRONMENT") and ``option`` (the configuration key)
    only name the selection in the message, which also shows the expression
    and, for a selection that cannot be read, MDAnalysis' reason.
    """
    try:
        selection = universe.select_atoms(expression, updating=updating)
    except Exception as exc:
        raise TupaError(
            f">>> ERROR: {role} selection (from {option}) cannot be parsed by "
            "MDAnalysis. You are literally speaking the wrong language.\n"
            f"    {option} = {expression}\n"
            f"    MDAnalysis: {exc}\n"
            "    Check the selection syntax: "
            "https://docs.mdanalysis.org/stable/documentation_pages/selections.html\n"
        ) from exc
    if not selection:
        raise TupaError(
            f">>> ERROR: {role} selection (from {option}) is empty. "
            "You may want to revisit our FAQ...\n"
            f"    {option} = {expression}\n"
        )
    return selection


def create_probe_selection(universe, config):
    """Build the probe selection for the configured calculation mode.

    The returned object depends on ``config.mode``:

    - ``"atom"`` and ``"bond"``: an ``AtomGroup``.
    - ``"coordinate"``: the coordinate configured in
      ``config.probecoordinate``.
    - ``"list"``: a list of ``numpy.ndarray`` coordinates, one per
      trajectory frame.
    """
    if config.include_solvent:
        print(
            ">>> Including solvent molecules within a radius of "
            f"{config.solvent_cutoff} Angstroms in the calculation..."
        )
    else:
        print(">>> Excluding solvent molecules from the calculation...")

    # for ATOM mode
    if config.mode == "atom":
        probe_selection = select_or_explain(
            universe, config.selatom, "PROBE", "selatom", updating=True
        )

        print("\n>>> Running in ATOM mode!")
        if len(probe_selection) > 1:
            print(
                ">>> Probe atoms (using center of geometry) = "
                f"{probe_selection.atoms}\n"
            )
        else:
            atom = probe_selection.atoms[0]
            print(
                f">>> Probe atom = {atom.name}-"
                f"{probe_selection.resnames[0]}"
                f"{probe_selection.resnums[0]}\n"
            )
        return probe_selection

    # for BOND mode
    if config.mode == "bond":
        bond1 = select_or_explain(
            universe, config.selbond1, "PROBE", "selbond1", updating=True
        )

        bond2 = select_or_explain(
            universe, config.selbond2, "PROBE", "selbond2", updating=True
        )

        for label, expr, sel in (
            ("selbond1", config.selbond1, bond1),
            ("selbond2", config.selbond2, bond2),
        ):
            if len(sel) != 1:
                raise TupaError(
                    f">>> ERROR: in BOND mode, {label} must select exactly "
                    f"one atom, but '{expr}' selects {len(sel)} atoms "
                    f"({sel.atoms})!\n"
                )
        if bond1.atoms[0].index == bond2.atoms[0].index:
            raise TupaError(
                ">>> ERROR: in BOND mode, selbond1 and selbond2 must select "
                "two different atoms!\n"
            )

        probe_selection = bond1 + bond2
        atom1 = bond1.atoms[0]
        atom2 = bond2.atoms[0]
        print("\n>>> Running in BOND mode!")
        print(f">>> Probe atoms = {probe_selection.atoms}")
        print(
            f">>> Bond axis direction = {atom1.name}-"
            f"{bond1.resnames[0]}{bond1.resnums[0]} --> "
            f"{atom2.name}-{bond2.resnames[0]}{bond2.resnums[0]}\n"
        )
        return probe_selection

    # for COORDINATE mode
    if config.mode == "coordinate":
        probe_selection = config.probecoordinate
        print("\n>>> Running in COORDINATE mode!")
        print(f">>> Probe XYZ position = {probe_selection}")
        if config.remove_self:
            print(
                ">>> Removing self contribution within a radial cutoff "
                f"of {config.remove_cutoff} Angstroms\n"
            )
        return probe_selection

    # for LIST mode
    if config.mode == "list":
        print("\n>>> Running in LIST mode!")
        probe_selection = []
        if not os.path.isfile(config.file_of_coordinates):
            raise TupaError(
                ">>> ERROR: file_of_coordinates not found: "
                f"{config.file_of_coordinates}\n"
            )
        with open(config.file_of_coordinates, "r", encoding="utf-8-sig") as coord_file:
            for n_line, line in enumerate(coord_file, start=1):
                stripped = line.strip()
                if not stripped or stripped[0] in ("#", "@"):
                    continue
                # X, Y, Z separated by commas and/or spaces/tabs
                parts = [p for p in re.split(r"[,\s]+", stripped) if p]
                if len(parts) != 3:
                    raise TupaError(
                        ">>> ERROR: File of coordinates could not be "
                        f"parsed (line {n_line}: '{stripped}')! Expecting 3 "
                        "columns (X, Y, Z) separated by commas and/or "
                        "spaces.\n"
                    )
                try:
                    x, y, z = (float(p) for p in parts)
                except ValueError as exc:
                    raise TupaError(
                        ">>> ERROR: File of coordinates could not be "
                        f"parsed (line {n_line}: '{stripped}')! Expecting "
                        "numbers (X, Y, Z).\n"
                    ) from exc
                probe_selection.append(np.array([x, y, z]))

        n_coords = len(probe_selection)
        n_frames = len(universe.trajectory)
        if n_coords != n_frames:
            raise TupaError(
                ">>> ERROR: File of coordinates and trajectory have "
                f"different lengths ({n_coords} lines and "
                f"{n_frames} frames)!\n"
            )

        print(f">>> Probe XYZ positions = {n_coords} XYZ coordinates")
        if config.remove_self:
            print(
                ">>> Removing self contribution within a radial cutoff "
                f"of {config.remove_cutoff} Angstroms\n"
            )
        return probe_selection

    # for GRID mode
    if config.mode == "grid":
        print("\n>>> Running in GRID mode!")
        print(f">>> Grid size: {config.grid_size} A")
        print(f">>> Grid center: {config.grid_center} A")
        print(f">>> Grid resolution: {config.grid_resolution} A\n")
        return None

    raise TupaError(
        ">>> MODE should be 'bond', 'atom', 'coordinate' or 'list'!"
    )


def make_axis(size, center, resolution):
    """Return a 1D array of grid coordinates along one Cartesian axis.

    Parameters
    ----------
    size : float
        Total extent along the axis, in Angstroms.
    center : float
        Coordinate of the grid center along the axis, in Angstroms.
    resolution : float
        Uniform spacing between adjacent grid points, in Angstroms.

    Returns
    -------
    ndarray
        1D array of grid coordinates, symmetric around ``center``.
    """
    if size <= 0 or resolution <= 0:
        raise TupaError(
            ">>> ERROR: grid size and resolution must be positive, got "
            f"size={size}, resolution={resolution}"
        )
    n_half = int(np.floor(size / (2.0 * resolution)))
    offsets = np.arange(-n_half, n_half + 1, dtype=np.float64) * resolution
    return center + offsets


def update_probe_position(universe, config, probe_selection):
    """Return the probe position for the current frame."""
    if config.mode == "atom":
        if len(probe_selection) > 1:
            return probe_selection.center_of_geometry()
        return probe_selection.atoms[0].position

    if config.mode == "bond":
        bond1 = universe.select_atoms(config.selbond1, updating=True)
        bond2 = universe.select_atoms(config.selbond2, updating=True)
        return (bond1.atoms[0].position + bond2.atoms[0].position) / 2

    if config.mode == "coordinate":
        return probe_selection

    if config.mode == "list":
        return probe_selection[universe.trajectory.ts.frame]

    raise ValueError(f"Unknown probe mode: {config.mode!r}")


def update_environment(universe, config, elecfield_selection, refposition,
                       warning_log=None, time=None):
    """Build the environment selection for the current frame.

    The returned selection contains the configured electrostatic
    environment, optionally augmented with solvent molecules within
    ``config.solvent_cutoff`` of the probe position, and optionally
    stripped of atoms within ``config.remove_cutoff`` of the probe
    (self-contribution removal).

    ``warning_log`` (a :class:`RepeatedWarnings`) and ``time`` (ps) are used
    to report atoms near the probe once per run instead of every frame;
    without ``warning_log`` the message is printed every time.
    """

    # Environment is updated if include_solvent is True
    if config.include_solvent:
        tmp_selection = universe.select_atoms(
            f"(byres point {refposition[0]} {refposition[1]} "
            f"{refposition[2]} {config.solvent_cutoff}) and "
            f"({config.solvent_selection})",
            periodic=True,
        )
        tmp_selection = repack_into_box(universe, tmp_selection, refposition)
        environment_selection = elecfield_selection + tmp_selection
    else:
        environment_selection = elecfield_selection

    # Check for self-contributions
    self_contribution = environment_selection.select_atoms(
        f"byres point {refposition[0]} {refposition[1]} "
        f"{refposition[2]} {config.remove_cutoff}",
        periodic=True,
    )

    # If there are atoms within the self-contribution cutoff
    if len(self_contribution.atoms) > 0:
        # If self-contribution removal is requested, remove them
        if config.remove_self:
            message = (
                ">>> WARNING! Removing self contribution of: "
                f"{self_contribution.atoms}"
            )
            kind = "self contribution removed (remove_self)"
            environment_selection = environment_selection - self_contribution
        # Otherwise, just warn the user
        else:
            message = (
                f">>> WARNING! Some atoms are closer than "
                f"{config.remove_cutoff} A : "
                f"{self_contribution.atoms} atoms"
            )
            kind = f"atoms closer than {config.remove_cutoff} A to the probe"
        if warning_log is None:
            print(message)
        else:
            warning_log.warn(kind, message, time)

    return environment_selection


def dump_coordinates(universe, time, environment_selection, outdir):
    """Dump the full frame and the environment to PDB if requested.

    If ``time`` is present in ``dumptime``, writes ``frame_<time>ps.pdb``
    and ``environment_<time>ps.pdb`` to ``outdir``.
    """

    framefile = os.path.join(outdir, f"frame_{time}ps.pdb")
    envfile = os.path.join(outdir, f"environment_{time}ps.pdb")
    print(f"   >>> Dumping frame (Time = {time} ps)! Check {framefile}")
    universe.select_atoms("all").write(framefile)
    environment_selection.select_atoms("all").write(envfile)


def dump_grid_as_xyz(outdir, xs, ys, zs, fname="grid_points.xyz"):
    """Write the grid points as an XYZ file (one dummy atom ``X`` per point).

    XYZ has no limit on the number of points and is read by practically
    every molecular viewer. The N-th point in the file is the N-th
    ``(Ex, Ey, Ez)`` triplet on each line of ``elecfield_grid.dat``
    (raster order: ``i`` slowest, ``k`` fastest).

    Parameters
    ----------
    outdir : str
        Output directory.
    xs, ys, zs : 1D ndarray
        Grid coordinates along each axis, in Angstroms.
    fname : str, optional
        Output filename. Default ``"grid_points.xyz"``.

    Returns
    -------
    str
        Full path to the written XYZ file.
    """
    Mx, My, Mz = len(xs), len(ys), len(zs)

    # Raster order matching fmt_grid_frame_line: meshgrid(indexing="ij")
    # then ravel() produces flat index i*My*Mz + j*Mz + k.
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
    positions = np.column_stack([X.ravel(), Y.ravel(), Z.ravel()])

    outpath = os.path.join(outdir, fname)
    with open(outpath, "w", encoding="utf-8") as fh:
        fh.write(f"{len(positions)}\n")
        fh.write(
            f"TUPA2 grid points ({Mx} x {My} x {Mz}), same order as "
            "elecfield_grid.dat (i slowest, k fastest), Angstrom\n"
        )
        np.savetxt(fh, positions, fmt="X %12.4f %12.4f %12.4f")
    print(f">>> Wrote grid points as XYZ: {outpath}")
    return outpath


##############################################################
# Periodic boundary and I/O helpers
##############################################################

def repack_into_box(universe, atom_group, center):
    """Move each atom to its periodic image nearest to ``center``.

    Works for orthorhombic and triclinic boxes (e.g. truncated octahedron,
    rhombic dodecahedron) and for any ``center``, inside or outside the
    primary unit cell. The nearest images come from MDAnalysis'
    ``minimize_vectors``, applied to vectors measured from ``center``
    wrapped into the primary cell; the resulting offsets are then added
    to ``center`` itself. (Rounding fractional coordinates, used before,
    picks a farther image for about a fifth of the atoms within 12 A in
    triclinic boxes.)
    """
    box = universe.dimensions
    center = np.asarray(center, dtype=np.float32).reshape(1, 3)

    # Atoms and centre in the primary cell, so all vectors are shorter
    # than about one box length, as minimize_vectors requires.
    wrapped_atoms = apply_PBC(atom_group.positions, box)
    wrapped_center = apply_PBC(center, box)

    offsets = minimize_vectors(wrapped_atoms - wrapped_center, box)
    atom_group.positions = center + offsets
    return atom_group


def _check_box_values(box, origin):
    """Raise ValueError unless ``box`` = [a, b, c, alpha, beta, gamma] is a
    valid unit cell (positive lengths, angles between 0 and 180 degrees,
    non-zero volume)."""
    box = np.asarray(box, dtype=np.float64)
    lengths, angles = box[:3], box[3:]
    if np.any(lengths <= 0) or np.any(angles <= 0) or np.any(angles >= 180):
        raise TupaError(
            f">>> ERROR: invalid box in {origin}: {box.tolist()}. Expected "
            "[a, b, c, alpha, beta, gamma] with a, b, c > 0 (Angstrom) and "
            "angles between 0 and 180 degrees.\n"
        )
    vectors = mdamath.triclinic_vectors(box.astype(np.float32))
    if not np.any(vectors) or abs(np.linalg.det(vectors)) < 1e-6:
        raise TupaError(
            f">>> ERROR: the box in {origin} ({box.tolist()}) has no volume "
            "(the angles are not compatible).\n"
        )


def check_box_vectors(universe, config):
    """Decide which periodic box to use, and check it.

    - ``redefine_box = True``: ``config.boxdimensions`` is used in every
      frame (returns ``True``; the caller applies it to all frames with an
      MDAnalysis ``set_dimensions`` transformation).
    - Otherwise the box stored in the trajectory is used (returns
      ``False``). It must exist: a missing box, an all-zero box or the
      1 x 1 x 1 placeholder written by some programs is an error.

    Orthorhombic and triclinic boxes are both accepted.
    """
    current = universe.dimensions
    if config.redefine_box:
        _check_box_values(config.boxdimensions, "boxdimensions")
        print(
            ">>> Using boxdimensions from the configuration in every frame: "
            f"{config.boxdimensions}"
        )
        if current is not None and np.any(current[:3] > 1):
            print(
                ">>> (the box stored in the trajectory, "
                f"{np.round(current, 3).tolist()}, is ignored)"
            )
        return True

    if (current is None or np.all(current[:3] == 0)
            or np.all(current[:3] == 1)):
        found = "none" if current is None else np.round(current, 3).tolist()
        raise TupaError(
            ">>> ERROR: the trajectory has no box information (first frame: "
            f"{found}). Set redefine_box = True and boxdimensions = "
            "[a, b, c, alpha, beta, gamma] in [Box Info].\n"
        )
    _check_box_values(current, "the trajectory (first frame)")
    return False


##############################################################
# Data structures
##############################################################

class RunningStats:
    """Average and standard deviation over frames, updated one frame at a time.

    Each call to :meth:`update` adds one frame's values and refreshes the
    average and the standard deviation, without keeping the earlier frames
    in memory. Memory use therefore stays the same however long the
    trajectory is.

    The results are the same as ``np.mean`` and ``np.std`` (population
    standard deviation, ddof = 0) computed over all frames at once. The
    update rule used (Welford's method) also avoids the loss of precision
    that the simpler "sum of squares" formula suffers on long trajectories.

    Parameters
    ----------
    shape : tuple of int
        Shape of the array added each frame, e.g. ``(n_residues, 2)``.
    """

    def __init__(self, shape):
        self.n = 0
        self.mean = np.zeros(shape, dtype=np.float64)
        self._m2 = np.zeros(shape, dtype=np.float64)

    def update(self, values):
        """Add one frame of values (same shape as ``shape``)."""
        values = np.asarray(values, dtype=np.float64)
        self.n += 1
        delta = values - self.mean
        self.mean += delta / self.n
        self._m2 += delta * (values - self.mean)

    @property
    def std(self):
        """Population standard deviation (zeros before any update)."""
        if self.n == 0:
            return np.zeros_like(self.mean)
        return np.sqrt(self._m2 / self.n)
