# Marcelo D. Polêto - mdpoleto[at]ufv.br
# Dec 2026

import sys
import os
import argparse
import importlib
import warnings
import random
from dataclasses import dataclass, field
from time import perf_counter
from typing import Any

import MDAnalysis as mda
from MDAnalysis.transformations import set_dimensions
import numpy as np

from tupa2 import __version__
from tupa2.lib import tupa_help
from tupa2.lib import format
from tupa2.lib.quotes import QUOTES
from tupa2.lib.utils import (
    Profiler, RepeatedWarnings, check_box_vectors, create_probe_selection,
    frame_time, select_frames, select_or_explain,
)
from tupa2.lib.config_parser import Configuration
from tupa2.lib.errors import TupaError

# Suppress warning regarding lack of PDB data
warnings.filterwarnings("ignore", message="Found no information for attr:")
warnings.filterwarnings("ignore", message="Found missing chainIDs")
# Suppress all DeprecationWarning messages
warnings.filterwarnings("ignore", category=DeprecationWarning)
np.set_printoptions(formatter={"float": "{: 0.4f}".format})


VALID_MODES = {"atom", "bond", "coordinate", "list", "grid"}


@dataclass
class TupaContext:
    """Shared state between the orchestrator and a mode handler.

    The handler (modes/<mode>.py) receives an instance of this class and
    is responsible for executing the entire pipeline of the mode: frame
    loop, field calculation, per-residue aggregation, result writing, and
    post-processing of averages.

    The ``profiler`` (lib/utils.Profiler) accumulates the time of each stage;
    it is only measured with ``--dev``. The orchestrator appends its table at
    the end of run_info.log.
    """
    universe: Any
    config: Any
    env_raw_selection: Any
    probe_selection: Any
    outdir: str
    dumptime: list[float]
    frames: Any                  # trajectory slice selected by -begin / -end / -skip
    profiler: Any = field(default_factory=Profiler)  # --dev: stage timings
    verbose: bool = False        # -verbose: one line per frame, every warning
    warnings: Any = None         # RepeatedWarnings shared with the mode


def build_parser():
    ap = argparse.ArgumentParser(
        description=tupa_help.header,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        usage="",
        add_help=False,
    )
    ap._optionals.title = "Options"
    ap.add_argument("-h", "--help", action="store_true",
                    help="Show this message and exit")
    ap.add_argument("-top", type=str, default=None, required=False, metavar="",
                    help="Topology file (.psf, .tpr, .prmtop, etc.)")
    ap.add_argument("-traj", type=str, default=None, required=False, metavar="",
                    help="Trajectory file (.dcd, .xtc, etc.)")
    ap.add_argument("-outdir", type=str, default="tupa_results/", required=False, metavar="",
                    help="Output folder in which results will be written (default: tupa_results/)")
    ap.add_argument("-config", type=str, default=None, required=False, metavar="",
                    help="Configuration file (required; create one with -template)")
    ap.add_argument("-template", type=str, default=None, required=False, nargs="?",
                    const="config.conf", metavar="FILE",
                    help="Write a template configuration file (default name: config.conf)")
    ap.add_argument("-dumptime", type=float, default=None, required=False, metavar="", nargs="+",
                    help="Times (in ps) of frames to write as PDB (whole system and environment); GRID mode also writes grid_points.xyz.")
    ap.add_argument("-begin", type=float, default=None, required=False, metavar="",
                    help="First time (in ps) to analyse (default: first frame).")
    ap.add_argument("-end", type=float, default=None, required=False, metavar="",
                    help="Last time (in ps) to analyse (default: last frame).")
    ap.add_argument("-skip", type=int, default=1, required=False, metavar="",
                    help="Analyse every n-th frame within [begin, end] (default: 1).")
    ap.add_argument("-ncpus", type=int, default=None, required=False, metavar="",
                    help="Threads for GRID mode (needs numba; default: all cores).")
    ap.add_argument("-verbose", action="store_true",
                    help="Print one line per frame and every warning, instead of a "
                         "progress bar and one warning per kind.")
    ap.add_argument("-pymol", action="store_true",
                    help="Print the path of the pyTUPAmol PyMOL plugin and exit.")
    ap.add_argument("-version", "--version", action="version",
                    version=f"TUPÃ2 {__version__}",
                    help="Print the version and exit.")
    # Developer option (hidden from -h): time profile in run_info.log
    ap.add_argument("--dev", action="store_true", help=argparse.SUPPRESS)
    return ap


def setup_grid_engine(mode, ncpus):
    """Check -ncpus and report the GRID engine (numba is optional)."""
    from tupa2.engines import math_numba

    if mode != "grid":
        if ncpus is not None:
            print(">>> WARNING: -ncpus only applies to GRID mode; ignored.\n")
        return

    if not math_numba.AVAILABLE:
        if ncpus is not None:
            print(">>> WARNING: -ncpus ignored: numba is not installed "
                  f"({math_numba.UNAVAILABLE_REASON}).")
        print(">>> GRID engine: NumPy, 1 thread. For a faster GRID mode, "
              "install numba: python -m pip install numba\n")
        return

    if ncpus is not None:
        available = math_numba.max_threads()
        if ncpus > available:
            print(f">>> WARNING: -ncpus {ncpus} is more than the {available} "
                  f"threads available; using {available}.")
            ncpus = available
        math_numba.set_threads(ncpus)
    print(f">>> GRID engine: numba, {math_numba.get_threads()} thread(s)\n")


def dispatch(config, context):
    """Import and run the selected mode handler (it writes all outputs)."""

    if config.mode not in VALID_MODES:
        raise TupaError(
            f">>> ERROR: Mode {config.mode!r} is not supported. "
            f"Valid modes: {sorted(VALID_MODES)}\n"
        )

    # Try to import the correct module for the selected calculation mode
    try:
        module = importlib.import_module(f"tupa2.modes.{config.mode}")
    except ImportError as exc:
        raise ImportError(
            f">>> ERROR: Could not import handler for mode {config.mode!r}: {exc}\n"
        ) from exc

    # Run the selected calculation mode
    return module.run(context)


def pymol_plugin_path():
    """Absolute path of the pyTUPÃmol plugin shipped with the package."""
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "pyTUPAmol.py")


def main(argv=None):
    """Entry point of the ``tupa2`` command (also ``python -m tupa2``).

    Errors in the user's input (TupaError) are printed without a Python
    traceback, and the command exits with status 1. ``--dev`` shows the
    traceback. Any other exception is a bug and keeps its traceback.
    """
    # Consoles whose encoding lacks a character TUPÃ2 prints (Ã, —, ...)
    # show "?" instead of stopping the run with UnicodeEncodeError.
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")
        except (AttributeError, ValueError):
            pass

    args = sys.argv[1:] if argv is None else argv
    try:
        _run(argv)
    except TupaError as exc:
        if "--dev" in args:
            raise
        sys.stdout.flush()
        print("\n" + str(exc).strip("\n") + "\n", file=sys.stderr)
        sys.exit(1)


def _run(argv):
    """Everything main() does; TupaError propagates to main()."""
    ap = build_parser()
    cmd = ap.parse_args(argv)

    if cmd.pymol:
        print(pymol_plugin_path())
        sys.exit(0)

    ###############################################################################
    # Early exits: printing help and writing template
    if cmd.help:
        ap.print_help()
        print(tupa_help.help)
        sys.exit(0)

    if cmd.template:
        if os.path.exists(cmd.template):
            sys.exit(
                f"\n>>> ERROR: {cmd.template} already exists; not overwriting it. "
                "Choose another name, e.g. -template my_config.conf\n"
            )
        with open(cmd.template, "w", encoding="utf-8") as configtemplate:
            configtemplate.write(tupa_help.template_content)
        print(
            "\n>>> Configuration template file ("
            + str(cmd.template)
            + ") written.\n>>> Exiting...\n"
        )
        sys.exit(0)

    t_init_start = perf_counter()

    ###############################################################################
    # Parse input paths and configuration
    top_file = cmd.top
    traj_file = cmd.traj
    outdir = cmd.outdir
    if not cmd.config:
        raise TupaError(
            ">>> ERROR: no configuration file given. Use -config <file>, or "
            "create one with -template <file>.\n"
        )
    if not (top_file and traj_file):
        raise TupaError(
            ">>> ERROR: both -top (topology with charges) and -traj "
            "(trajectory) are required.\n"
        )
    if cmd.ncpus is not None and cmd.ncpus < 1:
        raise TupaError(f">>> ERROR: -ncpus must be at least 1 (got {cmd.ncpus}).\n")
    configinput = os.path.abspath(cmd.config)
    dumptime = cmd.dumptime if cmd.dumptime else []

    config = Configuration(configinput)
    format.print_run_info(
        config, top_file, traj_file, outdir,
        begin=cmd.begin, end=cmd.end, skip=cmd.skip,
    )

    ###############################################################################
    # Build the MDA Universe
    print("\n########################################################")
    if not (top_file and traj_file):
        raise TupaError(
            ">>> ERROR: Topology or Trajectory not found. "
            "Please check the file paths.\n"
        )
    try:
        u = mda.Universe(top_file, traj_file)
    except Exception as exc:
        raise TupaError(
            ">>> ERROR: Topology or Trajectory could not be loaded by MDAnalysis. "
            "You are literally speaking the wrong language.\n"
            f"    MDAnalysis: {exc}\n"
        ) from exc

    # The field is computed from atomic partial charges: reading them
    # raises an error if the topology has none
    try:
        u.atoms.charges
    except (AttributeError, mda.exceptions.NoDataError):
        raise TupaError(
            f">>> ERROR: the topology file ({top_file}) has no atomic "
            "partial charges, which is required by TUPÃ2. "
            "Use a topology that stores them (e.g. .psf, .tpr, .prmtop).\n"
        ) from None

    # Checking box vectors or the need to define them
    # Box: from the trajectory, or from boxdimensions in every frame. A
    # transformation is needed because readers (e.g. DCD) reload the box
    # stored in the file at every frame.
    if check_box_vectors(u, config):
        u.trajectory.add_transformations(
            set_dimensions(np.asarray(config.boxdimensions, dtype=np.float32))
        )

    ###############################################################################
    # Sanity checks for selections
    env_raw_selection = select_or_explain(u, config.sele_elecfield,
                                          "ENVIRONMENT", "sele_environment")
    if config.include_solvent:
        # Used every frame (around the probe); check it once here, so a typo
        # or a selection matching no solvent is reported before the run
        select_or_explain(u, config.solvent_selection,
                          "SOLVENT", "solvent_selection")

    if not np.any(env_raw_selection.charges):
        print(
            ">>> WARNING: every atom in sele_environment has zero charge; "
            "the electric field will be zero.\n"
        )

    # Checking probe selection
    probe_selection = create_probe_selection(u, config)

    # If probe selection is in environment selection, issue a warning!
    if config.mode in ("atom", "bond"):
        for atom in probe_selection.atoms:
            if atom in env_raw_selection.atoms:
                print(
                    ">>> WARNING: Probe atom ("
                    + str(atom)
                    + ") included in Environment selection! Moving on...!\n"
                )

    ###############################################################################
    # Frames to analyse (-begin / -end / -skip, times in ps)
    start, stop, step = select_frames(
        len(u.trajectory), config.dt, cmd.begin, cmd.end, cmd.skip
    )
    frames = u.trajectory[start:stop:step]
    first_time = frame_time(config.dt, start)
    last_time = frame_time(config.dt, start + (len(frames) - 1) * step)
    print(
        f">>> Analysing {len(frames)} of {len(u.trajectory)} frames: "
        f"{first_time} to {last_time} ps, every {step} frame(s)\n"
    )
    # -dumptime only writes frames that are analysed; say which times are not
    analysed_times = {float(frame_time(config.dt, i)) for i in range(start, stop, step)}
    not_dumped = [t for t in dumptime if t not in analysed_times]
    if not_dumped:
        print(f">>> WARNING: -dumptime: nothing written for {', '.join(f'{t:g}' for t in not_dumped)} ps "
              "(no analysed frame at that time).\n")

    setup_grid_engine(config.mode, cmd.ncpus)

    profiler = Profiler(enabled=cmd.dev)
    profiler.add("setup", perf_counter() - t_init_start)

    ###############################################################################
    # Build context and dispatch to the mode handler
    context = TupaContext(
        universe=u,
        config=config,
        env_raw_selection=env_raw_selection,
        probe_selection=probe_selection,
        outdir=outdir,
        dumptime=dumptime,
        frames=frames,
        verbose=cmd.verbose,
        warnings=RepeatedWarnings(verbose=cmd.verbose),
        profiler=profiler,
    )

    dispatch(config, context)
    context.warnings.report(
        len(frames), logfile=os.path.join(outdir, "run_info.log")
    )

    ###############################################################################
    # Final timing report
    runtime = perf_counter() - t_init_start
    profiler.report(runtime, logfile=os.path.join(outdir, "run_info.log"))
    print("\n>>> Calculation complete!")
    print(f">>> Runtime: {round(runtime, 2)} sec")

    # My gift to you: a random Brazilian literature quote
    if QUOTES:
        print("\n" + "-" * 68)
        print("  " + random.choice(QUOTES))
        print("-" * 68)


if __name__ == "__main__":
    main()
