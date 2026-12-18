#Marcelo D. Polêto - mdpoleto[at]ufv.br
#Dec 2026

"""
Configuration file parser for TUPÃ.

The :class:`Configuration` object reads a TUPÃ configuration file
(INI-style) and exposes its parameters as attributes. Required
parameters raise :class:`ValueError` on absence or malformed input;
optional parameters fall back to their documented defaults.

The public attribute names (``sele_elecfield``, ``mode``, ``selatom``,
``selbond1``, ``selbond2``, ``probecoordinate``, ``file_of_coordinates``,
``remove_self``, ``remove_cutoff``, ``include_solvent``,
``solvent_selection``, ``solvent_cutoff``, ``dt``, ``redefine_box``,
``boxdimensions``, ``grid_size``, ``grid_center``, ``grid_resolution``)
are consumed by ``tupa2/cli.py`` and by the handlers in ``modes/``.
"""

import os
from configparser import ConfigParser, NoOptionError, NoSectionError

import numpy as np

from tupa2.lib.errors import TupaError


_ALLOWED_SECTIONS = frozenset({
    "Environment Selection",
    "Probe Selection",
    "Solvent",
    "Time",
    "Box Info",
})

_VALID_MODES = frozenset({"atom", "bond", "coordinate", "list", "grid"})

_MODE_ERROR = (
    ">>> ERROR: 'mode' must be defined as 'ATOM', 'BOND', "
    "'COORDINATE', 'LIST' or 'GRID'!\n"
)

# ConfigParser raises KeyError for ``config[section][option]`` access
# and NoSectionError / NoOptionError for ``config.get*(section, option)``.
# Catching all three lets the same ``except`` clause handle both styles.
_MISSING = (KeyError, NoSectionError, NoOptionError)


class Configuration:
    """Parsed TUPÃ configuration.

    Parameters
    ----------
    configinput : str
        Path to the configuration file.

    Attributes
    ----------
    sele_elecfield : str
        MDAnalysis selection for the electrostatic environment.
    mode : str
        One of ``"atom"``, ``"bond"``, ``"coordinate"``, ``"list"``,
        ``"grid"``.
    selatom : str or None
        Atom selection (set when ``mode == "atom"``).
    selbond1, selbond2 : str or None
        Bond-atom selections (set when ``mode == "bond"``).
    probecoordinate : numpy.ndarray or None
        Probe coordinate, shape ``(3,)`` (set when
        ``mode == "coordinate"``).
    file_of_coordinates : str or None
        Coordinate file (set when ``mode == "list"``).
    grid_size : list of float or None
        ``[sx, sy, sz]`` grid extents in Angstroms (set when
        ``mode == "grid"``).
    grid_center : list of float or None
        ``[cx, cy, cz]`` grid center in Angstroms (set when
        ``mode == "grid"``).
    grid_resolution : float or None
        Uniform grid spacing in Angstroms (set when ``mode == "grid"``).
    remove_self : bool
        Remove the probe's own contribution (coordinate and list modes).
    remove_cutoff : float
        Radial cutoff for self-contribution removal, in Angstroms.
    include_solvent : bool
        Whether to include solvent molecules in the environment.
    solvent_selection : str or None
        Solvent selection (set when ``include_solvent`` is True).
    solvent_cutoff : float
        Solvent radial cutoff, in Angstroms.
    dt : int or float
        Time between trajectory frames, in picoseconds (> 0). Stored as
        an ``int`` when it is a whole number, so integer time steps keep
        integer times in the output files.
    redefine_box : bool
        Whether to redefine the box from the configuration.
    boxdimensions : list of float or None
        ``[a, b, c, alpha, beta, gamma]`` (set when ``redefine_box`` is
        True).
    """

    def __init__(self, configinput):
        self.config = ConfigParser(
            allow_no_value=True, inline_comment_prefixes="#"
        )
        self.configinput = configinput

        # Initialize every attribute to its default so that instances
        # have a uniform shape regardless of mode; mode-specific
        # attributes remain None unless the mode requires them.
        self.sele_elecfield = None
        self.mode = None
        self.selatom = None
        self.selbond1 = None
        self.selbond2 = None
        self.probecoordinate = None
        self.file_of_coordinates = None
        self.grid_size = None
        self.grid_center = None
        self.grid_resolution = None
        self.remove_self = False
        self.remove_cutoff = 0.0
        self.include_solvent = False
        self.solvent_selection = None
        self.solvent_cutoff = 0.0
        self.dt = 1
        self.redefine_box = False
        self.boxdimensions = None

        self.parse_config()

    def parse_config(self):
        """Load and validate the configuration file."""
        if not self.configinput:
            raise TupaError(
                ">>> Configuration file is a mandatory input. "
                "Use -template to generate one.\n>>> Exiting...\n"
            )

        if not os.path.isfile(self.configinput):
            raise TupaError(
                f">>> Configuration file not found: {self.configinput}\n"
            )

        self.config.read(self.configinput, encoding="utf-8-sig")

        for section in self.config.sections():
            if section not in _ALLOWED_SECTIONS:
                raise TupaError(
                    f">>> ERROR: Unknown section ('{section}') in "
                    "configuration file!\n"
                )

        self.parse_environment_selection()
        self.parse_probe_selection()
        self.parse_solvent()
        self.parse_time()
        self.parse_box_info()

    def parse_environment_selection(self):
        """Parse the ``[Environment Selection]`` section."""
        try:
            value = self.config.get(
                "Environment Selection", "sele_environment"
            )
        except _MISSING:
            raise TupaError(
                "\n>>> ERROR: sele_environment must be defined with a "
                "valid MDAnalysis selection!\n"
            ) from None
        self.sele_elecfield = value.strip('"')

    def parse_probe_selection(self):
        """Parse the ``[Probe Selection]`` section for the selected mode."""
        try:
            self.mode = self.config.get(
                "Probe Selection", "mode"
            ).strip('"').lower()
        except _MISSING:
            raise TupaError(_MODE_ERROR) from None

        if self.mode not in _VALID_MODES:
            raise TupaError(_MODE_ERROR)

        if self.mode == "atom":
            self._parse_atom_selection()
        elif self.mode == "bond":
            self._parse_bond_selection()
        elif self.mode == "coordinate":
            self._parse_coordinate_selection()
        elif self.mode == "list":
            self._parse_list_selection()
        elif self.mode == "grid":
            self._parse_grid_selection()

        # Self-contribution removal applies only to point-probe modes
        # (COORDINATE and LIST), where the concept of "atoms near the
        # probe" is well defined. GRID mode spans a volume, so 
        # remove_self is not applicable.
        if self.mode in ("coordinate", "list"):
            self._parse_remove_self()
        else:
            self.remove_self = False
            self.remove_cutoff = 0.0

    def _parse_atom_selection(self):
        try:
            value = self.config.get("Probe Selection", "selatom")
        except _MISSING:
            raise TupaError(
                ">>> ERROR: in 'ATOM' mode, selatom must be defined!\n"
            ) from None
        self.selatom = value.strip('"')

    def _parse_bond_selection(self):
        try:
            bond1 = self.config.get("Probe Selection", "selbond1")
            bond2 = self.config.get("Probe Selection", "selbond2")
        except _MISSING:
            raise TupaError(
                ">>> ERROR: in 'BOND' mode, both selbond1 and selbond2 "
                "must be defined!\n"
            ) from None
        self.selbond1 = bond1.strip('"')
        self.selbond2 = bond2.strip('"')

    def _parse_coordinate_selection(self):
        try:
            raw = self.config.get("Probe Selection", "probecoordinate")
        except _MISSING:
            raise TupaError(
                ">>> ERROR: in 'COORDINATE' mode, a set of coordinates "
                "[X,Y,Z] must be provided!\n"
            ) from None
        try:
            self.probecoordinate = np.array(
                [float(item) for item in raw.strip("[]").split(",")]
            )
        except ValueError:
            raise TupaError(
                ">>> ERROR: in 'COORDINATE' mode, probecoordinate must be "
                "a set of three coordinates [X,Y,Z]!\n"
            ) from None
        if self.probecoordinate.shape != (3,):
            raise TupaError(
                ">>> ERROR: probecoordinate must contain exactly three "
                "values [X,Y,Z]!\n"
            )

    def _parse_list_selection(self):
        try:
            value = self.config.get(
                "Probe Selection", "file_of_coordinates"
            )
        except _MISSING:
            raise TupaError(
                ">>> ERROR: in 'LIST' mode, 'file_of_coordinates' must "
                "be defined!\n"
            ) from None
        self.file_of_coordinates = value.strip('"')

    def _parse_grid_selection(self):
        """Parse the GRID-mode parameters (size, center, resolution)."""
        self.grid_size = self._parse_three_floats(
            option="grid_size",
            mode="GRID",
            description="grid extents [sx, sy, sz]",
        )
        if any(s <= 0 for s in self.grid_size):
            raise TupaError(
                ">>> ERROR: grid_size values must be positive!\n"
            )

        self.grid_center = self._parse_three_floats(
            option="grid_center",
            mode="GRID",
            description="grid center [cx, cy, cz]",
        )

        try:
            self.grid_resolution = self.config.getfloat(
                "Probe Selection", "grid_resolution"
            )
        except _MISSING:
            raise TupaError(
                ">>> ERROR: in 'GRID' mode, grid_resolution must be "
                "defined!\n"
            ) from None
        except ValueError:
            raise TupaError(
                ">>> ERROR: grid_resolution must be a number!\n"
            ) from None
        if self.grid_resolution <= 0:
            raise TupaError(
                ">>> ERROR: grid_resolution must be positive!\n"
            )

    def _parse_three_floats(self, option, mode, description):
        """Parse a 3-element float list from ``[Probe Selection]``.

        Used by GRID mode for ``grid_size`` and ``grid_center``. The
        config value must be written as ``[a, b, c]``.
        """
        try:
            raw = self.config.get("Probe Selection", option)
        except _MISSING:
            raise TupaError(
                f">>> ERROR: in '{mode}' mode, {description} must be "
                "defined!\n"
            ) from None
        try:
            values = [
                float(item) for item in raw.strip("[]").split(",")
            ]
        except ValueError:
            raise TupaError(
                f">>> ERROR: {option} must be a set of three numbers "
                f"{description.split('[')[-1]}!\n"
            ) from None
        if len(values) != 3:
            raise TupaError(
                f">>> ERROR: {option} must contain exactly three "
                f"values {description.split('[')[-1]}!\n"
            )
        return values

    def _parse_remove_self(self):
        try:
            self.remove_self = self.config.getboolean(
                "Probe Selection", "remove_self", fallback=False
            )
        except ValueError:
            raise TupaError(
                ">>> ERROR: 'remove_self' must be a boolean!\n"
            ) from None

        if not self.remove_self:
            self.remove_cutoff = 0.0
            return

        try:
            self.remove_cutoff = self.config.getfloat(
                "Probe Selection", "remove_cutoff"
            )
        except (NoSectionError, NoOptionError):
            print(
                "\n>>> WARNING: 'remove_cutoff' was not provided! "
                "Using the default value (1 Angstrom)!...\n"
            )
            self.remove_cutoff = 1.0
        except ValueError:
            raise TupaError(
                ">>> ERROR: 'remove_cutoff' must be a number!\n"
            ) from None

    def parse_solvent(self):
        """Parse the ``[Solvent]`` section."""
        try:
            raw = self.config.get("Solvent", "include_solvent")
        except (NoSectionError, NoOptionError):
            self.include_solvent = False
            return

        if raw.strip('"').lower() != "true":
            self.include_solvent = False
            return

        self.include_solvent = True

        try:
            value = self.config.get("Solvent", "solvent_selection")
        except (NoSectionError, NoOptionError):
            raise TupaError(
                ">>> ERROR: solvent_selection must be a valid MDAnalysis "
                "selection!\n"
            ) from None
        self.solvent_selection = value.strip('"')

        try:
            self.solvent_cutoff = self.config.getfloat(
                "Solvent", "solvent_cutoff"
            )
        except (NoSectionError, NoOptionError, ValueError):
            raise TupaError(
                ">>> ERROR: solvent_cutoff must be a number!\n"
            ) from None

    def parse_time(self):
        """Parse the ``[Time]`` section."""
        try:
            dt = self.config.getfloat("Time", "dt", fallback=1.0)
        except ValueError:
            raise TupaError(
                ">>> ERROR: 'dt' must be a number (time between frames, "
                "in ps)!\n"
            ) from None
        if not np.isfinite(dt) or dt <= 0:
            raise TupaError(
                f">>> ERROR: 'dt' must be larger than zero (got {dt})!\n"
            )
        self.dt = int(dt) if float(dt).is_integer() else dt

    def parse_box_info(self):
        """Parse the ``[Box Info]`` section."""
        try:
            raw = self.config.get("Box Info", "redefine_box")
        except (NoSectionError, NoOptionError):
            self.redefine_box = False
            self.boxdimensions = None
            return

        if raw.strip('"').lower() != "true":
            self.redefine_box = False
            self.boxdimensions = None
            return

        self.redefine_box = True

        try:
            value = self.config.get("Box Info", "boxdimensions")
            self.boxdimensions = [
                float(item) for item in value.strip("][").split(",")
            ]
        except (_MISSING + (ValueError,)):
            raise TupaError(
                ">>> ERROR: to redefine the box, boxdimensions must be provided!\n"
            ) from None

        if len(self.boxdimensions) != 6:
            raise TupaError(
                ">>> ERROR: boxdimensions should contain "
                "[a, b, c, alpha, beta, gamma]!\n"
            )