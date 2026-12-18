#!/usr/bin/env python3
# -*- coding:utf-8 -*-
# Marcelo D. Polêto - mdpoleto[at]ufv.br
# Dec 2026

"""Banner, configuration template (-template) and configuration help (-h)."""

from tupa2 import __version__

_version_line = f"version {__version__} - LaSIM / UFV".center(73)


header = """
	###########################################################################
	#              TUPÃ2 - Electric field analyses for MD simulations         #
	#""" + _version_line + """#
	#                                                                         #
	#                    Marcelo D Polêto, Justin A Lemkul                    #
	#                                                                         #
	#  If you use TUPÃ2, please cite:                                         #
	#  TUPÃ: Electric field analyses for molecular simulations                #
	#  J. Comput. Chem. 43 (16), 1113-1119 (2022)                             #
	#  https://doi.org/10.1002/jcc.26873                                      #
	#                                                                         #
	#  Bugs and suggestions: https://github.com/lasim-ufv/tupa2/issues        #
	#                        mdpoleto[at]ufv.br                               #
	#                                                                         #
	#  License: GPL-3.0                                                       #
	###########################################################################\n\n"""

template_content = """# TUPÃ2 configuration file
# Lines starting with # are comments. Only the keys of the chosen mode are used.

###########################################################################
[Environment Selection]
# Atoms that exert the electric field (MDAnalysis selection)
sele_environment    = protein

[Probe Selection]
# Where the field is computed: ATOM, BOND, COORDINATE, LIST or GRID
mode                = ATOM

# ATOM: one atom, or the centre of geometry of several atoms
selatom             = resname LIG and name C5

# BOND: midpoint of two atoms; bond axis = selbond1 -> selbond2
# (each selection must match exactly one atom)
selbond1            = resname LIG and name C5
selbond2            = resname LIG and name O1

# COORDINATE: fixed point [X, Y, Z] in Angstrom
probecoordinate     = [0, 0, 0]

# LIST: file with one "X, Y, Z" line per frame of the whole trajectory
file_of_coordinates = probe_positions.dat

# COORDINATE and LIST only: drop residues with atoms within remove_cutoff
# of the probe (e.g. the molecule sitting on the probe point)
remove_self         = False
remove_cutoff       = 1       # Angstrom

# GRID: field on a 3D grid (all values in Angstrom)
grid_size           = [20, 20, 20]
grid_center         = [0, 0, 0]
grid_resolution     = 1.0

[Solvent]
# Add solvent residues (e.g. water, ions) within solvent_cutoff of the probe
# point (GRID: of grid_center), re-selected in every frame
include_solvent     = False
solvent_cutoff      = 10      # Angstrom (required if include_solvent = True)
solvent_selection   = resname TIP3 or resname SOD or resname CLA

[Time]
# Time between frames written in the trajectory (ps); frame i is at dt*(i+1)
dt                  = 10

[Box Info]
# Only for trajectories without box information
redefine_box        = False
boxdimensions       = [80, 80, 80, 90, 90, 90]   # a, b, c (A), alpha, beta, gamma (deg)
###########################################################################

# NOTES
# 1- All selections use MDAnalysis syntax.
# 2- Trajectories must be imaged/centred (whole molecules, probe well inside
#    the box). COORDINATE, LIST and GRID use fixed points in space: remove
#    translations/rotations first if the region of interest moves.
# 3- For ATOM or BOND mode, leave out of sele_environment anything whose
#    contribution you do not want (remove_self is not used there).
"""

help = """
  ###########################################################################
  # Configuration file inputs

  [Environment Selection]
  sele_environment    = (string)                         [required]

  [Probe Selection]
  mode                = ATOM | BOND | COORDINATE | LIST | GRID [required]
  selatom             = (string)                         [ATOM]
  selbond1            = (string)                         [BOND]
  selbond2            = (string)                         [BOND]
  probecoordinate     = [float, float, float]            [COORDINATE]
  file_of_coordinates = (path to file)                   [LIST]
  remove_self         = (True/False)                     [default: False]
  remove_cutoff       = (float)                          [default: 1 A]
  grid_size           = [float, float, float]            [GRID]
  grid_center         = [float, float, float]            [GRID]
  grid_resolution     = (float)                          [GRID]

  [Solvent]
  include_solvent     = (True/False)                     [default: False]
  solvent_cutoff      = (float)                          [required if include_solvent]
  solvent_selection   = (string)                         [required if include_solvent]

  [Time]
  dt                  = (float, ps)                      [default: 1]

  [Box Info]
  redefine_box        = (True/False)                     [default: False]
  boxdimensions       = [a, b, c, alpha, beta, gamma]    [required if redefine_box]

  ###########################################################################
  # Description
  
  [Environment Selection]
  sele_environment    = atoms that exert the electric field (MDAnalysis
                        selection). Their partial charges are read from the
                        topology. The field is reported per residue
                        (segid_resid) for these atoms.

  [Probe Selection]
  mode                = where the field is computed:

                        ATOM: position of one atom, followed through the
                        trajectory. If the selection has several atoms, their
                        centre of geometry is used.

                        BOND: midpoint of two atoms, followed through the
                        trajectory. The field is also projected onto the bond
                        axis, defined from selbond1 to selbond2.

                        COORDINATE: a fixed point [X, Y, Z] in every frame.

                        LIST: one point per frame, read from a file.

                        GRID: every point of a regular 3D grid, in every
                        frame.

  selatom             = ATOM mode selection.
  selbond1, selbond2  = BOND mode selections; each must match exactly one
                        atom, and the two atoms must differ.
  probecoordinate     = COORDINATE mode point [X, Y, Z], in Angstrom.
  file_of_coordinates = LIST mode file: one line "X, Y, Z" (commas and/or
                        spaces) for every frame of the whole trajectory, in
                        Angstrom. With -begin/-end/-skip, frame i still uses
                        line i. Lines starting with # or @ are ignored.
  remove_self         = COORDINATE and LIST modes only: leave out residues of
                        the environment that have atoms within remove_cutoff
                        of the probe point.
  remove_cutoff       = distance (Angstrom) used by remove_self.
  grid_size           = GRID mode extent along X, Y and Z, in Angstrom.
  grid_center         = GRID mode centre [X, Y, Z], in Angstrom.
  grid_resolution     = GRID mode spacing, in Angstrom. Each axis has
                        2*floor(size / (2*resolution)) + 1 points, symmetric
                        around the centre.

  [Solvent]
  include_solvent     = add solvent residues to the environment in every
                        frame.
  solvent_cutoff      = residues of solvent_selection with any atom within
                        this distance (Angstrom) of the probe point are
                        added (GRID mode: of grid_center). Periodic images
                        are taken into account.
  solvent_selection   = solvent atoms to consider (MDAnalysis selection).

  [Time]
  dt                  = time between frames written in the trajectory, in ps
                        (any positive number, e.g. 10 or 0.5). Frame i
                        (0-based) is reported at time dt * (i + 1); -begin
                        and -end use the same times.

  [Box Info]
  redefine_box        = use boxdimensions in every frame instead of the box
                        stored in the trajectory (for trajectories without box
                        information). Orthorhombic and triclinic boxes are
                        supported.
  boxdimensions       = [a, b, c, alpha, beta, gamma]: edge lengths in
                        Angstrom and angles in degrees.

  ###########################################################################
  # Output files (in -outdir)
  
  run_info.log                  parameters of the run
  probe_info.dat                probe position per frame
  elecfield.dat                 |E|, Ex, Ey, Ez per frame (MV/cm), with
                                average and standard deviation at the end
  elecfield_per_residue.dat     per residue: average and std of |E_i| and of
                                its alignment with the total field,
                                |proj(E_i -> E_total)| * 100 / |E_total|
  spatial_deviation.dat         per frame: angle between E(t) and the
                                time-averaged field, projection onto it, and
                                that projection as % of the average |E|
  BOND mode also writes:
  elecfield_proj_onto_bond.dat  projection of E onto the bond axis per frame
  elecfield_alignment.dat       alignment (%) and angle (deg) with the bond
  residue_alignment_to_bond.dat per residue: projection E_i . u_bond and
                                |E_i . u_bond| * 100 / |E_total|
  bond_axis_info.dat            bond vector, length and unit vector per frame
  GRID mode writes instead:
  elecfield_grid.dat            Ex, Ey, Ez at every grid point, one line per
                                frame
  postprocess_grid.py           script that writes per-point averages
  grid_points.xyz               with -dumptime: grid point coordinates, in the
                                same order as elecfield_grid.dat
"""
