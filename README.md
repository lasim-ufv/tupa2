<div align="center">

<img src="https://raw.githubusercontent.com/lasim-ufv/tupa2/main/Figures/TUPA_LOGO.png" width="420" alt="TUPÃ logo">

# TUPÃ2

**Electric field analyses for molecular dynamics simulations**

[![tests](https://github.com/lasim-ufv/tupa2/actions/workflows/tests.yml/badge.svg)](https://github.com/lasim-ufv/tupa2/actions/workflows/tests.yml)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](https://github.com/lasim-ufv/tupa2/blob/main/LICENSE)
[![Paper](https://img.shields.io/badge/J.%20Comput.%20Chem.-10.1002%2Fjcc.26873-b31b1b.svg)](https://doi.org/10.1002/jcc.26873)
[![Powered by MDAnalysis](https://img.shields.io/badge/powered%20by-MDAnalysis-orange.svg?logoWidth=16&logo=data:image/x-icon;base64,AAABAAEAEBAAAAEAIAAoBAAAFgAAACgAAAAQAAAAIAAAAAEAIAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAJD+XwCY/fEAkf3uAJf97wGT/a+HfHaoiIWE7n9/f+6Hh4fvgICAjwAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAACT/yYAlP//AJ///wCg//8JjvOchXly1oaGhv+Ghob/j4+P/39/f3IAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAJH8aQCY/8wAkv2kfY+elJ6al/yVlZX7iIiI8H9/f7h/f38UAAAAAAAAAAAAAAAAAAAAAAAAAAB/f38egYF/noqAebF8gYaagnx3oFpUUtZpaWr/WFhY8zo6OmT///8BAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAgICAn46Ojv+Hh4b/jouJ/4iGhfcAAADnAAAA/wAAAP8AAADIAAAAAwCj/zIAnf2VAJD/PAAAAAAAAAAAAAAAAICAgNGHh4f/gICA/4SEhP+Xl5f/AwMD/wAAAP8AAAD/AAAA/wAAAB8Aov9/ALr//wCS/Z0AAAAAAAAAAAAAAACBgYGOjo6O/4mJif+Pj4//iYmJ/wAAAOAAAAD+AAAA/wAAAP8AAABhAP7+FgCi/38Axf4fAAAAAAAAAAAAAAAAiIiID4GBgYKCgoKogoB+fYSEgZhgYGDZXl5e/m9vb/9ISEjpEBAQxw8AAFQAAAAAAAAANQAAADcAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAjo6Mb5iYmP+cnJz/jY2N95CQkO4pKSn/AAAA7gAAAP0AAAD7AAAAhgAAAAEAAAAAAAAAAACL/gsAkv2uAJX/QQAAAAB9fX3egoKC/4CAgP+NjY3/c3Nz+wAAAP8AAAD/AAAA/wAAAPUAAAAcAAAAAAAAAAAAnP4NAJL9rgCR/0YAAAAAfX19w4ODg/98fHz/i4uL/4qKivwAAAD/AAAA/wAAAP8AAAD1AAAAGwAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAALGxsVyqqqr/mpqa/6mpqf9KSUn/AAAA5QAAAPkAAAD5AAAAhQAAAAEAAAAAAAAAAAAAAAAAAAAAAAAAAAAAADkUFBSuZ2dn/3V1df8uLi7bAAAATgBGfyQAAAA2AAAAMwAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAB0AAADoAAAA/wAAAP8AAAD/AAAAWgC3/2AAnv3eAJ/+dgAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA9AAAA/wAAAP8AAAD/AAAA/wAKDzEAnP3WAKn//wCS/OgAf/8MAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAIQAAANwAAADtAAAA7QAAAMAAABUMAJn9gwCe/e0Aj/2LAP//AQAAAAAAAAAA)](https://www.mdanalysis.org)
<br>
[![GitHub stars](https://img.shields.io/github/stars/lasim-ufv/tupa2?style=social)](https://github.com/lasim-ufv/tupa2)
[![Bluesky](https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fpublic.api.bsky.app%2Fxrpc%2Fapp.bsky.actor.getProfile%2F%3Factor%3Dmdpoleto.bsky.social&query=%24.followersCount&style=social&logo=bluesky&label=Follow%20%40mdpoleto)](https://bsky.app/profile/mdpoleto.bsky.social)

</div>

---

**TUPÃ2** computes the electric field that a chosen set of atoms (protein, membrane, nucleic acid, solvent, ions...) exerts on a point of interest in every frame of a molecular dynamics trajectory. It works with any force field that assigns partial charges to atoms, additive or polarizable (AMBER, CHARMM, OPLS-AA, Drude, ...), and with the topology (with charges) and trajectory formats that [MDAnalysis](https://www.mdanalysis.org) reads.

TUPÃ2 is the new version of [TUPÃ](https://github.com/mdpoleto/tupa) ([Polêto & Lemkul, *J. Comput. Chem.* 2022](https://doi.org/10.1002/jcc.26873)), developed at [LaSIM](https://github.com/lasim-ufv), Federal University of Viçosa (UFV).

## Contents

- [What's new in TUPÃ2](#whats-new-in-tupã2)
- [Installation](#installation)
- [Quick start](#quick-start)
- [Command-line options](#command-line-options)
- [Configuration file](#configuration-file)
- [Calculation modes](#calculation-modes)
- [Output files](#output-files)
- [How the quantities are defined](#how-the-quantities-are-defined)
- [Visualizing fields in PyMOL](#visualizing-fields-in-pymol)
- [Running the tests](#running-the-tests)
- [Citing](#citing)
- [Contact and license](#contact-and-license)

## What's new in TUPÃ2

- **Easy installation**: `conda install -c conda-forge tupa2` or `pip install tupa2`, then run the `tupa2` command from any folder; the pyTUPÃmol plugin comes with it (`tupa2 -pymol`).
- **GRID mode**: the field on a regular 3D grid, frame by frame.
- **Frame selection**: `-begin`, `-end` and `-skip` restrict the analysis to a time window and stride.
- **Faster**: vectorized field calculation; per-residue averages use constant memory, however long the trajectory. GRID mode runs several times faster, on several cores (`-ncpus`), when the optional [numba](https://numba.pydata.org) package is installed.
- **Triclinic boxes**: truncated octahedra, rhombic dodecahedra and other triclinic cells are supported (solvent is placed at its true nearest periodic image); `redefine_box` now applies to every frame.

## Installation

TUPÃ2 runs on Linux, macOS and Windows with Python ≥ 3.10. It needs [MDAnalysis](https://www.mdanalysis.org) and NumPy, which are installed with it. Installing it in its own environment is recommended.

**With conda** (from [conda-forge](https://conda-forge.org)):

```bash
conda create -n tupa2 -c conda-forge tupa2 numba
conda activate tupa2
```

**With pip:**

```bash
python -m pip install "tupa2[fast]"
```

[numba](https://numba.pydata.org) is optional (leave out `numba` or `[fast]` to skip it). It makes GRID mode several times faster (about 3–4× on one core, and it uses every core by default; see `-ncpus`). Without numba, GRID mode uses NumPy on one core and gives the same results. The other modes don't use numba.

Either way, the `tupa2` command is then available: `tupa2 -version` prints the installed version.

**From the source code** (development version):

```bash
git clone https://github.com/lasim-ufv/tupa2.git
cd tupa2
python -m pip install -e ".[fast,test]"
```

With `-e` (editable), changes to the code take effect without reinstalling. To run a checkout without installing it (MDAnalysis and NumPy must be installed), use `python -m tupa2` from the repository folder.

## Quick start

1. Write a configuration template and edit it:

   ```bash
   tupa2 -template config.conf
   ```

2. Run the analysis on a topology with partial charges and an imaged trajectory:

   ```bash
   tupa2 -top system.psf -traj traj.dcd -config config.conf -outdir results
   ```

Example configuration for the field on a C=O bond (BOND mode), including water within 10 Å of the bond:

```ini
[Environment Selection]
sele_environment    = protein

[Probe Selection]
mode                = BOND
selbond1            = resname LIG and name C1
selbond2            = resname LIG and name O1

[Solvent]
include_solvent     = True
solvent_cutoff      = 10
solvent_selection   = resname TIP3

[Time]
dt                  = 10
```

> [!IMPORTANT]
> - Trajectories must be imaged and centred, with whole molecules and the probe well inside the box.
> - COORDINATE, LIST and GRID use fixed points in space: remove translations and rotations first if the region of interest moves.
> - All selections use [MDAnalysis selection syntax](https://docs.mdanalysis.org/stable/documentation_pages/selections.html).

## Command-line options

| Option | Description |
|---|---|
| `-top FILE` | Topology with partial charges (`.psf`, `.tpr`, `.prmtop`, ...) |
| `-traj FILE` | Trajectory (`.dcd`, `.xtc`, `.trr`, `.nc`, ...) |
| `-config FILE` | Configuration file (required) |
| `-outdir DIR` | Output folder (default: `tupa_results/`) |
| `-begin T`, `-end T` | First and last time to analyse, in ps (inclusive) |
| `-skip N` | Analyse every N-th frame within the time window |
| `-ncpus N` | Threads for GRID mode (needs numba; default: all cores). Ignored, with a warning, without numba or in other modes |
| `-verbose` | Print one line per frame and every warning (default: a progress bar, and each kind of warning once plus a summary at the end; all warnings are listed in `run_info.log`) |
| `-dumptime T [T ...]` | Write the frames at these times (ps) as PDB files (GRID mode: also the grid points, `grid_points.xyz`) |
| `-pymol` | Print the path of the pyTUPÃmol PyMOL plugin |
| `-version` | Print the version |
| `-template [FILE]` | Write a configuration template (default: `config.conf`; never overwrites) |
| `-h` | Show the options and the full configuration reference |

Times follow the trajectory frames: frame *i* (counting from 0) is at time `dt × (i + 1)` ps, as in every output file.

## Configuration file

The configuration file has five sections. `tupa2 -h` prints the full reference.

| Section | Key | Meaning |
|---|---|---|
| `[Environment Selection]` | `sele_environment` | Atoms that exert the field |
| `[Probe Selection]` | `mode` | `ATOM`, `BOND`, `COORDINATE`, `LIST` or `GRID` |
| | `selatom` | ATOM: atom (or atoms, centre of geometry) |
| | `selbond1`, `selbond2` | BOND: one atom each; bond axis from `selbond1` to `selbond2` |
| | `probecoordinate` | COORDINATE: `[X, Y, Z]` in Å |
| | `file_of_coordinates` | LIST: file with one `X, Y, Z` line per trajectory frame |
| | `remove_self`, `remove_cutoff` | COORDINATE/LIST: leave out residues within `remove_cutoff` Å of the probe |
| | `grid_size`, `grid_center`, `grid_resolution` | GRID: extent, centre and spacing in Å |
| `[Solvent]` | `include_solvent` | Add solvent residues near the probe in every frame |
| | `solvent_cutoff` | Distance (Å) from the probe point (GRID: from `grid_center`) |
| | `solvent_selection` | Solvent atoms to consider |
| `[Time]` | `dt` | Time between trajectory frames, in ps |
| `[Box Info]` | `redefine_box`, `boxdimensions` | Box `[a, b, c, α, β, γ]` for trajectories without box information |

## Calculation modes

| Mode | Probe point | Typical use |
|---|---|---|
| **ATOM** | Position of one atom (or the centre of geometry of several), followed through the trajectory | Field felt by a ligand atom or an ion |
| **BOND** | Midpoint of two atoms, followed through the trajectory; the field is also projected onto the bond axis | Field on a reacting bond (e.g. a carbonyl in an active site) |
| **COORDINATE** | A fixed point `[X, Y, Z]` | Field at a site in a channel or cavity |
| **LIST** | One point per frame, read from a file | Probe positions from another analysis |
| **GRID** | Every point of a 3D grid | Map of the field in a region |

In LIST mode the file has one line for every frame of the *whole* trajectory; with `-begin`, `-end` and `-skip`, frame *i* still uses line *i*.

## Output files

Fields are in MV/cm (1 MV/cm = 10⁸ V/m = 0.1 V/Å). Time-series files end with the average and standard deviation over the analysed frames; per-residue files give each residue's average and standard deviation.

| File | Content | TUPÃ 1 name |
|---|---|---|
| `run_info.log` | Parameters of the run | `run_info.log` |
| `probe_info.dat` | Probe position per frame | `probe_info.dat` |
| `elecfield.dat` | \|E\|, Ex, Ey, Ez per frame | `ElecField.dat` |
| `elecfield_per_residue.dat` | Per residue: \|E<sub>i</sub>\| and its alignment with the total field | `ElecField_per_residue.dat` |
| `spatial_deviation.dat` | Orientation of E(t) relative to the time-averaged field | `Spatial_Deviation.dat` |
| **BOND mode** | | |
| `elecfield_proj_onto_bond.dat` | Projection of E onto the bond axis | `ElecField_proj_onto_bond.dat` |
| `elecfield_alignment.dat` | Alignment (%) and angle (°) between E and the bond axis | `ElecField_alignment.dat` (columns swapped) |
| `residue_alignment_to_bond.dat` | Per residue: projection onto the bond axis and its alignment | `Residue_alignment_to_bond.dat` |
| `bond_axis_info.dat` | Bond vector, length and unit vector | `bond_axis_info.dat` |
| **GRID mode** | | |
| `elecfield_grid.dat` | Ex, Ey, Ez at every grid point, one line per frame | — |
| `postprocess_grid.py` | Script that writes per-point averages and standard deviations | — |
| `grid_points.xyz` | With `-dumptime`: grid point coordinates, in the same order as `elecfield_grid.dat` | — |

## How the quantities are defined

The field at the probe position **r** is the Coulomb sum over the *N* environment atoms with partial charges *q<sub>i</sub>* at **r**<sub>*i*</sub>:

$$\mathbf{E}(\mathbf{r}) = \frac{1}{4\pi\varepsilon_0} \sum_{i=1}^{N} \frac{q_i\,(\mathbf{r}-\mathbf{r}_i)}{|\mathbf{r}-\mathbf{r}_i|^{3}}$$

- **Alignment of a residue with the total field**: the field of residue *i*, **E**<sub>*i*</sub>, projected onto **E**<sub>total</sub>, as a percentage of |**E**<sub>total</sub>|:

  $$\text{alignment}_i = \frac{|\mathbf{E}_i \cdot \hat{\mathbf{E}}_{\text{total}}|}{|\mathbf{E}_{\text{total}}|} \times 100\%$$

  It can exceed 100 % when other residues partly cancel the field of residue *i*.

- **BOND mode**: with **û** the unit vector from `selbond1` to `selbond2`, the projection of a field is **E** · **û** (positive when it points from `selbond1` to `selbond2`), and its alignment is |**E** · **û**| / |**E**<sub>total</sub>| × 100 %.

- **Spatial deviation**: for each frame, the angle between **E**(*t*) and the time-averaged field ⟨**E**⟩, the projection of **E**(*t*) onto ⟨**E**⟩, and that projection as a percentage of ⟨|**E**|⟩.

Fields are computed in real space from all selected atoms; no cutoff or Ewald summation is applied. See the [TUPÃ paper](https://doi.org/10.1002/jcc.26873) for a discussion of long-range contributions. The accuracy of the field depends on the force field's charges.

## Visualizing fields in PyMOL

**pyTUPÃmol** ([`pyTUPAmol.py`](https://github.com/lasim-ufv/tupa2/blob/main/tupa2/pyTUPAmol.py)) is a PyMOL plugin, installed together with TUPÃ2, that draws electric field vectors as arrows next to the molecules. Each arrow starts at the probe position and its length is the field magnitude multiplied by `scale`.

<p align="center">
<img src="https://raw.githubusercontent.com/lasim-ufv/tupa2/main/Figures/pyTUPAmol_example.png" width="600" alt="Electric field vectors drawn with pyTUPÃmol on a benzene ring">
</p>

**Installation:** `tupa2 -pymol` prints where the plugin file is, for example `/home/user/miniforge3/envs/tupa2/lib/python3.13/site-packages/tupa2/pyTUPAmol.py`. In PyMOL, open *Plugin → Plugin Manager → Install New Plugin*, choose that file and click *Install*; PyMOL keeps a copy, so this is needed only once. Alternatively, load it for one session with `run <path>` in PyMOL's command line. PyMOL does not need to be in the same environment as TUPÃ2. Type `help_tupa` in PyMOL for a summary.

**Commands** (use the field components from `elecfield.dat`, e.g. its `#AVG:` line):

| Command | Draws |
|---|---|
| `efield_point` | Field vector at an atom (or the centre of several atoms) or at an `[X, Y, Z]` point |
| `efield_bond` | Field vector at the midpoint of two atoms |
| `efield_traj` | One field vector per frame, read from a TUPÃ2 field file, as states that follow the trajectory |
| `efield_grid` | The time-averaged field at every point of a GRID-mode grid, coloured by its magnitude |
| `draw_bond_axis` | Arrow along the axis between two atoms (from the first to the second) |

```
efield_point segid LIG and name O1, efield=[-117.9143, 150.3252, 86.5553], scale=0.01, color=red, name=efield_O1
efield_bond resname LIG and name C1, resname LIG and name O1, efield=[-94.2675, -9.6722, 58.2067], scale=0.01, color=blue, name=efield_C1-O1
draw_bond_axis resname LIG and name C1, resname LIG and name O1, color=gray60, name=axis_C1-O1
efield_traj tupa_output/elecfield.dat, tupa_output/probe_info.dat, scale=0.01, step=10
efield_grid tupa_output/grid_field_avg.dat, scale=0.01, stride=2, max_field=200
```

All arrows share one style: the shaft radius is fixed (`radius`, in Å), the head radius is a multiple of it (`head_width`, default 2) and the head takes a fraction of the arrow length (`head_length`, default 0.3), so only the length changes with the field. `stdev_angle` adds a translucent cone (half-angle in degrees, e.g. the average angle in `spatial_deviation.dat`) to show how much the field direction fluctuates, and `gap` shortens both ends of the bond axis arrow (default 0.2 Å).

`efield_traj` reads a field file (`elecfield.dat`, or `elecfield_proj_onto_bond.dat` for the field projected onto the bond) and the probe positions (`probe_info.dat`, given as `probe_file`; it is required), and loads one arrow per frame (or every `step`-th frame) as PyMOL states. Load the same trajectory that TUPÃ2 analysed (same frames, without fitting) and the arrows follow it when you play the movie; the command warns if the number of states differs from the loaded structures. Tested with PyMOL 3.2.

`efield_grid` draws the field averaged over the trajectory at every grid point, from the `grid_field_avg.dat` written by `postprocess_grid.py` (run `python postprocess_grid.py` in the GRID output folder first). Each arrow points along the average field and is coloured with a PyMOL `spectrum` palette (`palette`, default `white_magenta`; e.g. `rainbow`, `blue_white_red`) from the weakest to the strongest field; the range is printed in PyMOL. `stride` draws every N-th point along each axis. Arrows stronger than `max_field` (MV/cm) are cut to that length, so that the fields next to charged atoms do not cross the whole scene, and arrows weaker than `min_field` are lengthened to it, so that they stay visible; both keep their direction, and the colours then run from `min_field` to `max_field`.

## Running the tests

The tests run TUPÃ2 on small systems of point charges whose fields are known analytically:

```bash
python -m pip install -e ".[test]"
python -m pytest
```

The tests use the installed package, so install it first (from the repository folder, as above).

## Citing

If you use TUPÃ2, please cite:

> M. D. Polêto, J. A. Lemkul. TUPÃ: Electric field analyses for molecular simulations. *J. Comput. Chem.* **2022**, 43, 1113–1119. https://doi.org/10.1002/jcc.26873

```bibtex
@article{Poleto2022TUPA,
  author  = {Pol\^{e}to, Marcelo D. and Lemkul, Justin A.},
  title   = {TUPÃ: Electric field analyses for molecular simulations},
  journal = {Journal of Computational Chemistry},
  volume  = {43},
  number  = {16},
  pages   = {1113--1119},
  year    = {2022},
  doi     = {10.1002/jcc.26873}
}
```

### Why "Tupã"?

In Brazilian folklore, [Tupã](https://en.wikipedia.org/wiki/Tup%C3%A3_(mythology)) is a manifestation of God in the form of thunder. The name is pronounced [*tu-pan*](https://translate.google.com/?hl=pt-BR&sl=pt&tl=en&text=tup%C3%A3&op=translate).

## Contact and license

- Bugs and feature requests: [GitHub issues](https://github.com/lasim-ufv/tupa2/issues)
- E-mail: mdpoleto[at]ufv.br

TUPÃ2 is free software, distributed under the [GNU General Public License v3.0](https://github.com/lasim-ufv/tupa2/blob/main/LICENSE).

<a href="https://trackgit.com">
<img src="https://us-central1-trackgit-analytics.cloudfunctions.net/token/ping/l02lg00zonn9v19irctl" alt="trackgit-views" />
</a>
