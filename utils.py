#!/usr/bin/env python3
# -*- coding:utf-8 -*-
#Marcelo D. Poleto
#MAR 2023

import os
import json
import timeit
import numpy as np
from MDAnalysis.lib.distances import distance_array


##############################################################
# Defining analytical functions

def mag(vector):
    """ Returns the magnitude of the vector.  """
    mag = np.linalg.norm(vector)
    return mag

def unit_vector(vector):
    """ Returns the unit vector of the vector.  """
    return vector / np.linalg.norm(vector)

def alignment(value1,value2):
    """ Returns % alignment between 2 values """
    # V2 is the total reference
    return abs(value1 / value2) * 100

def projection(v1,v2):
    """ Returns projection of vector v1 onto vector v2 """
    return v2*(np.dot(v1, v2)/np.dot(v2,v2))

def angle_between(v1, v2):
    """ Returns angle (in degrees) between vector v1 and vector v2 """
    v1_u = unit_vector(v1)
    v2_u = unit_vector(v2)
    return np.degrees(np.arccos(np.clip(np.dot(v1_u, v2_u), -1.0, 1.0)))

def calc_ElectricField(atom,refposition):
    """Calculate electric field exerted by 'atom' at 'refposition'
    Parameters
    ----------
    atom: Atom MDA object
        input DataFrame
    refposition: np.array 
        numpy array of shape (N,3) with X Y Z coordinates
    Returns
    -------
    Ef: np.array (N,3)
        numpy array of shape (N,3) with X Y Z electric field vectors
    """
   
    k =  8987551792.261173  # in (N*m**2)/C**2, pre-computed from  1 / (4 * np.pi * Epsilon) 
    rvec = (refposition * 1e-10) - (atom.position * 1e-10)  # Converting A to meters

    rmag = mag(rvec)
    rhat = unit_vector(rvec)

    # convert charge (elementary charge unit, 1.60217733*(10**(-19)), to Coulomb)
    charge = np.round(atom.charge, 6) * 1.60217733e-19

    # Calculate Electric Field in N/C:  Ef = k*Q/r2; charge = coulomb ; r = meter
    Ef = rhat *( k * charge / rmag ** 2)
    Ef *= 1e-8 #Convert to MegaVolt per centimeter
    # 1 MV/cm = 10**8 V/m (the SI unit), 1.944*10**(−4) atomic units
    # 10 MV/cm = 1 V/nm = 0.1 V/Angstrom
    return Ef

def calculate_Efprojection(universe, totalEf, config):
    """ Calculate Electric Field projection onto bond"""
    # Calculate efield projection
    bond1 = universe.select_atoms(config.selbond1, updating=True)
    bond2 = universe.select_atoms(config.selbond2, updating=True)
    rbond_vec = (bond2.atoms[0].position - bond1.atoms[0].position)* 1e-10 # convert from Angstrom to meter
    Efproj = projection(totalEf,rbond_vec)

    # Calculate projection direction (either 1 or -1)
    angle_deg = angle_between(totalEf,rbond_vec)
    proj_direction = np.cos(np.radians(angle_deg)) / abs(np.cos(np.radians(angle_deg)))
    # cosine betwenn 0-90 is positive (direction = 1)
    # cosine between 90-180 is negative (directions = -1)
    return Efproj, proj_direction, angle_deg, rbond_vec

def pack_around(universe, atom_group, center):
    """ Transpose coordinates in a rectangular PBC box """
    tmp_group = atom_group # we will update tmp_group below
    atom_group.pack_into_box()
    positions = atom_group.positions.copy() # working with a tmp copy of positions
    sub = positions - center

    # Get the box for the current frame
    box = universe.dimensions[:3]
    culprits = np.where(np.sqrt(sub**2) > box / 2)

    # Actually translate the coordinates.
    positions[culprits] -= (universe.dimensions[culprits[1]] * np.sign(sub[culprits]))
    tmp_group.positions = positions

    return tmp_group


def check_box_vectors(universe, config):
    """ Check whether trajectory file has box dimension information and
        redefine it (if it has been requested in the configuration file) """
    always_redefine_box_flag = False

    if universe.dimensions is not None:
        boxangles = universe.dimensions[3:]
        checkangles = [i for i in boxangles if float(i) != 90.]
        if len(checkangles) == 0:
            if universe.dimensions[0] == 1 and universe.dimensions[1] == 1 and universe.dimensions[2] == 1:
                if config.redefine_box:
                    print("\n>>> Redefining box dimensions to:", config.boxdimensions)
                    always_redefine_box_flag = True
                else:
                    raise ValueError(""">>> ERROR: Your trajectory does not contain information regarding box size. Provide them in the configuration file!\n""")
            elif universe.dimensions[0] == 0 and universe.dimensions[1] == 0 and universe.dimensions[2] == 0:
                print(f"\n>>> Redefining box dimensions to: {config.boxdimensions}")
                always_redefine_box_flag = True
            else:
                if config.redefine_box:
                    print(f"\n>>> Redefining box dimensions to: {config.boxdimensions}")
                    always_redefine_box_flag = True
        else:
            raise ValueError(""">>> WARNING: Your box does not seem to be orthorhombic. We are currently working to support non-rectangular boxes.\n""")
    elif universe.dimensions is None and config.redefine_box:
        always_redefine_box_flag = True
    else:
        raise ValueError(""">>> ERROR: Your trajectory does not contain information regarding box size. Provide them in the configuration file!\n""")

    return always_redefine_box_flag


def dump_coor_time(universe, time, dumptime, enviroment_selection, outdir):
    """Dump specific frame coordinates if requested."""
    dumptime = np.array(dumptime, dtype='float64')
    if float(time) in dumptime:
        framefile = os.path.join(outdir,"frame_" + str(time) + "ps.pdb")
        envfile   = os.path.join(outdir,"environment_" + str(time) + "ps.pdb")
        print("   >>> Dumping frame (Time = " + str(time) + " ps)! Check " + framefile)
        universe.select_atoms("all").write(framefile)
        enviroment_selection.select_atoms("all").write(envfile)


def create_probe_selection(universe, config):
    #####################################
    # Verbose output for solvent inclusion in calculation. Selection is done within the trajectory loop
    if config.include_solvent:
        print(">>> Including solvent molecules within a radius of " + str(config.solvent_cutoff) + " Angstroms in the calculation...")
    else:
        print(">>> Excluding solvent molecules from the calculation...")


    if config.mode == "atom":
        try:
            probe_selection = universe.select_atoms(config.selatom, updating=True)
            if not probe_selection:
                raise ValueError(">>> ERROR: PROBE selection (from selatom) is empty. Check your selection!\n")
        except Exception:
            raise ValueError(">>> ERROR: PROBE selection (from selatom) could not be parsed. Check your selection!\n")

        if len(probe_selection) > 1:
            print("\n>>> Running in ATOM mode!")
            print(">>> Probe atoms (using center of geometry) = "+ str(probe_selection.atoms) + "\n")
        else:
            print("\n>>> Running in ATOM mode!")
            print(">>> Probe atom = "+ str(probe_selection.atoms[0].name) +"-"+ str(probe_selection.resnames[0]) + str(probe_selection.resnums[0]) + "\n")
        return probe_selection

    elif config.mode == "bond":
        try:
            bond1 = universe.select_atoms(config.selbond1, updating=True)
            bond2 = universe.select_atoms(config.selbond2, updating=True)
            if not bond1 or not bond2:
                raise ValueError(f">>> ERROR: PROBE selection (from selbond) is empty.\n")
        except Exception:
            raise ValueError(">>> ERROR: PROBE selection (from selbond) could not be parsed.\n")

        probe_selection = bond1 + bond2
        print("\n>>> Running in BOND mode!")
        print(">>> Probe atoms = " + str(probe_selection.atoms))
        print(">>> Bond axis direction = " + str(bond1.atoms[0].name) +"-"+ str(bond1.resnames[0]) + str(bond1.resnums[0]) + " --> " + str(bond2.atoms[0].name) +"-"+ str(bond2.resnames[0]) + str(bond2.resnums[0]) + "\n")
        return probe_selection

    elif config.mode == "coordinate":
        probe_selection = config.probecoordinate
        print("\n>>> Running in COORDINATE mode!")
        print(">>> Probe XYZ position = " +  str(probe_selection))
        if config.remove_self:
            print(">>> Removing self contribution within a radial cutoff of " +  str(config.remove_cutoff) + " Angstroms\n")
        return probe_selection

    elif config.mode == "list":
        print("\n>>> Running in LIST mode!")
        # If mode == LIST, parse the file of coordinates
        loc = open(config.file_of_coordinates, 'r')
        probe_selection = []
        while True:
            coorline = loc.readline()
            if not coorline: break
            if coorline[0] != "#" and coorline[0] != "@":
                if len(coorline.split(",")) == 3:
                    try:
                        listcoorX = float(coorline.split(",")[0])
                        listcoorY = float(coorline.split(",")[1])
                        listcoorZ = float(coorline.split(",")[2])
                    except:
                        raise ValueError(""">>> ERROR: File of coordinates could not be parsed! Expecting floats or integers (X, Y, Z). Check your inputs!\n""")
                    
                    tmpcoorlist = np.array([listcoorX, listcoorY, listcoorZ])
                    probe_selection.append(tmpcoorlist)
                else:
                    raise ValueError(""">>> ERROR: File of coordinates could not be parsed! Expecting 3 columns (X, Y, Z). Check your inputs!\n""")

        # Sanity check: list of coordinates should have the same length as the trajectory
        if len(probe_selection) != len(universe.trajectory):
            raise ValueError(""">>> ERROR: File of coordinates and trajectory have different lengths (""" + str(len(probe_selection)) + """ lines and """ + str(len(universe.trajectory)) + """ frames)!\n""")

        print(">>> Probe XYZ positions = " + str(len(probe_selection)) + """ XYZ coordinates""")
        if config.remove_self == True:
            print(">>> Removing self contribution within a radial cutoff of " +  str(config.remove_cutoff) + " Angstroms\n")
        return 
        
    else:
        raise ValueError(">>> MODE should be 'bond', 'atom', 'coordinate' or 'list'!")


def update_probe_position(universe, config, probe_selection):
    """Updating the probe position. No need to be verbose """
    if config.mode == "atom":
        return probe_selection.center_of_geometry() if len(probe_selection) > 1 else probe_selection.atoms[0].position

    elif config.mode == "bond":
        bond1 = universe.select_atoms(config.selbond1, updating=True)
        bond2 = universe.select_atoms(config.selbond2, updating=True)
        return (bond1.atoms[0].position + bond2.atoms[0].position) / 2 # midway for both atoms

    elif config.mode == "coordinate":
        return probe_selection

    elif config.mode == "list":
        return probe_selection[universe.trajectory.ts.frame]


def update_environment(universe, config, elecfield_selection, refposition, fast_solvent=False, all_solvent=None):
    """
    Update environment selection. 
    Uses original string-based dynamic selection by default. 
    Uses fast vectorized arrays if fast_solvent=True.
    """
    if fast_solvent and all_solvent is not None:
        # Fast Vectorized Execution
        env_indices = elecfield_selection.indices
        
        if config.include_solvent:
            dists = distance_array(refposition, all_solvent.positions, box=universe.dimensions)
            close_mask = dists[0] <= config.solvent_cutoff
            
            if np.any(close_mask):
                close_atoms = all_solvent[close_mask]
                close_resindices = np.unique(close_atoms.resindices)
                solvent_mask = np.isin(all_solvent.resindices, close_resindices)
                
                tmp_selection = all_solvent[solvent_mask]
                tmp_selection = pack_around(universe, tmp_selection, refposition)
                
                env_indices = np.union1d(env_indices, tmp_selection.indices)
                enviroment_selection = universe.atoms[env_indices]
            else:
                enviroment_selection = elecfield_selection
        else:
            enviroment_selection = elecfield_selection

        if config.remove_cutoff > 0:
            dists_env = distance_array(refposition, enviroment_selection.positions, box=universe.dimensions)
            self_mask = dists_env[0] <= config.remove_cutoff
            
            if np.any(self_mask):
                self_atoms = enviroment_selection[self_mask]
                self_resindices = np.unique(self_atoms.resindices)
                remove_mask = np.isin(enviroment_selection.resindices, self_resindices)
                
                if config.remove_self:
                    enviroment_selection = enviroment_selection[~remove_mask]
                else:
                    print(f">>> WARNING! Some atoms are closer than {config.remove_cutoff} A")
                    
        return enviroment_selection

    else:
        # Original Dynamic String Parsing Execution (Slower but evaluates topology every frame)
        if config.include_solvent:
            sel_str = f"(byres point {refposition[0]} {refposition[1]} {refposition[2]} {config.solvent_cutoff}) and ({config.solvent_selection})"
            tmp_selection = universe.select_atoms(sel_str, periodic=True)
            tmp_selection = pack_around(universe, tmp_selection, refposition)
            enviroment_selection = elecfield_selection + tmp_selection
        else:
            enviroment_selection = elecfield_selection

        if config.remove_cutoff > 0:
            sel_str_remove = f"byres point {refposition[0]} {refposition[1]} {refposition[2]} {config.remove_cutoff}"
            self_contribution = enviroment_selection.select_atoms(sel_str_remove, periodic=True)

            if len(self_contribution.atoms) > 0:
                if config.remove_self:
                    print(f">>> WARNING! Removing self contribution of: {self_contribution.atoms}")
                    enviroment_selection = enviroment_selection - self_contribution
                else:
                    print(f">>> WARNING! Some atoms are closer than {config.remove_cutoff} A : {self_contribution.atoms} atoms")

        return enviroment_selection

def build_residue_maps(env_raw_selection, total_universe_atoms):
    """Builds integer mappings to replace slow dictionary string hashes."""
    residue_cache = {atom: f"{atom.segid}_{atom.resid}" for atom in env_raw_selection.atoms}
    
    # Substituímos o set() pelo fromkeys() para preservar a ordem exata da topologia
    unique_residues = list(dict.fromkeys(residue_cache.values()))
    
    res_to_id = {res: i for i, res in enumerate(unique_residues)}
    id_to_res = {i: res for i, res in enumerate(unique_residues)}
    
    global_atom_idx_to_res_id = np.full(total_universe_atoms, -1, dtype=np.int32)
    for atom in env_raw_selection.atoms:
        global_atom_idx_to_res_id[atom.index] = res_to_id[residue_cache[atom]]
        
    return unique_residues, res_to_id, id_to_res, global_atom_idx_to_res_id
"""
def build_residue_maps(env_raw_selection, total_universe_atoms):
    ###Builds integer mappings to replace slow dictionary string hashes.
    residue_cache = {atom: f"{atom.segid}_{atom.resid}" for atom in env_raw_selection.atoms}
    unique_residues = list(set(residue_cache.values()))
    res_to_id = {res: i for i, res in enumerate(unique_residues)}
    id_to_res = {i: res for i, res in enumerate(unique_residues)}
    
    global_atom_idx_to_res_id = np.full(total_universe_atoms, -1, dtype=np.int32)
    for atom in env_raw_selection.atoms:
        global_atom_idx_to_res_id[atom.index] = res_to_id[residue_cache[atom]]
        
    return unique_residues, res_to_id, id_to_res, global_atom_idx_to_res_id"""

class Profiler:
    """Hidden Developer Profiler to track performance without polluting output."""
    def __init__(self, active=False):
        self.active = active
        self.timers = {}
        self.starts = {}

    def start(self, name):
        if self.active:
            self.starts[name] = timeit.default_timer()

    def stop(self, name):
        if self.active and name in self.starts:
            self.timers[name] = self.timers.get(name, 0.0) + (timeit.default_timer() - self.starts[name])

    def dump(self):
        return json.dumps(self.timers) if self.active else ""


class Results:
    def __init__(self):
        self.tmp_dict_res = {}
        self.res_contribution_per_frame = {}

        self.efield_timeseries = {}
        self.spatialdev = []
        self.resEFalignment_total = {}

        self.projection_timeseries = {}
        self.projalignment = {}
        self.resEFalignment_bond_per_frame = {}
