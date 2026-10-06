#!/usr/bin/env python3
# -*- coding:utf-8 -*-
#Marcelo D. Poleto
#Apr 2023
# Refactored for modular engines and profiling - oct 2026

import sys, os, argparse, timeit
import MDAnalysis as mda
import numpy as np
import configparser as cp
import warnings
sys.dont_write_bytecode = True
warnings.filterwarnings("ignore", message="Found no information for attr:")
warnings.filterwarnings("ignore", message="Found missing chainIDs")
np.set_printoptions(formatter={'float': '{: 0.4f}'.format})

#####################################
# import methods and functions
from lib import tupa_help
from lib import format
from lib.utils import *
from lib.config_parser import Configuration
#####################################

#####################################
# import tools for parallelization
import multiprocessing
from multiprocessing import Pool
from functools import partial
#####################################


# Parse user input and options
ap = argparse.ArgumentParser(description=tupa_help.header,
                             formatter_class=argparse.RawDescriptionHelpFormatter,
                             usage="",
                             add_help=False)
ap._optionals.title = 'Options'
ap.add_argument('-h', '--help', action="store_true", help='Show this message and exit')
ap.add_argument('-top', type=str, default=None, required=False, metavar='',
                help='Topology file (.psf, .tpr, .prmtop, etc.)')
ap.add_argument('-traj', type=str, default=None, required=False, metavar='',
                help='Trajectory file (.dcd, .xtc, etc.)')
ap.add_argument('-outdir', type=str, default="Tupã_results/", required=False, metavar='',
                help='Output folder in which results will be written (default: Tupã_results/)')
ap.add_argument('-config', type=str, default=None, required=False, metavar='',
                help='Input configuration file (default: config.dat)')
ap.add_argument('-template', type=str, default=None, required=False, nargs="?", metavar='',
                help='Create a template for input configuration file')
ap.add_argument('-dumptime', type=int, default=None, required=False, metavar='', nargs='+',
                help='Choose times (in ps) to dump the coordinates from.')
ap.add_argument('-ncpus', type=int, default=1, required=False, metavar='',
                help='Number of CPUS to run calculations on (default: 1).')

# Dev CLI arguments (hidden from standard help)
ap.add_argument('--engine', type=str, default='auto', help=argparse.SUPPRESS)
ap.add_argument('--profile', action='store_true', help=argparse.SUPPRESS)

#global engine function
calcular_campo = None

def init_engine(cmd_args):
    """Loads the specified math engine (numpy or cpp)"""
    global calcular_campo
    if cmd_args.engine == 'numpy':
        from engines.math_numpy import calcular_campo as calc
        calcular_campo = calc
    elif cmd_args.engine == 'cpp':
        from engines import tupa_core
        calcular_campo = tupa_core.calculate_efield
    else:
        try:
            from engines import tupa_core
            calcular_campo = tupa_core.calculate_efield
        except ImportError:
            from engines.math_numpy import calcular_campo as calc
            calcular_campo = calc


def calc_atom_contribution(atomid, refposition, env_selection):
    atom = env_selection.atoms[atomid]
    Ef_xyz = calc_ElectricField(atom, refposition)
    return [atomid, Ef_xyz]




if __name__ == '__main__':
    #initialize profiling timers
    t_init_start = timeit.default_timer()
    t_mda = 0.0
    t_math = 0.0
    t_io = 0.0
    t_agg = 0.0

    cmd = ap.parse_args()
    init_engine(cmd)

    start = timeit.default_timer()

    ###############################################################################
    # Printing help info and template
    if cmd.help:
        ap.print_help()
        sys.exit()

    if cmd.template:
        with open(cmd.template, 'w') as configtemplate:
            configtemplate.write(tupa_help.template_content)
        sys.exit("\n>>> Configuration template file (" + str(cmd.template) + ") written.\n>>> Exiting...\n")


    #####################################
    # Parsing command line arguments
    top_file      = cmd.top
    traj_file     = cmd.traj
    outdir        = cmd.outdir
    configinput   = os.path.abspath(cmd.config)
    dumptime    = cmd.dumptime if cmd.dumptime else []

    n_cpus = int(cmd.ncpus)

    #####################################
    # Parsing configuration file and parameters
    config = Configuration(configinput)

    #####################################
    # writing and printing run info
    format.print_run_info(config, top_file, traj_file, outdir)

    # creating file objects to write in them on the fly
    out, outres, outangle, outprobe = format.open_outputs(outdir)
    if config.mode == "bond":
        outproj, outalig, outrbond, outresbond = format.open_outputs_bond(outdir)


    ###############################################################################
    ###############################################################################
    # From this point on, we will start to 1) process topology and trajectory;
    # 2) setup some conditions to proceed with the calculation; 3) actually
    # calculate the electric field in different modes and 4) write to the
    # different output files.
    ###############################################################################
    ###############################################################################


    #####################################
    # Creating MDA Universe
    print("\n########################################################")
    if top_file and traj_file:
        try:
            u = mda.Universe(top_file, traj_file)
        except:
            raise ValueError(""">>> ERROR: Topology or Trajectory could not be loaded. Check your inputs!\n""")
    else:
        raise ValueError(""">>> ERROR: Topology or Trajectory not found. Aren't you forgetting something?!\n""")


    # Check whether trajectory file has box dimension information and redefine it
    # (if it has been requested in the configuration file)
    always_redefine_box_flag = check_box_vectors(u, config)
    if always_redefine_box_flag:
        u.dimensions = config.boxdimensions

    #####################################
    # Sanity check1: sele_environment and probe_selection should NOT be empty
    # Selecting the atoms that exert the electric field
    try:
        env_raw_selection = u.select_atoms(config.sele_elecfield)
        if not env_raw_selection:
            # Sanity check1: environment selection can not be empty.
            raise ValueError(">>> ERROR: ENVIRONMENT selection (from sele_environment) is empty. Check your selection!\n")
    except:
        # Sanity check1: environment selection must be parsed.
        raise ValueError(">>> ERROR: ENVIRONMENT selection (from sele_environment) cannot be parsed. Check your selection!\n")

    probe_selection = create_probe_selection(u, config)


    #####################################
    # Sanity check2: atoms in probe_selection should NOT be in env_raw_selection
    if config.mode == "atom" or config.mode == "bond":
        for atom in probe_selection.atoms:
            if atom in env_raw_selection.atoms:
                print(">>> WARNING: Probe atom (" + str(atom) + ") included in Environment selection! Moving on...!\n")

    # Calculate init time
    t_init = timeit.default_timer() - t_init_start
    ###############################################################################
    # Looping over the trajectory
    print("\n########################################################")
    print("\n>>> Calculating Electric Field:")

    results = Results() # Creating the Result Object carrying the analyzes results

    buffer_probe = []
    buffer_efield = []
    buffer_proj = []
    buffer_alig = []
    buffer_rbond = []

    residue_cache = {atom: f"{atom.segid}_{atom.resid}" for atom in env_raw_selection.atoms}

    for ts in u.trajectory:
        t0_mda = timeit.default_timer()

        #####################################
        # Update environment selections and probe position
        refposition = update_probe_position(u, config, probe_selection)
        # We incorporate the solvent selection around the probe here for each mode
        enviroment_selection = update_environment(u, config, env_raw_selection, refposition)

        #####################################
        # Converting MDanalysis frames using defined dt in picoseconds
        time = config.dt * (int(ts.frame) + 1)
        t_mda += (timeit.default_timer() - t0_mda)
        print("Time (ps) = {0:<12d} -> (Probe position: {1})".format(time,refposition))

        #M3 Write the probe coordinates
        lineprobe = format.fmt_probe_position(time, refposition)
        t0_io = timeit.default_timer()
        buffer_probe.append(lineprobe)
        t_io += (timeit.default_timer() - t0_io)

        # Dumping a specific frame if asked
        dump_coor_time(u, time, dumptime, enviroment_selection, outdir)

        #####################################
        # Using multiple processes to calculate atomic contribution to the
        # electric field. Store results as an array like:
        # [ [ atomid1   array([Xvec1  Yvec1  Zvec1]) ]
        #   [ atomid2   array([Xvec2  Yvec2  Zvec2]) ]
        #    ...
        #   [ atomidN   array([XvecN  YvecN  ZvecN]) ]   ]

        atomid_values = np.arange(len(enviroment_selection.atoms))


        # 1. Pega TODAS as posições e cargas da MDAnalysis de uma vez só
        t0_math = timeit.default_timer()
        positions = enviroment_selection.positions * 1e-10
        cargas = np.round(enviroment_selection.charges, 6) * 1.60217733e-19
        ref_pos = refposition * 1e-10
        

        #Calling the active engine (Numpy or C++)
        per_atom_Ef = calcular_campo(positions, cargas, ref_pos)

        totalEf  = np.sum(per_atom_Ef, axis=0)
        totalEfmag = mag(totalEf)
        results.efield_timeseries[time] = np.append(totalEfmag, totalEf)
        t_math += (timeit.default_timer() - t0_math)

        t0_io = timeit.default_timer()
        buffer_efield.append(format.fmt_efield_out_line(results.efield_timeseries[time], t=time))
        t_io += (timeit.default_timer() - t0_io)

        #####################################
        # Calculate information exclusive to BOND mode (Projection of Efield to bond)
        if config.mode == "bond":
            t0_math = timeit.default_timer()
            Efproj, proj_direction, angle_deg, rbond_vec = calculate_Efprojection(u, totalEf, config)
            Efprojmag = mag(Efproj)*proj_direction
            results.projection_timeseries[time] = np.append(Efprojmag, Efproj)
            aligned = alignment(Efprojmag,totalEfmag)*proj_direction
            results.projalignment[time] = [angle_deg, aligned]
            t_math += (timeit.default_timer() - t0_math)

            #io
            t0_io = timeit.default_timer()
            buffer_proj.append(format.fmt_proj_out_line(results.projection_timeseries[time], t=time, optarr=[proj_direction]))
            buffer_alig.append(format.fmt_align_out_line([time, angle_deg, aligned]))
            buffer_rbond.append(format.fmt_rbond_info([time, rbond_vec, unit_vector(rbond_vec), mag(rbond_vec)]))
            t_io += (timeit.default_timer() - t0_io)


        #####################################
        # opening a temporary dictionary to hold the contribution of each residue
        # for each frame
        t0_agg = timeit.default_timer()
        tmp_dict_res = {}


        for idx, atom in enumerate(enviroment_selection.atoms):
            if atom in env_raw_selection.atoms:
                residue = residue_cache[atom]
                contribution = per_atom_Ef[idx]
                if residue in tmp_dict_res:
                    tmp_dict_res[residue] += contribution
                else:
                    tmp_dict_res[residue] = np.copy(contribution)

        for r, resEf in tmp_dict_res.items():
            resEfmag = mag(resEf)
            resEf_array = np.append(resEfmag, resEf)
            resEfproj = projection(resEf, totalEf) 
            resEfprojmag = mag(resEfproj)
            resEfalignment = alignment(resEfprojmag, totalEfmag)
            resEf_array = np.append(resEf_array, [resEfprojmag, resEfalignment])
            
            if r not in results.res_contribution_per_frame:
                results.res_contribution_per_frame[r] = []
            results.res_contribution_per_frame[r].append(resEf_array)

            # Calculate residue contribution to the projected efield
            if config.mode == "bond":
                resEfproj_bond = projection(resEf,rbond_vec)

                # Calculate projection direction (either 1 or -1)
                angle_deg = angle_between(resEfproj_bond,rbond_vec)
                proj_direction = np.cos(angle_deg)/abs(np.cos(angle_deg))
                resEfprojmag_bond = mag(resEfproj_bond)*proj_direction
                resEfalignment_bond = alignment(resEfprojmag_bond,totalEfmag)            

                new_res_array1 = np.append(time, [resEfprojmag_bond,resEfalignment_bond])
                if r not in results.resEFalignment_bond_per_frame.keys():
                    results.resEFalignment_bond_per_frame[r]  = [new_res_array1]
                else:
                    new_res_array1 = np.append(time, [resEfprojmag_bond,resEfalignment_bond])
                    old_res_array  = results.resEFalignment_bond_per_frame[r]
                    new_res_array2 = np.append(old_res_array, [new_res_array1], axis=0)
                    results.resEFalignment_bond_per_frame[r]  = new_res_array2

        t_agg += (timeit.default_timer() - t0_agg)


    #M3 writing buffer content in solid memory
    t0_io = timeit.default_timer()
    outprobe.writelines(buffer_probe)
    out.writelines(buffer_efield)
    if config.mode == "bond":
        outproj.writelines(buffer_proj)
        outalig.writelines(buffer_alig)
        outrbond.writelines(buffer_rbond)
    t_io += (timeit.default_timer() - t0_io)

    t0_agg = timeit.default_timer()
    for r in results.res_contribution_per_frame:
        results.res_contribution_per_frame[r] = np.array(results.res_contribution_per_frame[r])

    ###############################################################################
    # Calculate the average contribution of each residue to the total field
    for r, timeseries in results.res_contribution_per_frame.items():
        # timeseries[0] = resEfmag
        # timeseries[1,2,3] = resEfmag
        # timeseries[4] = resEfprojmag
        # timeseries[5] = resEfalignment
        if len(timeseries.shape) > 1: # to handle multiple frames (2D array)
            resEfmag       = timeseries[:,0].astype('float32')
            resEfprojmag   = timeseries[:,4].astype('float32')
            resEfalignment = timeseries[:,5].astype('float32')
        else:                         # to handle a single frame/pdb (1D array)
            resEfmag       = timeseries[0].astype('float32')
            resEfprojmag   = timeseries[4].astype('float32')
            resEfalignment = timeseries[5].astype('float32')

        resEfmag_avg  = np.average(resEfmag)
        resEfmag_std  = np.std(resEfmag)
        resEfalig_avg = np.average(resEfalignment)
        resEfalig_std = np.std(resEfalignment)

        # write contribution of each residue
        lineres = format.fmt_res_out_line([r, resEfmag_avg, resEfmag_std, resEfalig_avg, resEfalig_std])
        outres.write(lineres)

    if config.mode == 'bond':
        for r, timeseries in results.resEFalignment_bond_per_frame.items():
            #r = r.partition('_')[2] # ignore resname and keep resid
            resEfprojmag_bond   = timeseries[:,1].astype('float32')
            resEfalignment_bond = timeseries[:,2].astype('float32')

            resEfmag_avg_bond  = np.average(resEfprojmag_bond)
            resEfmag_std_bond  = np.std(resEfprojmag_bond)
            resEfalig_avg_bond = np.average(resEfalignment_bond)
            resEfalig_std_bond = np.std(resEfalignment_bond)

            # write contribution of each residue
            lineresbond = format.fmt_res_out_line([r, resEfmag_avg_bond, resEfmag_std_bond, resEfalig_avg_bond, resEfalig_std_bond])
            outresbond.write(lineresbond)


    ###############################################################################
    # Calculate average Efield vector and its angle to the field vector of each frame (Efield(t)).
    # The ultimate goal here is to create a 3D standard deviation to be plotted with the field vector in pyTUPÃ.
    avgfield        = np.average(list(results.efield_timeseries.values()), axis=0)
    stdfield        = np.std(list(results.efield_timeseries.values()), axis=0)
    avgfieldmag     = avgfield[0] # magnitude is the first array item
    results.spatialdev = np.array([], dtype='float32')

    for time,field in results.efield_timeseries.items():
        # Projection between Efield(t) and average Efield
        tmp_proj      = projection(field[1:],avgfield[1:]) #excluding the first item (magnitude)
        tmp_projmag   = mag(tmp_proj)
        # Alignment between Efield(t) and average Efield
        tmp_projalig     = alignment(tmp_projmag,avgfieldmag)
        #theta = Angle between Efield(t) and average Efield
        theta     = angle_between(field, avgfield)

        tmp_spacedev_array = np.array([theta, tmp_projmag, tmp_projalig])
        results.spatialdev = np.append(results.spatialdev, [tmp_spacedev_array])

        lineangle  = format.fmt_spatialdev_out_line(tmp_spacedev_array, t=time)
        outangle.write(lineangle)

    # reshape the array to allow sum vertically
    results.spatialdev = np.reshape(results.spatialdev, (-1,3))
    # write average angle between Efield(t) and the average Efield.
    avgangle,   avgprojmag, avgprojalig = np.average(results.spatialdev, axis=0)
    stdevangle, stdprojmag, stdprojalig = np.std(results.spatialdev, axis=0)

    outangle.write("#---#\n")
    string_avgangle = format.fmt_spatialdev_out_line([avgangle,   avgprojmag, avgprojalig], lastline = True)
    string_stdangle = format.fmt_spatialdev_out_line([stdevangle, stdprojmag, stdprojalig], lastline = True)
    outangle.write("#AVG:       " + string_avgangle)
    outangle.write("#STDEV:     " + string_stdangle)
    outangle.close()

    # write average Efield to the output file
    avgmag, avgx,  avgy,  avgz   = avgfield
    stdmag, stdx , stdy,  stdz   = stdfield

    out.write("#---#\n")
    string_avgmag = format.fmt_efield_out_line([avgmag, avgx, avgy, avgz], lastline = True)
    string_stdmag = format.fmt_efield_out_line([stdmag, stdx, stdy, stdz], lastline = True)
    out.write("#AVG:       " + string_avgmag)
    out.write("#STDEV:     " + string_stdmag)

    if config.mode == "bond":
        avgproj         = np.average(list(results.projection_timeseries.values()), axis=0)
        stdproj         = np.std(list(results.projection_timeseries.values()), axis=0)
        # write average ElecField_proj_onto_bond to the output file
        avgmag, avgx, avgy, avgz   = avgproj
        stdmag, stdx, stdy, stdz   = stdproj

        outproj.write("#---#\n")
        string_avgmag = format.fmt_proj_out_line([avgmag, avgx, avgy, avgz], lastline = True)
        string_stdmag = format.fmt_proj_out_line([stdmag, stdx, stdy, stdz], lastline = True)
        outproj.write("#AVG:       " + string_avgmag)
        outproj.write("#STDEV:     " + string_stdmag)

        # write average alignment and average angle between Efield(t) and Proj(t)
        avgangle,   avgalign   = np.average(list(results.projalignment.values()), axis=0)
        stdevangle, stdevalign = np.std(list(results.projalignment.values()), axis=0)

        outalig.write("#---#\n")
        string_avgalig = format.fmt_align_out_line([avgangle,   avgalign],   lastline = True)
        string_stdalig = format.fmt_align_out_line([stdevangle, stdevalign], lastline = True)
        outalig.write("#AVG:       " + string_avgalig)
        outalig.write("#STDEV:     " + string_stdalig)
        outalig.close()

    t_agg += (timeit.default_timer() - t0_agg)


    ###############################################################################
    # Close output files
    t0_io = timeit.default_timer()
    outres.close()
    out.close()
    outangle.close()
    if config.mode == "bond":
        outproj.close()
        outrbond.close()

    t_io += (timeit.default_timer() - t0_io)

    stop = timeit.default_timer()
    print("\n>>> Calculation complete!")
    print('>>> Runtime: {} sec'.format(round(stop - start,2)))

    # Garanta que este bloco esteja "solto" no final do arquivo, e não dentro de uma função
    if cmd.profile:
        import json
        relatorio = {
            "t_inicializacao": t_init,
            "t_mdanalysis_load": t_mda,
            "t_math_core": t_math,
            "t_aggregation": t_agg,
            "t_io_disk": t_io
        }
        print(f"__PROFILER_DATA__:{json.dumps(relatorio)}", flush=True)
