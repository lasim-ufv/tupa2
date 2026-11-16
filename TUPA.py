#!/usr/bin/env python3
# -*- coding:utf-8 -*-
#Marcelo D. Poleto
#Apr 2023
# Refactored for modular engines and profiling - oct 2026

import sys
import os
import argparse
import timeit
import json
import warnings
import MDAnalysis as mda
import numpy as np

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

# Environment configurations for optimized utilization of C++ core
os.environ["OMP_WAIT_POLICY"] = "PASSIVE"

# Parse user input and options
ap = argparse.ArgumentParser(
    description=tupa_help.header,
    formatter_class=argparse.RawDescriptionHelpFormatter,
    usage="",
    add_help=False
)
ap._optionals.title = 'Options'
ap.add_argument('-h', '--help', action="store_true", help='Show this message and exit')
ap.add_argument('-top','--top', type=str, default=None, required=False, metavar='',
                help='Topology file (.psf, .tpr, .prmtop, etc.)')
ap.add_argument('-traj', '--traj' type=str, default=None, required=False, metavar='',
                help='Trajectory file (.dcd, .xtc, etc.)')
ap.add_argument('-outdir', '--outdir',  type=str, default="Tupã_results/", required=False, metavar='',
                help='Output folder in which results will be written (default: Tupã_results/)')
ap.add_argument('-config', '--config', type=str, default=None, required=False, metavar='',
                help='Input configuration file (default: config.dat)')
ap.add_argument('-template', '--template', type=str, default=None, required=False, nargs="?", metavar='',
                help='Create a template for input configuration file')
ap.add_argument('-dumptime', '--dumptime', type=int, default=None, required=False, metavar='', nargs='+',
                help='Choose times (in ps) to dump the coordinates from.')
ap.add_argument('-ncpus', '--ncpus', type=int, default=1, required=False, metavar='',
                help='Number of CPUS to run calculations on (default: 1).')
ap.add_argument('-fast_solvent', '--fast_solvent', action="store_true",
                help='Use vectorized solvent selection (Assumes solvent topology is static).')

# Dev CLI arguments (hidden from standard help)
ap.add_argument('--engine', type=str, default='auto', help=argparse.SUPPRESS)
ap.add_argument('--dev', action='store_true', help=argparse.SUPPRESS)

#global engine function
calculate_field = None

def init_engine(cmd_args):
    """Loads the specified math engine (numpy or cpp)"""
    global calculate_field
    if cmd_args.engine == 'numpy':
        from engines.math_numpy import calculate_field as calc
        calculate_field = calc
    elif cmd_args.engine == 'cpp':
        from engines import tupa_core
        calculate_field = tupa_core.calculate_efield
    else:
        try:
            from engines import tupa_core
            calculate_field = tupa_core.calculate_efield
        except ImportError:
            from engines.math_numpy import calculate_field as calc
            calculate_field = calc


if __name__ == '__main__':

    cmd = ap.parse_args()
    profiler = Profiler(active=cmd.dev)
    profiler.start("t_inicializacao")

    init_engine(cmd)
    start_time = timeit.default_timer()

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

    # creating file objects to write the results
    out, outres, outangle, outprobe = format.open_outputs(outdir)
    if config.mode == "bond":
        outproj, outalig, outrbond, outresbond = format.open_outputs_bond(outdir)



    ###############################################################################
    # From this point on, we will start to 1) process topology and trajectory;
    # 2) setup some conditions to proceed with the calculation; 3) actually
    # calculate the electric field in different modes and 4) write to the
    # different output files.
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
    try:
        env_raw_selection = u.select_atoms(config.sele_elecfield)
        if not env_raw_selection:
            # Sanity check1: environment selection can not be empty.
            raise ValueError(">>> ERROR: ENVIRONMENT selection (from sele_environment) is empty. Check your selection!\n")
    except:
        # Sanity check1: environment selection must be parsed.
        raise ValueError(">>> ERROR: ENVIRONMENT selection (from sele_environment) cannot be parsed. Check your selection!\n")

    # Pre-calculate solvent group ONLY if fast-solvent is enabled
    all_solvent_selection = None
    if config.include_solvent and cmd.fast_solvent:
        try:
            all_solvent_selection = u.select_atoms(config.solvent_selection)
        except Exception as e:
            raise ValueError(f">>> ERROR: SOLVENT selection could not be parsed: {e}\n")

    probe_selection = create_probe_selection(u, config)

    #####################################
    # Sanity check2: atoms in probe_selection should NOT be in env_raw_selection
    if config.mode == "atom" or config.mode == "bond":
        for atom in probe_selection.atoms:
            if atom in env_raw_selection.atoms:
                print(">>> WARNING: Probe atom (" + str(atom) + ") included in Environment selection! Moving on...!\n")

    profiler.stop("t_inicializacao")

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


    # Build mapping dictionaries to avoid slow string lookups
    res_maps = build_residue_maps(env_raw_selection, u.atoms.n_atoms)
    unique_residues, res_to_id, id_to_res, global_atom_idx_to_res_id = res_maps
    raw_indices = env_raw_selection.indices


    for ts in u.trajectory:
        profiler.start("t_mdanalysis_load")

        #####################################
        # Update environment selections and probe position
        refposition = update_probe_position(u, config, probe_selection)

        # We incorporate the solvent selection around the probe here for each mode
        enviroment_selection = update_environment(u, config, env_raw_selection, refposition, all_solvent_selection)

        #####################################
        # Converting MDanalysis frames using defined dt in picoseconds
        time = config.dt * (int(ts.frame) + 1)
        profiler.stop("t_mdanalysis_load")

        print(f"Time (ps) = {time:<12d} -> (Probe position: {refposition})")

        profiler.start("t_io_disk")
        buffer_probe.append(format.fmt_probe_position(time, refposition))
        profiler.stop("t_io_disk")

        # Dumping a specific frame if asked
        if dumptime:
            dump_coor_time(u, time, dumptime, enviroment_selection, outdir)

        #####################################
        # electric field. Store results as an array like:
        # [ [ atomid1   array([Xvec1  Yvec1  Zvec1]) ]
        #   [ atomid2   array([Xvec2  Yvec2  Zvec2]) ]
        #    ...
        #   [ atomidN   array([XvecN  YvecN  ZvecN]) ]   ]


        #####################################
        # Calculating Atomic Contributions
        profiler.start("t_math_core")
        positions = enviroment_selection.positions * 1e-10
        cargas = np.round(enviroment_selection.charges, 6) * 1.60217733e-19
        ref_pos = refposition * 1e-10
        

        #Calling the active engine (Numpy or C++)
        per_atom_Ef = calculate_field(positions, cargas, ref_pos)

        totalEf  = np.sum(per_atom_Ef, axis=0)
        totalEfmag = mag(totalEf)
        results.efield_timeseries[time] = np.append(totalEfmag, totalEf)
        profiler.stop("t_math_core")

        profiler.start("t_io_disk")
        buffer_efield.append(format.fmt_efield_out_line(results.efield_timeseries[time], t=time))
        profiler.stop("t_io_disk")

        #####################################
        # Calculate information exclusive to BOND mode (Projection of Efield to bond)
        if config.mode == "bond":
            profiler.start("t_math_core")
            Efproj, proj_direction, angle_deg, rbond_vec = calculate_Efprojection(u, totalEf, config)
            Efprojmag = mag(Efproj)*proj_direction
            results.projection_timeseries[time] = np.append(Efprojmag, Efproj)
            aligned = alignment(Efprojmag,totalEfmag)*proj_direction
            results.projalignment[time] = [angle_deg, aligned]
            profiler.stop("t_math_core")

            profiler.start("t_io_disk")
            buffer_proj.append(format.fmt_proj_out_line(results.projection_timeseries[time], t=time, optarr=[proj_direction]))
            buffer_alig.append(format.fmt_align_out_line([time, angle_deg, aligned]))
            buffer_rbond.append(format.fmt_rbond_info([time, rbond_vec, unit_vector(rbond_vec), mag(rbond_vec)]))
            profiler.start("t_io_disk")


        #####################################
        #aggregation of residues
        profiler.start("t_aggregation")
        global_indices = enviroment_selection.indices
        res_ids = global_atom_idx_to_res_id[global_indices]

        if cmd.engine == 'cpp' or (cmd.engine == 'auto' and calculate_field.__module__ != 'engines.math_numpy'):
            import engines.tupa_core as tc
            agg_efs = tc.aggregate_residues(res_ids, per_atom_Ef, len(unique_residues))
        else:
            # NumPy Fallback
            agg_efs = np.zeros((len(unique_residues), 3))
            valid_mask = res_ids != -1
            np.add.at(agg_efs, res_ids[valid_mask], per_atom_Ef[valid_mask])

        tmp_dict_res = {}
        valid_res_ids = np.unique(res_ids[res_ids != -1])
        for rid in valid_res_ids:
            tmp_dict_res[id_to_res[rid]] = agg_efs[rid]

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

            if config.mode == "bond":
                resEfproj_bond = projection(resEf, rbond_vec)
                angle_deg_bond = angle_between(resEfproj_bond, rbond_vec)
                proj_direction_bond = np.cos(np.radians(angle_deg_bond)) / abs(np.cos(np.radians(angle_deg_bond)))
                resEfprojmag_bond = mag(resEfproj_bond) * proj_direction_bond
                resEfalignment_bond = alignment(resEfprojmag_bond, totalEfmag)

                new_res_array = np.append(time, [resEfprojmag_bond, resEfalignment_bond])
                if r not in results.resEFalignment_bond_per_frame:
                    results.resEFalignment_bond_per_frame[r] = [new_res_array]
                else:
                    results.resEFalignment_bond_per_frame[r] = np.vstack(
                        (results.resEFalignment_bond_per_frame[r], new_res_array)
                    )

        profiler.stop("t_aggregation")



    ###########################################################################
    # Writing buffer content to disk
    profiler.start("t_io_disk")
    outprobe.writelines(buffer_probe)
    out.writelines(buffer_efield)
    if config.mode == "bond":
        outproj.writelines(buffer_proj)
        outalig.writelines(buffer_alig)
        outrbond.writelines(buffer_rbond)
    profiler.stop("t_io_disk")

    profiler.start("t_aggregation")
    for r in results.res_contribution_per_frame:
        results.res_contribution_per_frame[r] = np.array(results.res_contribution_per_frame[r])
        
    ###########################################################################
    # Calculate the average contribution of each residue to the total field
    for r, timeseries in results.res_contribution_per_frame.items():
        if len(timeseries.shape) > 1:
            resEfmag = timeseries[:, 0].astype('float32')
            resEfalignment = timeseries[:, 5].astype('float32')
        else:
            resEfmag = timeseries[0].astype('float32')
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

        outangle.write(format.fmt_spatialdev_out_line(tmp_spacedev_array, t=time))

    # reshape the array to allow sum vertically
    results.spatialdev = np.reshape(results.spatialdev, (-1,3))
    # write average angle between Efield(t) and the average Efield.
    avgangle,   avgprojmag, avgprojalig = np.average(results.spatialdev, axis=0)
    stdevangle, stdprojmag, stdprojalig = np.std(results.spatialdev, axis=0)

    outangle.write("#---#\n")
    outangle.write("#AVG:       " + format.fmt_spatialdev_out_line([avgangle,   avgprojmag, avgprojalig], lastline = True))
    outangle.write("#STDEV:     " + format.fmt_spatialdev_out_line([stdevangle, stdprojmag, stdprojalig], lastline = True))

    out.write("#---#\n")
    out.write("#AVG:       " + format.fmt_efield_out_line(avgfield, lastline=True))
    out.write("#STDEV:     " + format.fmt_efield_out_line(stdfield, lastline=True))

    if config.mode == "bond":
        avgproj = np.average(list(results.projection_timeseries.values()), axis=0)
        stdproj = np.std(list(results.projection_timeseries.values()), axis=0)
        
        outproj.write("#---#\n")
        outproj.write("#AVG:       " + format.fmt_proj_out_line(avgproj, lastline=True))
        outproj.write("#STDEV:     " + format.fmt_proj_out_line(stdproj, lastline=True))

        avgangle, avgalign = np.average(list(results.projalignment.values()), axis=0)
        stdevangle, stdevalign = np.std(list(results.projalignment.values()), axis=0)

        outalig.write("#---#\n")
        outalig.write("#AVG:       " + format.fmt_align_out_line([avgangle, avgalign], lastline=True))
        outalig.write("#STDEV:     " + format.fmt_align_out_line([stdevangle, stdevalign], lastline=True))
        outalig.close()

    profiler.stop("t_aggregation")


    ###############################################################################
    # Close output files
    outres.close()
    out.close()
    outangle.close()
    if config.mode == "bond":
        outproj.close()
        outrbond.close()

    stop = timeit.default_timer()
    print("\n>>> Calculation complete!")
    print('>>> Runtime: {} sec'.format(round(stop - start,2)))

    if cmd.dev:
        print(f"__PROFILER_DATA__:{profiler.dump()}", flush=True)
