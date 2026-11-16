#!/usr/bin/env python3
# -*- coding:utf-8 -*-
#Marcelo D. Poleto
#Apr 2023

import os


##############################################################
# Opening output files
##############################################################

def print_run_info(parsed_configuration, top_file, traj_file, outdir):
    mode = parsed_configuration.mode
    remove_cutoff = 0
    probestr = ""

    if mode == "atom":
        probestr += f"selatom             = {parsed_configuration.selatom}"
    elif mode == "bond":
        probestr += f"selbond1            = {parsed_configuration.selbond1}\nselbond2            = {parsed_configuration.selbond2}"
    elif mode == "coordinate":
        probestr += f"probecoordinate     = {parsed_configuration.probecoordinate}"
        remove_cutoff = parsed_configuration.remove_cutoff
    elif mode == "list":
        probestr += f"file_of_coordinates = {parsed_configuration.file_of_coordinates}\n"
        if parsed_configuration.remove_self:
            remove_cutoff = parsed_configuration.remove_cutoff
            probestr += f"remove_self         = {parsed_configuration.remove_self}\nremove_cutoff       = {remove_cutoff}"

    solvstr = ""
    if parsed_configuration.include_solvent:
        solvstr = f"solvent_selection   = {parsed_configuration.solvent_selection}\nsolvent_cutoff      = {parsed_configuration.solvent_cutoff}"

    boxstr = ""
    if parsed_configuration.redefine_box:
        boxstr = f"boxdimensions       = {parsed_configuration.boxdimensions}"

    if not os.path.exists(outdir):
        os.makedirs(outdir)

    runinfo = f"""########################################################
>>> Parameters used to run TUPÃ:

Topology file       = {top_file}
Trajectory file     = {traj_file}

[Environment Selection]
sele_environment    = {parsed_configuration.sele_elecfield}

[Probe Selection]
mode                = {mode}
{probestr}

[Solvent]
include_solvent     = {parsed_configuration.include_solvent}
{solvstr}

[Time]
dt                  = {parsed_configuration.dt}

[Box Info]
redefine_box        = {parsed_configuration.redefine_box}
{boxstr}
########################################################
"""
    with open(os.path.join(outdir, "run_info.log"), 'w') as out:
        out.write(runinfo)

    print(runinfo)


def open_outputs(outdir):
	out = open(os.path.join(outdir,"ElecField.dat"),'w')
	out.write("""@    title "Electric Field"\n@    xaxis  label "Time (ps)"\n@    yaxis  label "MV/cm"\n""")
	out.write("#time             Magnitude      Efield_X       Efield_Y       Efield_Z\n")
	out.write("@type xy\n")

	outres = open(os.path.join(outdir,"ElecField_per_residue.dat"),'w')
	outres.write("""@    title "Magnitude of Electric Field"\n@    xaxis  label "Residues"\n@    yaxis  label "MV/cm"\n""")
	outres.write("#time              Ef_per_res     Std.Dev        Alignment%     Alignment_Std\n")
	outres.write("@type xydy\n")

	outangle = open(os.path.join(outdir,"Spatial_Deviation.dat"), "w")
	outangle.write("#time   Angle(Efield(t), avg_field)   Projection(Efield(t), avg_field)   Alignment(Efield(t), avg_field)\n")

	outprobe = open(os.path.join(outdir,"probe_info.dat"), "w")
	outprobe.write("#time     probe_coordinates\n")

	return out, outres, outangle, outprobe


def open_outputs_bond(outdir):
	outproj = open(os.path.join(outdir,"ElecField_proj_onto_bond.dat"),'w')
	outproj.write("""@    title "Efield_Projection"\n@    xaxis  label "Time (ps)"\n@    yaxis  label "MV/cm"\n""")
	outproj.write("#time             Magnitude       Efield_X       Efield_Y      Efield_Z        Direction\n")
	outproj.write("@type xy\n")

	outalig = open(os.path.join(outdir,"ElecField_alignment.dat"),'w')
	outalig.write("""@    title "Efield_Projection"\n@    xaxis  label "Time (ps)"\n@    yaxis  label "Alignment_percentage"\n""")
	outalig.write("#time             Angle           Alignment%\n")
	outalig.write("@type xy\n")

	outresbond = open(os.path.join(outdir,"Residue_alignment_to_bond.dat"),'w')
	outresbond.write("""@    title "Magnitude of Electric Field"\n@    xaxis  label "Residues"\n@    yaxis  label "MV/cm"\n""")
	outresbond.write("#time              Efproj_res     Std.Dev        AVG_align%     Std_align%\n")
	outresbond.write("@type xydy\n")

	outrbond = open(os.path.join(outdir,"bond_axis_info.dat"), "w")
	outrbond.write("#time       rbondvec_in_meters                                   rbond_magnitude             rbond_unit_vector\n")

	return outproj, outalig, outrbond, outresbond


##############################################################
# Formatting output lines
##############################################################

def fmt_efield_out_line(field_array, t=None, lastline=False):
    if not lastline:
        return f"{t:<12}{field_array[0]: 15.6f}{field_array[1]: 15.6f}{field_array[2]: 15.6f}{field_array[3]: 15.6f}\n"
    return f"{field_array[0]: 15.6f}{field_array[1]: 15.6f}{field_array[2]: 15.6f}{field_array[3]: 15.6f}\n"


def fmt_res_out_line(field_array):
	string = "{a:<12}{b: 15.6f}{c: 15.6f}{d: 15.6f}{e: 15.6f}\n".format(a=field_array[0], b=field_array[1], c=field_array[2], d=field_array[3],e=field_array[4])
	return string


def fmt_spatialdev_out_line(field_array, t=None, lastline=False):
    if not lastline:
        return f"{t:<12}{field_array[0]: 15.6f}{field_array[1]: 30.6f}{field_array[2]: 33.6f}\n"
    return f"{field_array[0]: 15.6f}{field_array[1]: 30.6f}{field_array[2]: 33.6f}\n"


def fmt_proj_out_line(field_array, t=None, lastline=False, optarr=None):
    if not lastline:
        return f"{t:<12}{field_array[0]: 15.6f}{field_array[1]: 15.6f}{field_array[2]: 15.6f}{field_array[3]: 15.6f}{optarr[0]: 15.6f}\n"
    return f"{field_array[0]: 15.6f}{field_array[1]: 15.6f}{field_array[2]: 15.6f}{field_array[3]: 15.6f}\n"


def fmt_align_out_line(field_array, lastline=False):
    if not lastline:
        return f"{field_array[0]:<12}{field_array[1]: 15.6f}{field_array[2]: 15.6f}\n"
    return f"{field_array[0]: 15.6f}{field_array[1]: 15.6f}\n"

def fmt_rbond_info(field_array):
    list1 = f"[{field_array[1][0]},{field_array[1][1]},{field_array[1][2]}]"
    list2 = f"[{field_array[2][0]},{field_array[2][1]},{field_array[2][2]}]"
    return f"{field_array[0]:<12}{list1:50s}{field_array[3]: 11.6f}                    {list2:<50s}\n"

def fmt_probe_position(time, array):
    return f"{str(time).ljust(10, ' ')}[{array[0]: 6.4f}, {array[1]: 6.4f}, {array[2]: 6.4f}]\n"
