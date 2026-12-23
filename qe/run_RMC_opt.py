#partition=main
#nprocshared=32
#mem=4000MB

import argparse
import os
import re
import sys
import pathlib
import pickle

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))
from qe import sanitize, folder_exist, update_db

import numpy as np
from ase.optimize import GPMin, BFGS
import ase.db as db
from ase.calculators.mixing import SumCalculator
from ase.parallel import parprint, world, barrier
from ase import Atoms
from ase.calculators.espresso import Espresso, EspressoProfile
from ase.io import read, write
from ase.io.espresso import write_espresso_in, read_espresso_out
from ase.optimize import LBFGS
#from dftd4.ase import DFTD4


def optimiser_observer(atoms: Atoms, db_dir: str, db_id: int, goals: list[float]) -> None:
    global next_goal
    if next_goal != goals[0] and max([np.linalg.norm(force) for force in atoms.get_forces()]):
        next_goal = [goal for goal in goals if goal < next_goal][-1]
        if world.rank == 0: update_db(db_dir, dict(id=db_id, atoms=atoms.copy(), relaxed=True, vibration=False, vib_en=False))


def main(db_id: int, db_dir: str, fmax: float = 0.3, restart: bool = False):

    # read from  database
    if not os.path.basename(db_dir) in os.listdir(db_path if len(db_path := os.path.dirname(db_dir))>0 else '.'): raise FileNotFoundError("Can't find database")
    with db.connect(db_dir) as db_obj:
        row = db_obj.get(selection=f'id={db_id}')
        atoms: Atoms = row.toatoms()
        functional = row.get('xc')
        structure_str = row.get('structure_str')
        adsorbate_str = row.get('adsorbate_str')
        dftd4_bool = row.get('dftd4')
        dft_calc_pickle = eval(row.data.get('dft_calc_pickle'))
        # pickle lets you retrieve python dicts into files and vice-versa
        # as a file, it can be stored in the db too
        initial_fmax = row.get('fmax')

    parprint(f'outstd of opt calculation for db entry {db_id} with structure: {structure_str}, adsorbate: {adsorbate_str} and functional: {functional}')

    functional_folder = sanitize(functional) + ('_D4' if dftd4_bool else '')
    if world.rank == 0: folder_exist(functional_folder)

    dft_calc_dict = pickle.loads(dft_calc_pickle)

    dft_calc_dict['txt'] = f'{functional_folder}/opt_id{db_id}_{structure_str}_{adsorbate_str}.txt'




    #if dftd4_bool: calc = SumCalculator([DFTD4(method=functional), GPAW(**dft_calc_dict)])
    #else: calc = GPAW(**dft_calc_dict)
    #atoms.calc = calc


    # test data
    # atoms = read("/home/lanna/PycharmProjects/DFT_U_test_calculations/benz.xyz")

#TODO: write a function to parse this automatically from the pseudos.json
    all_pseudopotentials = {
        'Ac': "Ac.us.z_11.ld1.psl.v1.0.0-high.upf",
        'Al': "Al.pbe-n-kjpaw_psl.1.0.0.UPF",
        'Am': "Am.paw.z_17.ld1.uni-marburg.v0.upf",
        'Ar': "Ar_ONCV_PBE-1.1.oncvpsp.upf",
        'As': "As.pbe-n-rrkjus_psl.0.2.UPF",
        'At': "At.us.z_17.ld1.psl.v1.0.0-high.upf",
        'Au': "Au_ONCV_PBE-1.0.oncvpsp.upf",
        'B': "b_pbe_v1.4.uspp.F.UPF",
        'Ba': "Ba.pbe-spn-kjpaw_psl.1.0.0.UPF",
        'Be': "be_pbe_v1.4.uspp.F.UPF",
        'Bi': "Bi_pbe_v1.uspp.F.UPF",
        'Bk': "Bk.paw.z_19.ld1.uni-marburg.v0.upf",
        'Br': "br_pbe_v1.4.uspp.F.UPF",
        'C': 'C.pbe-n-kjpaw_psl.1.0.0.UPF',
        'Ca': "Ca_pbe_v1.uspp.F.UPF",
        'Cd': "Cd.pbe-dn-rrkjus_psl.0.3.1.UPF",
        'Ce': "Ce.paw.z_12.atompaw.wentzcovitch.v1.2.upf",
        'Cf': "Cf.paw.z_20.ld1.uni-marburg.v0.upf",
        'Cl': "cl_pbe_v1.4.uspp.F.UPF",
        'Cm': "Cm.paw.z_18.ld1.uni-marburg.v0.upf",
        'Co': "Co_pbe_v1.2.uspp.F.UPF",
        'Cr': "cr_pbe_v1.5.uspp.F.UPF",
        'Cs': "Cs_pbe_v1.uspp.F.UPF",
        'Cu': "Cu.paw.z_11.ld1.psl.v1.0.0-low.upf",
        'Dy': "Dy.paw.z_20.atompaw.wentzcovitch.v1.2.upf",
        'Er': "Er.paw.z_22.atompaw.wentzcovitch.v1.2.upf",
        'Es': "Es.paw.z_21.ld1.uni-marburg.v0.upf",
        'Eu': "Eu.paw.z_17.atompaw.wentzcovitch.v1.2.upf",
        'F': "f_pbe_v1.4.uspp.F.UPF",
        'Fe': "Fe.pbe-spn-kjpaw_psl.0.2.1.UPF",
        'Fm': "Fm.paw.z_22.ld1.uni-marburg.v0.upf",
        'Fr': "Fr.paw.z_19.ld1.psl.v1.0.0-high.upf",
        'Ga': "Ga.pbe-dn-kjpaw_psl.1.0.0.UPF",
        'Gd': "Gd.paw.z_18.atompaw.wentzcovitch.v1.2.upf",
        'Ge': "ge_pbe_v1.4.uspp.F.UPF",
        'H': 'H.pbe-rrkjus_psl.1.0.0.UPF',
        'He': "He_ONCV_PBE-1.0.oncvpsp.upf",
        'Hf': "Hf-sp.oncvpsp.upf",
        'Hg': "Hg_ONCV_PBE-1.0.oncvpsp.upf",
        'Ho': "Ho.paw.z_21.atompaw.wentzcovitch.v1.2.upf",
        'I': "I.pbe-n-kjpaw_psl.0.2.UPF",
        'In': "In.pbe-dn-rrkjus_psl.0.2.2.UPF",
        'Ir': "Ir_pbe_v1.2.uspp.F.UPF",
        'K': "K.pbe-spn-kjpaw_psl.1.0.0.UPF",
        'Kr': "Kr_ONCV_PBE-1.0.oncvpsp.upf",
        'La': "La.paw.z_11.atompaw.wentzcovitch.v1.2.upf",
        'Li': "li_pbe_v1.4.uspp.F.UPF",
        'Lr': "Lr.paw.z_25.ld1.uni-marburg.v0.upf",
        'Lu': "Lu.paw.z_25.atompaw.wentzcovitch.v1.2.upf",
        'Md': "Md.paw.z_23.ld1.uni-marburg.v0.upf",
        'Mn': "mn_pbe_v1.5.uspp.F.UPF",
        'Mo': "Mo_ONCV_PBE-1.0.oncvpsp.upf",
        'N': 'N.pbe-n-radius_5.UPF',
        'Na': "na_pbe_v1.5.uspp.F.UPF",
        'Nb': "Nb.pbe-spn-kjpaw_psl.0.3.0.UPF",
        'Nd': "Nd.paw.z_14.atompaw.wentzcovitch.v1.2.upf",
        'Ne': "Ne_ONCV_PBE-1.0.oncvpsp.upf",
        'Ni': "ni_pbe_v1.4.uspp.F.UPF",
        'No': "No.paw.z_24.ld1.uni-marburg.v0.upf",
        'Np': "Np.paw.z_15.ld1.uni-marburg.v0.upf",
        'O': "O.pbe-n-kjpaw_psl.0.1.UPF",
        'Os': "Os_pbe_v1.2.uspp.F.UPF",
        'P': "P.pbe-n-rrkjus_psl.1.0.0.UPF",
        'Pa': "Pa.paw.z_13.ld1.uni-marburg.v0.upf",
        'Pb': "Pb.pbe-dn-kjpaw_psl.0.2.2.UPF",
        'Pd': "Pd_ONCV_PBE-1.0.oncvpsp.upf",
        'Pm': "Pm.paw.z_15.atompaw.wentzcovitch.v1.2.upf",
        'Po': "Po.pbe-dn-rrkjus_psl.1.0.0.UPF",
        'Pr': "Pr.paw.z_13.atompaw.wentzcovitch.v1.2.upf",
        'Pt': "pt_pbe_v1.4.uspp.F.UPF",
        'Pu': "Pu.paw.z_16.ld1.uni-marburg.v0.upf",
        'Ra': "Ra.paw.z_20.ld1.psl.v1.0.0-high.upf",
        'Rb': "Rb_ONCV_PBE-1.0.oncvpsp.upf",
        'Re': "Re_pbe_v1.2.uspp.F.UPF",
        'Rh': "Rh_ONCV_PBE-1.0.oncvpsp.upf",
        'Rn': "Rn.pbe-dn-kjpaw_psl.1.0.0.UPF",
        'Ru': "Ru_ONCV_PBE-1.0.oncvpsp.upf",
        'S': "s_pbe_v1.4.uspp.F.UPF",
        'Sb': "sb_pbe_v1.4.uspp.F.UPF",
        'Sc': "Sc_ONCV_PBE-1.0.oncvpsp.upf",
        'Se': "Se_pbe_v1.uspp.F.UPF",
        'Si': "Si.pbe-n-rrkjus_psl.1.0.0.UPF",
        'Sm': "Sm.paw.z_16.atompaw.wentzcovitch.v1.2.upf",
        'Sn': "Sn_pbe_v1.uspp.F.UPF",
        'Sr': "Sr_pbe_v1.uspp.F.UPF",
        'Ta': "Ta_pbe_v1.uspp.F.UPF",
        'Tb': "Tb.paw.z_19.atompaw.wentzcovitch.v1.2.upf",
        'Tc': "Tc_ONCV_PBE-1.0.oncvpsp.upf",
        'Te': "Te_pbe_v1.uspp.F.UPF",
        'Th': "Th.paw.z_12.ld1.uni-marburg.v0.upf",
        'Ti': "ti_pbe_v1.4.uspp.F.UPF",
        'Tl': "Tl_pbe_v1.2.uspp.F.UPF",
        'Tm': "Tm.paw.z_23.atompaw.wentzcovitch.v1.2.upf",
        'U': "U.paw.z_14.ld1.uni-marburg.v0.upf",
        'V': "v_pbe_v1.4.uspp.F.UPF",
        'W': "W_pbe_v1.2.uspp.F.UPF",
        'Xe': "Xe_ONCV_PBE-1.1.oncvpsp.upf",
        'Y': "Y_pbe_v1.uspp.F.UPF",
        'Yb': "Yb.paw.z_24.atompaw.wentzcovitch.v1.2.upf",
        'Zn': "Zn_pbe_v1.uspp.F.UPF",
        'Zr': "Zr_pbe_v1.uspp.F.UPF"
    }

    pseudopotentials = {}
    for el in set(atoms.get_chemical_symbols()):
        if el not in all_pseudopotentials:
            print("Missing pseudopotentials for el:", el)
        else:
            pseudopotentials[el] = all_pseudopotentials[el]

    # Optionally create profile to override paths in ASE configuration:
    profile = EspressoProfile(
        command='mpirun -np 4 /home/lanna/qe-7.4.1/bin/pw.x', pseudo_dir='/home/lanna/SSSP_1.3.0_PBE_efficiency/'
    )
    input_data = {
        'calculation': 'scf',
        'restart_mode': 'from_scratch',
        'outdir': './out',
        'tprnfor': True,
        'etot_conv_thr': 1e-4,
        'forc_conv_thr': 1e-3,
        'verbosity': 'high',
        'ecutwfc': 60,
        'ecutrho': 480,
        'occupations': 'smearing',
        'degauss': 0.02,
        'smearing': 'mv',
        'nspin': 2,
        'starting_magnetization(1)': 0.5,
        'conv_thr': 1e-10,
        'electron_maxstep': 100,
        'mixing_beta': 0.4,
        'ion_dynamics': 'bfgs',
        'ion_positions': 'default',
    }  # This flat dictionary will be converted to a nested dictionary where, for example, "calculation" will be put into the "control" section
    # 'verbosity': 'high' - not always needed, but needed for Hubbard hp.x calculations, and for some post-processing
    # dynamics, positions and maxstep will only be used for relax calculations
    # for relax, remember to add nstep=1000 so the calculation has enough to go until convergency
    atoms.get_chemical_symbols()
    calc = Espresso(profile=profile, input_data=input_data, kpts=None, pseudopotentials=pseudopotentials)


    atoms.calc = calc
    energy = atoms.get_potential_energy()
    print(energy)






    if isinstance(fmax, float) or isinstance(fmax, int): fmax = [fmax]
    fmax = sorted(fmax)

    if len(fmax) > 1:
        global next_goal
        if initial_fmax:
            goals = [goal for goal in fmax if goal < initial_fmax and not restart]
        else: goals = fmax
        next_goal = fmax[-1]
    else: goals = fmax

    # define optimizer
    #dyn = GPMin(atoms, trajectory=None)
    dyn = BFGS(atoms, trajectory=None)
    if len(fmax) > 1: dyn.attach(optimiser_observer,
                                 atoms=atoms,
                                 db_dir=db_dir,
                                 db_id=db_id,
                                 goals=goals
                                 )
    barrier()
    # run relaxation to a maximum force of 0.03 eV / Angstroms
    dyn.run(fmax=goals[0])
    if world.rank == 0: update_db(db_dir, dict(id=db_id, atoms=atoms, relaxed=True, vibration=False, vib_en=False))

#    for i, fm in enumerate(fmax):
#        if initial_fmax is not None and initial_fmax < fm and initial_fmax != 0: continue
#        parprint(f'Starting {i+1} opt calculations with fmax={fm}')
#        dft_calc_dict['txt'] = f'{functional_folder}/opt_id{db_id}_{structure_str}_{adsorbate_str}_{fm}fm.txt'
#        if dftd4_bool: calc = SumCalculator([DFTD4(method=functional), GPAW(**dft_calc_dict)])
#        else: calc = GPAW(**pickle.loads(dft_calc_pickle))
#        atoms.set_calculator(calc)
#        barrier()
        # define optimizer
#        dyn = GPMin(atoms, trajectory=None)
        # run relaxation to a maximum force of 0.03 eV / Angstroms
#        dyn.run(fmax=fm)
#        if world.rank == 0: update_db(db_dir, dict(id=db_id, atoms=atoms, relaxed=True, vibration=False, vib_en=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('data_base_id',type=int)
    parser.add_argument('database', help='directory to the database.')
    parser.add_argument('--fmax', '-fm', default=0.3, type=float, nargs='+', help='state the fmax to use and if multiple runs the optimisation sequentially for each maximum force.')
    parser.add_argument('--restart', '-R', action='store_true', default=False)
    args = parser.parse_args()

    # this is for testing all structures in db
    # for i in range (1, 21):
    #     try:
    #         main(i, args.database, fmax=args.fmax, restart=args.restart)
    #     except Exception as e:
    #         print(f"id {i} failed: {e}")

    main(args.data_base_id, args.database, fmax=args.fmax, restart=args.restart)
