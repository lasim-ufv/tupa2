import subprocess
import json
import time
import threading
import psutil
import numpy as np
import matplotlib.pyplot as plt
import os
import sys
from datetime import datetime

# Test configurations
ITERATIONS = 1
ENGINES = ['cpp', 'numpy']
MAX_RAM_MB = 12000  # Kill switch if process exceeds 4GB RAM
CPU_CORES = 12     # Thread limit for underlying math libraries

RUN_ID = datetime.now().strftime("%Y%m%d_%H%M%S")

# Define the cases you want to test here
TEST_CASES = [
    {
        "name": "GitHub_Base_NoSolvent",
        "top": "benchmarkFiles/exemplos_git/inputs/227l.drude.full.psf",
        "traj": "benchmarkFiles/exemplos_git/inputs/227l.drude.full.dcd",
        "config": "benchmarkFiles/exemplos_git/inputs/config.conf",
        "outdir": "benchmarkResults/git_nosolvent"
    },
    {
        "name": "GitHub_Base_WITH_Solvent",
        "top": "benchmarkFiles/exemplos_git/inputs/227l.drude.full.psf",
        "traj": "benchmarkFiles/exemplos_git/inputs/227l.drude.full.dcd",
        "config": "benchmarkFiles/exemplos_git/inputs/config_solvent.conf",
        "outdir": "benchmarkResults/git_solvent"
    },
    {
        "name": "6eqe",
        "top": "benchmarkFiles/6eqe/6eqe_pet3.drude.psf",
        "traj": "benchmarkFiles/6eqe/6eqe_pet3.drude.prod_pbc_center-002.dcd",
        "config": "benchmarkFiles/6eqe/tupa_CO_pet3.dat",
        "outdir": "benchmarkResults/6eqe"
    },
    {
        "name": "6eqe_noSolvent",
        "top": "benchmarkFiles/6eqe/6eqe_pet3.drude.psf",
        "traj": "benchmarkFiles/6eqe/6eqe_pet3.drude.prod_pbc_center-002.dcd",
        "config": "benchmarkFiles/6eqe/tupa_CO_pet3_noSolvent.dat",
        "outdir": "benchmarkResults/6eqe"
    },
    # Add your lab tests here following the same dictionary structure
    # { "name": "Lab_6eqe", "top": "...", "traj": "...", "config": "...", "outdir": "..." }
]

def monitorar_recursos(pid, stop_event, data_cpu, data_mem, data_time):
    """Thread that collects CPU and RAM usage and acts as a kill switch"""
    try:
        processo = psutil.Process(pid)
        start_time = time.time()
        while not stop_event.is_set():
            ram_usada = processo.memory_info().rss / (1024 * 1024)
            data_cpu.append(processo.cpu_percent(interval=0.1))
            data_mem.append(ram_usada) # MB
            data_time.append(time.time() - start_time)
            
            # OOM Kill Switch
            if ram_usada > MAX_RAM_MB:
                processo.terminate()
                print(f"\n[FAIL] Process killed! RAM usage exceeded {MAX_RAM_MB} MB limit.")
                break
    except psutil.NoSuchProcess:
        pass

def run_test(engine, test_case):
    print(f"\n[{engine.upper()}] Case: {test_case['name']} ({ITERATIONS} iterations)")

    unique_outdir = os.path.join(test_case['outdir'], f"run_{RUN_ID}", engine)
    os.makedirs(unique_outdir, exist_ok=True)

    cmd = [
        sys.executable, "TUPA.py",
        "-top", test_case['top'],
        "-traj", test_case['traj'],
        "-config", test_case['config'],
        "-outdir", unique_outdir,
        "--engine", engine,
        "--profile"
    ]

    # Limit underlying C libraries (OpenBLAS, MKL) threads
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(CPU_CORES)
    env["OPENBLAS_NUM_THREADS"] = str(CPU_CORES)
    env["MKL_NUM_THREADS"] = str(CPU_CORES)
    env["NUMEXPR_NUM_THREADS"] = str(CPU_CORES)

    tempos = {"t_inicializacao": [], "t_mdanalysis_load": [], "t_math_core": [], "t_aggregation": [], "t_io_disk": []}
    cpu_data, mem_data, time_data = [], [], []

    for i in range(ITERATIONS):
        processo = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        
        stop_event = threading.Event()
        if i == ITERATIONS - 1: # Profiling only in the last iteration
            monitor_thread = threading.Thread(target=monitorar_recursos, args=(processo.pid, stop_event, cpu_data, mem_data, time_data))
            monitor_thread.start()

        out, erro = processo.communicate()
        stop_event.set()

        if processo.returncode != 0:
            print(f"Error ({engine}):\n{erro}")
            return None, None

        # Extrai o JSON impresso pelo TUPA.py
        tag_encontrada = False
        for linha in out.split('\n'):
            if "__PROFILER_DATA__:" in linha:
                tag_encontrada = True
                dados = json.loads(linha.split("__PROFILER_DATA__:")[1])
                for k in tempos.keys():
                    tempos[k].append(dados[k])

        if not tag_encontrada:
            print("\n[ALERTA TUPÃ] O Profiler didn't return. Flushed lines:")
            print("\n".join(out.split('\n')[-15:]))

        """
        # Save numpy run as the baseline for math comparison
        target_file = os.path.join(test_case['outdir'], "ElecField.dat")
        if engine == 'numpy' and i == 0 and os.path.exists(target_file):
            os.rename(target_file, target_file + ".base")"""

    medias = {k: np.mean(v) for k, v in tempos.items()}
    return medias, (time_data, cpu_data, mem_data)

def validar_resultados(test_case):
    """Compara os resultados e exibe a diferença máxima"""
    #target_file = os.path.join(test_case['outdir'], "ElecField.dat")
    base_file = os.path.join(test_case['outdir'], f"run_{RUN_ID}", "numpy", "ElecField.dat")
    teste_file = os.path.join(test_case['outdir'], f"run_{RUN_ID}", "cpp", "ElecField.dat")

    try:
        base = np.loadtxt(base_file, comments=("#", "@", "!"))
        teste = np.loadtxt(teste_file, comments=("#", "@", "!"))
        
        diff = np.abs(base - teste)
        max_diff = np.max(diff)
        
        if np.allclose(base, teste, atol=1e-5):
            print(f"  └─[PASS] A matemática confere! (Diferença máx: {max_diff:.2e})")
        else:
            print(f"  └─[FAIL] Divergência na matriz {test_case['name']}! Diferença máx: {max_diff:.2e}")
            
    except Exception as e:
        print(f"  └─[SKIP] Falha ao tentar comparar {test_case['name']}: {e}")

if __name__ == '__main__':
    for caso in TEST_CASES:
        resultados = {}
        graficos = {}
        print(f"\n{'='*60}\nRUNNING TEST CASE: {caso['name']}\n{'='*60}")
        
        for eng in ENGINES:
            medias, grafico_dados = run_test(eng, caso)
            if medias:
                resultados[eng] = medias
                graficos[eng] = grafico_dados

        if 'cpp' in resultados and 'numpy' in resultados:
            validar_resultados(caso)

        print("\n--- PERFORMANCE REPORT ---")
        for eng, m in resultados.items():
            print(f"\nEngine: {eng.upper()}")
            print(f"  ├─ Python Init       : {m['t_inicializacao']:.4f} s")
            print(f"  ├─ MDAnalysis (I/O)  : {m['t_mdanalysis_load']:.4f} s")
            print(f"  ├─ Math Core         : {m['t_math_core']:.4f} s")
            print(f"  ├─ Aggregation         : {m['t_aggregation']:.4f} s")
            print(f"  └─ Disk Write        : {m['t_io_disk']:.4f} s")

        plt.figure(figsize=(10, 5))
        for eng in resultados.keys():
            t_data, c_data, _ = graficos[eng]
            if len(t_data) > 0:
                plt.plot(t_data, c_data, label=f'CPU Usage - {eng.upper()}')
        
        plt.title(f'Hardware Usage Profile - {caso["name"]}')
        plt.xlabel('Time (seconds)')
        plt.ylabel('CPU Usage (%)')
        plt.legend()
        plt.grid(True)
        img_name = f'profile_{caso["name"]}.png'
        plt.savefig(img_name)
        print(f"\n>>> Profile chart saved as '{img_name}'")