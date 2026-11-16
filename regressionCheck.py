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

# ==========================================
# DIRETÓRIOS E CONFIGURAÇÕES DE TESTE
# ==========================================
ORIGINAL_DIR = r"C:\tupa-main"
NEW_DIR = r"C:\tupaGit"

ITERATIONS = 1
VERSOES = ['original', 'new_numpy', 'new_cpp']
MAX_RAM_MB = 12000  
CPU_CORES = 12     

RUN_ID = datetime.now().strftime("%Y%m%d_%H%M%S")

TEST_CASES = [
    {
        "name": "GitHub_Base_NoSolvent",
        "top": r"benchmarkFiles\exemplos_git\inputs\227l.drude.full.psf",
        "traj": r"benchmarkFiles\exemplos_git\inputs\227l.drude.full.dcd",
        "config": r"benchmarkFiles\exemplos_git\inputs\config.conf",
        "outdir": r"benchmarkResults\git_nosolvent"
    },
    {
        "name": "GitHub_Base_WITH_Solvent",
        "top": r"benchmarkFiles\exemplos_git\inputs\227l.drude.full.psf",
        "traj": r"benchmarkFiles\exemplos_git\inputs\227l.drude.full.dcd",
        "config": r"benchmarkFiles\exemplos_git\inputs\config_solvent.conf",
        "outdir": r"benchmarkResults\git_solvent"
    },
    {
        "name": "6eqe",
        "top": r"benchmarkFiles\6eqe\6eqe_pet3.drude.psf",
        "traj": r"benchmarkFiles\6eqe\6eqe_pet3.drude.prod_pbc_center-002.dcd",
        "config": r"benchmarkFiles\6eqe\tupa_CO_pet3.dat",
        "outdir": r"benchmarkResults\6eqe"
    },
    {
        "name": "6eqe_noSolvent",
        "top": r"benchmarkFiles\6eqe\6eqe_pet3.drude.psf",
        "traj": r"benchmarkFiles\6eqe\6eqe_pet3.drude.prod_pbc_center-002.dcd",
        "config": r"benchmarkFiles\6eqe\tupa_CO_pet3_noSolvent.dat",
        "outdir": r"benchmarkResults\6eqe_nosolvent_out"
    }
]

def monitorar_recursos(pid, stop_event, data_cpu, data_mem, data_time):
    try:
        processo = psutil.Process(pid)
        start_time = time.time()
        while not stop_event.is_set():
            ram_usada = processo.memory_info().rss / (1024 * 1024)
            data_cpu.append(processo.cpu_percent(interval=0.1))
            data_mem.append(ram_usada)
            data_time.append(time.time() - start_time)
            
            if ram_usada > MAX_RAM_MB:
                processo.terminate()
                print(f"\n[FAIL] Process killed! RAM usage exceeded {MAX_RAM_MB} MB limit.")
                break
    except psutil.NoSuchProcess:
        pass

def extrair_numeros_do_arquivo(filepath):
    """
    Extrator blindado: Remove palavras, símbolos e formatações de texto.
    Extrai puramente os números reais presentes no arquivo de texto.
    """
    floats = []
    if not os.path.exists(filepath):
        return None
        
    with open(filepath, 'r') as f:
        for linha in f:
            # Ignora configurações internas do gerador de gráficos xmgrace
            if linha.startswith('@'):
                continue
            
            # Limpa colchetes, vírgulas e dois pontos
            linha_limpa = linha.replace('[', ' ').replace(']', ' ').replace(',', ' ').replace(':', ' ')
            
            for token in linha_limpa.split():
                try:
                    floats.append(float(token))
                except ValueError:
                    pass
    return np.array(floats)

def run_test(versao, caso, top_abs, traj_abs, config_abs, outdir_base):
    print(f"\n[{versao.upper()}] Case: {caso['name']}")

    unique_outdir = os.path.join(outdir_base, f"run_{RUN_ID}", versao)
    os.makedirs(unique_outdir, exist_ok=True)

    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(CPU_CORES)
    env["OPENBLAS_NUM_THREADS"] = str(CPU_CORES)
    env["MKL_NUM_THREADS"] = str(CPU_CORES)
    env["NUMEXPR_NUM_THREADS"] = str(CPU_CORES)
    env["OMP_WAIT_POLICY"] = "PASSIVE" 

    # Roteamento Inteligente: TUPÃ Original vs Novo
    if versao == 'original':
        script_path = os.path.join(ORIGINAL_DIR, "TUPA.py")
        cmd = [sys.executable, script_path, "-top", top_abs, "-traj", traj_abs, "-config", config_abs, "-outdir", unique_outdir]
        cwd = ORIGINAL_DIR
    else:
        # Versões Novas (new_numpy ou new_cpp)
        engine = versao.split('_')[1]
        script_path = os.path.join(NEW_DIR, "TUPA.py")
        cmd = [sys.executable, script_path, "-top", top_abs, "-traj", traj_abs, "-config", config_abs, "-outdir", unique_outdir, "--engine", engine, "--dev"]
        cwd = NEW_DIR

    tempos = {"t_inicializacao": [], "t_mdanalysis_load": [], "t_math_core": [], "t_aggregation": [], "t_io_disk": []}
    cpu_data, mem_data, time_data = [], [], []

    processo = subprocess.Popen(cmd, env=env, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    
    stop_event = threading.Event()
    monitor_thread = threading.Thread(target=monitorar_recursos, args=(processo.pid, stop_event, cpu_data, mem_data, time_data))
    monitor_thread.start()

    out, erro = processo.communicate()
    stop_event.set()

    if processo.returncode != 0:
        print(f"Error ({versao}):\n{erro}")
        return None, None

    # O TUPA original não emite __PROFILER_DATA__, então só os novos terão tempos preenchidos
    if versao != 'original':
        tag_encontrada = False
        for linha in out.split('\n'):
            if "__PROFILER_DATA__:" in linha:
                tag_encontrada = True
                dados = json.loads(linha.split("__PROFILER_DATA__:")[1])
                for k in tempos.keys():
                    tempos[k].append(dados[k])
        
        if not tag_encontrada:
            print("\n[ALERTA TUPÃ] O Profiler não retornou dados.")

    medias = {k: np.mean(v) if len(v) > 0 else 0.0 for k, v in tempos.items()}
    return medias, (time_data, cpu_data, mem_data)


def validar_arquivos(versao_teste, outdir_base):
    """Compara todos os arquivos .dat gerados pelo TUPA original contra a versão atual."""
    dir_original = os.path.join(outdir_base, f"run_{RUN_ID}", "original")
    dir_teste = os.path.join(outdir_base, f"run_{RUN_ID}", versao_teste)
    
    if not os.path.exists(dir_original):
        print("  └─[SKIP] Execução original ausente para comparação.")
        return False
        
    arquivos_dat = [f for f in os.listdir(dir_original) if f.endswith('.dat')]
    
    if not arquivos_dat:
        print("  └─[SKIP] Nenhum arquivo .dat encontrado na pasta original.")
        return False

    print(f"\n  [VALIDAÇÃO COMPLETA] ORIGINAL vs {versao_teste.upper()}:")
    all_passed = True
    
    for arq in arquivos_dat:
        file_original = os.path.join(dir_original, arq)
        file_teste = os.path.join(dir_teste, arq)
        
        if not os.path.exists(file_teste):
            print(f"    ├─[FAIL] {arq}: Arquivo não foi gerado pela versão {versao_teste}!")
            all_passed = False
            continue
            
        num_orig = extrair_numeros_do_arquivo(file_original)
        num_teste = extrair_numeros_do_arquivo(file_teste)
        
        if num_orig is None or num_teste is None:
            continue
            
        if len(num_orig) != len(num_teste):
            print(f"    ├─[FAIL] {arq}: Diferença estrutural! ({len(num_orig)} números originais vs {len(num_teste)} novos)")
            all_passed = False
            continue
            
        diff = np.abs(num_orig - num_teste)
        max_diff = np.max(diff) if len(diff) > 0 else 0.0
        
        if max_diff <= 1e-3:
            print(f"    ├─[PASS] {arq} (Diff máx: {max_diff:.2e})")
        else:
            print(f"    ├─[FAIL] {arq} (Diff máx: {max_diff:.2e} ultrapassa tolerância de 1e-3)")
            all_passed = False
            
    return all_passed

if __name__ == '__main__':
    # Resolve os caminhos base
    BASE_CWD = os.getcwd()

    for caso in TEST_CASES:
        print(f"\n{'='*70}\nRUNNING TEST CASE: {caso['name']}\n{'='*70}")
        
        # Garante caminhos absolutos, independente da pasta original ou nova
        top_abs = os.path.abspath(os.path.join(BASE_CWD, caso['top']))
        traj_abs = os.path.abspath(os.path.join(BASE_CWD, caso['traj']))
        config_abs = os.path.abspath(os.path.join(BASE_CWD, caso['config']))
        outdir_base = os.path.abspath(os.path.join(BASE_CWD, caso['outdir']))
        
        resultados = {}
        graficos = {}
        sucesso_total = True
        
        # Executa as 3 versões em sequência (Original, NumPy, C++)
        for versao in VERSOES:
            medias, grafico_dados = run_test(versao, caso, top_abs, traj_abs, config_abs, outdir_base)
            if medias is not None:
                resultados[versao] = medias
                graficos[versao] = grafico_dados

        # Realiza a validação completa de todos os arquivos
        if 'original' in resultados:
            if 'new_numpy' in resultados:
                pass_numpy = validar_arquivos('new_numpy', outdir_base)
                if not pass_numpy: sucesso_total = False
                
            if 'new_cpp' in resultados:
                pass_cpp = validar_arquivos('new_cpp', outdir_base)
                if not pass_cpp: sucesso_total = False
                
        # Interrompe o benchmark se houver falha
        if not sucesso_total:
            print(f"\n[!!!] ATENÇÃO: Falha de regressão detectada no teste '{caso['name']}'.")
            print("[!!!] Interrompendo a suíte de testes conforme protocolo de segurança.")
            break

        # Gera o relatório de desempenho e os gráficos
        print("\n--- PERFORMANCE REPORT (New Versions Only) ---")
        for versao, m in resultados.items():
            if versao == 'original': continue
            print(f"\nEngine: {versao.upper()}")
            print(f"  ├─ Python Init       : {m['t_inicializacao']:.4f} s")
            print(f"  ├─ MDAnalysis (I/O)  : {m['t_mdanalysis_load']:.4f} s")
            print(f"  ├─ Math Core         : {m['t_math_core']:.4f} s")
            print(f"  ├─ Aggregation       : {m['t_aggregation']:.4f} s")
            print(f"  └─ Disk Write        : {m['t_io_disk']:.4f} s")

        plt.figure(figsize=(10, 5))
        for versao in resultados.keys():
            # Tupa original não tem dados de CPU úteis pro gráfico pq não tem dev profile ativo
            if versao == 'original': continue 
            t_data, c_data, _ = graficos[versao]
            if len(t_data) > 0:
                plt.plot(t_data, c_data, label=f'CPU Usage - {versao.upper()}')
        
        plt.title(f'Hardware Usage Profile - {caso["name"]}')
        plt.xlabel('Time (seconds)')
        plt.ylabel('CPU Usage (%)')
        plt.legend()
        plt.grid(True)
        img_name = f'profile_{caso["name"]}.png'
        plt.savefig(img_name)
        print(f"\n>>> Profile chart saved as '{img_name}'")