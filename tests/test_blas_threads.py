import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_app_limits_blas_to_one_thread(tmp_path):
    # Matrizes pequenas: várias threads do OpenBLAS disputam a CPU com o navegador
    # e deixam o treino ~3x mais lento. O app fixa uma thread antes de carregar o numpy.
    env = {k: v for k, v in os.environ.items() if k != "OPENBLAS_NUM_THREADS"}
    env["CARTPOLE_LAB_DATA_DIR"] = str(tmp_path)  # não ler a rede real do usuário
    code = "import backend.app, os; print(os.environ.get('OPENBLAS_NUM_THREADS'))"
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env,
                         capture_output=True, text=True, check=True)
    assert out.stdout.strip().splitlines()[-1] == "1"
