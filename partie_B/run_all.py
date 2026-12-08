"""Relance toute la reproduction (étapes 1, 2, 3 et bonus) et régénère tableaux et figures dans results/.

Usage :
    python run_all.py              # tout (≈ 2 h 45 sur 32 cœurs logiques)
    python run_all.py --fast       # saute les deux calculs longs si leurs résultats existent déjà
    python run_all.py --only bonus # une seule étape : step1, step2, step3, bonus
"""
import argparse
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")

STEPS = {
    "step1": [("reproduce_zheng2017.py", "per_experiment_de_LDS.csv"), ("plot_figure10.py", None)],
    "step2": [("raw_de.py", None), ("identify_smoothing.py", None), ("question2.py", "q2_per_experiment.csv"), ("plot_question2.py", None)],
    "step3": [("extension3_loso.py", "ext3_loso_per_experiment.csv")],
    "bonus": [("bonus_eog_circularity.py", None), ("bonus_figures_9_12.py", None)],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true", help="ne pas recalculer ce qui existe déjà")
    ap.add_argument("--only", choices=list(STEPS))
    a = ap.parse_args()
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               PYTHONIOENCODING="utf-8")
    for step, scripts in STEPS.items():
        if a.only and step != a.only:
            continue
        for script, output in scripts:
            if a.fast and output and os.path.exists(os.path.join(RES, output)):
                print(f"[{step}] {script} : résultat déjà présent, sauté (--fast)")
                continue
            t = time.time()
            print(f"[{step}] {script} ...", flush=True)
            log = open(os.path.join(RES, f"log_{os.path.splitext(script)[0]}.txt"), "w", encoding="utf-8")
            r = subprocess.run([sys.executable, script], cwd=HERE, env=env, stdout=log, stderr=subprocess.STDOUT)
            print(f"    terminé en {time.time() - t:.0f} s (code {r.returncode})")
            if r.returncode:
                sys.exit(f"Échec de {script} : voir results/log_{os.path.splitext(script)[0]}.txt")


if __name__ == "__main__":
    os.makedirs(RES, exist_ok=True)
    main()
