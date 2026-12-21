from pathlib import Path
import os
import subprocess
import tempfile
import sys

ROOT = Path(__file__).resolve().parent
CODE = Path("submission/code/scripts")
FIGURE_JOBS = [
    Path("reproduce_main_figures.py"),
    CODE / "plot_si_s1.py",
    Path("make_rf_gp_paired_seed_metrics.py"),
    Path("make_model_downstream_12bar_datasetcolors.py"),
    CODE / "plot_final_si_s4.py",
    CODE / "plot_si_s5_s6.py",
    Path("make_prior_ablation_and_diversity_figures.py"),
    Path("make_diversity_all_variables.py"),
    CODE / "plot_aryl_weight_cd_raw.py",
    CODE / "plot_direct_ext_weight_cd_raw.py",
    CODE / "make_six_external_seed_paired_figure.py",
    CODE / "plot_si_s12.py",
]

if __name__ == "__main__":
    env = dict(os.environ, MPLBACKEND="Agg", PYTHONDONTWRITEBYTECODE="1")
    env.setdefault('MPLCONFIGDIR', str(Path(tempfile.gettempdir()) / 'mgea_reproduction_matplotlib'))
    for job in FIGURE_JOBS:
        subprocess.run([sys.executable, str(ROOT / job)], cwd=ROOT, env=env, check=True)
    print("Generated 17 data figures. The original Fig. 1 schematic is in paper_source/embedded_figures.")
