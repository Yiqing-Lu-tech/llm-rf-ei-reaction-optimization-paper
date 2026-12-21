from __future__ import annotations

import subprocess
import sys
import os
from pathlib import Path


os.environ.setdefault("MPLBACKEND", "Agg")


ROOT = Path(__file__).resolve().parent
SCRIPTS = ROOT / "submission" / "code" / "scripts"


def run_script(name: str) -> None:
    path = SCRIPTS / name
    print(f"[run] {path.relative_to(ROOT)}")
    subprocess.run([sys.executable, str(path)], cwd=ROOT, check=True)


def run_gp_figure() -> None:
    sys.path.insert(0, str(SCRIPTS))
    import build_supplement_artifacts as supplement

    supplement.setup_style()
    supplement.figure_rf_vs_gp()
    print("[run] Figure 3 RF/GP trajectory function")


if __name__ == "__main__":
    run_script("make_search_random_3x3_uniform_fonts.py")
    run_gp_figure()
    run_script("plot_six_panel_uniform_fonts.py")
    run_script("make_compact_optimization_figure.py")
    run_script("make_six_external_validation_figure.py")
    print("[done] Coded main figures regenerated. Figure 1 is the embedded raster.")
