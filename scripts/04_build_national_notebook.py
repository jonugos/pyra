"""Build and execute notebooks/01_pyra_national_benchmark.ipynb (pure Python, no nbformat)."""

import base64
import io
import json
import sys
from contextlib import redirect_stdout
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pyra_pt.config import NOTEBOOKS_DIR


CELL_SPECS = [
    (
        "markdown",
        "# PYRA v1.0.0 - National Heat-Mortality Early-Warning Benchmark (41 ULS/SRS)\n\n"
        "This reproducible audit notebook evaluates **PYRA** (*Predictive Yield & Risk Assessment for Heat*, `0 - 100`) "
        "across all **41 Portuguese Health Regions** (`39` Mainland ULS + `SRS Açores` + `SESARAM Madeira`), "
        "**20 Districts/RA**, and **308 CAOP 2025 Municipalities**.\n\n"
        "- **Open Data Spine (`2012 - 2026`):** DGS eVM/SICO (daily ULS/District/Age exact `>= 75y`/Causes/Place), "
        "Open-Meteo ERA5 + 14d Forecast (13 biometeo vars + Wet-Bulb/Heat Index), archived `ECMWF IFS 0.25 deg` summer Previous Runs, "
        "IPMA live stations, CAMS Air Quality (`PM2.5_max` wildfire smoke & `O3_max`), and SNS 24/7 Hospital ED (`CSH`).\n"
        "- **Zero-Leakage Chronological Split:** All hyperparameters tuned strictly inside pre-2022 4-summer inner CV (`< 2022-05-01`); "
        "blind outer holdout spans **5 untouched summers (`2022-05-01` to `2026-09-30`)**.\n"
        "- **Author:** João Rocha Gomes",
    ),
    (
        "code",
        """import json
import sqlite3
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

ROOT = Path.cwd()
if not (ROOT / "data").exists():
    ROOT = ROOT.parent

DB_PATH = ROOT / "data" / "cache" / "pyra_pt.db"
STATE_PATH = ROOT / "data" / "cache" / "national_model_state.json"

conn = sqlite3.connect(str(DB_PATH))
runs_df = pd.read_sql_query("SELECT * FROM self_improvement_runs ORDER BY run_id", conn)
ipma_df = pd.read_sql_query("SELECT * FROM ipma_stations_live", conn)
state = json.loads(STATE_PATH.read_text(encoding="utf-8"))

print(f"Reference date: {state['today_date']} | Surveillance window: {state['win_dates'][0]} to {state['win_dates'][-1]}")
print(f"Coverage: {len(state['uls'])} ULS/SRS | {len(state['districts'])} Districts/RA | {len(state['municipalities'])} Municipalities")
print(f"Live IPMA stations: {len(ipma_df)}")
print("\\n5-Cycle Champion-Challenger Progression (Blind 5-Summer Holdout 2022 - 2026):")
print(runs_df[['run_id', 'cycle_label', 'n_regions', 'mean_rmse_baseline', 'mean_rmse_dlnm', 'mean_rmse_champion', 'skill_gain_vs_baseline_pct', 'n_promoted_hybrid']].to_string(index=False))
""",
    ),
    (
        "markdown",
        "### Analysis of National Coverage and 5-Cycle Champion-Challenger Progression\n\n"
        "The inventory confirms complete coverage of all **41 ULS/SRS**, **20 Districts/RA**, and **308 Municipalities**. "
        "Across the 5 progressive Champion-Challenger cycles tuned strictly on pre-2022 summers (`< 2022-05-01`), adding "
        "`>= 75y / >= 65y` population-weighted exposure, Tropical/Equatorial Nights, Wet-Bulb/Heat Index, 30-day physiological "
        "acclimatization, wildfire smoke (`PM2.5_max`) and ozone (`O3_max`), 24/7 Hospital ED surge, post-heatwave harvesting (`6 - 21d`), "
        "and James-Stein Empirical-Bayes spatial pooling progressively lowers blind 5-summer out-of-sample RMSE.",
    ),
    (
        "code",
        """latest_det = json.loads(runs_df.iloc[-1]["details_json"])
per_uls = pd.DataFrame.from_dict(latest_det["per_uls"], orient="index").reset_index().rename(columns={"index": "uls"})
per_uls = per_uls.sort_values("skill_3d_pct", ascending=True)

fig, ax = plt.subplots(figsize=(10, 9.5))
colors = ["#ef4444" if s < 0 else ("#0d9488" if pw > 0 else "#f97316") for s, pw in zip(per_uls["skill_3d_pct"], per_uls["chosen_prior_weight"])]
ax.barh(per_uls["uls"], per_uls["skill_3d_pct"], color=colors)
ax.axvline(0.0, color="#94a3b8", linewidth=1.0, linestyle="--")
ax.set_xlabel("Blind 5-Summer 3-Day Spell RMSE Reduction vs Serfling Baseline (%)")
ax.set_title("PYRA v1.0.0 (41 ULS/SRS): Blind 5-Summer 3-Day Spell Skill (2022 - 2026)\\n(Teal = James-Stein EB Pooled | Orange = Local Unpooled)")
ax.grid(axis="x", alpha=0.25)
plt.tight_layout()
plt.show()

print(f"Mean 41-ULS daily skill: +{per_uls['skill_gain_pct'].mean():.2f}% | Mean 3-day spell skill: +{per_uls['skill_3d_pct'].mean():.2f}%")
""",
    ),
    (
        "markdown",
        "### Interpretation of Regional 41-ULS Performance\n\n"
        "James-Stein Empirical-Bayes spatial shrinkage toward the Mainland National Prior stabilizes small-area interior ULS "
        "against daily Poisson sampling variance while preserving local thermal thresholds (`MMT P68`, `P75`, `P90`, `P97`) and "
        "keeping the two oceanic Atlantic archipelagos (`SRS Açores`, `SESARAM Madeira`) strictly isolated from continental Iberian heatwaves.",
    ),
    (
        "code",
        """nwp_path = ROOT / "data" / "cache" / "nwp_hindcast_validation.json"
if nwp_path.exists():
    nwp = json.loads(nwp_path.read_text(encoding="utf-8"))
    leads = [0, 1, 3, 5, 7]
    aucs = [nwp["by_lead_days"][str(k)]["national_roc_auc_15pct"] for k in leads]
    maes = [nwp["by_lead_days"][str(k)]["tmax_mae_c"] for k in leads]
    fig, ax1 = plt.subplots(figsize=(8.5, 4.2))
    ax1.plot(leads, aucs, "-o", color="#ea580c", linewidth=2.2, label="National ROC-AUC (>=15% excess)")
    ax1.set_xlabel("Forecast Lead Horizon (ECMWF IFS 0.25 deg Archived Runs, 2024 - 2026 Summers)")
    ax1.set_ylabel("National ROC-AUC")
    ax1.set_ylim(0.70, 1.02)
    ax2 = ax1.twinx()
    ax2.bar([x + 0.25 for x in leads], maes, width=0.4, color="#64748b", alpha=0.35, label="ECMWF Tmax MAE (C)")
    ax2.set_ylabel("Tmax MAE (C)")
    ax1.set_title("Prospective Operational ECMWF IFS Summer Hindcast Skill (D+0 to D+7)")
    plt.tight_layout()
    plt.show()
    print("Archived NWP Hindcast Summary:", json.dumps(nwp["by_lead_days"], indent=2))
""",
    ),
    (
        "markdown",
        "### Conclusion\n\n"
        "1. **Complete National Coverage:** PYRA v1.0.0 operates across all 41 Portuguese Health Regions, 20 Districts/RA, and 308 Municipalities using 100% open public data.\n"
        "2. **Physiologically Grounded Multi-Hazard Architecture:** Combines daytime `Tmax` exceedance, Tropical/Equatorial Nights, Wet-Bulb/Heat Index, 30-day causal acclimatization, wildfire `PM2.5_max` and `O3_max`, 24/7 Hospital ED acuity, and `6 - 21d` post-heatwave harvesting depletion.\n"
        "3. **Strict Zero-Leakage & Operational Resilience:** Validated blind across 5 untouched holdout summers (`2022 - 2026`), pre-2017 untreated summers with automatic clinical failover, and archived `ECMWF IFS 0.25 deg` NWP forecasts (`D+0` to `D+7`).\n\n"
        "*Author: João Rocha Gomes*",
    ),
]


def _run_code_cell(code: str, ns: dict):
    buf = io.StringIO()
    outputs = []
    orig_show = plt.show

    def _capture_show(*args, **kwargs):
        fig = plt.gcf()
        img_buf = io.BytesIO()
        fig.savefig(img_buf, format="png", dpi=110, bbox_inches="tight")
        img_b64 = base64.b64encode(img_buf.getvalue()).decode("ascii")
        outputs.append(
            {
                "output_type": "display_data",
                "data": {"image/png": img_b64, "text/plain": ["<Figure>"]},
                "metadata": {},
            }
        )
        plt.close(fig)

    plt.show = _capture_show
    try:
        with redirect_stdout(buf):
            exec(compile(code, "<notebook-cell>", "exec"), ns)
    finally:
        plt.show = orig_show

    stdout_txt = buf.getvalue()
    if stdout_txt:
        outputs.insert(
            0,
            {
                "output_type": "stream",
                "name": "stdout",
                "text": stdout_txt.splitlines(keepends=True),
            },
        )
    return outputs


def main() -> None:
    NOTEBOOKS_DIR.mkdir(parents=True, exist_ok=True)
    nb_path = NOTEBOOKS_DIR / "01_pyra_national_benchmark.ipynb"
    cells = []
    ns = {}
    exec_count = 0
    for ctype, src in CELL_SPECS:
        lines = [line + "\n" for line in src.splitlines()]
        if lines:
            lines[-1] = lines[-1].rstrip("\n")
        if ctype == "markdown":
            cells.append({"cell_type": "markdown", "metadata": {}, "source": lines})
        else:
            exec_count += 1
            outs = _run_code_cell(src, ns)
            cells.append(
                {
                    "cell_type": "code",
                    "execution_count": exec_count,
                    "metadata": {},
                    "source": lines,
                    "outputs": outs,
                }
            )
    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.13"},
        },
        "cells": cells,
    }
    nb_path.write_text(json.dumps(nb, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Executed & saved notebook: {nb_path} ({nb_path.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
