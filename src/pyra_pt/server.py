"""FastAPI backend for PYRA (Predictive Yield & Risk Assessment for Heat - National Heat-Mortality Platform)."""

import asyncio
import json
import math
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from pyra_pt.config import (
    DATA_GEO_DIR,
    HEAT_PHENOMENON_LABELS,
    PYRA_CRITICO,
    PYRA_ELEVADO,
    PYRA_MODERADO,
    WEB_DIR,
    pt_sort_key,
)
from pyra_pt.data.air_quality import sync_air_quality
from pyra_pt.data.db import assign_extended_warm_season, assign_summer_season, get_connection, get_db_summary, get_meta
from pyra_pt.data.evm_sico import sync_evm_sico
from pyra_pt.data.ipma_live import sync_ipma_live
from pyra_pt.data.sns_api import sync_sns_ed_national
from pyra_pt.data.weather_nwp import sync_national_weather
from pyra_pt.learning.self_improver import AUDIT_REPORT_PATH, run_champion_challenger_cycle
from pyra_pt.models.national_dlnm import MODEL_STATE_PATH, level_to_label

_STATE_CACHE: Optional[Dict[str, Any]] = None
_SYNC_LOCK = asyncio.Lock()


def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, float):
        return None if (math.isnan(obj) or math.isinf(obj)) else obj
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_json(v) for v in obj]
    return obj


def _load_state(force_reload: bool = False) -> Dict[str, Any]:
    global _STATE_CACHE
    if _STATE_CACHE is not None and not force_reload:
        return _STATE_CACHE
    if not MODEL_STATE_PATH.exists():
        raise RuntimeError("Model state not found. Run scripts/02_sync_and_train_national.py first.")
    _STATE_CACHE = json.loads(MODEL_STATE_PATH.read_text(encoding="utf-8"))
    return _STATE_CACHE


def _run_full_sync_blocking() -> Dict[str, Any]:
    conn = get_connection()
    try:
        r_ipma = sync_ipma_live(conn)
        r_sico = sync_evm_sico(conn)
        r_w = sync_national_weather(conn)
        r_aq = sync_air_quality(conn)
        r_sns = sync_sns_ed_national(conn)
        r_cc = run_champion_challenger_cycle(
            conn=conn,
            cycle_label="cycle_live_auto_refresh",
            ridge_lambda=45.0,
            tune_lambda_cv=True,
            recency_half_life_yr=4.5,
            include_dow=True,
            tune_ar_cv=True,
            cv_mode="rolling_4summer",
            enable_eb_pooling=True,
            enable_hybrid_lgbm=True,
            use_ipma_bias=True,
        )
        return {"ipma": r_ipma, "sico": r_sico, "weather": r_w, "air_quality": r_aq, "sns_ed": r_sns, "champion": r_cc}
    finally:
        conn.close()


async def _periodic_sync_loop() -> None:
    """Autonomous 6-hour background data sync & Champion-Challenger recalibration."""
    while True:
        await asyncio.sleep(6 * 3600)
        try:
            async with _SYNC_LOCK:
                await asyncio.to_thread(_run_full_sync_blocking)
                _load_state(force_reload=True)
        except Exception:
            pass


@asynccontextmanager
async def lifespan(app: FastAPI):
    if MODEL_STATE_PATH.exists():
        _load_state(force_reload=True)
    bg_task = asyncio.create_task(_periodic_sync_loop())
    try:
        yield
    finally:
        bg_task.cancel()


app = FastAPI(
    title="PYRA: Predictive Yield & Risk Assessment for Heat",
    version="1.0.0",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)
if DATA_GEO_DIR.exists():
    app.mount("/geo", StaticFiles(directory=str(DATA_GEO_DIR)), name="geo")


def _build_comunicado_text(
    region_name: str, level_label: str, summary: Dict[str, Any], active_warnings: List[Dict[str, Any]]
) -> str:
    pyra_now = summary.get("today_pyra", 0.0)
    pyra_75 = summary.get("today_pyra_75p", pyra_now)
    pyra_65 = summary.get("today_pyra_65p", pyra_now)
    pyra_calor = summary.get("today_pyra_calor", 0.0)
    prob15 = summary.get("today_prob_exc15_pct", 0.0)
    pyra_9d = summary.get("peak_pyra_9d", 0.0)
    pyra_14d = summary.get("peak_pyra_14d", 0.0)
    peak_dt = summary.get("peak_date_14d", "")
    tmax = summary.get("today_tmax_c", 0.0)
    tmin = summary.get("today_tmin_c", 0.0)
    twb = summary.get("today_twb_max_c", 0.0)
    pm25 = summary.get("today_pm25_max", 0.0)
    o3 = summary.get("today_o3_max", 0.0)
    phen = summary.get("today_phenom_label", "Sem Fenomeno Termico Critico")
    warn_txt = (
        "; ".join(sorted({f"{w['awareness_type']} ({w['level'].upper()})" for w in active_warnings}, key=pt_sort_key))
        if active_warnings
        else "Sem avisos meteorologicos IPMA ativos de nivel Amarelo/Laranja/Vermelho"
    )
    if pyra_9d >= PYRA_CRITICO:
        rec = (
            "Ativar plano de contingencia de calor extremo, reforcar vigilancia ativa em ERPI e domicilios de idosos >= 75 anos, "
            "assegurar espacos climatizados e capacidade de urgencia hospitalar, e emitir alerta publico imediato."
        )
    elif pyra_9d >= PYRA_ELEVADO:
        rec = (
            "Emitir comunicado preventivo regional de saude publica para protecao contra o calor, recomendando hidratacao frequente, "
            "arrefecimento noturno de habitacoes, reducao de exposicao solar/fumo florestal e acompanhamento de idosos isolados."
        )
    elif pyra_9d >= PYRA_MODERADO:
        rec = (
            "Reforcar monitorizacao diaria de temperatura maxima, noites tropicais e qualidade do ar (PM2.5/O3) "
            "para grupos vulneraveis (>= 75 anos e doenca cronica cardiorrespiratoria)."
        )
    else:
        rec = "Manter vigilancia epidemiologica e biometeorologica de rotina; sem necessidade de comunicado extraordinario nesta data."

    return (
        f"COMUNICADO TECNICO DE VIGILANCIA DE CALOR E SAUDE - {region_name.upper()}\n"
        f"Estado de Risco (PYRA): {level_label}\n"
        f"Indice PYRA Global: {pyra_now:.1f} / 100 | Pico 9d: {pyra_9d:.1f} | Pico 14d: {pyra_14d:.1f} ({peak_dt})\n"
        f"Estratos Especificos: Idosos 75+ {pyra_75:.1f} | Idosos 65+ {pyra_65:.1f} | PYRA-Calor (Meteo) {pyra_calor:.1f} | Prob. Excesso >=15%: {prob15:.0f}%\n"
        f"Exposicao Termica e Ar: Tmax {tmax:.1f} C | Tmin {tmin:.1f} C | Wet-Bulb {twb:.1f} C | PM2.5 max {pm25:.1f} ug/m3 | O3 max {o3:.1f} ug/m3\n"
        f"Fenomeno Dominante: {phen}\n"
        f"Avisos IPMA na Area: {warn_txt}\n\n"
        f"Recomendacao Operacional:\n{rec}\n\n"
        f"Nota Metodologica: Estimativa gerada pelo sistema nacional PYRA v1.0.0 (Serfling + DLNM Calor-Fumo-Aclimatacao + Calibracao IPMA/SICO/CAMS/SNS)."
    )


@app.get("/")
def serve_index():
    idx = WEB_DIR / "index.html"
    if not idx.exists():
        raise HTTPException(status_code=404, detail="web/index.html not found")
    return FileResponse(str(idx))


@app.get("/api/national/overview")
def get_national_overview():
    state = _load_state()
    conn = get_connection()
    try:
        stations = [
            dict(r)
            for r in conn.execute(
                """
                SELECT station_id, name, lat, lon, municipality, uls, district,
                       latest_temp_c, min_temp_24h_c, max_temp_24h_c, humidity_pct,
                       wind_kmh, precip_24h_mm, observed_at
                FROM ipma_stations_live
                WHERE latest_temp_c IS NOT NULL OR max_temp_24h_c IS NOT NULL
                """
            ).fetchall()
        ]
        stations.sort(key=lambda s: pt_sort_key(s.get("name", "")))

        warnings = [
            dict(r)
            for r in conn.execute(
                """
                SELECT area_code, district, awareness_type, level, start_time, end_time, text
                FROM ipma_warnings_live
                WHERE level IN ('yellow', 'orange', 'red')
                """
            ).fetchall()
        ]
        warnings.sort(key=lambda w: (pt_sort_key(w.get("district", "")), pt_sort_key(w.get("awareness_type", ""))))

        runs = [
            dict(r)
            for r in conn.execute(
                """
                SELECT run_id, run_at, cycle_label, n_regions, mean_rmse_baseline,
                       mean_rmse_dlnm, mean_rmse_champion, skill_gain_vs_baseline_pct, n_promoted_hybrid
                FROM self_improvement_runs
                ORDER BY run_id DESC
                LIMIT 12
                """
            ).fetchall()
        ]
        db_sum = get_db_summary(conn)
        champ_meta = get_meta(conn, "latest_champion_summary", {})
    finally:
        conn.close()

    uls_compact = {}
    n_crit = n_elev = n_mod = n_baixo = 0
    max_pyra_today = 0.0
    max_pyra_14d = 0.0
    top_region = ""

    for uid in sorted(state["uls"].keys(), key=pt_sort_key):
        r = state["uls"][uid]
        s = r["summary"]
        lvl = s["peak_level_9d"]
        if lvl >= 3:
            n_crit += 1
        elif lvl == 2:
            n_elev += 1
        elif lvl == 1:
            n_mod += 1
        else:
            n_baixo += 1

        if s["today_pyra"] >= max_pyra_today:
            max_pyra_today = s["today_pyra"]
        if s["peak_pyra_14d"] >= max_pyra_14d:
            max_pyra_14d = s["peak_pyra_14d"]
            top_region = uid

        uls_compact[uid] = {
            "id": uid,
            "name": uid,
            "macro_region": r["meta"]["macro_region"],
            "districts": r["meta"]["districts"],
            "n_municipalities": r["meta"]["n_municipalities"],
            "pop": r["meta"]["pop"],
            "elderly_pct": r["meta"]["elderly_pct"],
            "elderly_75_pct": r["meta"].get("elderly_75_pct", 11.8),
            "elev_m": r["meta"]["elev_m"],
            "lat": r["meta"]["lat"],
            "lon": r["meta"]["lon"],
            "bbox": r["meta"]["bbox"],
            "champion_model": r["champion_model"],
            "bias_c": r["bias_c"],
            "summary": s,
            "pyra_series": r["window_series"]["pyra"],
            "tmax_series": r["window_series"]["tmax_c"],
            "tmin_series": r["window_series"]["tmin_c"],
            "phenom_series": r["window_series"]["phenom_code"],
        }

    dist_compact = {}
    for did in sorted(state["districts"].keys(), key=pt_sort_key):
        r = state["districts"][did]
        dist_compact[did] = {
            "id": did,
            "name": did,
            "macro_region": r["meta"]["macro_region"],
            "pop": r["meta"]["pop"],
            "elev_m": r["meta"]["elev_m"],
            "lat": r["meta"]["lat"],
            "lon": r["meta"]["lon"],
            "bbox": r["meta"]["bbox"],
            "summary": r["summary"],
            "pyra_series": r["window_series"]["pyra"],
            "tmax_series": r["window_series"]["tmax_c"],
            "tmin_series": r["window_series"]["tmin_c"],
            "phenom_series": r["window_series"]["phenom_code"],
        }

    mun_compact = {}
    ref_idx = state.get("ref_idx", state["today_idx"])
    today_win_idx = min(max(ref_idx - state["win_start"], 0), max(0, len(state["win_dates"]) - 1))
    for mid in sorted(state["municipalities"].keys(), key=pt_sort_key):
        m = state["municipalities"][mid]
        pyra_arr = m["pyra"]
        t_idx = min(max(today_win_idx, 0), len(pyra_arr) - 1)
        mun_compact[mid] = {
            "name": mid,
            "uls": m["meta"]["uls"],
            "district": m["meta"]["district"],
            "macro": m["meta"]["macro"],
            "pop": m["meta"]["pop"],
            "elderly_pct": m["meta"]["elderly_pct"],
            "elderly_75_pct": m["meta"].get("elderly_75_pct", 11.8),
            "elev_m": m["meta"]["elev_m"],
            "lat": m["meta"]["lat"],
            "lon": m["meta"]["lon"],
            "today_pyra": pyra_arr[t_idx],
            "today_tmax_c": m["tmax_c"][t_idx],
            "today_tmin_c": m["tmin_c"][t_idx],
            "today_phenom_code": m["phenom_code"][t_idx],
            "pyra_series": pyra_arr,
            "tmax_series": m["tmax_c"],
            "tmin_series": m["tmin_c"],
            "phenom_series": m["phenom_code"],
        }

    return JSONResponse(
        _sanitize_json(
            {
                "generated_at": state["generated_at"],
                "today_date": state["today_date"],
                "provisional_cutoff_date": state.get("provisional_cutoff_date", ""),
                "today_win_idx": today_win_idx,
                "win_dates": state["win_dates"],
                "seasons": state["seasons"],
                "thresholds": {
                    "moderado": PYRA_MODERADO,
                    "elevado": PYRA_ELEVADO,
                    "critico": PYRA_CRITICO,
                },
                "phenomenon_labels": HEAT_PHENOMENON_LABELS,
                "national_kpis": {
                    "total_uls": len(uls_compact),
                    "total_districts": len(dist_compact),
                    "total_municipalities": len(mun_compact),
                    "uls_critico": n_crit,
                    "uls_elevado": n_elev,
                    "uls_moderado": n_mod,
                    "uls_baixo": n_baixo,
                    "max_pyra_today": round(max_pyra_today, 1),
                    "max_pyra_14d": round(max_pyra_14d, 1),
                    "top_risk_uls": top_region,
                    "active_ipma_warnings": len(warnings),
                    "live_ipma_stations": len(stations),
                },
                "uls": uls_compact,
                "districts": dist_compact,
                "municipalities": mun_compact,
                "ipma_stations": stations,
                "ipma_warnings": warnings,
                "self_improvement_runs": list(reversed(runs)),
                "champion_summary": champ_meta,
                "db_summary": db_sum,
            }
        )
    )


@app.get("/api/region/{level}/{region_id:path}")
def get_region_dossier(level: str, region_id: str):
    state = _load_state()
    lvl = level.lower().strip()

    if lvl == "municipality":
        m = state["municipalities"].get(region_id)
        if not m:
            raise HTTPException(status_code=404, detail=f"Municipality not found: {region_id}")
        parent_uls = m["meta"]["uls"]
        parent = state["uls"].get(parent_uls)
        if not parent:
            raise HTTPException(status_code=404, detail=f"Parent ULS not found: {parent_uls}")
        dossier = _assemble_region_dossier(state, "uls", parent_uls, parent)
        dossier["selected_municipality"] = m
        return JSONResponse(_sanitize_json(dossier))

    if lvl == "uls":
        reg = state["uls"].get(region_id)
        if not reg:
            raise HTTPException(status_code=404, detail=f"ULS not found: {region_id}")
        return JSONResponse(_sanitize_json(_assemble_region_dossier(state, "uls", region_id, reg)))

    if lvl == "district":
        reg = state["districts"].get(region_id)
        if not reg:
            raise HTTPException(status_code=404, detail=f"District not found: {region_id}")
        return JSONResponse(_sanitize_json(_assemble_region_dossier(state, "district", region_id, reg)))

    raise HTTPException(status_code=400, detail=f"Unsupported level: {level}")


def _assemble_region_dossier(state: Dict[str, Any], lvl: str, region_id: str, reg: Dict[str, Any]) -> Dict[str, Any]:
    ref_idx = state.get("ref_idx", state["today_idx"])
    today_win_idx = min(max(ref_idx - state["win_start"], 0), max(0, len(state["win_dates"]) - 1))
    meta = reg["meta"]
    districts = meta.get("districts", [region_id] if lvl == "district" else [])

    muns_out = []
    for mid, m in state["municipalities"].items():
        match = (lvl == "uls" and m["meta"]["uls"] == region_id) or (
            lvl == "district" and m["meta"]["district"] == region_id
        )
        if match:
            t_idx = min(max(today_win_idx, 0), len(m["pyra"]) - 1)
            muns_out.append(
                {
                    "name": mid,
                    "uls": m["meta"]["uls"],
                    "district": m["meta"]["district"],
                    "pop": m["meta"]["pop"],
                    "elderly_pct": m["meta"]["elderly_pct"],
                    "elderly_75_pct": m["meta"].get("elderly_75_pct", 11.8),
                    "elev_m": m["meta"]["elev_m"],
                    "today_pyra": m["pyra"][t_idx],
                    "today_tmax_c": m["tmax_c"][t_idx],
                    "today_tmin_c": m["tmin_c"][t_idx],
                    "today_phenom_code": m["phenom_code"][t_idx],
                    "today_phenom_label": HEAT_PHENOMENON_LABELS.get(m["phenom_code"][t_idx], "Rotina"),
                }
            )
    muns_out.sort(key=lambda x: pt_sort_key(x["name"]))

    conn = get_connection()
    try:
        col_filter = "uls" if lvl == "uls" else "district"
        st_rows = conn.execute(
            f"""
            SELECT station_id, name, municipality, latest_temp_c, min_temp_24h_c,
                   max_temp_24h_c, humidity_pct, wind_kmh, precip_24h_mm, observed_at
            FROM ipma_stations_live
            WHERE {col_filter} = ?
            """,
            (region_id,),
        ).fetchall()
        stations = sorted([dict(r) for r in st_rows], key=lambda s: pt_sort_key(s.get("name", "")))

        if districts:
            ph = ",".join("?" for _ in districts)
            warn_rows = conn.execute(
                f"""
                SELECT area_code, district, awareness_type, level, start_time, end_time, text
                FROM ipma_warnings_live
                WHERE district IN ({ph}) AND level IN ('yellow', 'orange', 'red')
                """,
                tuple(districts),
            ).fetchall()
            warnings = sorted(
                [dict(r) for r in warn_rows],
                key=lambda w: (pt_sort_key(w.get("district", "")), pt_sort_key(w.get("awareness_type", ""))),
            )
        else:
            warnings = []

        latest_run = conn.execute(
            "SELECT run_id, cycle_label, details_json FROM self_improvement_runs ORDER BY run_id DESC LIMIT 1"
        ).fetchone()
        region_eval = {}
        if latest_run and latest_run["details_json"]:
            try:
                det = json.loads(latest_run["details_json"])
                region_eval = det.get("per_uls", {}).get(region_id, {})
            except Exception:
                region_eval = {}
    finally:
        conn.close()

    lvl_lbl = level_to_label(reg["summary"]["peak_level_9d"])
    comunicado = _build_comunicado_text(region_id, lvl_lbl, reg["summary"], warnings)

    return {
        "level": lvl,
        "region_id": region_id,
        "today_date": state["today_date"],
        "today_win_idx": today_win_idx,
        "win_dates": state["win_dates"],
        "meta": meta,
        "champion_model": reg["champion_model"],
        "tuned_lambda": reg.get("tuned_lambda", 45.0),
        "tuned_prior_weight": reg.get("tuned_prior_weight", 0.0),
        "tuned_ar_alpha": reg.get("tuned_ar_alpha", 0.0),
        "tuned_lgbm_weight": reg.get("tuned_lgbm_weight", 0.0),
        "provisional_cutoff_date": state.get("provisional_cutoff_date", ""),
        "bias_c": reg["bias_c"],
        "p68_tmax": reg["p68_tmax"],
        "p75_tmax": reg["p75_tmax"],
        "p90_tmax": reg["p90_tmax"],
        "p97_tmax": reg["p97_tmax"],
        "sigma_r": reg["sigma_r"],
        "summary": reg["summary"],
        "window_series": reg["window_series"],
        "municipalities": muns_out,
        "ipma_stations": stations,
        "ipma_warnings": warnings,
        "evaluation": region_eval,
        "comunicado_draft": comunicado,
    }


@app.get("/api/history/{level}/{region_id:path}")
def get_region_history(
    level: str,
    region_id: str,
    season: Optional[str] = Query(default=None),
    include_shoulders: bool = Query(default=False),
):
    state = _load_state()
    lvl = level.lower().strip()
    bucket = state["uls"] if lvl == "uls" else state["districts"]
    reg = bucket.get(region_id)
    if not reg:
        raise HTTPException(status_code=404, detail=f"Region not found: {level}/{region_id}")

    dates = state["dates"]
    fh = reg["full_history"]
    nat_mean = state.get("national_pyra_mean", [0.0] * len(dates))

    target_season = season or (state["seasons"][-1] if state["seasons"] else "2026")
    fn_season = assign_extended_warm_season if include_shoulders else assign_summer_season
    sel_idx = [i for i, d in enumerate(dates) if fn_season(d) == target_season]
    if not sel_idx:
        sel_idx = list(range(max(0, len(dates) - 153), len(dates)))

    sel_dates = [dates[i] for i in sel_idx]
    return JSONResponse(
        _sanitize_json(
            {
                "level": lvl,
                "region_id": region_id,
                "season": target_season,
                "include_shoulders": include_shoulders,
                "available_seasons": state["seasons"],
                "dates": sel_dates,
                "pyra": [fh["pyra"][i] for i in sel_idx],
                "pyra_nacional_mean": [nat_mean[i] for i in sel_idx],
                "deaths_obs": [fh["deaths_obs"][i] for i in sel_idx],
                "baseline": [fh["baseline"][i] for i in sel_idx],
                "pred_deaths": [fh["pred_deaths"][i] for i in sel_idx],
                "tmax_c": [fh["tmax_c"][i] for i in sel_idx],
                "tmin_c": [fh["tmin_c"][i] for i in sel_idx],
            }
        )
    )


@app.get("/api/audit/report")
def get_audit_report():
    conn = get_connection()
    try:
        db_sum = get_db_summary(conn)
        champ = get_meta(conn, "latest_champion_summary", {})
    finally:
        conn.close()
    report = json.loads(AUDIT_REPORT_PATH.read_text(encoding="utf-8")) if AUDIT_REPORT_PATH.exists() else {}
    return JSONResponse(
        _sanitize_json(
            {
                "champion_summary": champ,
                "db_summary": db_sum,
                "audit_report": report,
            }
        )
    )


@app.get("/api/global/summary")
def get_global_summary():
    """Return country-agnostic 3-tier global & cross-border validation summary if available."""
    p = MODEL_STATE_PATH.parent / "global_crossborder_validation.json"
    if not p.exists():
        return JSONResponse({"status": "not_generated", "message": "Run scripts/09_validate_global_crossborder.py"})
    return JSONResponse(_sanitize_json(json.loads(p.read_text(encoding="utf-8"))))


@app.post("/api/sync")
async def trigger_live_sync():
    if _SYNC_LOCK.locked():
        return JSONResponse({"status": "busy", "message": "Sincronizacao ja em curso."})
    async with _SYNC_LOCK:
        res = await asyncio.to_thread(_run_full_sync_blocking)
        _load_state(force_reload=True)
        return JSONResponse({"status": "ok", "result": res})
