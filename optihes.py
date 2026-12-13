# -*- coding: utf-8 -*-
"""
Hybrid UI — prettier Tkinter/ttk with charts & tables
- Misma funcionalidad de parsing/HTY/TPY/assemble
- UI mejorada: estilo ttk, gráficos (HTY, precios, curtailment) y tablas bonitas
- BESS sizing con heatmap NPV + líneas NPV vs Potencia y export del dispatch óptimo

Requisitos adicionales: matplotlib, pulp, requests, pandas, numpy
"""

from __future__ import annotations

import os
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, scrolledtext

import pandas as pd
import numpy as np
from io import StringIO
from typing import List, Dict

import datetime as dt
import calendar
import requests

# === PuLP for BESS optimization ===
try:
    import pulp
except ImportError:
    pulp = None  # sentinel: disable BESS if not installed

# === matplotlib for charts ===
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
import matplotlib.dates as mdates

# ==========================
# Utilidades de IO/parsers
# ==========================

def _read_lines_any_encoding(file_path: str, encodings=("utf-8","latin-1","iso-8859-1","cp1252")) -> list[str]:
    for enc in encodings:
        try:
            with open(file_path, "r", encoding=enc) as f:
                return f.readlines()
        except UnicodeDecodeError:
            continue
    with open(file_path, "rb") as f:
        return f.read().decode("latin-1", errors="ignore").splitlines(True)

def parse_pvsyst_csv(file_path: str) -> pd.DataFrame:
    lines = _read_lines_any_encoding(file_path, ("latin-1","utf-8","cp1252"))
    header_idx = None
    for i, line in enumerate(lines):
        ll = line.lower()
        if "fecha" in ll and ("e_grid" in ll or "eoutinv" in ll):
            header_idx = i
            break
    if header_idx is None:
        raise ValueError("PVSyst CSV: no encuentro cabecera (esperado: 'fecha;E_Grid' / 'EOutInv').")

    header_cols = [c.strip() for c in lines[header_idx].strip().split(";")]
    data_start = header_idx + 2
    while data_start < len(lines) and lines[data_start].strip().replace(";", "") == "":
        data_start += 1

    df = pd.read_csv(
        StringIO("".join(lines[data_start:])),
        sep=";",
        engine="python",
        header=None,
        names=header_cols,
        decimal=","
    )

    date_col = next((c for c in df.columns if c.lower().startswith("fecha") or "date" in c.lower()), df.columns[0])
    power_col = "EOutInv" if "EOutInv" in df.columns else ("E_Grid" if "E_Grid" in df.columns else df.columns[1])

    out = pd.DataFrame({
        "datetime": pd.to_datetime(df[date_col], errors="coerce", dayfirst=True),
        "pv_power_kw": pd.to_numeric(df[power_col], errors="coerce")
    }).dropna()

    out["pv_power_mw"] = out["pv_power_kw"] / 1000.0
    out = out[["datetime", "pv_power_mw"]].sort_values("datetime").drop_duplicates("datetime")
    return out

def parse_wind_txt(file_path: str) -> pd.DataFrame:
    lines = _read_lines_any_encoding(file_path)
    units_idx = None
    for i, line in enumerate(lines):
        ll = line.lower()
        if ll.startswith("date-time;") or ll.startswith("date/time;") or ll.startswith("date-time ;"):
            units_idx = i
            break
    if units_idx is None:
        for i, line in enumerate(lines):
            if any(ch.isdigit() for ch in line[:10]) and ";" in line:
                units_idx = i - 1
                break
    data_start = max(0, units_idx + 1)

    df = pd.read_csv(
        StringIO("".join(lines[data_start:])),
        sep=";",
        engine="python",
        header=None,
        decimal=","
    )
    if df.shape[1] < 2:
        raise ValueError("Wind TXT: se esperan al menos dos columnas (datetime;power).")

    out = pd.DataFrame({
        "datetime": pd.to_datetime(df.iloc[:, 0], errors="coerce", dayfirst=True),
        "wind_power_kw": pd.to_numeric(df.iloc[:, 1], errors="coerce")
    }).dropna()

    out["wind_power_mw"] = out["wind_power_kw"] / 1000.0
    out = out[["datetime", "wind_power_mw"]].sort_values("datetime").drop_duplicates("datetime")
    return out

# ==========================
# Helpers de series + HTY
# ==========================

def to_hourly_unique(df: pd.DataFrame, value_cols: List[str]) -> pd.DataFrame:
    out = df.copy()
    out["datetime"] = pd.to_datetime(out["datetime"], errors="coerce")
    out = out.dropna(subset=["datetime"])
    out = (
        out.set_index("datetime")
           .groupby(pd.Grouper(freq="h"))
           .agg({c: "mean" for c in value_cols})
           .dropna(how="all")
           .reset_index()
           .sort_values("datetime")
    )
    return out

def load_pv(paths: List[str]) -> pd.DataFrame:
    dfs = []
    for p in paths:
        try:
            dfs.append(parse_pvsyst_csv(p))
        except Exception as e:
            raise ValueError(f"{os.path.basename(p)}: {e}")
    out = pd.concat(dfs, ignore_index=True).sort_values("datetime").drop_duplicates("datetime")
    return to_hourly_unique(out, ["pv_power_mw"])

def load_wind(paths: List[str]) -> pd.DataFrame:
    dfs = []
    for p in paths:
        try:
            dfs.append(parse_wind_txt(p))
        except Exception as e:
            raise ValueError(f"{os.path.basename(p)}: {e}")
    out = pd.concat(dfs, ignore_index=True).sort_values("datetime").drop_duplicates("datetime")
    return to_hourly_unique(out, ["wind_power_mw"])

def make_hybrid_df(pv_df: pd.DataFrame, wind_df: pd.DataFrame) -> pd.DataFrame:
    hybrid = (
        pd.merge(
            pv_df[["datetime", "pv_power_mw"]],
            wind_df[["datetime", "wind_power_mw"]],
            on="datetime", how="inner"
        )
        .sort_values("datetime")
    )
    hybrid["total_power_mw"] = hybrid["pv_power_mw"] + hybrid["wind_power_mw"]
    return hybrid

def _quantile_distance(candidate: pd.Series, reference: pd.Series, q_grid=None) -> float:
    cand = pd.to_numeric(candidate, errors="coerce").dropna()
    ref  = pd.to_numeric(reference, errors="coerce").dropna()
    if q_grid is None: q_grid = np.linspace(0.05, 0.95, 19)
    if len(cand) < 10 or len(ref) < 10: return 1.0
    cand_q = np.quantile(cand, q_grid); ref_q = np.quantile(ref, q_grid)
    span = np.quantile(ref, 0.95) - np.quantile(ref, 0.05)
    span = span if span > 1e-6 else 1.0
    return float(np.mean(np.abs(cand_q - ref_q)) / span)

def _fs_distance(candidate: pd.Series, reference: pd.Series, q_grid=None) -> float:
    cand = pd.to_numeric(candidate, errors="coerce").dropna()
    ref  = pd.to_numeric(reference, errors="coerce").dropna()
    if q_grid is None: q_grid = np.linspace(0.05, 0.95, 19)
    if len(cand) < 10 or len(ref) < 10: return 1.0
    v_ref = np.quantile(ref, q_grid)
    cand_sorted = np.sort(cand)
    idx = np.searchsorted(cand_sorted, v_ref, side="right")
    F_cand = idx / max(1, len(cand_sorted))
    return float(np.mean(np.abs(F_cand - q_grid)))

def _ramp_profile(df: pd.DataFrame, value_col: str) -> pd.Series:
    s = df.sort_values("datetime")[["datetime", value_col]].copy()
    s["ramp"] = s[value_col].diff()
    is_month_start = (s["datetime"].dt.day == 1) & (s["datetime"].dt.hour == 0)
    s.loc[is_month_start, "ramp"] = np.nan
    s["hour"] = s["datetime"].dt.hour
    prof = s.groupby("hour")["ramp"].mean()
    return prof.reindex(range(24), fill_value=0.0)

def generate_hty(
    hybrid_df: pd.DataFrame,
    weights: Dict[str,float] | None = None,
    base_year: int = 2019,
    mode: str = "monthly",
    energy_tolerance_pct: float = 5.0,
    enforce_tolerance: bool = True,
    fs_strict: bool = True,
    min_month_coverage: float = 0.98
):
    if weights is None:
        weights = dict(wPV=0.35, wW=0.35, wR=0.15, wRho=0.15)

    df = hybrid_df.dropna(subset=["pv_power_mw", "wind_power_mw"]).copy()
    df["year"]  = df["datetime"].dt.year
    df["month"] = df["datetime"].dt.month
    df["hour"]  = df["datetime"].dt.hour
    years = sorted(df["year"].unique())

    ref = {}
    for m in range(1, 12+1):
        mdf = df[df["month"] == m]
        if len(mdf) == 0: continue
        pv_ref = mdf["pv_power_mw"]; w_ref = mdf["wind_power_mw"]
        rho_ref = pv_ref.corr(w_ref)
        pv_ramp_ref = _ramp_profile(mdf[["datetime","pv_power_mw"]], "pv_power_mw")
        w_ramp_ref  = _ramp_profile(mdf[["datetime","wind_power_mw"]], "wind_power_mw")
        ref[m] = dict(
            pv_ref=pv_ref, w_ref=w_ref, rho_ref=rho_ref,
            pv_ramp_ref=pv_ramp_ref, w_ramp_ref=w_ramp_ref,
            pv_ramp_scale=np.nanpercentile(np.abs(pv_ref.diff().dropna()), 95) or 1.0,
            w_ramp_scale=np.nanpercentile(np.abs(w_ref.diff().dropna()), 95) or 1.0
        )

    def score_month(y: int, m: int):
        cdf = df[(df["year"] == y) & (df["month"] == m)].sort_values("datetime")
        if len(cdf) < 24: return float("inf"), {}
        expected_hours = calendar.monthrange(y, m)[1] * 24
        if len(cdf) < int(expected_hours * min_month_coverage):
            return float("inf"), {}
        pv = cdf["pv_power_mw"]; w = cdf["wind_power_mw"]
        d_pv = _fs_distance(pv, ref[m]["pv_ref"]) if fs_strict else _quantile_distance(pv, ref[m]["pv_ref"])
        d_w  = _fs_distance(w,  ref[m]["w_ref"])  if fs_strict else _quantile_distance(w,  ref[m]["w_ref"])
        rho_y = pv.corr(w); rho_ref = ref[m]["rho_ref"]
        d_rho = abs((rho_y if pd.notna(rho_y) else 0.0) - (rho_ref if pd.notna(rho_ref) else 0.0)) / 2.0
        pv_ramp = _ramp_profile(cdf[["datetime","pv_power_mw"]], "pv_power_mw")
        w_ramp  = _ramp_profile(cdf[["datetime","wind_power_mw"]], "wind_power_mw")
        mae_pv = float(np.mean(np.abs(pv_ramp - ref[m]["pv_ramp_ref"])) / (ref[m]["pv_ramp_scale"] or 1.0))
        mae_w  = float(np.mean(np.abs(w_ramp  - ref[m]["w_ramp_ref"]))  / (ref[m]["w_ramp_scale"]  or 1.0))
        d_ramp = mae_pv + mae_w
        J = (weights["wPV"]*d_pv + weights["wW"]*d_w + weights["wRho"]*d_rho + weights["wR"]*d_ramp)

        hours = len(cdf)
        pv_lt = float(ref[m]["pv_ref"].mean()) * hours
        w_lt  = float(ref[m]["w_ref"].mean())  * hours
        pv_e  = float(pv.sum()); w_e = float(w.sum())
        pv_err = 0.0 if pv_lt == 0 else abs(pv_e - pv_lt) / pv_lt * 100.0
        w_err  = 0.0 if w_lt  == 0 else abs(w_e  - w_lt ) / w_lt  * 100.0
        tol = max(0.0, energy_tolerance_pct)
        penalty = 0.5 * (max(0.0, pv_err - tol)/(tol or 1.0) + max(0.0, w_err - tol)/(tol or 1.0))
        J_eff = J + (1.0 + penalty if enforce_tolerance and (pv_err > tol or w_err > tol) else 0.1*penalty)
        return J_eff, dict(J=J, d_pv=d_pv, d_w=d_w, d_rho=d_rho, d_ramp=d_ramp,
                            pv_error_pct=pv_err, wind_error_pct=w_err, hours=hours)

    month_to_year = {}
    if mode.lower() == "single_year":
        best_year = (None, float("inf"))
        for y in years:
            vals = [score_month(y, m)[0] for m in range(1,13) if m in ref]
            if vals and np.mean(vals) < best_year[1]:
                best_year = (y, float(np.mean(vals)))
        if best_year[0] is not None:
            for m in range(1,13):
                if m in ref: month_to_year[m] = best_year[0]
    else:
        for m in range(1,13):
            if m not in ref: continue
            best = (None, float("inf"))
            for y in years:
                s,_ = score_month(y,m)
                if s < best[1]: best = (y,s)
            if best[0] is not None: month_to_year[m] = best[0]

    segments = []
    for m in range(1, 13):
        if m not in month_to_year: continue
        y = month_to_year[m]
        seg = df[(df["year"] == y) & (df["month"] == m)].sort_values("datetime")[["datetime","pv_power_mw","wind_power_mw"]].copy()
        # A leap-year February placed in a non-leap base year would spill 24 h into March
        seg = seg.iloc[:calendar.monthrange(base_year, m)[1] * 24]
        hours = len(seg)
        start = pd.Timestamp(year=base_year, month=m, day=1, hour=0)
        seg["datetime"] = pd.date_range(start=start, periods=hours, freq="h")
        segments.append(seg)

    hty_df = pd.concat(segments, ignore_index=True) if segments else pd.DataFrame()
    if not hty_df.empty:
        hty_df["total_power_mw"] = hty_df["pv_power_mw"] + hty_df["wind_power_mw"]

    lt_month_energy = df.groupby("month")[["pv_power_mw","wind_power_mw"]].mean()
    rows = []
    for m in range(1,13):
        if m not in month_to_year or hty_df.empty: continue
        seg = hty_df[hty_df["datetime"].dt.month == m]; hours = len(seg)
        lt_avg = lt_month_energy.loc[m]
        lt_pv = float(lt_avg["pv_power_mw"]) * hours
        lt_w  = float(lt_avg["wind_power_mw"])  * hours
        pv_e  = float(seg["pv_power_mw"].sum())
        w_e   = float(seg["wind_power_mw"].sum())
        total_lt = lt_pv + lt_w; total_hty = pv_e + w_e
        rows.append(dict(
            month=m, chosen_year=month_to_year[m], hours=hours,
            pv_energy_mwh=pv_e, pv_lt_energy_mwh=lt_pv,
            wind_energy_mwh=w_e, wind_lt_energy_mwh=lt_w,
            total_energy_mwh=total_hty, total_lt_energy_mwh=total_lt,
            pv_error_pct=0.0 if lt_pv == 0 else (pv_e-lt_pv)/lt_pv*100.0,
            wind_error_pct=0.0 if lt_w  == 0 else (w_e-lt_w)/lt_w *100.0,
            total_error_pct=0.0 if total_lt==0 else (total_hty-total_lt)/total_lt*100.0
        ))
    energy_error_df = pd.DataFrame(rows)

    return hty_df, month_to_year, energy_error_df

def _detect_omie_price_col(df: pd.DataFrame) -> str | None:
    cands = [c for c in df.columns if any(k in str(c).lower() for k in
             ("marginal", "precio", "eur", "€/mwh", "eur/mwh"))]
    return cands[0] if cands else None

def _fetch_omie_day(date_obj: dt.date, local_tz: str = "Europe/Madrid") -> pd.Series:
    url = f"https://www.omie.es/es/file-download?filename=marginalpdbc_{date_obj.strftime('%Y%m%d')}.1&parents=marginalpdbc"
    r = requests.get(url, timeout=20)
    r.raise_for_status()
    try:
        txt = r.content.decode("latin-1")
    except UnicodeDecodeError:
        txt = r.content.decode("utf-8", errors="ignore")
    df = pd.read_csv(StringIO(txt), sep=";", engine="python")
    price_col = _detect_omie_price_col(df)
    if price_col is None:
        return pd.Series(dtype=float)
    vals = pd.to_numeric(df[price_col], errors="coerce").dropna().values.astype(float)
    if len(vals) == 0:
        return pd.Series(dtype=float)
    # Hourly files have 23/24/25 periods (DST days); since 1 Oct 2025 the OMIE
    # day-ahead market is quarter-hourly (92/96/100 periods). Timestamps are built
    # from local midnight in absolute time, so DST days are handled correctly and
    # 15-min values are later averaged to hourly by to_hourly_unique().
    freq = "15min" if len(vals) > 30 else "h"
    idx = pd.date_range(start=pd.Timestamp(date_obj).tz_localize(local_tz), periods=len(vals), freq=freq)
    return pd.Series(vals, index=idx, dtype=float)

def download_omie_prices(start, end=None, local_tz: str = "Europe/Madrid") -> pd.DataFrame:
    s = pd.to_datetime(start, dayfirst=True, errors="coerce")
    e = pd.to_datetime(end if end is not None else start, dayfirst=True, errors="coerce")
    if pd.isna(s) or pd.isna(e): raise ValueError("Invalid start/end")
    s, e = s.normalize().date(), e.normalize().date()
    if s > e: s, e = e, s
    series = []
    for d in pd.date_range(s, e, freq="D"):
        try:
            day_s = _fetch_omie_day(d.date(), local_tz=local_tz)
            if day_s is not None and not day_s.empty:
                series.append(day_s)
        except Exception:
            continue
    if not series:
        return pd.DataFrame(columns=["datetime", "price_eur_mwh"])
    full = pd.concat(series).sort_index()
    out = pd.DataFrame({
        "datetime": full.index.tz_convert("UTC").tz_localize(None),
        "price_eur_mwh": full.values.astype(float)
    }).dropna().drop_duplicates("datetime").sort_values("datetime").reset_index(drop=True)
    return to_hourly_unique(out, ["price_eur_mwh"])

def download_omie_prices_year(year: int, local_tz: str = "Europe/Madrid") -> pd.DataFrame:
    return download_omie_prices(dt.date(int(year), 1, 1), dt.date(int(year), 12, 31), local_tz=local_tz)

def download_omie_prices_years(years: List[int], local_tz: str = "Europe/Madrid") -> pd.DataFrame:
    dfs = [download_omie_prices_year(y, local_tz=local_tz) for y in sorted(set(int(y) for y in years))]
    if not dfs:
        return pd.DataFrame(columns=["datetime", "price_eur_mwh"])
    out = pd.concat(dfs, ignore_index=True).drop_duplicates("datetime").sort_values("datetime")
    return to_hourly_unique(out, ["price_eur_mwh"])

def generate_tpy(
    prices_df: pd.DataFrame,
    base_year: int = 2019,
    mode: str = "monthly",
    fs_strict: bool = True,
    weights: Dict[str,float] | None = None
):
    if weights is None:
        weights = dict(wP=0.7, wR=0.3)

    df = prices_df.dropna(subset=["price_eur_mwh"]).copy()
    df["year"]  = df["datetime"].dt.year
    df["month"] = df["datetime"].dt.month
    df["hour"]  = df["datetime"].dt.hour
    years = sorted(df["year"].unique())

    ref = {}
    for m in range(1, 13):
        mdf = df[df["month"] == m].sort_values("datetime")
        if len(mdf) == 0: continue
        p_ref = mdf["price_eur_mwh"]
        p_ramp_ref = _ramp_profile(mdf[["datetime","price_eur_mwh"]], "price_eur_mwh")
        ref[m] = dict(
            p_ref=p_ref,
            p_ramp_ref=p_ramp_ref,
            ramp_scale=np.nanpercentile(np.abs(p_ref.diff().dropna()), 95) or 1.0
        )

    def score_month(y: int, m: int):
        cdf = df[(df["year"] == y) & (df["month"] == m)].sort_values("datetime")
        if len(cdf) < 24: return float("inf"), {}

        # Robustness check: Ensure at least 98% of the month's hours are present
        expected_hours = calendar.monthrange(y, m)[1] * 24
        if len(cdf) / expected_hours < 0.98:
            return float("inf"), {}

        p = cdf["price_eur_mwh"]
        d_p = _fs_distance(p, ref[m]["p_ref"]) if fs_strict else _quantile_distance(p, ref[m]["p_ref"])
        p_ramp = _ramp_profile(cdf[["datetime","price_eur_mwh"]], "price_eur_mwh")
        mae_r = float(np.mean(np.abs(p_ramp - ref[m]["p_ramp_ref"])) / (ref[m]["ramp_scale"] or 1.0))
        J = weights["wP"]*d_p + weights["wR"]*mae_r
        return J, dict(J=J, d_price=d_p, d_ramp=mae_r, hours=len(cdf))

    month_to_year = {}
    if mode.lower() == "single_year":
        best_year = (None, float("inf"))
        for y in years:
            vals = [score_month(y, m)[0] for m in range(1,13) if m in ref]
            if vals and np.mean(vals) < best_year[1]:
                best_year = (y, float(np.mean(vals)))
        if best_year[0] is not None:
            for m in range(1,13):
                if m in ref: month_to_year[m] = best_year[0]
    else:
        for m in range(1,13):
            if m not in ref: continue
            best = (None, float("inf"))
            for y in years:
                s,_ = score_month(y,m)
                if s < best[1]: best = (y,s)
            if best[0] is not None: month_to_year[m] = best[0]

    segments = []
    for m in range(1, 13):
        if m not in month_to_year: continue
        y = month_to_year[m]
        seg = df[(df["year"] == y) & (df["month"] == m)].sort_values("datetime")[["datetime","price_eur_mwh"]].copy()
        # A leap-year February placed in a non-leap base year would spill 24 h into March
        seg = seg.iloc[:calendar.monthrange(base_year, m)[1] * 24]
        hours = len(seg)
        start = pd.Timestamp(year=base_year, month=m, day=1, hour=0)
        seg["datetime"] = pd.date_range(start=start, periods=hours, freq="h")
        segments.append(seg)
    tpy_df = pd.concat(segments, ignore_index=True) if segments else pd.DataFrame(columns=["datetime","price_eur_mwh"])

    lt_month_mean = df.groupby("month")["price_eur_mwh"].mean()
    rows = []
    for m in range(1,13):
        if m not in month_to_year or tpy_df.empty: continue
        seg = tpy_df[tpy_df["datetime"].dt.month == m]
        lt_avg = float(lt_month_mean.get(m, np.nan))
        m_avg = float(seg["price_eur_mwh"].mean())
        rows.append(dict(
            month=m, chosen_year=month_to_year[m], hours=len(seg),
            avg_price_eur_mwh=m_avg, lt_avg_price_eur_mwh=lt_avg,
            error_pct=0.0 if np.isnan(lt_avg) or lt_avg==0 else (m_avg - lt_avg)/lt_avg*100.0
        ))
    diag_df = pd.DataFrame(rows)

    return tpy_df, month_to_year, diag_df

def price_stats(prices_df: pd.DataFrame, top_n_ts: int = 50) -> Dict[str, pd.DataFrame]:
    df = prices_df.dropna(subset=["price_eur_mwh"]).copy()
    df["date"] = df["datetime"].dt.date
    df["hour"] = df["datetime"].dt.hour

    hourly_bands = (df.groupby("hour")["price_eur_mwh"]
                       .agg(mean="mean", median="median",
                            p10=lambda s: s.quantile(0.10),
                            p90=lambda s: s.quantile(0.90),
                            min="min", max="max")
                       .reset_index().sort_values("hour"))

    value_hour_ranking = (hourly_bands
                          .sort_values(["mean","median","p90"], ascending=False)
                          .reset_index(drop=True))

    top_hours_ts = df.nlargest(top_n_ts, "price_eur_mwh")[["datetime","price_eur_mwh"]]
    bottom_hours_ts = df.nsmallest(top_n_ts, "price_eur_mwh")[["datetime","price_eur_mwh"]]
    daily_avg = df.groupby("date")["price_eur_mwh"].mean().reset_index(name="avg_price_eur_mwh").sort_values("avg_price_eur_mwh", ascending=False)

    return dict(hourly_bands=hourly_bands,
                value_hour_ranking=value_hour_ranking,
                top_hours_ts=top_hours_ts,
                bottom_hours_ts=bottom_hours_ts,
                daily_avg=daily_avg)

def export_tpy_prices_csv(tpy_df: pd.DataFrame, path: str):
    df = tpy_df.copy()
    df["price_eur_mwh"] = pd.to_numeric(df["price_eur_mwh"], errors="coerce").round(2)
    df.to_csv(path, index=False)

def base_calendar_index(base_year: int) -> pd.DatetimeIndex:
    start = pd.Timestamp(base_year, 1, 1, 0)
    end   = pd.Timestamp(base_year + 1, 1, 1, 0) - pd.Timedelta(hours=1)
    return pd.date_range(start, end, freq="h")

def restamp_and_reindex(df: pd.DataFrame, base_year: int, cols: list[str]) -> pd.DataFrame:
    idx = base_calendar_index(base_year)
    tmp = df[["datetime"] + cols].copy()
    tmp["datetime"] = pd.to_datetime(tmp["datetime"], errors="coerce")
    tmp = (tmp.dropna(subset=["datetime"])
           .sort_values("datetime")
           .groupby("datetime", as_index=False)[cols].mean())
    out = (tmp.set_index("datetime")[cols]
           .reindex(idx)
           .rename_axis("datetime")
           .reset_index())
    return out

def assemble_ops_df(hty_df: pd.DataFrame, tpy_df: pd.DataFrame, base_year: int) -> pd.DataFrame:
    pv_cols = ["pv_power_mw","wind_power_mw","total_power_mw"]
    h = restamp_and_reindex(hty_df[["datetime"] + pv_cols], base_year, pv_cols)
    p = restamp_and_reindex(tpy_df[["datetime","price_eur_mwh"]], base_year, ["price_eur_mwh"])
    ops = (h.merge(p, on="datetime", how="inner")
            .sort_values("datetime")
            .reset_index(drop=True))
    for c in ["pv_power_mw","wind_power_mw","total_power_mw","price_eur_mwh"]:
        ops[c] = ops[c].interpolate(limit_direction="both")
    return ops

def load_exported_price_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, sep=None, engine="python")
    dt_col = next((c for c in df.columns if str(c).lower() in ("datetime","date","timestamp","date_time","date/time")), df.columns[0])
    price_col = next((c for c in df.columns if str(c).lower() in ("price_eur_mwh","price","precio","eur/mwh","€/mwh")), None)
    if price_col is None:
        num_cols = [c for c in df.columns if c != dt_col and pd.to_numeric(df[c], errors="coerce").notna().sum() > 0]
        price_col = num_cols[0] if num_cols else df.columns[1]
    out = pd.DataFrame({
        "datetime": pd.to_datetime(df[dt_col], errors="coerce", dayfirst=True),
        "price_eur_mwh": pd.to_numeric(df[price_col].astype(str).str.replace(",", ".", regex=False), errors="coerce")
    }).dropna()
    out = out.drop_duplicates("datetime").sort_values("datetime")
    return to_hourly_unique(out, ["price_eur_mwh"])

# ==================================
# BESS Sizing & Dispatch (MILP)
# ==================================

def compute_baseline_revenue(ops_df: pd.DataFrame, G_max: float) -> float:
    """Optimal merchant revenue with NO BESS (curtail at price <= 0)."""
    df = ops_df.copy().fillna(0)
    dt = 1.0
    export_cap = np.minimum(df["total_power_mw"].values, G_max)
    export_effective = np.where(df["price_eur_mwh"].values > 0.0, export_cap, 0.0)
    return float(np.sum(export_effective * df["price_eur_mwh"].values * dt))

def optimize_bess_dispatch_no_grid_buy(
    ops_df: pd.DataFrame,
    P_BESS: float, E_BESS: float, G_max: float,
    eta_ch: float, eta_dis: float,
    SoC_min_frac: float, SoC_max_frac: float,
    p_cut: float | None = None,           # forbid export below this price
    degradation_cost: float = 0.0,
    enforce_cycle_closure: bool = True,
    start_soc_frac: float | None = None,
    return_timeseries: bool = False,
    strategy: str = "full_arbitrage"
) -> Dict[str, any]:
    """MILP: No grid imports. Technical & optional economic curtailment via p_cut."""
    if pulp is None:
        raise ImportError("The 'pulp' library is required for BESS optimization.")

    df = ops_df.copy().fillna(0)
    T = len(df); hours = range(T); dt = 1.0
    price = df['price_eur_mwh'].values

    model = pulp.LpProblem("BESS_NoGridBuy", pulp.LpMaximize)

    # Vars
    P_ch  = pulp.LpVariable.dicts("P_ch",  hours, lowBound=0, upBound=P_BESS, cat='Continuous')
    P_dis = pulp.LpVariable.dicts("P_dis", hours, lowBound=0, upBound=P_BESS, cat='Continuous')
    Pout  = pulp.LpVariable.dicts("Pout",  hours, lowBound=0, upBound=G_max,  cat='Continuous')
    SoC   = pulp.LpVariable.dicts("SoC",   range(T+1), lowBound=0, upBound=E_BESS, cat='Continuous')
    Curt  = pulp.LpVariable.dicts("Curt",  hours, lowBound=0, cat='Continuous')
    y_ch  = pulp.LpVariable.dicts("y_ch",  hours, cat='Binary')   # charge/discharge toggle

    # Objective: revenue − throughput degradation
    revenue = pulp.lpSum(price[t] * Pout[t] * dt for t in hours)
    wear    = degradation_cost * pulp.lpSum((P_ch[t] + P_dis[t]) * dt / 2.0 for t in hours)
    model += revenue - wear

    # SOC & cycle
    SoC_max = SoC_max_frac * E_BESS
    if strategy == 'curtailment_capture':
        SoC_min = 0.0  # Allow battery to be fully empty for this strategy
    else:
        SoC_min = SoC_min_frac * E_BESS

    # For curtailment_capture strategy, start with empty battery and don't enforce cycle closure
    if strategy == 'curtailment_capture':
        model += SoC[0] == 0  # Start empty since we can only charge from curtailment
        model += SoC[T] >= 0  # Don't enforce cycle closure
    else:
        SoC0_frac = SoC_min_frac if (start_soc_frac is None) else float(start_soc_frac)
        model += SoC[0] == SoC0_frac * E_BESS
        model += (SoC[T] == SoC[0]) if enforce_cycle_closure else (SoC[T] >= SoC[0])

    for t in hours:
        # --- Strategy Constraints (must come before balance to properly limit charging) ---
        if strategy == 'curtailment_capture':
            # Battery can ONLY charge from technical curtailment (when P_total > G_max)
            technical_curtailment = max(0.0, df['total_power_mw'][t] - G_max)
            model += P_ch[t] <= technical_curtailment

        elif strategy == 'restricted_arbitrage':
            # Can charge from curtailment + can divert generation when price <= 0
            if price[t] > 0:
                # When price is positive, only charge from technical curtailment
                technical_curtailment = max(0.0, df['total_power_mw'][t] - G_max)
                model += P_ch[t] <= technical_curtailment
        # For 'full_arbitrage', no extra constraint is needed on P_ch

        # Balance equation (no grid imports in this function)
        model += df['total_power_mw'][t] + P_dis[t] == Pout[t] + P_ch[t] + Curt[t]

        # SOC dynamics & bounds
        model += SoC[t+1] == SoC[t] + eta_ch*P_ch[t]*dt - (1.0/eta_dis)*P_dis[t]*dt
        model += SoC[t+1] >= SoC_min
        model += SoC[t+1] <= SoC_max

        # No simultaneous charge/discharge
        model += P_ch[t]  <= y_ch[t] * P_BESS
        model += P_dis[t] <= (1 - y_ch[t]) * P_BESS

        # PoC limit
        model += Pout[t] <= G_max

        # Economic curtailment: forbid export if price < p_cut
        if p_cut is not None and price[t] < p_cut:
            model += Pout[t] <= 0.0

    model.solve(pulp.PULP_CBC_CMD(msg=0))
    status = pulp.LpStatus[model.status]
    if status != 'Optimal': return {"status": status}

    res = {
        "status": "Optimal",
        "annual_revenue_eur": float(pulp.value(revenue)),
        "annual_deg_cost_eur": float(pulp.value(wear)),
        "annual_export_mwh":   float(sum(pulp.value(Pout[t]) for t in hours) * dt),
        "annual_discharge_mwh":float(sum(pulp.value(P_dis[t]) for t in hours) * dt),
        "annual_charge_mwh":   float(sum(pulp.value(P_ch[t])  for t in hours) * dt),
        "annual_curtailment_mwh": float(sum(pulp.value(Curt[t]) for t in hours) * dt),
    }
    if return_timeseries:
        out = df[["datetime","total_power_mw","price_eur_mwh"]].copy()
        out["P_ch_MW"]  = [pulp.value(P_ch[t])  for t in hours]
        out["P_dis_MW"] = [pulp.value(P_dis[t]) for t in hours]
        out["Pout_MW"]  = [pulp.value(Pout[t])  for t in hours]
        out["Curt_MW"]  = [pulp.value(Curt[t])  for t in hours]
        # SoC en el FINAL de cada hora => SoC[t+1], longitud T (evita 8761 filas)
        out["SoC_MWh"]  = [pulp.value(SoC[t+1]) for t in hours]
        res["dispatch_8760"] = out
    return res

def optimize_bess_dispatch_with_grid_buy(
    ops_df: pd.DataFrame,
    P_BESS: float, E_BESS: float, G_max: float,
    eta_ch: float, eta_dis: float,
    SoC_min_frac: float, SoC_max_frac: float,
    p_cut: float | None = None,           # forbid export below this price (optional)
    p_buy_max: float | None = None,       # allow import only if price <= this
    degradation_cost: float = 0.0,
    enforce_cycle_closure: bool = True,
    start_soc_frac: float | None = None,
    return_timeseries: bool = False,
    strategy: str = "full_arbitrage"
) -> Dict[str, any]:
    """MILP: Grid imports allowed (policy via p_buy_max). No import+export at same time."""
    if pulp is None:
        raise ImportError("The 'pulp' library is required for BESS optimization.")

    df = ops_df.copy().fillna(0)
    T = len(df); hours = range(T); dt = 1.0
    price = df['price_eur_mwh'].values

    model = pulp.LpProblem("BESS_WithGridBuy", pulp.LpMaximize)

    # Main decision variables
    P_ch  = pulp.LpVariable.dicts("P_ch",  hours, lowBound=0, upBound=P_BESS, cat='Continuous')
    P_dis = pulp.LpVariable.dicts("P_dis", hours, lowBound=0, upBound=P_BESS, cat='Continuous')
    Pout  = pulp.LpVariable.dicts("Pout",  hours, lowBound=0, upBound=G_max,  cat='Continuous')
    Pin   = pulp.LpVariable.dicts("Pin",   hours, lowBound=0, upBound=G_max,  cat='Continuous')
    SoC   = pulp.LpVariable.dicts("SoC",   range(T+1), lowBound=0, upBound=E_BESS, cat='Continuous')
    Curt  = pulp.LpVariable.dicts("Curt",  hours, lowBound=0, cat='Continuous')
    y_ch  = pulp.LpVariable.dicts("y_ch",  hours, cat='Binary')
    v_in  = pulp.LpVariable.dicts("v_in",  hours, cat='Binary')
    v_out = pulp.LpVariable.dicts("v_out", hours, cat='Binary')

    # Helper variables to correctly model charge sources for strategy constraints
    P_ch_from_plant = pulp.LpVariable.dicts("P_ch_from_plant", hours, lowBound=0)
    P_ch_from_grid  = pulp.LpVariable.dicts("P_ch_from_grid",  hours, lowBound=0)

    # Objective
    revenue = pulp.lpSum((price[t] * (Pout[t] - Pin[t]) * dt) for t in hours)
    wear    = degradation_cost * pulp.lpSum((P_ch[t] + P_dis[t]) * dt / 2.0 for t in hours)
    model += revenue - wear

    # SOC & cycle
    SoC_max = SoC_max_frac * E_BESS
    if strategy == 'curtailment_capture':
        SoC_min = 0.0  # Allow battery to be fully empty for this strategy
    else:
        SoC_min = SoC_min_frac * E_BESS

    # For curtailment_capture strategy, start with empty battery and don't enforce cycle closure
    if strategy == 'curtailment_capture':
        model += SoC[0] == 0  # Start empty since we can only charge from curtailment
        model += SoC[T] >= 0  # Don't enforce cycle closure
    else:
        SoC0_frac = SoC_min_frac if (start_soc_frac is None) else float(start_soc_frac)
        model += SoC[0] == SoC0_frac * E_BESS
        model += (SoC[T] == SoC[0]) if enforce_cycle_closure else (SoC[T] >= SoC[0])

    for t in hours:
        # --- Corrected Balance & Definition Constraints ---
        # 1. Total charge is the sum of charge from plant and grid
        model += P_ch[t] == P_ch_from_plant[t] + P_ch_from_grid[t]

        # 2. Power balance for on-site resources (plant generation + BESS discharge)
        model += df['total_power_mw'][t] + P_dis[t] == Pout[t] + P_ch_from_plant[t] + Curt[t]

        # 3. Power imported from the grid is exclusively for charging the BESS
        model += Pin[t] == P_ch_from_grid[t]

        # --- Strategy Constraints (applied to the correct charge source) ---
        curtailed_power = max(0.0, df['total_power_mw'][t] - G_max)

        if strategy == 'curtailment_capture':
            # Charge from plant can only be curtailed power.
            model += P_ch_from_plant[t] <= curtailed_power
            # Forbid charging from the grid in this mode, as it's not "curtailment capture"
            model += P_ch_from_grid[t] == 0
        elif strategy == 'restricted_arbitrage':
            # If price is positive, charge from plant can only be curtailed power.
            if price[t] > 0:
                model += P_ch_from_plant[t] <= curtailed_power
        # For 'full_arbitrage', no extra constraint is needed on P_ch_from_plant

        # --- Standard Physical Constraints ---
        # SOC dynamics & bounds
        model += SoC[t+1] == SoC[t] + eta_ch*P_ch[t]*dt - (1.0/eta_dis)*P_dis[t]*dt
        model += SoC[t+1] >= SoC_min
        model += SoC[t+1] <= SoC_max

        # No simultaneous charge/discharge
        model += P_ch[t]  <= y_ch[t] * P_BESS
        model += P_dis[t] <= (1 - y_ch[t]) * P_BESS

        # PoC limits + grid no-simultaneity
        model += Pout[t] <= v_out[t] * G_max
        model += Pin[t]  <= v_in[t]  * G_max
        model += v_in[t] + v_out[t] <= 1

        # Policy: export blocked if price < p_cut
        if p_cut is not None and price[t] < p_cut:
            model += Pout[t] <= 0.0

        # Policy: import allowed only if price <= p_buy_max
        if p_buy_max is not None and price[t] > p_buy_max:
            model += Pin[t] <= 0.0

    model.solve(pulp.PULP_CBC_CMD(msg=0))
    status = pulp.LpStatus[model.status]
    if status != 'Optimal': return {"status": status}

    res = {
        "status": "Optimal",
        "annual_revenue_eur": float(pulp.value(revenue)),
        "annual_deg_cost_eur": float(pulp.value(wear)),
        "annual_export_mwh":   float(sum(pulp.value(Pout[t]) for t in hours) * dt),
        "annual_import_mwh":   float(sum(pulp.value(Pin[t])  for t in hours) * dt),
        "annual_discharge_mwh":float(sum(pulp.value(P_dis[t]) for t in hours) * dt),
        "annual_charge_mwh":   float(sum(pulp.value(P_ch[t])  for t in hours) * dt),
        "annual_curtailment_mwh": float(sum(pulp.value(Curt[t]) for t in hours) * dt),
    }
    if return_timeseries:
        out = df[["datetime","total_power_mw","price_eur_mwh"]].copy()
        out["P_ch_MW"]  = [pulp.value(P_ch[t])  for t in hours]
        out["P_dis_MW"] = [pulp.value(P_dis[t]) for t in hours]
        out["Pout_MW"]  = [pulp.value(Pout[t])  for t in hours]
        out["Pin_MW"]   = [pulp.value(Pin[t])   for t in hours]
        out["Curt_MW"]  = [pulp.value(Curt[t])  for t in hours]
        # SoC al final de cada hora (SoC[t+1]) -> exactamente 8760
        out["SoC_MWh"]  = [pulp.value(SoC[t+1]) for t in hours]
        res["dispatch_8760"] = out
    return res

def calculate_npv(
    annual_revenue: float,   # pass uplift (with-BESS − baseline)
    P_BESS: float, E_BESS: float,
    capex_kw: float, capex_kwh: float,
    opex_kw_yr: float,
    discount_rate: float, lifetime_yrs: int
) -> float:
    """Calculates project NPV from incremental annual cash flow."""
    initial_investment = (P_BESS * 1000 * capex_kw) + (E_BESS * 1000 * capex_kwh)
    annual_cash_flow = annual_revenue - (P_BESS * 1000 * opex_kw_yr)
    discount_factors = [(1 / (1 + discount_rate)) ** year for year in range(1, lifetime_yrs + 1)]
    present_value_of_cash_flows = sum(annual_cash_flow * df for df in discount_factors)
    npv = present_value_of_cash_flows - initial_investment
    return npv

def compute_irr(annual_cash_flow: float, initial_investment: float, lifetime_yrs: int,
                low: float = 0.0, high: float = 2.0, tol: float = 1e-7, max_iter: int = 200) -> float | None:
    """
    IRR via bisection for level annual cash flow:
      NPV(r) = -I + A * sum_{t=1..N} (1+r)^(-t) = 0
    Returns r (as decimal) or None if not found or cash flows invalid.
    """
    if annual_cash_flow <= 0 or initial_investment <= 0 or lifetime_yrs <= 0:
        return None

    def npv_at(r: float) -> float:
        if r <= -0.999999999:
            return float("inf")
        df = sum((1.0 / (1.0 + r)) ** t for t in range(1, lifetime_yrs + 1))
        return -initial_investment + annual_cash_flow * df

    f_low = npv_at(low)
    f_high = npv_at(high)
    # Expand bracket if needed
    tries = 0
    while f_low * f_high > 0 and tries < 10:
        high *= 2.0
        f_high = npv_at(high)
        tries += 1
        if high > 1000:  # absurdly high IRR not realistic
            return None
    if f_low * f_high > 0:
        return None

    for _ in range(max_iter):
        mid = 0.5 * (low + high)
        f_mid = npv_at(mid)
        if abs(f_mid) < tol:
            return mid
        if f_low * f_mid <= 0:
            high = mid
            f_high = f_mid
        else:
            low = mid
            f_low = f_mid
    return mid

def _parse_float_list(text: str) -> List[float | None]:
    """Helper to parse comma-separated floats/None."""
    if text is None: return []
    out = []
    for tok in str(text).replace(";", ",").split(","):
        t = tok.strip()
        if not t: continue
        if t.lower() in ("none","null","na"): out.append(None)
        else:
            try: out.append(float(t))
            except: pass
    return out

def run_bess_sizing_sweep(
    ops_df: pd.DataFrame, params: Dict[str, any],
    update_callback=None
) -> pd.DataFrame:
    """
    Outer loop for BESS sizing.
    Supports optional iteration over p_cut and p_buy_max lists.
    params must include:
      - g_max, eta_ch, eta_dis, soc_min, soc_max, capex_kw, capex_kwh, opex_kw, deg_cost, discount, lifetime
      - p_min, p_max, p_step, d_min, d_max, d_step
      - allow_grid_buy (bool), p_cut_list (list), p_buy_list (list)
      - strategy: 'full_arbitrage', 'restricted_arbitrage', or 'curtailment_capture'
      - (optional) lambda_util in [0,1] to compute a weighted utility: λ·revenue − (1−λ)·CAPEX
    """
    power_range = np.arange(params['p_min'], params['p_max'] + params['p_step'], params['p_step'])
    duration_range = np.arange(params['d_min'], params['d_max'] + params['d_step'], params['d_step'])

    p_cut_list = params.get('p_cut_list', [None]) or [None]
    allow_grid_buy = bool(params.get('allow_grid_buy', False))
    p_buy_list = params.get('p_buy_list', [None]) if allow_grid_buy else [None]
    if not p_buy_list: p_buy_list = [None]

    strategy = params.get('strategy', 'full_arbitrage')
    lambda_util = params.get('lambda_util', None)
    if lambda_util is not None:
        try:
            lambda_util = float(lambda_util)
            if not (0.0 <= lambda_util <= 1.0):
                lambda_util = None
        except:
            lambda_util = None

    baseline_rev = compute_baseline_revenue(ops_df, params['g_max'])

    results = []
    total_runs = len(power_range) * len(duration_range) * len(p_cut_list) * len(p_buy_list)
    run_count = 0

    for p_mw in power_range:
        if p_mw <= 0: continue
        for d_hr in duration_range:
            if d_hr <= 0: continue
            e_mwh = p_mw * d_hr

            # CAPEX and annual OPEX for this size
            initial_investment = (p_mw * 1000 * params['capex_kw']) + (e_mwh * 1000 * params['capex_kwh'])
            annual_opex = (p_mw * 1000 * params['opex_kw'])

            for p_cut in p_cut_list:
                for p_buy_max in p_buy_list:
                    run_count += 1
                    if update_callback:
                        update_callback(f"Running {run_count}/{total_runs}: P={p_mw}MW, D={d_hr}h, p_cut={p_cut}, p_buy≤{p_buy_max}")

                    if allow_grid_buy:
                        opt = optimize_bess_dispatch_with_grid_buy(
                            ops_df, p_mw, e_mwh, params['g_max'],
                            params['eta_ch'], params['eta_dis'],
                            params['soc_min'], params['soc_max'],
                            p_cut=p_cut, p_buy_max=p_buy_max,
                            degradation_cost=params['deg_cost'],
                            enforce_cycle_closure=True,
                            strategy=strategy
                        )
                    else:
                        opt = optimize_bess_dispatch_no_grid_buy(
                            ops_df, p_mw, e_mwh, params['g_max'],
                            params['eta_ch'], params['eta_dis'],
                            params['soc_min'], params['soc_max'],
                            p_cut=p_cut,
                            degradation_cost=params['deg_cost'],
                            enforce_cycle_closure=True,
                            strategy=strategy
                        )

                    if opt.get("status") != "Optimal":
                        # For curtailment_capture, an infeasible solution might mean no curtailment available
                        # In this case, record it with zero revenues
                        if strategy == 'curtailment_capture' and opt.get("status") == "Infeasible":
                            # Create a "zero result" for this configuration
                            annual_rev_bess = baseline_rev  # No additional revenue from BESS
                            bess_uplift_eur = 0
                            annual_cash_flow = -annual_opex  # Only costs, no revenue
                            npv = calculate_npv(
                                annual_revenue=0,
                                P_BESS=p_mw, E_BESS=e_mwh,
                                capex_kw=params['capex_kw'], capex_kwh=params['capex_kwh'],
                                opex_kw_yr=params['opex_kw'],
                                discount_rate=params['discount'], lifetime_yrs=params['lifetime']
                            )
                            irr = None  # No positive cash flows
                            payback = None  # Never pays back

                            utility = None
                            if lambda_util is not None:
                                utility = lambda_util * baseline_rev - (1.0 - lambda_util) * initial_investment

                            row = {
                                "P_BESS_MW": p_mw,
                                "Duration_h": d_hr,
                                "E_BESS_MWh": e_mwh,
                                "p_cut_eur_mwh": p_cut,
                                "p_buy_max_eur_mwh": p_buy_max if allow_grid_buy else None,
                                "Baseline_Revenue_kEUR": baseline_rev / 1000,
                                "Annual_Revenue_kEUR": baseline_rev / 1000,  # Same as baseline
                                "BESS_Uplift_kEUR": 0,
                                "Annual_OPEX_kEUR": annual_opex / 1000,
                                "CAPEX_kEUR": initial_investment / 1000,
                                "NPV_kEUR": npv / 1000,
                                "IRR_pct": None,
                                "Payback_years": None,
                                "Annual_Discharge_MWh": 0,
                                "Annual_Curtailment_MWh": 0,
                                "Annual_Import_MWh": 0,
                                "Annual_DegCost_kEUR": 0,
                                "Utility_value": utility
                            }
                            results.append(row)
                        # Skip to next configuration regardless
                        continue

                    annual_rev_bess = opt["annual_revenue_eur"]
                    bess_uplift_eur = annual_rev_bess - baseline_rev
                    annual_cash_flow = bess_uplift_eur - annual_opex
                    npv = calculate_npv(
                        annual_revenue=bess_uplift_eur,
                        P_BESS=p_mw, E_BESS=e_mwh,
                        capex_kw=params['capex_kw'], capex_kwh=params['capex_kwh'],
                        opex_kw_yr=params['opex_kw'],
                        discount_rate=params['discount'], lifetime_yrs=params['lifetime']
                    )
                    irr = compute_irr(annual_cash_flow, initial_investment, params['lifetime'])
                    payback = (initial_investment / annual_cash_flow) if annual_cash_flow > 0 else None

                    utility = None
                    if lambda_util is not None:
                        utility = lambda_util * annual_rev_bess - (1.0 - lambda_util) * initial_investment

                    row = {
                        "P_BESS_MW": p_mw,
                        "Duration_h": d_hr,
                        "E_BESS_MWh": e_mwh,
                        "p_cut_eur_mwh": p_cut,
                        "p_buy_max_eur_mwh": p_buy_max if allow_grid_buy else None,
                        "Baseline_Revenue_kEUR": baseline_rev / 1000,
                        "Annual_Revenue_kEUR": annual_rev_bess / 1000,
                        "BESS_Uplift_kEUR": bess_uplift_eur / 1000,
                        "Annual_OPEX_kEUR": annual_opex / 1000,
                        "CAPEX_kEUR": initial_investment / 1000,
                        "NPV_kEUR": npv / 1000,
                        "IRR_pct": (irr * 100.0) if irr is not None else None,
                        "Payback_years": payback,
                        "Annual_Discharge_MWh": opt["annual_discharge_mwh"],
                        "Annual_Curtailment_MWh": opt["annual_curtailment_mwh"],
                        "Annual_Import_MWh": opt.get("annual_import_mwh", 0.0),
                        "Annual_DegCost_kEUR": opt.get("annual_deg_cost_eur", 0.0) / 1000,
                        "Utility_value": utility
                    }
                    results.append(row)

    if update_callback:
        update_callback("Sizing sweep complete.")

    if not results:
        return pd.DataFrame()

    return pd.DataFrame(results)

# ==========================
# Helpers de UI (tablas + plots)
# ==========================

def style_app(root: tk.Tk):
    """Applies a modern dark theme to the application."""
    root.title("⚡ Hybrid Power Plant Toolkit ⚡")

    COLORS = {
        "bg_dark": "#0f172a",       # Slate 900
        "bg_medium": "#1e293b",     # Slate 800
        "bg_light": "#334155",      # Slate 700
        "bg_card": "#1e293b",       # Card background
        "fg_text": "#cbd5e1",       # Slate 300
        "fg_heading": "#e2e8f0",    # Slate 200
        "accent_blue": "#38bdf8",   # Sky 400
        "accent_button": "#2563eb", # Blue 600
        "accent_hover": "#3b82f6"   # Blue 500
    }
    root.configure(bg=COLORS["bg_dark"])
    style = ttk.Style(root)
    try:
        style.theme_use("clam")
    except tk.TclError:
        pass

    # General widget styling
    style.configure(".", font=("Segoe UI", 10), background=COLORS["bg_dark"], foreground=COLORS["fg_text"])
    style.configure("TFrame", background=COLORS["bg_dark"])
    style.configure("TLabel", background=COLORS["bg_dark"], foreground=COLORS["fg_text"])
    style.configure("Header.TLabel", font=("Segoe UI Semibold", 12), foreground=COLORS["fg_heading"])

    # Card-like LabelFrame
    style.configure("Card.TLabelframe", background=COLORS["bg_card"], borderwidth=0)
    style.configure("Card.TLabelframe.Label", font=("Segoe UI Semibold", 11),
                    background=COLORS["bg_card"], foreground=COLORS["accent_blue"])

    # Buttons
    style.configure("TButton", padding=5, font=("Segoe UI Semibold", 10))
    style.configure("Accent.TButton", background=COLORS["accent_button"], foreground="white")
    style.map("Accent.TButton", background=[("active", COLORS["accent_hover"]), ("pressed", COLORS["accent_button"])])

    # Notebook (Tabs)
    style.configure("TNotebook", background=COLORS["bg_dark"], borderwidth=0)
    style.configure("TNotebook.Tab", background=COLORS["bg_medium"], foreground=COLORS["fg_text"],
                    padding=[8, 4], font=("Segoe UI Semibold", 10))
    style.map("TNotebook.Tab",
              background=[("selected", COLORS["bg_light"])],
              foreground=[("selected", "white")])

    # Treeview (Tables)
    style.configure("Treeview",
                    background=COLORS["bg_medium"],
                    fieldbackground=COLORS["bg_medium"],
                    foreground=COLORS["fg_text"],
                    rowheight=25,
                    borderwidth=0)
    style.configure("Treeview.Heading",
                    background=COLORS["bg_light"],
                    foreground="white",
                    font=("Segoe UI Semibold", 10),
                    padding=5)
    style.map("Treeview.Heading", background=[('active', COLORS["bg_light"])])
    style.layout("Treeview", [('Treeview.treearea', {'sticky': 'nswe'})])  # Remove borders

    # Scrollbar
    style.configure("Vertical.TScrollbar", background=COLORS["bg_light"], troughcolor=COLORS["bg_dark"])

def treeview_from_df(parent, df: pd.DataFrame, height=12):
    """Creates a styled Treeview with alternating row colors."""
    for w in parent.winfo_children():
        w.destroy()

    tv = ttk.Treeview(parent, columns=list(df.columns), show="headings", height=height)

    # Define alternating row colors
    tv.tag_configure('oddrow', background="#273345") # Slightly lighter than bg_medium
    tv.tag_configure('evenrow', background="#1e293b") # bg_medium

    for c in df.columns:
        tv.heading(c, text=c)
        tv.column(c, width=140, anchor="center")

    for i, row in df.iterrows():
        tag = 'evenrow' if i % 2 == 0 else 'oddrow'
        vals = [f"{v:.3f}" if isinstance(v, (float, np.floating)) else v for v in row]
        tv.insert("", "end", values=vals, tags=(tag,))

    vsb = ttk.Scrollbar(parent, orient="vertical", command=tv.yview)
    tv.configure(yscrollcommand=vsb.set)

    parent.grid_rowconfigure(0, weight=1)
    parent.grid_columnconfigure(0, weight=1)
    tv.grid(row=0, column=0, sticky="nsew")
    vsb.grid(row=0, column=1, sticky="ns")
    return tv

def plot_series(frame, x, ys: Dict[str, pd.Series|np.ndarray], title: str, date_fmt: str="%b"):
    """Creates a beautifully styled matplotlib chart for the dark theme."""
    for w in frame.winfo_children():
        w.destroy()

    # Enhanced color palette for plots
    COLORS = {
        "bg_dark": "#0f172a",
        "bg_plot": "#1e293b",
        "fg_text": "#cbd5e1",
        "grid": "#475569",
        "spines": "#94a3b8",
        "plot_lines": ["#38bdf8", "#f87171", "#4ade80", "#fbbf24", "#a78bfa", "#f472b6"]
    }

    fig = Figure(figsize=(9.5, 3.8), dpi=100)
    fig.patch.set_facecolor(COLORS["bg_dark"])
    ax = fig.add_subplot(111)

    # Set background and colors
    ax.set_facecolor(COLORS["bg_plot"])
    ax.set_prop_cycle(color=COLORS["plot_lines"])

    # Plot data
    for label, series in ys.items():
        ax.plot(x, series, label=label, linewidth=1.5)

    # Style grid, spines, and ticks
    ax.grid(True, color=COLORS["grid"], linestyle='--', linewidth=0.5)
    for spine in ax.spines.values():
        spine.set_edgecolor(COLORS["spines"])
    ax.tick_params(axis='x', colors=COLORS["fg_text"])
    ax.tick_params(axis='y', colors=COLORS["fg_text"])

    # Style labels and title
    ax.set_title(title, fontsize=12, color="white", weight='bold')
    ax.set_xlabel("Fecha", color=COLORS["fg_text"])
    ax.set_ylabel("MW / €/MWh", color=COLORS["fg_text"])

    # Legend styling
    legend = ax.legend(loc="upper right", ncol=3, fontsize=9)
    legend.get_frame().set_facecolor(COLORS["bg_dark"])
    legend.get_frame().set_edgecolor(COLORS["grid"])
    for text in legend.get_texts():
        text.set_color(COLORS["fg_text"])

    # Date formatting
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter(date_fmt))
    fig.autofmt_xdate()
    fig.tight_layout()

    canvas = FigureCanvasTkAgg(fig, master=frame)
    canvas.draw()
    canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

# === NUEVO: gráficos del sweep (heatmap y líneas) ===


def plot_heatmap(frame, z_df: pd.DataFrame, title: str, fmt: str=".0f"):
    for w in frame.winfo_children(): w.destroy()
    if z_df is None or z_df.empty: return

    fig = Figure(figsize=(5.4, 3.2), dpi=100)
    fig.patch.set_facecolor("#0f172a")  # Fondo oscuro para la figura
    ax = fig.add_subplot(111)
    ax.set_facecolor("#1e293b")

    data = z_df.values
    im = ax.imshow(data, aspect="auto", origin="lower", cmap="viridis")
    ax.set_xticks(range(data.shape[1])); ax.set_xticklabels([f"{c:.0f}" for c in z_df.columns])
    ax.set_yticks(range(data.shape[0])); ax.set_yticklabels([f"{r:.1f} h" for r in z_df.index])
    ax.set_xlabel("Potencia BESS (MW)"); ax.set_ylabel("Duración (h)")
    ax.set_title(title, color="white", fontsize=11, weight="bold")
    ax.grid(False)

    # Estilo de ejes y ticks para tema oscuro
    ax.tick_params(axis='x', colors='white')
    ax.tick_params(axis='y', colors='white')
    ax.xaxis.label.set_color('white')
    ax.yaxis.label.set_color('white')
    for spine in ax.spines.values():
        spine.set_edgecolor("#475569")

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("NPV (k€)", color='white')
    cbar.ax.tick_params(colors='white')
    cbar.outline.set_edgecolor("#475569")

    # etiquetas opcionales
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            v = data[i, j]
            if np.isfinite(v): ax.text(j, i, format(v, fmt), ha="center", va="center", color="white", fontsize=8)

    fig.tight_layout()
    cv = FigureCanvasTkAgg(fig, master=frame); cv.draw(); cv.get_tk_widget().pack(fill=tk.BOTH, expand=True)

def plot_sweep_lines(frame, lines_pivot: pd.DataFrame, title: str):
    """index = P_BESS_MW, columns = Duration_h"""
    for w in frame.winfo_children(): w.destroy()
    if lines_pivot is None or lines_pivot.empty: return

    fig = Figure(figsize=(5.4, 3.2), dpi=100)
    fig.patch.set_facecolor("#0f172a")  # Fondo oscuro para la figura
    ax = fig.add_subplot(111)
    ax.set_facecolor("#1e293b")

    for dur in lines_pivot.columns:
        ax.plot(lines_pivot.index, lines_pivot[dur], marker="o", linewidth=1.5, label=f"{dur:.1f} h")

    ax.set_xlabel("Potencia BESS (MW)"); ax.set_ylabel("NPV (k€)")
    ax.set_title(title, color="white", fontsize=11, weight="bold")
    ax.grid(True, color="#475569", linestyle="--", linewidth=0.5)

    # Estilo de ejes, ticks y bordes para tema oscuro
    ax.tick_params(axis='x', colors='white')
    ax.tick_params(axis='y', colors='white')
    ax.xaxis.label.set_color('white')
    ax.yaxis.label.set_color('white')
    for spine in ax.spines.values():
        spine.set_edgecolor("#475569")

    leg = ax.legend(loc="best", ncol=3, fontsize=8)
    leg.get_frame().set_facecolor("#0f172a"); leg.get_frame().set_edgecolor("#475569")
    for text in leg.get_texts():
        text.set_color("white")

    fig.tight_layout()
    cv = FigureCanvasTkAgg(fig, master=frame); cv.draw(); cv.get_tk_widget().pack(fill=tk.BOTH, expand=True)


# ==========================
# GUI
# ==========================

class SimpleHybridGUI:
    def __init__(self, root):
        self.root = root
        style_app(self.root)
        self.root.geometry("1280x820")

        # datos en memoria
        self.pv_files: List[str] = []
        self.wind_files: List[str] = []
        self.pv_df: pd.DataFrame | None = None
        self.wind_df: pd.DataFrame | None = None
        self.hybrid_df: pd.DataFrame | None = None
        self.hty_df: pd.DataFrame | None = None
        self.hty_map: Dict[int,int] | None = None
        self.hty_energy_df: pd.DataFrame | None = None
        self.price_df: pd.DataFrame | None = None
        self.tpy_df: pd.DataFrame | None = None
        self.tpy_map: Dict[int,int] | None = None
        self.tpy_diag_df: pd.DataFrame | None = None
        self.ops_df: pd.DataFrame | None = None
        self.best_dispatch_df: pd.DataFrame | None = None

        # status bar
        self.status = tk.StringVar(value="Listo")
        sb = ttk.Label(self.root, textvariable=self.status, style="Header.TLabel", padding=(10, 5))
        sb.pack(side=tk.BOTTOM, fill=tk.X)

        # notebook
        self.nb = ttk.Notebook(self.root)
        self.nb.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        self._build_tab_pv()
        self._build_tab_wind()
        self._build_tab_prices()
        self._build_tab_hty()
        self._build_tab_summary()
        self._build_tab_analytics()
        self._build_tab_bess_sizing()

    # ---- PV tab
    def _build_tab_pv(self):
        f = ttk.Frame(self.nb); self.nb.add(f, text="  PV   ")
        title = ttk.Label(f, text="Carga de Datos Fotovoltaicos (PVSyst)", style="Header.TLabel"); title.pack(anchor="w", padx=10, pady=8)

        btns = ttk.Frame(f); btns.pack(fill=tk.X, padx=10, pady=6)
        ttk.Button(btns, text="➕ Añadir Archivos CSV", style="Accent.TButton", command=self.add_pv_files).pack(side=tk.LEFT, padx=5)
        ttk.Button(btns, text="🧹 Limpiar Lista", command=self.clear_pv_files).pack(side=tk.LEFT, padx=5)
        ttk.Button(btns, text="⚙️ Procesar Datos", command=self.process_pv).pack(side=tk.LEFT, padx=5)

        body = ttk.Frame(f); body.pack(fill=tk.BOTH, expand=True, padx=10, pady=6)
        left = ttk.LabelFrame(body, text="Archivos Cargados", style="Card.TLabelframe"); left.pack(side=tk.LEFT, fill=tk.Y, padx=6, pady=6)
        self.pv_list = tk.Listbox(left, height=12, bg="#0b1220", fg="#e5e7eb", relief="flat", borderwidth=0, highlightthickness=0)
        self.pv_list.pack(fill=tk.BOTH, expand=True, padx=8, pady=8)

        right = ttk.LabelFrame(body, text="Vista Previa y Resumen", style="Card.TLabelframe"); right.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=6, pady=6)
        self.pv_preview = scrolledtext.ScrolledText(right, height=16, bg="#0b1220", fg="#e5e7eb", insertbackground="#93c5fd", relief="flat", borderwidth=0)
        self.pv_preview.pack(fill=tk.BOTH, expand=True, padx=8, pady=8)

    def add_pv_files(self):
        files = filedialog.askopenfilenames(title="Select PV CSV files", filetypes=[("CSV","*.csv"),("All","*.*")])
        if files:
            self.pv_files.extend(files)
            self.pv_list.delete(0, tk.END)
            for p in self.pv_files: self.pv_list.insert(tk.END, os.path.basename(p))
            self.status.set(f"{len(self.pv_files)} ficheros PV añadidos.")

    def clear_pv_files(self):
        self.pv_files = []; self.pv_list.delete(0, tk.END); self.pv_preview.delete(1.0, tk.END); self.pv_df=None
        self.status.set("Lista de PV limpiada.")

    def process_pv(self):
        if not self.pv_files:
            messagebox.showwarning("PV", "Primero debe cargar archivos CSV de PVSyst."); return
        try:
            self.pv_df = load_pv(self.pv_files)
            txt = []
            txt.append("DATOS FOTOVOLTAICOS COMBINADOS\n" + "="*35 + "\n\n")
            txt.append(f"Número de registros: {len(self.pv_df):,}\n")
            txt.append(f"Rango de fechas: {self.pv_df['datetime'].min()} → {self.pv_df['datetime'].max()}\n")
            txt.append(f"Potencia Media: {self.pv_df['pv_power_mw'].mean():.3f} MW\n")
            txt.append(f"Potencia Pico: {self.pv_df['pv_power_mw'].max():.3f} MW\n\n")
            txt.append("Primeras 10 filas:\n" + "-"*20 + "\n")
            txt.append(self.pv_df.head(10).to_string(index=False))
            self.pv_preview.delete(1.0, tk.END); self.pv_preview.insert(1.0, "".join(txt))
            self.update_summary()
            self.status.set("Datos PV procesados correctamente.")
        except Exception as e:
            messagebox.showerror("Error al Procesar PV", str(e))



    # ---- Wind tab
    def _build_tab_wind(self):
        f = ttk.Frame(self.nb); self.nb.add(f, text="  Eólica   ")
        title = ttk.Label(f, text="Carga de Datos Eólicos (WindPRO)", style="Header.TLabel"); title.pack(anchor="w", padx=10, pady=8)

        btns = ttk.Frame(f); btns.pack(fill=tk.X, padx=10, pady=6)
        ttk.Button(btns, text="➕ Añadir Archivos TXT", style="Accent.TButton", command=self.add_wind_files).pack(side=tk.LEFT, padx=5)
        ttk.Button(btns, text="🧹 Limpiar Lista", command=self.clear_wind_files).pack(side=tk.LEFT, padx=5)
        ttk.Button(btns, text="⚙️ Procesar Datos", command=self.process_wind).pack(side=tk.LEFT, padx=5)

        body = ttk.Frame(f); body.pack(fill=tk.BOTH, expand=True, padx=10, pady=6)
        left = ttk.LabelFrame(body, text="Archivos Cargados", style="Card.TLabelframe"); left.pack(side=tk.LEFT, fill=tk.Y, padx=6, pady=6)
        self.wind_list = tk.Listbox(left, height=12, bg="#0b1220", fg="#e5e7eb", relief="flat", borderwidth=0, highlightthickness=0)
        self.wind_list.pack(fill=tk.BOTH, expand=True, padx=8, pady=8)

        right = ttk.LabelFrame(body, text="Vista Previa y Resumen", style="Card.TLabelframe"); right.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=6, pady=6)
        self.wind_preview = scrolledtext.ScrolledText(right, height=16, bg="#0b1220", fg="#e5e7eb", insertbackground="#93c5fd", relief="flat", borderwidth=0)
        self.wind_preview.pack(fill=tk.BOTH, expand=True, padx=8, pady=8)

    def add_wind_files(self):
        files = filedialog.askopenfilenames(title="Select Wind TXT files", filetypes=[("Text","*.txt"),("All","*.*")])
        if files:
            self.wind_files.extend(files)
            self.wind_list.delete(0, tk.END)
            for p in self.wind_files: self.wind_list.insert(tk.END, os.path.basename(p))
            self.status.set(f"{len(self.wind_files)} ficheros eólicos añadidos.")

    def clear_wind_files(self):
        self.wind_files = []; self.wind_list.delete(0, tk.END); self.wind_preview.delete(1.0, tk.END); self.wind_df=None
        self.status.set("Lista de archivos eólicos limpiada.")

    def process_wind(self):
        if not self.wind_files:
            messagebox.showwarning("Eólica", "Primero debe cargar archivos TXT de WindPRO."); return
        try:
            self.wind_df = load_wind(self.wind_files)
            txt = []
            txt.append("DATOS EÓLICOS COMBINADOS\n" + "="*30 + "\n\n")
            txt.append(f"Número de registros: {len(self.wind_df):,}\n")
            txt.append(f"Rango de fechas: {self.wind_df['datetime'].min()} → {self.wind_df['datetime'].max()}\n")
            txt.append(f"Potencia Media: {self.wind_df['wind_power_mw'].mean():.3f} MW\n")
            txt.append(f"Potencia Pico: {self.wind_df['wind_power_mw'].max():.3f} MW\n\n")
            txt.append("Primeras 10 filas:\n" + "-"*20 + "\n")
            txt.append(self.wind_df.head(10).to_string(index=False))
            self.wind_preview.delete(1.0, tk.END); self.wind_preview.insert(1.0, "".join(txt))
            self.update_summary()
            self.status.set("Datos eólicos procesados correctamente.")
        except Exception as e:
            messagebox.showerror("Error al Procesar Eólica", str(e))

    # ---- Prices tab
    def _build_tab_prices(self):
        f = ttk.Frame(self.nb); self.nb.add(f, text="  Precios (TPY)   ")
        title = ttk.Label(f, text="Precios de Mercado (OMIE) y Año Típico de Precios (TPY)", style="Header.TLabel"); title.pack(anchor="w", padx=10, pady=8)

        grid = ttk.LabelFrame(f, text="Parámetros TPY", style="Card.TLabelframe"); grid.pack(fill=tk.X, padx=10, pady=6)
        self.price_years = tk.StringVar(value=str(dt.date.today().year))
        self.tpy_base_year = tk.IntVar(value=2019)
        self.tpy_mode = tk.StringVar(value="monthly")
        self.topN = tk.IntVar(value=50)

        def row(lbl, var, col=0, width=20):
            r = ttk.Frame(grid); r.pack(fill=tk.X, padx=6, pady=3)
            ttk.Label(r, text=lbl, width=22, anchor="e").pack(side=tk.LEFT)
            ttk.Entry(r, textvariable=var, width=width).pack(side=tk.LEFT, padx=6)

        row("Años a descargar (,)", self.price_years)
        row("Año base para TPY", self.tpy_base_year, width=10)
        rmode = ttk.Frame(grid); rmode.pack(fill=tk.X, padx=6, pady=3)
        ttk.Label(rmode, text="Modo de selección", width=22, anchor="e").pack(side=tk.LEFT)
        ttk.Combobox(rmode, textvariable=self.tpy_mode, values=("monthly","single_year"), state="readonly", width=14).pack(side=tk.LEFT, padx=6)
        row("Top N horas (stats)", self.topN, width=10)

        btns = ttk.Frame(f); btns.pack(fill=tk.X, padx=10, pady=6)
        ttk.Button(btns, text="⬇ Descargar Precios", style="Accent.TButton", command=self.on_download_prices).pack(side=tk.LEFT, padx=6)
        ttk.Button(btns, text="⚙️ Generar TPY", command=self.on_generate_tpy_prices).pack(side=tk.LEFT, padx=6)
        ttk.Button(btns, text="💾 Exportar TPY", command=self.on_export_tpy).pack(side=tk.LEFT, padx=6)
        ttk.Button(btns, text="📈 Ver Estadísticas", command=self.on_show_price_stats).pack(side=tk.LEFT, padx=6)
        ttk.Button(btns, text="📂 Cargar CSV", command=self.on_load_exported_prices).pack(side=tk.LEFT, padx=6)

        split = ttk.PanedWindow(f, orient=tk.HORIZONTAL)
        split.pack(fill=tk.BOTH, expand=True, padx=10, pady=6)

        left = ttk.LabelFrame(split, text="Información y Estadísticas", style="Card.TLabelframe")
        right = ttk.LabelFrame(split, text="Gráfico de Precios", style="Card.TLabelframe")
        split.add(left, weight=1); split.add(right, weight=2)

        self.prices_text = scrolledtext.ScrolledText(left, height=26, bg="#0b1220", fg="#e5e7eb", insertbackground="#93c5fd", relief="flat", borderwidth=0)
        self.prices_text.pack(fill=tk.BOTH, expand=True, padx=8, pady=8)

        self.price_chart = ttk.Frame(right)
        self.price_chart.pack(fill=tk.BOTH, expand=True, padx=8, pady=8)

    def _parse_years(self) -> List[int]:
        ys = []
        for tok in str(self.price_years.get()).replace(";", ",").split(","):
            t = tok.strip()
            if not t: continue
            try: ys.append(int(t))
            except: pass
        return sorted(list(set(ys)))

    def on_download_prices(self):
        years = self._parse_years()
        if not years:
            messagebox.showwarning("Precios", "Introduzca uno o más años válidos."); return
        try:
            self.status.set(f"Descargando precios para los años: {years}...")
            self.root.update_idletasks()
            self.price_df = download_omie_prices_years(years)
            if self.price_df is None or self.price_df.empty:
                messagebox.showwarning("Precios", "No se pudieron descargar datos para los años seleccionados."); return

            txt = []
            txt.append("PRECIOS OMIE DESCARGADOS\n" + "="*30 + "\n\n")
            txt.append(f"Registros: {len(self.price_df):,}\n")
            txt.append(f"Rango: {self.price_df['datetime'].min()} → {self.price_df['datetime'].max()}\n")
            p = self.price_df["price_eur_mwh"]
            txt.append(f"Precio Medio/Min/Max (€/MWh): {p.mean():.2f} / {p.min():.2f} / {p.max():.2f}\n\n")
            txt.append("Primeras 10 filas:\n" + "-"*20 + "\n")
            txt.append(self.price_df.head(10).to_string(index=False))
            self.prices_text.delete(1.0, tk.END); self.prices_text.insert(1.0, "".join(txt))

            df = self.price_df.copy()
            plot_series(self.price_chart, df["datetime"], {"Precio (€/MWh)": df["price_eur_mwh"].rolling(24*7, min_periods=1).mean()},
                        f"OMIE Precios (Media móvil 7 días) - {', '.join(map(str, years))}", date_fmt="%Y-%b")
            self.status.set("Precios OMIE descargados correctamente.")
        except Exception as e:
            messagebox.showerror("Error de Descarga", str(e))
            self.status.set("Fallo en la descarga de precios.")

    def on_load_exported_prices(self):
        path = filedialog.askopenfilename(title="Seleccionar archivo CSV de precios", filetypes=[("CSV","*.csv"),("All","*.*")])
        if not path: return
        try:
            self.price_df = load_exported_price_csv(path)
            if self.price_df is None or self.price_df.empty:
                messagebox.showwarning("Precios", "No se pudieron parsear datos del archivo."); return

            txt = []
            txt.append("PRECIOS IMPORTADOS DE CSV\n" + "="*30 + "\n\n")
            txt.append(f"Registros: {len(self.price_df):,}\n")
            txt.append(f"Rango: {self.price_df['datetime'].min()} → {self.price_df['datetime'].max()}\n")
            p = self.price_df["price_eur_mwh"]
            txt.append(f"Precio Medio/Min/Max (€/MWh): {p.mean():.2f} / {p.min():.2f} / {p.max():.2f}\n\n")
            txt.append("Primeras 10 filas:\n" + "-"*20 + "\n")
            txt.append(self.price_df.head(10).to_string(index=False))
            self.prices_text.delete(1.0, tk.END); self.prices_text.insert(1.0, "".join(txt))

            plot_series(self.price_chart, self.price_df["datetime"],
                        {"Precio (€/MWh)": self.price_df["price_eur_mwh"].rolling(24*7, min_periods=1).mean()},
                        "Precios Importados (Media móvil 7 días)", date_fmt="%Y-%b")
            self.status.set("Precios importados de CSV correctamente.")
        except Exception as e:
            messagebox.showerror("Error al Importar", str(e))

    def on_generate_tpy_prices(self):
        if self.price_df is None or self.price_df.empty:
            messagebox.showwarning("TPY", "Primero debe descargar o cargar los precios de mercado."); return
        try:
            self.status.set("Generando TPY...")
            self.root.update_idletasks()
            tpy, month_map, diag = generate_tpy(self.price_df, base_year=self.tpy_base_year.get(), mode=self.tpy_mode.get())
            if tpy is None or tpy.empty:
                messagebox.showwarning("TPY", "No se pudo generar el TPY. Revise los datos de entrada."); return

            self.tpy_df = tpy; self.tpy_map = month_map; self.tpy_diag_df = diag

            txt = []
            txt.append("RESUMEN AÑO TÍPICO DE PRECIOS (TPY)\n" + "="*40 + "\n\n")
            txt.append(f"Horas: {len(tpy):,}\n")
            txt.append(f"Rango: {tpy['datetime'].min()} → {tpy['datetime'].max()}\n")
            p = tpy["price_eur_mwh"]
            txt.append(f"Precio Medio/Min/Max (€/MWh): {p.mean():.2f} / {p.min():.2f} / {p.max():.2f}\n\n")
            txt.append("Mapa de meses (Mes → Año elegido):\n" + "-"*35 + "\n")
            if self.tpy_map:
                for m in range(1,13):
                    if m in self.tpy_map: txt.append(f"  Mes {m:02d} → Año {self.tpy_map[m]}\n")
            if diag is not None and not diag.empty:
                txt.append("\nError del precio medio vs. media histórica mensual:\n" + "-"*55 + "\n")
                show = ["month","chosen_year","avg_price_eur_mwh","lt_avg_price_eur_mwh","error_pct"]
                txt.append(diag[show].to_string(index=False))
            self.prices_text.delete(1.0, tk.END); self.prices_text.insert(1.0, "".join(txt))

            df = self.tpy_df.copy()
            plot_series(self.price_chart, df["datetime"],
                        {"Precio TPY (€/MWh)": df["price_eur_mwh"].rolling(24*7, min_periods=1, center=True).mean()},
                        "Año Típico de Precios (TPY) - Media móvil 7 días")
            self.status.set("Año Típico de Precios (TPY) generado.")
        except Exception as e:
            messagebox.showerror("Error al Generar TPY", str(e))
            self.status.set("Fallo en la generación de TPY.")

    def on_export_tpy(self):
        if self.tpy_df is None or self.tpy_df.empty:
            messagebox.showwarning("TPY", "Primero debe generar un TPY."); return
        path = filedialog.asksaveasfilename(defaultextension=".csv", filetypes=[("CSV","*.csv")], title="Guardar TPY como CSV...")
        if not path: return
        try:
            export_tpy_prices_csv(self.tpy_df, path)
            messagebox.showinfo("TPY", f"TPY exportado correctamente a:\n{os.path.basename(path)}")
        except Exception as e:
            messagebox.showerror("Error al Exportar", str(e))

    def on_show_price_stats(self):
        if self.price_df is None or self.price_df.empty:
            messagebox.showwarning("Estadísticas", "Primero debe descargar o cargar los precios de mercado."); return
        try:
            n = max(1, int(self.topN.get()))
        except Exception:
            n = 50
        st = price_stats(self.price_df, top_n_ts=n)

        txt = []
        txt.append("ESTADÍSTICAS DE PRECIOS\n" + "="*30 + "\n\n")
        txt.append("Perfil horario de precios (€/MWh):\n" + "-"*40 + "\n")
        txt.append(st["hourly_bands"].round(2).to_string(index=False)); txt.append("\n\n")
        txt.append("Ranking de horas más valiosas del día:\n" + "-"*40 + "\n")
        txt.append(st["value_hour_ranking"].round(2).to_string(index=False)); txt.append("\n\n")
        txt.append(f"Top {n} horas más caras:\n" + "-"*25 + "\n")
        txt.append(st["top_hours_ts"].head(n).round(2).to_string(index=False)); txt.append("\n\n")
        txt.append(f"Top {n} horas más baratas:\n" + "-"*25 + "\n")
        txt.append(st["bottom_hours_ts"].head(n).round(2).to_string(index=False)); txt.append("\n\n")
        txt.append("Días con la media de precio más alta (Top 15):\n" + "-"*50 + "\n")
        txt.append(st["daily_avg"].head(15).round(2).to_string(index=False))
        self.prices_text.delete(1.0, tk.END); self.prices_text.insert(1.0, "".join(txt))
        self.status.set("Estadísticas de precios mostradas.")

    # ---- HTY tab
    def _build_tab_hty(self):
        f = ttk.Frame(self.nb); self.nb.add(f, text="  HTY   ")
        title = ttk.Label(f, text="Año Típico Híbrido (HTY)", style="Header.TLabel"); title.pack(anchor="w", padx=10, pady=8)

        g = ttk.LabelFrame(f, text="Parámetros HTY", style="Card.TLabelframe"); g.pack(fill=tk.X, padx=10, pady=6)
        self.wPV = tk.DoubleVar(value=0.35)
        self.wW  = tk.DoubleVar(value=0.35)
        self.wR  = tk.DoubleVar(value=0.15)
        self.wRho= tk.DoubleVar(value=0.15)
        self.baseYear = tk.IntVar(value=2019)
        self.mode = tk.StringVar(value="monthly")
        self.energy_tol = tk.DoubleVar(value=5.0)
        self.enforce_tol = tk.BooleanVar(value=True)
        self.fs_strict = tk.BooleanVar(value=True)

        def row(parent, label, var, width=12):
            r = ttk.Frame(parent); r.pack(fill=tk.X, padx=6, pady=3)
            ttk.Label(r, text=label, width=18, anchor="e").pack(side=tk.LEFT)
            ttk.Entry(r, textvariable=var, width=width).pack(side=tk.LEFT, padx=6)

        row(g, "Peso PV (wPV)", self.wPV); row(g, "Peso Eólica (wW)", self.wW)
        row(g, "Peso Rampas (wR)", self.wR); row(g, "Peso Correlación (wRho)", self.wRho)
        row(g, "Año base", self.baseYear, width=10)

        rmode = ttk.Frame(g); rmode.pack(fill=tk.X, padx=6, pady=3)
        ttk.Label(rmode, text="Modo Selección", width=18, anchor="e").pack(side=tk.LEFT)
        ttk.Combobox(rmode, textvariable=self.mode, values=("monthly","single_year"), state="readonly", width=14).pack(side=tk.LEFT, padx=6)
        row(g, "Tolerancia Energía (%)", self.energy_tol, width=10)

        toggles = ttk.Frame(g); toggles.pack(fill=tk.X, padx=6, pady=3)
        ttk.Checkbutton(toggles, text="Forzar Tolerancia", variable=self.enforce_tol).pack(side=tk.LEFT, padx=25)
        ttk.Checkbutton(toggles, text="Distancia FS Estricta", variable=self.fs_strict).pack(side=tk.LEFT, padx=6)

        btns = ttk.Frame(f); btns.pack(fill=tk.X, padx=10, pady=6)
        ttk.Button(btns, text="⚙️ Generar HTY", style="Accent.TButton", command=self.on_generate_hty).pack(side=tk.LEFT, padx=6)
        ttk.Button(btns, text="💾 Exportar HTY", command=self.on_export_hty).pack(side=tk.LEFT, padx=6)

        split = ttk.PanedWindow(f, orient=tk.HORIZONTAL); split.pack(fill=tk.BOTH, expand=True, padx=10, pady=6)
        left = ttk.LabelFrame(split, text="Resumen y Diagnóstico", style="Card.TLabelframe")
        right = ttk.LabelFrame(split, text="Gráfico HTY", style="Card.TLabelframe")
        split.add(left, weight=1); split.add(right, weight=2)

        self.hty_text = scrolledtext.ScrolledText(left, height=26, bg="#0b1220", fg="#e5e7eb", insertbackground="#93c5fd", relief="flat", borderwidth=0)
        self.hty_text.pack(fill=tk.BOTH, expand=True, padx=8, pady=8)

        self.hty_chart = ttk.Frame(right); self.hty_chart.pack(fill=tk.BOTH, expand=True, padx=8, pady=8)

    def on_generate_hty(self):
        if self.hybrid_df is None:
            if self.pv_df is None or self.wind_df is None:
                messagebox.showwarning("HTY", "Primero debe cargar y procesar los datos de PV y Eólica."); return
            self.hybrid_df = make_hybrid_df(self.pv_df, self.wind_df)
        try:
            self.status.set("Generando HTY...")
            self.root.update_idletasks()
            weights = dict(wPV=self.wPV.get(), wW=self.wW.get(), wR=self.wR.get(), wRho=self.wRho.get())
            hty, month_map, energy_df = generate_hty(
                self.hybrid_df, weights=weights, base_year=self.baseYear.get(),
                mode=self.mode.get(), energy_tolerance_pct=self.energy_tol.get(),
                enforce_tolerance=self.enforce_tol.get(), fs_strict=self.fs_strict.get()
            )
            if hty is None or hty.empty:
                messagebox.showwarning("HTY", "No se pudo generar el HTY."); return

            self.hty_df = hty; self.hty_map = month_map; self.hty_energy_df = energy_df

            txt = []
            txt.append("RESUMEN AÑO TÍPICO HÍBRIDO (HTY)\n" + "="*35 + "\n\n")
            txt.append(f"Horas: {len(hty):,}\n")
            txt.append(f"Rango: {hty['datetime'].min()} → {hty['datetime'].max()}\n")
            txt.append(f"Potencia Media PV/Eólica/Total (MW): {hty['pv_power_mw'].mean():.3f} / {hty['wind_power_mw'].mean():.3f} / {hty['total_power_mw'].mean():.3f}\n")
            txt.append(f"Potencia Pico PV/Eólica/Total (MW): {hty['pv_power_mw'].max():.3f} / {hty['wind_power_mw'].max():.3f} / {hty['total_power_mw'].max():.3f}\n\n")
            txt.append("Mapa de meses (Mes → Año elegido):\n" + "-"*35 + "\n")
            if self.hty_map:
                for m in range(1,13):
                    if m in self.hty_map:
                        txt.append(f"  Mes {m:02d} → Año {self.hty_map[m]}\n")
            txt.append("\nError de energía vs. media histórica mensual:\n" + "-"*50 + "\n")
            if energy_df is not None and not energy_df.empty:
                show_cols = ["month","chosen_year","total_energy_mwh","total_error_pct"]
                txt.append(energy_df[show_cols].to_string(index=False))
            self.hty_text.delete(1.0, tk.END); self.hty_text.insert(1.0, "".join(txt))

            df = self.hty_df.copy()
            plot_series(self.hty_chart, df["datetime"],
                        {"PV (MW)": df["pv_power_mw"].rolling(24, min_periods=1).mean(),
                         "Eólica (MW)": df["wind_power_mw"].rolling(24, min_periods=1).mean(),
                         "Total (MW)": df["total_power_mw"].rolling(24, min_periods=1).mean()},
                        "Producción HTY (Media móvil 24h)")
            self.status.set("HTY generado correctamente.")
        except Exception as e:
            messagebox.showerror("Error al Generar HTY", str(e))
            self.status.set("Fallo en la generación de HTY.")

    def on_export_hty(self):
        if self.hty_df is None or self.hty_df.empty:
            messagebox.showwarning("HTY", "Primero debe generar un HTY."); return
        path = filedialog.asksaveasfilename(defaultextension=".csv", filetypes=[("CSV","*.csv")], title="Guardar HTY como CSV...")
        if not path: return
        try:
            df = self.hty_df.copy()
            for c in ["pv_power_mw","wind_power_mw","total_power_mw"]:
                df[c] = pd.to_numeric(df[c], errors="coerce").round(3)
            df.to_csv(path, index=False)
            messagebox.showinfo("HTY", f"HTY exportado correctamente a:\n{os.path.basename(path)}")
        except Exception as e:
            messagebox.showerror("Error al Exportar", str(e))

    # ---- Summary tab (OPS)
    def _build_tab_summary(self):
        f = ttk.Frame(self.nb); self.nb.add(f, text="  Resumen y OPS   ")
        title = ttk.Label(f, text="Resumen de Datos y Ensamblaje de Series Operacionales (OPS)", style="Header.TLabel"); title.pack(anchor="w", padx=10, pady=8)

        btns = ttk.Frame(f); btns.pack(fill=tk.X, padx=10, pady=6)
        ttk.Button(btns, text="🧩 Ensamblar OPS", style="Accent.TButton", command=self.on_assemble_ops).pack(side=tk.LEFT, padx=6)
        ttk.Button(btns, text="💾 Exportar OPS", command=self.on_export_ops).pack(side=tk.LEFT, padx=6)

        split = ttk.PanedWindow(f, orient=tk.HORIZONTAL); split.pack(fill=tk.BOTH, expand=True, padx=10, pady=6)
        left = ttk.LabelFrame(split, text="Resumen de Datos Cargados", style="Card.TLabelframe")
        right = ttk.LabelFrame(split, text="Gráfico de OPS (Producción vs. Precio)", style="Card.TLabelframe")
        split.add(left, weight=1); split.add(right, weight=2)

        self.summary_txt = scrolledtext.ScrolledText(left, height=28, bg="#0b1220", fg="#e5e7eb", insertbackground="#93c5fd", relief="flat", borderwidth=0)
        self.summary_txt.pack(fill=tk.BOTH, expand=True, padx=8, pady=8)

        self.ops_chart = ttk.Frame(right); self.ops_chart.pack(fill=tk.BOTH, expand=True, padx=8, pady=8)
        self.update_summary()  # Initial call

    def update_summary(self):
        if not hasattr(self, "summary_txt"): return
        lines = ["RESUMEN DE DATOS\n" + "="*20 + "\n\n"]
        has_pv = self.pv_df is not None and not self.pv_df.empty
        has_wind = self.wind_df is not None and not self.wind_df.empty

        if has_pv:
            lines.append("✓ DATOS FOTOVOLTAICOS\n")
            lines.append(f"  - Registros: {len(self.pv_df):,}\n")
            lines.append(f"  - Rango: {self.pv_df['datetime'].min().date()} → {self.pv_df['datetime'].max().date()}\n\n")
        else:
            lines.append("✗ DATOS FOTOVOLTAICOS (no cargados)\n\n")

        if has_wind:
            lines.append("✓ DATOS EÓLICOS\n")
            lines.append(f"  - Registros: {len(self.wind_df):,}\n")
            lines.append(f"  - Rango: {self.wind_df['datetime'].min().date()} → {self.wind_df['datetime'].max().date()}\n\n")
        else:
            lines.append("✗ DATOS EÓLICOS (no cargados)\n\n")

        if has_pv and has_wind:
            self.hybrid_df = make_hybrid_df(self.pv_df, self.wind_df)
            lines.append("✓ DATOS HÍBRIDOS (PV + Eólica)\n")
            lines.append(f"  - Registros (intersección): {len(self.hybrid_df):,}\n")
            lines.append(f"  - Potencia Media Total: {self.hybrid_df['total_power_mw'].mean():.3f} MW\n")
            lines.append(f"  - Correlación PV/Eólica: {self.hybrid_df['pv_power_mw'].corr(self.hybrid_df['wind_power_mw']):.3f}\n\n")

        self.summary_txt.configure(state=tk.NORMAL)
        self.summary_txt.delete(1.0, tk.END)
        self.summary_txt.insert(1.0, "".join(lines))
        self.summary_txt.configure(state=tk.DISABLED)
        self.status.set("Resumen actualizado.")

    def on_assemble_ops(self):
        if self.hty_df is None or self.hty_df.empty:
            messagebox.showwarning("OPS", "Primero debe generar un HTY en la pestaña 'HTY'."); return
        if self.tpy_df is None or self.tpy_df.empty:
            messagebox.showwarning("OPS", "Primero debe generar un TPY en la pestaña 'Precios (TPY)'."); return
        try:
            self.status.set("Ensamblando series OPS...")
            self.root.update_idletasks()
            cal_year = int(self.baseYear.get())  # Use HTY base year for consistency
            self.ops_df = assemble_ops_df(self.hty_df, self.tpy_df, cal_year)

            na_cnt = int(self.ops_df.isna().sum().sum())
            txt = []
            txt.append("SERIES OPERACIONALES (OPS) ENSAMBLADAS\n" + "="*45 + "\n\n")
            txt.append(f"Total de Horas: {len(self.ops_df):,}\n")
            txt.append(f"Rango de Fechas: {self.ops_df['datetime'].min()} → {self.ops_df['datetime'].max()}\n")
            if na_cnt > 0: txt.append(f"Aviso: {na_cnt} valores ausentes fueron interpolados.\n")
            txt.append(f"Precio Medio Anual: {self.ops_df['price_eur_mwh'].mean():.2f} €/MWh\n")
            txt.append(f"Producción Media Total: {self.ops_df['total_power_mw'].mean():.3f} MW\n\n")
            txt.append("Primeras 10 filas del OPS:\n" + "-"*30 + "\n")
            txt.append(self.ops_df.head(10).to_string(index=False))

            self.summary_txt.configure(state=tk.NORMAL)
            self.summary_txt.delete(1.0, tk.END)
            self.summary_txt.insert(1.0, "".join(txt))
            self.summary_txt.configure(state=tk.DISABLED)

            df = self.ops_df.copy()
            plot_series(self.ops_chart, df["datetime"],
                        {"Producción Total (MW)": df["total_power_mw"].rolling(24, min_periods=1).mean(),
                         "Precio (€/MWh)": df["price_eur_mwh"].rolling(24, min_periods=1).mean()},
                        "Visión General de OPS (Media móvil 24h)")
            self.status.set("OPS ensamblado y listo para análisis.")
        except Exception as e:
            messagebox.showerror("Error al Ensamblar OPS", str(e))
            self.status.set("Fallo en el ensamblaje de OPS.")

    def on_export_ops(self):
        if self.ops_df is None or self.ops_df.empty:
            messagebox.showwarning("OPS", "Primero ensamble el dataset OPS."); return
        path = filedialog.asksaveasfilename(defaultextension=".csv", filetypes=[("CSV","*.csv")], title="Guardar OPS como CSV...")
        if not path: return
        try:
            df = self.ops_df.copy()
            for c in ["pv_power_mw","wind_power_mw","total_power_mw"]:
                df[c] = pd.to_numeric(df[c], errors="coerce").round(3)
            df["price_eur_mwh"] = pd.to_numeric(df["price_eur_mwh"], errors="coerce").round(2)
            df.to_csv(path, index=False)
            messagebox.showinfo("OPS", f"Dataset OPS exportado correctamente a:\n{os.path.basename(path)}")
        except Exception as e:
            messagebox.showerror("Error al Exportar OPS", str(e))

    # ---- Analytics tab: Curtailment & Tables
# Reemplaza este método completo en tu código
    def _build_tab_analytics(self):
        f = ttk.Frame(self.nb); self.nb.add(f, text="  Análisis   ")
        title = ttk.Label(f, text="Análisis de Curtailment y Gráficos Adicionales", style="Header.TLabel"); title.pack(anchor="w", padx=10, pady=8)

        params = ttk.LabelFrame(f, text="Parámetros de Análisis", style="Card.TLabelframe"); params.pack(fill=tk.X, padx=10, pady=6)
        self.Pcap = tk.DoubleVar(value=50.0)
        self.p_thr = tk.DoubleVar(value=10.0)
        r1 = ttk.Frame(params); r1.pack(fill=tk.X, padx=6, pady=3)
        ttk.Label(r1, text="Límite en PoC (MW)", width=25, anchor="e").pack(side=tk.LEFT)
        ttk.Entry(r1, textvariable=self.Pcap, width=12).pack(side=tk.LEFT, padx=8)
        r2 = ttk.Frame(params); r2.pack(fill=tk.X, padx=6, pady=3)
        ttk.Label(r2, text="Umbral de precio bajo (€/MWh)", width=25, anchor="e").pack(side=tk.LEFT)
        ttk.Entry(r2, textvariable=self.p_thr, width=12).pack(side=tk.LEFT, padx=8)

        # --- CÓDIGO DE BOTONES CORREGIDO ---
        btns = ttk.Frame(f); btns.pack(fill=tk.X, padx=10, pady=6)

        # Tus 4 botones originales, restaurados
        ttk.Button(btns, text="📊 Calcular Tabla de Curtailment", style="Accent.TButton", command=self.on_compute_curtailment).pack(side=tk.LEFT, padx=6)
        ttk.Button(btns, text="📈 Graficar Curtailment", command=self.on_plot_curtailment).pack(side=tk.LEFT, padx=6)
        ttk.Button(btns, text="📈 Graficar Precios TPY", command=self.on_plot_prices_big).pack(side=tk.LEFT, padx=6)
        ttk.Button(btns, text="📈 Graficar Producción HTY", command=self.on_plot_hty_big).pack(side=tk.LEFT, padx=6)

        # Los 2 nuevos botones, añadidos correctamente al final y con el texto corregido
        ttk.Button(btns, text="📈 Correlación y Perfil", command=self.on_open_correlation_window).pack(side=tk.LEFT, padx=6)
        ttk.Button(btns, text=" Matriz de Curtailment", command=self.on_open_curtailment_matrix_window).pack(side=tk.LEFT, padx=6)

        split = ttk.PanedWindow(f, orient=tk.HORIZONTAL); split.pack(fill=tk.BOTH, expand=True, padx=10, pady=6)
        left = ttk.LabelFrame(split, text="Tabla de Curtailment Mensual", style="Card.TLabelframe")
        right = ttk.LabelFrame(split, text="Gráfico de Análisis", style="Card.TLabelframe")
        split.add(left, weight=2); split.add(right, weight=3)

        self.curt_table_frame = ttk.Frame(left)
        self.curt_table_frame.pack(fill=tk.BOTH, expand=True, padx=8, pady=8)

        self.analytics_chart = ttk.Frame(right)
        self.analytics_chart.pack(fill=tk.BOTH, expand=True, padx=8, pady=8)

    def _compute_curtailment_table(self) -> pd.DataFrame:
        if self.ops_df is None or self.ops_df.empty:
            return pd.DataFrame()
        df = self.ops_df.copy()
        df["month"] = df["datetime"].dt.to_period("M").dt.to_timestamp()
        dt_h = 1.0

        # Technical and economic curtailment (baseline: no BESS)
        G = float(self.Pcap.get())
        p_thr = float(self.p_thr.get())

        export_cap = np.minimum(df["total_power_mw"].values, G)  # exportable if price allowed
        tech_curt = np.maximum(df["total_power_mw"].values - G, 0.0)  # > G cannot be exported
        econ_curt = np.where(df["price_eur_mwh"].values < p_thr, export_cap, 0.0)

        df["Curt_Tech_MW"] = tech_curt
        df["Curt_Econ_MW"] = econ_curt
        df["GrossGen_MW"] = df["total_power_mw"].values

        agg = (df.groupby("month")[["Curt_Tech_MW","Curt_Econ_MW","GrossGen_MW"]]
               .sum()
               .rename(columns={"Curt_Tech_MW":"Tech_MWh","Curt_Econ_MW":"Econ_MWh","GrossGen_MW":"Gross_MWh"}))
        agg["Total_MWh"] = agg["Tech_MWh"] + agg["Econ_MWh"]
        agg["Curt_%_of_Gross"] = 100.0 * agg["Total_MWh"] / agg["Gross_MWh"].replace(0.0, np.nan)
        agg = agg.reset_index()
        return agg

    def on_compute_curtailment(self):
        if self.ops_df is None or self.ops_df.empty:
            messagebox.showwarning("Análisis", "Primero ensamble OPS en la pestaña 'Resumen y OPS'."); return
        table = self._compute_curtailment_table()
        if table is None or table.empty:
            messagebox.showwarning("Análisis", "No hay datos para calcular el curtailment."); return
        # Round and show
        show = table.copy()
        for c in ["Tech_MWh","Econ_MWh","Total_MWh","Gross_MWh","Curt_%_of_Gross"]:
            show[c] = pd.to_numeric(show[c], errors="coerce").round(2)
        treeview_from_df(self.curt_table_frame, show, height=14)
        self.status.set("Tabla de curtailment mensual calculada.")

    def on_plot_curtailment(self):
        table = self._compute_curtailment_table()
        if table is None or table.empty:
            messagebox.showwarning("Gráfico", "Calcule primero la tabla de curtailment."); return
        x = pd.to_datetime(table["month"])
        ys = {
            "Curt. Técnica (MWh)": table["Tech_MWh"].values,
            "Curt. Económica (MWh)": table["Econ_MWh"].values,
            "Total (MWh)": table["Total_MWh"].values
        }
        plot_series(self.analytics_chart, x, ys, f"Curtailment Mensual — PoC={self.Pcap.get()} MW, p<{self.p_thr.get()} €/MWh", date_fmt="%Y-%b")
        self.status.set("Gráfico de curtailment actualizado.")

    def on_plot_prices_big(self):
        if self.tpy_df is None or self.tpy_df.empty:
            messagebox.showwarning("TPY", "Primero genere el TPY en la pestaña 'Precios (TPY)'."); return
        df = self.tpy_df.copy()
        plot_series(self.analytics_chart, df["datetime"],
                    {"Precio TPY (€/MWh)": df["price_eur_mwh"].rolling(24*7, min_periods=1).mean()},
                    "OMIE — Precio TPY (Media móvil 7 días)", date_fmt="%Y-%b")
        self.status.set("Gráfico de TPY mostrado.")

    def on_plot_hty_big(self):
        if self.hty_df is None or self.hty_df.empty:
            messagebox.showwarning("HTY", "Primero genere el HTY en la pestaña 'HTY'."); return
        df = self.hty_df.copy()
        plot_series(self.analytics_chart, df["datetime"],
                    {"PV (MW)": df["pv_power_mw"].rolling(24, min_periods=1).mean(),
                     "Eólica (MW)": df["wind_power_mw"].rolling(24, min_periods=1).mean(),
                     "Total (MW)": df["total_power_mw"].rolling(24, min_periods=1).mean()},
                    "HTY — Producción (Media móvil 24h)", date_fmt="%Y-%b")
        self.status.set("Gráfico de HTY mostrado.")


# 1. REEMPLAZA el método de correlación por esta versión simplificada (sin pestañas)
    def on_open_correlation_window(self):
        if self.hybrid_df is None or self.hybrid_df.empty:
            messagebox.showwarning("Correlación", "Primero cargue y procese datos de PV y Eólica.")
            return

        try:
            df = self.hybrid_df.copy()
            hourly_corr = df['pv_power_mw'].corr(df['wind_power_mw'])
            monthly_df = df.set_index('datetime')[['pv_power_mw', 'wind_power_mw']].resample('ME').sum()
            monthly_corr = monthly_df['pv_power_mw'].corr(monthly_df['wind_power_mw']) if len(monthly_df) >= 2 else float('nan')
            df['hour'] = df['datetime'].dt.hour
            daily_profile = df.groupby('hour')[['pv_power_mw', 'wind_power_mw']].mean().reset_index()

            corr_window = tk.Toplevel(self.root)
            corr_window.title("Análisis de Correlación y Perfil Diario")
            corr_window.geometry("950x850")
            corr_window.configure(bg="#0f172a")

            results_card = ttk.LabelFrame(corr_window, text="Coeficiente de Correlación de Pearson", style="Card.TLabelframe")
            results_card.pack(fill=tk.X, padx=10, pady=(10, 5))
            results_text = scrolledtext.ScrolledText(results_card, height=6, wrap='word', bg="#0b1220", fg="#e5e7eb", relief="flat", borderwidth=0, font=("Courier New", 10))
            results_text.pack(fill=tk.X, expand=True, padx=8, pady=8)
            report = (f"Correlación Horaria: {hourly_corr:.4f}\n" f"Correlación Mensual: {monthly_corr:.4f}")
            results_text.insert(tk.END, report)
            results_text.config(state='disabled')

            table_card = ttk.LabelFrame(corr_window, text="Tabla de Datos del Perfil Diario Promedio (MW)", style="Card.TLabelframe")
            table_card.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)
            df_tabla = daily_profile.copy()
            df_tabla.rename(columns={'hour': 'Hora', 'pv_power_mw': 'PV Media (MW)', 'wind_power_mw': 'Eólica Media (MW)'}, inplace=True)
            treeview_from_df(table_card, df_tabla.round(3), height=10)

            plot_card = ttk.LabelFrame(corr_window, text="Gráfico del Perfil Diario Promedio (0-23h)", style="Card.TLabelframe")
            plot_card.pack(fill=tk.BOTH, expand=True, padx=10, pady=(5, 10))
            fig = Figure(figsize=(8, 5.5), dpi=100)
            fig.patch.set_facecolor("#0f172a")
            ax = fig.add_subplot(111)
            ax.set_facecolor("#1e293b")
            ax.plot(daily_profile['hour'], daily_profile['pv_power_mw'], label='PV Promedio (MW)', color="#fbbf24", linewidth=2)
            ax.plot(daily_profile['hour'], daily_profile['wind_power_mw'], label='Eólica Promedio (MW)', color="#38bdf8", linewidth=2)
            ax.set_title('Perfil Diario Promedio: PV vs. Eólica', color="white", weight="bold")
            ax.set_xlabel('Hora del Día', color="#cbd5e1")
            ax.set_ylabel('Potencia Media (MW)', color="#cbd5e1")
            ax.grid(True, color="#475569", linestyle='--', linewidth=0.5)
            ax.tick_params(axis='x', colors="#cbd5e1")
            ax.tick_params(axis='y', colors="#cbd5e1")
            ax.set_xticks(range(0, 24, 2))
            ax.set_xlim(0, 23)
            for spine in ax.spines.values():
                spine.set_edgecolor("#94a3b8")
            legend = ax.legend(loc="upper right", fontsize=9)
            legend.get_frame().set_facecolor("#0f172a")
            legend.get_frame().set_edgecolor("#475569")
            for text in legend.get_texts():
                text.set_color("#e5e7eb")
            fig.tight_layout()
            canvas = FigureCanvasTkAgg(fig, master=plot_card)
            canvas.draw()
            canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True, padx=8, pady=8)
        except Exception as e:
            messagebox.showerror("Error de Análisis", f"Ocurrió un error: {e}")

    # 2. AÑADE este nuevo método para la ventana de la matriz
    def on_open_curtailment_matrix_window(self):
        if self.ops_df is None or self.ops_df.empty:
            messagebox.showwarning("Análisis", "Se requieren las series OPS para el análisis de curtailment. Por favor, ensamble OPS primero.")
            return

        try:
            matrix_window = tk.Toplevel(self.root)
            matrix_window.title("Matriz de Energía Recortada (Curtailment)")
            matrix_window.geometry("1000x750")
            matrix_window.configure(bg="#0f172a")

            card = ttk.LabelFrame(matrix_window, text="Curtailment Total (Técnico + Económico) en MWh", style="Card.TLabelframe")
            card.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

            df = self.ops_df.copy()
            df["hour"] = df["datetime"].dt.hour
            df["month"] = df["datetime"].dt.month

            G = float(self.Pcap.get())
            p_thr = float(self.p_thr.get())

            tech_curt = np.maximum(df["total_power_mw"].values - G, 0.0)
            export_cap = np.minimum(df["total_power_mw"].values, G)
            econ_curt = np.where(df["price_eur_mwh"].values < p_thr, export_cap, 0.0)
            df["total_curtailment_mwh"] = tech_curt + econ_curt

            matrix = df.pivot_table(index='hour', columns='month', values='total_curtailment_mwh', aggfunc='sum').fillna(0)
            matrix = matrix.reindex(columns=range(1, 13), fill_value=0).reindex(index=range(24), fill_value=0)
            matrix['Grand Total'] = matrix.sum(axis=1)
            matrix.loc['Grand Total'] = matrix.sum(axis=0)

            # Llamar a la función de ayuda para dibujar la matriz
            self._draw_curtailment_matrix(card, matrix)

        except Exception as e:
            messagebox.showerror("Error de Matriz", f"Ocurrió un error al generar la matriz: {e}")

    # 3. AÑADE este nuevo método de ayuda para dibujar la matriz
    def _draw_curtailment_matrix(self, parent_frame, matrix_df):
        container = ttk.Frame(parent_frame)
        container.pack(fill=tk.BOTH, expand=True, padx=8, pady=8)

        header_labels = ["Hora"] + [f"Mes {i}" for i in range(1, 13)] + ["Total Anual"]
        for col, text in enumerate(header_labels):
            lbl = tk.Label(container, text=text, font=("Segoe UI Semibold", 9), bg="#334155", fg="white", relief='raised', borderwidth=1)
            lbl.grid(row=0, column=col, sticky="nsew", ipadx=5, ipady=2)

        for hour in range(24):
            lbl = tk.Label(container, text=str(hour), font=("Segoe UI Semibold", 9), bg="#334155", fg="white", relief='raised', borderwidth=1)
            lbl.grid(row=hour + 1, column=0, sticky="nsew", ipadx=5, ipady=2)
        lbl = tk.Label(container, text="Total Mensual", font=("Segoe UI Semibold", 9), bg="#334155", fg="white", relief='raised', borderwidth=1)
        lbl.grid(row=25, column=0, sticky="nsew", ipadx=5, ipady=2)

        max_val = matrix_df.iloc[:-1, :-1].max().max()
        max_val = 1 if max_val == 0 else max_val

        for r in range(25):
            for c in range(13):
                value = matrix_df.iloc[r, c]

                norm_val = value / max_val
                if value == 0: bg_color = "#2f855a"
                elif norm_val < 0.33: bg_color = "#9ae6b4"
                elif norm_val < 0.66: bg_color = "#faf089"
                else: bg_color = "#feb2b2"

                if r == 24 or c == 12: bg_color = "#4a5568"
                fg_color = "black" if (norm_val > 0.25 and bg_color != "#2f855a" and not (r==24 or c==12)) else "white"

                cell = tk.Label(container, text=f"{value:.1f}", bg=bg_color, fg=fg_color, relief='raised', borderwidth=1, font=("Segoe UI", 9))
                cell.grid(row=r + 1, column=c + 1, sticky="nsew")

        for i in range(26): container.grid_rowconfigure(i, weight=1)
        for i in range(14): container.grid_columnconfigure(i, weight=1)

    # ---- BESS sizing tab
    def _build_tab_bess_sizing(self):
        f = ttk.Frame(self.nb); self.nb.add(f, text="  BESS Sizing   ")
        title = ttk.Label(f, text="Dimensionamiento BESS (MILP) + NPV/IRR", style="Header.TLabel"); title.pack(anchor="w", padx=10, pady=8)

        grid = ttk.PanedWindow(f, orient=tk.HORIZONTAL); grid.pack(fill=tk.BOTH, expand=True, padx=10, pady=6)
        left = ttk.LabelFrame(grid, text="Parámetros", style="Card.TLabelframe")
        right = ttk.LabelFrame(grid, text="Resultados del Sweep", style="Card.TLabelframe")
        grid.add(left, weight=2); grid.add(right, weight=5)

        # --- Parameters form
        sec1 = ttk.LabelFrame(left, text="Sistema y Pérdidas", style="Card.TLabelframe"); sec1.pack(fill=tk.X, padx=8, pady=6)
        self.g_max = tk.DoubleVar(value=50.0)
        self.eta_ch = tk.DoubleVar(value=0.95)
        self.eta_dis = tk.DoubleVar(value=0.95)
        self.soc_min = tk.DoubleVar(value=0.05)
        self.soc_max = tk.DoubleVar(value=0.95)
        self.deg_cost = tk.DoubleVar(value=0.0)

        def row(parent, label, var, width=10):
            r = ttk.Frame(parent); r.pack(fill=tk.X, padx=6, pady=3)
            ttk.Label(r, text=label, width=24, anchor="e").pack(side=tk.LEFT)
            ttk.Entry(r, textvariable=var, width=width).pack(side=tk.LEFT, padx=6)

        row(sec1, "Límite PoC G_max (MW)", self.g_max)
        row(sec1, "Rend. carga η_ch", self.eta_ch)
        row(sec1, "Rend. descarga η_dis", self.eta_dis)
        row(sec1, "SoC mín (fracción)", self.soc_min)
        row(sec1, "SoC máx (fracción)", self.soc_max)
        row(sec1, "Coste degradación (€/MW·h)", self.deg_cost)

        sec2 = ttk.LabelFrame(left, text="Política de Precio", style="Card.TLabelframe"); sec2.pack(fill=tk.X, padx=8, pady=6)
        self.p_cut_str = tk.StringVar(value="None")
        self.allow_buy = tk.BooleanVar(value=False)
        self.p_buy_str = tk.StringVar(value="None")
        r = ttk.Frame(sec2); r.pack(fill=tk.X, padx=6, pady=3)
        ttk.Label(r, text="p_cut (€/MWh) lista", width=24, anchor="e").pack(side=tk.LEFT)
        ttk.Entry(r, textvariable=self.p_cut_str, width=20).pack(side=tk.LEFT, padx=6)
        r = ttk.Frame(sec2); r.pack(fill=tk.X, padx=6, pady=3)
        ttk.Checkbutton(r, text="Permitir compra de red", variable=self.allow_buy).pack(side=tk.LEFT, padx=6)
        ttk.Label(r, text="p_buy_max (lista)", width=16, anchor="e").pack(side=tk.LEFT)
        ttk.Entry(r, textvariable=self.p_buy_str, width=20).pack(side=tk.LEFT, padx=6)

        sec_strategy = ttk.LabelFrame(left, text="Estrategia de Operación", style="Card.TLabelframe"); sec_strategy.pack(fill=tk.X, padx=8, pady=6)
        self.bess_strategy = tk.StringVar(value="Arbitraje Completo (Cualquier Precio)")
        r_strat = ttk.Frame(sec_strategy); r_strat.pack(fill=tk.X, padx=6, pady=3)
        ttk.Label(r_strat, text="Modo de despacho", width=24, anchor="e").pack(side=tk.LEFT)
        ttk.Combobox(r_strat, textvariable=self.bess_strategy,
                       values=["Arbitraje Completo (Cualquier Precio)",
                               "Arbitraje Restringido (Precios ≤ 0)",
                               "Captura de Curtailment Técnico"],
                       state="readonly", width=28).pack(side=tk.LEFT, padx=6)

        sec3 = ttk.LabelFrame(left, text="Costes y Finanzas", style="Card.TLabelframe"); sec3.pack(fill=tk.X, padx=8, pady=6)
        self.capex_kw = tk.DoubleVar(value=50.0)     # €/kW
        self.capex_kwh = tk.DoubleVar(value=150.0)    # €/kWh
        self.opex_kw = tk.DoubleVar(value=2.0)      # €/kW·año
        self.discount = tk.DoubleVar(value=0.08)      # 8%
        self.lifetime = tk.IntVar(value=15)
        row(sec3, "CAPEX potencia (€/kW)", self.capex_kw)
        row(sec3, "CAPEX energía (€/kWh)", self.capex_kwh)
        row(sec3, "OPEX anual (€/kW·año)", self.opex_kw)
        row(sec3, "Tasa descuento", self.discount)
        row(sec3, "Vida útil (años)", self.lifetime)

        sec4 = ttk.LabelFrame(left, text="Barrido de Tamaños", style="Card.TLabelframe"); sec4.pack(fill=tk.X, padx=8, pady=6)
        self.p_min = tk.DoubleVar(value=10.0)
        self.p_max = tk.DoubleVar(value=60.0)
        self.p_step = tk.DoubleVar(value=10.0)
        self.d_min = tk.DoubleVar(value=1.0)
        self.d_max = tk.DoubleVar(value=4.0)
        self.d_step = tk.DoubleVar(value=1.0)
        row(sec4, "P_MW: min", self.p_min); row(sec4, "P_MW: max", self.p_max); row(sec4, "P_MW: paso", self.p_step)
        row(sec4, "Duración h: min", self.d_min); row(sec4, "Duración h: max", self.d_max); row(sec4, "Duración h: paso", self.d_step)

        sec5 = ttk.LabelFrame(left, text="Opción multi-objetivo (λ)", style="Card.TLabelframe"); sec5.pack(fill=tk.X, padx=8, pady=6)
        self.lambda_util = tk.StringVar(value="")  # empty = no utility
        r = ttk.Frame(sec5); r.pack(fill=tk.X, padx=6, pady=3)
        ttk.Label(r, text="λ (0..1) para utilidad λ·Ingresos − (1−λ)·CAPEX", width=40, anchor="e").pack(side=tk.LEFT)
        ttk.Entry(r, textvariable=self.lambda_util, width=10).pack(side=tk.LEFT, padx=6)

        # Buttons
        ctrl = ttk.Frame(left); ctrl.pack(fill=tk.X, padx=8, pady=8)
        ttk.Button(ctrl, text="🚀 Ejecutar Sweep", style="Accent.TButton", command=self.on_run_sizing).pack(side=tk.LEFT, padx=6)
        ttk.Button(ctrl, text="💾 Exportar Resultados", command=self.on_export_sizing).pack(side=tk.LEFT, padx=6)
        ttk.Button(ctrl, text="📤 Exportar Dispatch (mejor NPV)", command=self.on_export_best_dispatch).pack(side=tk.LEFT, padx=6)

        # --- LAYOUT del panel derecho: Tabla arriba, Gráficas en medio, Texto abajo
        right_split = ttk.PanedWindow(right, orient=tk.VERTICAL)
        right_split.pack(fill=tk.BOTH, expand=True, padx=8, pady=8)

        # 1) Tabla
        self.sizing_table_frame = ttk.Frame(right_split)
        right_split.add(self.sizing_table_frame, weight=3)

        # 2) Gráficas (dos columnas)
        charts_split = ttk.PanedWindow(right_split, orient=tk.HORIZONTAL)
        right_split.add(charts_split, weight=2)

        heat_card = ttk.LabelFrame(charts_split, text="Heatmap NPV (k€)", style="Card.TLabelframe")
        line_card = ttk.LabelFrame(charts_split, text="NPV vs Tamaño", style="Card.TLabelframe")
        charts_split.add(heat_card, weight=1); charts_split.add(line_card, weight=1)

        self.sizing_heat_frame = ttk.Frame(heat_card)
        self.sizing_line_frame = ttk.Frame(line_card)
        self.sizing_heat_frame.pack(fill=tk.BOTH, expand=True, padx=8, pady=8)
        self.sizing_line_frame.pack(fill=tk.BOTH, expand=True, padx=8, pady=8)

        # 3) Texto resumen
        self.sizing_text = scrolledtext.ScrolledText(right, height=10, bg="#0b1220", fg="#e5e7eb",
                                                     insertbackground="#93c5fd", relief="flat", borderwidth=0)
        self.sizing_text.pack(fill=tk.BOTH, expand=False, padx=8, pady=8)
        self.sizing_df: pd.DataFrame | None = None

    def _update_sizing_charts(self):
        if getattr(self, "sizing_df", None) is None or self.sizing_df.empty:
            # limpia si no hay datos
            for fr in (getattr(self, "sizing_heat_frame", None), getattr(self, "sizing_line_frame", None)):
                if fr is None: continue
                for w in fr.winfo_children(): w.destroy()
            return

        # Heatmap: mejor NPV por celda (P, Dur)
        z = (self.sizing_df.pivot_table(index="Duration_h",
                                        columns="P_BESS_MW",
                                        values="NPV_kEUR",
                                        aggfunc="max")
                           .sort_index()
                           .sort_index(axis=1))

        plot_heatmap(self.sizing_heat_frame, z, "NPV (k€) — mejor por (P, Dur)", fmt=".0f")

        # Líneas: NPV vs P para cada Duración (usar el mismo pivot transpuesto)
        plot_sweep_lines(self.sizing_line_frame, z.T, "NPV vs. Tamaño de BESS")

    def on_run_sizing(self):
        if pulp is None:
            messagebox.showwarning("MILP", "No se encontró PuLP. Instale con: pip install pulp"); return
        if self.ops_df is None or self.ops_df.empty:
            messagebox.showwarning("BESS", "Ensamble primero OPS (HTY + TPY)."); return

        try:
            strategy_map = {
                "Arbitraje Completo (Cualquier Precio)": "full_arbitrage",
                "Arbitraje Restringido (Precios ≤ 0)": "restricted_arbitrage",
                "Captura de Curtailment Técnico": "curtailment_capture"
            }
            strategy_ui = self.bess_strategy.get()
            params = dict(
                g_max=float(self.g_max.get()),
                eta_ch=float(self.eta_ch.get()),
                eta_dis=float(self.eta_dis.get()),
                soc_min=float(self.soc_min.get()),
                soc_max=float(self.soc_max.get()),
                capex_kw=float(self.capex_kw.get()),
                capex_kwh=float(self.capex_kwh.get()),
                opex_kw=float(self.opex_kw.get()),
                deg_cost=float(self.deg_cost.get()),
                discount=float(self.discount.get()),
                lifetime=int(self.lifetime.get()),
                p_min=float(self.p_min.get()),
                p_max=float(self.p_max.get()),
                p_step=float(self.p_step.get()),
                d_min=float(self.d_min.get()),
                d_max=float(self.d_max.get()),
                d_step=float(self.d_step.get()),
                allow_grid_buy=bool(self.allow_buy.get()),
                p_cut_list=_parse_float_list(self.p_cut_str.get()),
                p_buy_list=_parse_float_list(self.p_buy_str.get()),
                strategy=strategy_map.get(strategy_ui, "full_arbitrage")
            )
            lam = self.lambda_util.get().strip()
            if lam != "":
                try: params["lambda_util"] = float(lam)
                except: params["lambda_util"] = None

            self.status.set("Ejecutando barrido de tamaños...")
            self.root.update_idletasks()
            df = run_bess_sizing_sweep(self.ops_df, params, update_callback=lambda s: self.status.set(s))
            if df is None or df.empty:
                messagebox.showwarning("BESS", "El sweep no devolvió resultados (¿inviable?)."); return
            self.sizing_df = df.sort_values(["NPV_kEUR","BESS_Uplift_kEUR"], ascending=[False, False]).reset_index(drop=True)

            # Show table (top 200 rows for UI)
            show_cols = ["P_BESS_MW","Duration_h","E_BESS_MWh","p_cut_eur_mwh","p_buy_max_eur_mwh",
                         "Baseline_Revenue_kEUR","Annual_Revenue_kEUR","BESS_Uplift_kEUR",
                         "Annual_OPEX_kEUR","CAPEX_kEUR","NPV_kEUR","IRR_pct","Payback_years","Utility_value",
                         "Annual_Discharge_MWh","Annual_Curtailment_MWh","Annual_Import_MWh","Annual_DegCost_kEUR"]
            show = self.sizing_df[show_cols].copy()
            for c in ["Baseline_Revenue_kEUR","Annual_Revenue_kEUR","BESS_Uplift_kEUR",
                      "Annual_OPEX_kEUR","CAPEX_kEUR","NPV_kEUR","IRR_pct","Payback_years",
                      "Annual_Discharge_MWh","Annual_Curtailment_MWh","Annual_Import_MWh","Annual_DegCost_kEUR","Utility_value"]:
                if c in show.columns:
                    show[c] = pd.to_numeric(show[c], errors="coerce")
            treeview_from_df(self.sizing_table_frame, show.head(200), height=16)

            # Summary text
            best_npv = self.sizing_df.loc[self.sizing_df["NPV_kEUR"].idxmax()]
            best_irr = self.sizing_df.loc[self.sizing_df["IRR_pct"].idxmax()] if self.sizing_df["IRR_pct"].notna().any() else None
            best_util = None
            if "Utility_value" in self.sizing_df.columns and self.sizing_df["Utility_value"].notna().any():
                best_util = self.sizing_df.loc[self.sizing_df["Utility_value"].idxmax()]

            lines = []
            lines.append("MEJORES CONFIGURACIONES\n" + "="*26 + "\n\n")
            lines.append(f"► Máxima NPV: P={best_npv.P_BESS_MW:.1f} MW, D={best_npv.Duration_h:.1f} h — NPV={best_npv.NPV_kEUR:,.1f} k€ | IRR={best_npv.IRR_pct if pd.notna(best_npv.IRR_pct) else 'NA'}%\n")
            if best_irr is not None:
                lines.append(f"► Máxima IRR: P={best_irr.P_BESS_MW:.1f} MW, D={best_irr.Duration_h:.1f} h — IRR={best_irr.IRR_pct:.2f}% | NPV={best_irr.NPV_kEUR:,.1f} k€\n")
            if best_util is not None:
                lines.append(f"► Máxima Utilidad(λ): P={best_util.P_BESS_MW:.1f} MW, D={best_util.Duration_h:.1f} h — U={best_util.Utility_value:,.0f}\n")

            self.sizing_text.configure(state=tk.NORMAL)
            self.sizing_text.delete(1.0, tk.END)
            self.sizing_text.insert(1.0, "".join(lines))
            self.sizing_text.configure(state=tk.DISABLED)

            # Dibujar heatmap y líneas
            self._update_sizing_charts()

            # Recalcular dispatch del mejor NPV para exportar
            try:
                allow_grid_buy_now = bool(self.allow_buy.get())
                P = float(best_npv.P_BESS_MW)
                E = float(best_npv.E_BESS_MWh)
                p_cut = None if pd.isna(best_npv.p_cut_eur_mwh) else float(best_npv.p_cut_eur_mwh)
                p_buy = None if pd.isna(best_npv.p_buy_max_eur_mwh) else float(best_npv.p_buy_max_eur_mwh)
                strategy_now = params.get('strategy', 'full_arbitrage')

                if allow_grid_buy_now:
                    opt_best = optimize_bess_dispatch_with_grid_buy(
                        self.ops_df, P, E, float(self.g_max.get()),
                        float(self.eta_ch.get()), float(self.eta_dis.get()),
                        float(self.soc_min.get()), float(self.soc_max.get()),
                        p_cut=p_cut, p_buy_max=p_buy,
                        degradation_cost=float(self.deg_cost.get()),
                        enforce_cycle_closure=True,
                        return_timeseries=True,
                        strategy=strategy_now
                    )
                else:
                    opt_best = optimize_bess_dispatch_no_grid_buy(
                        self.ops_df, P, E, float(self.g_max.get()),
                        float(self.eta_ch.get()), float(self.eta_dis.get()),
                        float(self.soc_min.get()), float(self.soc_max.get()),
                        p_cut=p_cut,
                        degradation_cost=float(self.deg_cost.get()),
                        enforce_cycle_closure=True,
                        return_timeseries=True,
                        strategy=strategy_now
                    )
                self.best_dispatch_df = opt_best.get("dispatch_8760")
            except Exception:
                self.best_dispatch_df = None

            self.status.set("Barrido BESS completado.")
        except Exception as e:
            messagebox.showerror("Error BESS", str(e))
            self.status.set("Error en el barrido BESS.")

    def on_export_sizing(self):
        if self.sizing_df is None or self.sizing_df.empty:
            messagebox.showwarning("Exportar", "No hay resultados del sweep para exportar."); return
        path = filedialog.asksaveasfilename(defaultextension=".csv", filetypes=[("CSV","*.csv")], title="Guardar resultados BESS...")
        if not path: return
        try:
            df = self.sizing_df.copy()
            df.to_csv(path, index=False)
            messagebox.showinfo("Exportar", f"Resultados guardados en:\n{os.path.basename(path)}")
        except Exception as e:
            messagebox.showerror("Error al Exportar", str(e))

    def on_export_best_dispatch(self):
        if self.best_dispatch_df is None or self.best_dispatch_df.empty:
            messagebox.showwarning("Dispatch", "Ejecute el sweep primero; no hay dispatch seleccionado.")
            return
        path = filedialog.asksaveasfilename(defaultextension=".csv", filetypes=[("CSV","*.csv")], title="Guardar dispatch (8760) del mejor NPV...")
        if not path: return
        try:
            df = self.best_dispatch_df.copy()
            # redondeos amistosos
            for c in ["total_power_mw","P_ch_MW","P_dis_MW","Pout_MW","Pin_MW","Curt_MW","SoC_MWh"]:
                if c in df.columns:
                    df[c] = pd.to_numeric(df[c], errors="coerce").round(3)
            if "price_eur_mwh" in df.columns:
                df["price_eur_mwh"] = pd.to_numeric(df["price_eur_mwh"], errors="coerce").round(2)
            df.to_csv(path, index=False)
            messagebox.showinfo("Dispatch", f"Dispatch exportado correctamente:\n{os.path.basename(path)}")
        except Exception as e:
            messagebox.showerror("Error al Exportar", str(e))

# ==========================
# Main
# ==========================
if __name__ == "__main__":
    root = tk.Tk()
    app = SimpleHybridGUI(root)
    root.mainloop()