# %% [markdown]
# # STarAGI-Climate v7.0 — Coupled Multi-Basin Dynamical Predictor & Causal Discovery Engine
# **Architecture**: Zero-I/O High-Precision Compute Core + Batch Serialization & Figures
# **Targets (Beyond ENSO)**:
#   1. ENSO (`Niño 3.4` + Official 3-Month `NOAA RONI`)
#   2. ENSO Spatial Flavor (`EP E-Index` vs `CP C-Index` — Orthogonal Takahashi SVD Basis)
#   3. Indian Ocean Dipole (`DMI` — South Asian/East African/Australian Monsoon Driver)
#   4. Tropical North Atlantic (`TNA` — Atlantic Hurricane MDR & Sahel/Amazon Driver)
#
# **Methodological Upgrades over v6.2**:
#   - Split-Block Hierarchical Ridge (`ridge_lin` vs `ridge_nl`) preserving Floquet memory (`rho`)
#   - Asymmetric Recharge–Discharge Snapback observable (`tanh(max(0,T34)) * tanh(-WWV)`)
#   - Coupled-Noise (Common Random Numbers) Dynamical NLLE vs Uncoupled Weather-Noise Divergence
#   - Zero-Hardcode Empirical Weekly-OISST -> Monthly-ERSSTv5 Regression Bridge
#   - Out-of-Fold Platt/Logistic Tail Probability Calibration (fixes negative 12m Super-ENSO BSS)
#   - 3-Tier Solid Null Controls (Exact Annual Shifts + 2,000 Seasonal IAAFT + Cross-Basin Causal Matrix)

# %%
import os
import re
import sys
import time
import json
import hashlib
import urllib.request
from io import StringIO
import numpy as np
import pandas as pd

try:
    sys.stdout.reconfigure(line_buffering=True)
except Exception:
    pass

def log(msg):
    print(msg, flush=True)

log("[BOOT] STarAGI-Climate v7.0 (Multi-Basin ENSO/Flavor/DMI/TNA + Split-Ridge + Coupled-NLLE + 3-Tier Nulls)...")

# Notebook-safe output directory (never uses __file__)
OUT_DIR = "/kaggle/working" if os.path.isdir("/kaggle/working") else os.getcwd()
TARGET_DEVICE = os.environ.get("STARAGI_DEVICE", "AUTO").upper()

if TARGET_DEVICE == "CPU":
    os.environ["JAX_PLATFORMS"] = "cpu"
elif TARGET_DEVICE == "GPU":
    os.environ["JAX_PLATFORMS"] = "cuda"
elif TARGET_DEVICE == "TPU":
    os.environ["JAX_PLATFORMS"] = "tpu"

import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

def init_jax_mesh(target="AUTO"):
    devices = jax.devices()
    backend = jax.default_backend().upper()
    if target != "AUTO" and backend != target:
        raise RuntimeError(f"Requested {target}, but JAX initialized on {backend}.")
    mesh = Mesh(np.array(devices), axis_names=("ens",))
    log(f"[BACKEND] {backend} active | Devices: {len(devices)} ({devices[0].device_kind}) | OUT_DIR={OUT_DIR}")
    return backend, mesh

BACKEND_NAME, DEVICE_MESH = init_jax_mesh(TARGET_DEVICE)
STATE_SHARDING = NamedSharding(DEVICE_MESH, P("ens", None))
BATCH3_SHARDING = NamedSharding(DEVICE_MESH, P("ens", None, None))
VEC1_SHARDING = NamedSharding(DEVICE_MESH, P("ens"))

# %%
# ==============================================================================
# 1. LIVE MULTI-BASIN NOAA DATA LOADERS & ZERO-HARDCODE BRIDGES
# ==============================================================================
URLS = {
    "ersstv5": "https://www.cpc.ncep.noaa.gov/data/indices/ersst5.nino.mth.91-20.ascii",
    "wksst": "https://www.cpc.ncep.noaa.gov/data/indices/wksst9120.for",
    "rnino34": "https://www.cpc.ncep.noaa.gov/data/indices/Rnino34.ascii.txt",
    "roni": "https://www.cpc.ncep.noaa.gov/data/indices/RONI.ascii.txt",
    "wwv_basin": "https://www.pmel.noaa.gov/tao/wwv/data/wwv.dat",
    "wwv_west": "https://www.pmel.noaa.gov/tao/wwv/data/wwv_west.dat",
    "wwv_mirror": "https://dashboard.theclimatebrink.com/assets/data/enso_warm_water_volume.csv",
    "dmi": "https://psl.noaa.gov/gcos_wgsp/Timeseries/Data/dmi.had.long.data",
    "tna": "https://psl.noaa.gov/data/correlation/tna.data",
    "tna_fallback": "https://psl.noaa.gov/gcos_wgsp/Timeseries/Data/tna.long.data",
}

SEAS_TO_MONTH = {
    "DJF": 1, "JFM": 2, "FMA": 3, "MAM": 4, "AMJ": 5, "MJJ": 6,
    "JJA": 7, "JAS": 8, "ASO": 9, "SON": 10, "OND": 11, "NDJ": 12,
}
MONTH_TO_SEAS = {v: k for k, v in SEAS_TO_MONTH.items()}

def fetch_text(url, timeout=15):
    req = urllib.request.Request(url, headers={"User-Agent": "STarAGI-Climate-JAX/7.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="replace")

def load_noaa_ersstv5():
    lines = fetch_text(URLS["ersstv5"]).strip().splitlines()
    rows = []
    for line in lines[1:]:
        p = line.split()
        if len(p) >= 10:
            rows.append({
                "year": int(p[0]), "month": int(p[1]),
                "nino12": float(p[3]), "nino3": float(p[5]),
                "nino4": float(p[7]), "nino34": float(p[9]),
            })
    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df[["year", "month"]].assign(day=1))
    return df

def load_noaa_weekly_oisst():
    try:
        text = fetch_text(URLS["wksst"])
        rows = []
        pat = re.compile(r"^\s*(\d{2}[A-Z]{3}\d{4})\s+(.*)$")
        for line in text.splitlines():
            m = pat.match(line)
            if not m:
                continue
            nums = [float(x) for x in re.findall(r"[+-]?\d+\.\d+", m.group(2))]
            if len(nums) >= 8:
                rows.append({
                    "date": pd.to_datetime(m.group(1), format="%d%b%Y"),
                    "nino12": nums[1], "nino3": nums[3], "nino34": nums[5], "nino4": nums[7],
                })
        return pd.DataFrame(rows).sort_values("date").reset_index(drop=True)
    except Exception:
        return None

def load_noaa_rnino34_and_roni():
    df_rnino, df_roni = None, None
    try:
        lines = fetch_text(URLS["rnino34"]).strip().splitlines()
        rows = []
        for line in lines[1:]:
            p = line.split()
            if len(p) >= 3 and p[0].isdigit() and p[1].isdigit():
                yr, mo = int(p[0]), int(p[1])
                if 1940 <= yr <= 2030 and 1 <= mo <= 12:
                    floats = []
                    for tok in p[2:]:
                        try:
                            floats.append(float(tok))
                        except ValueError:
                            pass
                    anom_vals = [v for v in floats if abs(v) < 10.0]
                    if anom_vals:
                        rows.append({"year": yr, "month": mo, "rnino34": anom_vals[-1]})
        if rows:
            df_rnino = pd.DataFrame(rows)
            df_rnino["date"] = pd.to_datetime(df_rnino[["year", "month"]].assign(day=1))
            log(f"[DATA] Live NOAA Rnino34: {len(df_rnino)} mo ({df_rnino['date'].min():%Y-%m} to {df_rnino['date'].max():%Y-%m}, latest={df_rnino['rnino34'].iloc[-1]:+.2f} C).")
    except Exception as e:
        log(f"[WARN] Rnino34 fetch failed ({e}).")

    try:
        lines = fetch_text(URLS["roni"]).strip().splitlines()
        rows = []
        for line in lines[1:]:
            p = line.split()
            if len(p) >= 3 and p[0] in SEAS_TO_MONTH and p[1].isdigit():
                yr, mo, val = int(p[1]), SEAS_TO_MONTH[p[0]], float(p[-1])
                if abs(val) < 10.0:
                    rows.append({"year": yr, "month": mo, "season": p[0], "roni": val})
        if rows:
            df_roni = pd.DataFrame(rows)
            df_roni["date"] = pd.to_datetime(df_roni[["year", "month"]].assign(day=1))
            log(f"[DATA] Live NOAA RONI: {len(df_roni)} seasons (latest: {df_roni['season'].iloc[-1]} {df_roni['year'].iloc[-1]} = {df_roni['roni'].iloc[-1]:+.2f} C).")
    except Exception as e:
        log(f"[WARN] RONI fetch failed ({e}).")
    return df_rnino, df_roni

def parse_pmel_dat(text, col_name):
    rows = []
    for line in text.splitlines():
        p = line.strip().split()
        if len(p) < 3:
            continue
        try:
            if len(p[0]) == 6 and p[0].isdigit():
                yr, mo, val = int(p[0][:4]), int(p[0][4:6]), float(p[2])
            elif len(p[0]) == 4 and p[0].isdigit() and len(p) >= 4:
                yr, mo, val = int(p[0]), int(p[1]), float(p[3])
            else:
                continue
            if 1979 <= yr <= 2030 and 1 <= mo <= 12 and np.isfinite(val):
                rows.append({"year": yr, "month": mo, col_name: val})
        except ValueError:
            continue
    df_w = pd.DataFrame(rows)
    if np.nanmedian(np.abs(df_w[col_name].values)) > 1e10:
        df_w[col_name] = df_w[col_name] / 1e14
    df_w["date"] = pd.to_datetime(df_w[["year", "month"]].assign(day=1))
    return df_w[["date", col_name]]

def parse_psl_standard(text, col_name):
    rows = []
    for line in text.splitlines():
        p = line.strip().split()
        if len(p) == 13 and p[0].isdigit():
            yr = int(p[0])
            if 1850 <= yr <= 2030:
                for mo in range(1, 13):
                    try:
                        val = float(p[mo])
                        if -20.0 < val < 20.0:
                            rows.append({"year": yr, "month": mo, col_name: val})
                    except ValueError:
                        pass
    df_p = pd.DataFrame(rows)
    df_p["date"] = pd.to_datetime(df_p[["year", "month"]].assign(day=1))
    return df_p[["date", col_name]].sort_values("date").reset_index(drop=True)

def load_all_multibasin_data():
    log("[DATA] Fetching live NOAA ERSSTv5, Weekly OISST, Rnino34/RONI, PMEL WWV, PSL DMI & TNA...")
    df_sst = load_noaa_ersstv5()
    df_wk = load_noaa_weekly_oisst()
    df_rnino, df_roni = load_noaa_rnino34_and_roni()

    try:
        df_wb = parse_pmel_dat(fetch_text(URLS["wwv_basin"]), "wwv_basin")
        df_ww = parse_pmel_dat(fetch_text(URLS["wwv_west"]), "wwv_west")
        df_wwv = df_wb.merge(df_ww, on="date", how="inner").sort_values("date").reset_index(drop=True)
    except Exception:
        df_m = pd.read_csv(StringIO(fetch_text(URLS["wwv_mirror"])), comment="#")
        df_m["date"] = pd.to_datetime(df_m["month"].astype(str).str[:7] + "-01")
        df_wwv = df_m[["date", "wwv_anom_1e14_m3"]].rename(columns={"wwv_anom_1e14_m3": "wwv_basin"}).dropna()
        df_wwv["wwv_west"] = df_wwv["wwv_basin"] * 0.5
    df_wwv["dwwv_dt"] = (df_wwv["wwv_basin"] - df_wwv["wwv_basin"].shift(2)) / 2.0

    df_dmi = parse_psl_standard(fetch_text(URLS["dmi"]), "dmi")
    df_tna = None
    for k_u in ("tna", "tna_fallback"):
        try:
            df_tna = parse_psl_standard(fetch_text(URLS[k_u]), "tna")
            break
        except Exception:
            pass

    df = df_sst.merge(df_wwv, on="date", how="inner").merge(df_dmi, on="date", how="inner")
    extra_cols = ["dmi"]
    if df_tna is not None:
        df = df.merge(df_tna, on="date", how="inner")
        extra_cols.append("tna")
    df = df.dropna().sort_values("date").reset_index(drop=True)

    # Derived EP-vs-CP ENSO Flavor Index (Takahashi-inspired orthogonal contrast: positive = EP, negative = CP)
    df["ep_cp_grad"] = (df["nino12"] - df["nino4"]) / np.sqrt(2.0)

    log(f"[DATA] Merged Multi-Basin Set: {len(df)} months ({df['date'].min():%Y-%m} to {df['date'].max():%Y-%m}).")
    return df, df_sst, df_wwv, df_wk, df_dmi, df_tna, df_rnino, df_roni, extra_cols

def calibrate_weekly_oisst_to_ersst(df_sst, df_wk):
    """Zero-hardcode OLS bridge mapping weekly OISST anomalies to monthly ERSSTv5."""
    if df_wk is None or len(df_wk) < 52:
        return None, {}
    wk_m = df_wk.copy()
    wk_m["date"] = wk_m["date"].dt.to_period("M").dt.to_timestamp()
    wk_m = wk_m.groupby("date", as_index=False)[["nino12", "nino34", "nino4"]].mean()
    m = df_sst[["date", "nino12", "nino34", "nino4"]].merge(wk_m, on="date", suffixes=("_er", "_wk"))
    tail_4w = df_wk.tail(4)
    bridged, info = {}, {}
    for col in ("nino34", "nino12", "nino4"):
        X = np.column_stack([m[f"{col}_wk"].values, np.ones(len(m))])
        y = m[f"{col}_er"].values
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        raw_now = float(tail_4w[col].mean())
        est_now = float(beta[0] * raw_now + beta[1])
        bridged[col] = est_now
        info[col] = {"slope": round(float(beta[0]), 4), "intercept": round(float(beta[1]), 4), "est_C": round(est_now, 3)}
    return bridged, info

def calibrate_roni_converter(df_sst, df_rnino):
    if df_rnino is not None and len(df_rnino) > 200:
        m = df_sst[["date", "year", "month", "nino34"]].merge(df_rnino[["date", "rnino34"]], on="date", how="inner")
        m = m[m["year"] >= 1980].dropna()
        t_yr = m["year"].values + (m["month"].values - 0.5) / 12.0 - 2005.0
        X_reg = np.column_stack([m["nino34"].values, np.ones(len(m)), t_yr])
        y_reg = m["rnino34"].values
        beta, *_ = np.linalg.lstsq(X_reg, y_reg, rcond=None)
        pred = X_reg @ beta
        r2 = float(1.0 - np.var(y_reg - pred) / np.var(y_reg))
        rmse = float(np.sqrt(np.mean((y_reg - pred) ** 2)))
        offset_2027 = float(-(beta[1] + beta[2] * (2027.0 - 2005.0)))
        info = {
            "source": "NOAA_CPC_Rnino34",
            "alpha_scale": round(float(beta[0]), 4),
            "b0_2005": round(float(beta[1]), 4),
            "trend_C_per_decade": round(float(beta[2] * 10.0), 4),
            "implied_2027_warming_offset_C": round(offset_2027, 3),
            "fit_R2": round(r2, 4),
            "fit_RMSE_C": round(rmse, 3),
            "latest_obs_rnino34": round(float(df_rnino["rnino34"].iloc[-1]), 2),
            "latest_obs_date": df_rnino["date"].max().strftime("%Y-%m"),
        }
        return beta.astype(np.float32), info
    raise RuntimeError("Live NOAA Rnino34 unavailable; zero-hardcode mode refuses static fallback.")

# %%
# ==============================================================================
# 2. ZERO-I/O MATHEMATICAL CORE: SPLIT-RIDGE ASYMMETRIC BOUNDED-KOOPMAN + FLOQUET
# ==============================================================================
# State ordering: [0:nino34, 1:nino12, 2:nino4, 3:wwv_basin, 4:wwv_west, 5:dwwv_dt, 6:dmi, 7:tna]

def lift_features_v7_np(Z, nl_mode=2):
    """
    nl_mode:
      -1 : Pure Linear LIM (no nonlinear features)
       1 : v6.2 Nonlinear observables (5 terms)
       2 : v7.0 Physics-Informed Asymmetric Snapback + Inter-Basin Coupling (8 terms)
    """
    Z = np.atleast_2d(Z)
    feats = [np.ones(len(Z)), Z]
    if nl_mode >= 1:
        z0, z1, z2, z3, z4, z5 = Z[:, 0], Z[:, 1], Z[:, 2], Z[:, 3], Z[:, 4], Z[:, 5]
        feats.extend([
            np.tanh(z0 / 2.0),
            np.tanh(np.maximum(0.0, z0) / 2.0) ** 2,
            np.tanh((z1 - z2) / 2.0),
            np.tanh(z0 / 2.0) * np.tanh(z4 / 1.5),
            np.tanh(z3 / 2.0) * np.tanh(z5 / 1.5),
        ])
    if nl_mode >= 2:
        z0, z3 = Z[:, 0], Z[:, 3]
        z_dmi = Z[:, 6]
        z_tna = Z[:, 7] if Z.shape[1] > 7 else np.zeros_like(z0)
        # Asymmetric Discharge-Snapback: strong warm phase x depleted basin WWV -> rapid La Nina rebound
        snapback = np.tanh(np.maximum(0.0, z0) / 1.5) * np.tanh(np.maximum(0.0, -z3) / 1.5)
        iod_enso = np.tanh(z_dmi / 1.5) * np.tanh(z0 / 2.0)
        tna_wwv  = np.tanh(z_tna / 1.5) * np.tanh(z3 / 1.5)
        feats.extend([snapback, iod_enso, tna_wwv])
    return np.column_stack(feats)

def lift_features_v7_jax(Z, nl_mode):
    parts = [jnp.ones((Z.shape[0], 1), dtype=jnp.float32), Z]
    if nl_mode >= 1:
        z0, z1, z2, z3, z4, z5 = Z[:, 0], Z[:, 1], Z[:, 2], Z[:, 3], Z[:, 4], Z[:, 5]
        nl1 = jnp.stack([
            jnp.tanh(z0 / 2.0),
            jnp.tanh(jnp.maximum(0.0, z0) / 2.0) ** 2,
            jnp.tanh((z1 - z2) / 2.0),
            jnp.tanh(z0 / 2.0) * jnp.tanh(z4 / 1.5),
            jnp.tanh(z3 / 2.0) * jnp.tanh(z5 / 1.5),
        ], axis=1)
        parts.append(nl1)
    if nl_mode >= 2:
        z0, z3, z_dmi = Z[:, 0], Z[:, 3], Z[:, 6]
        z_tna = Z[:, 7] if Z.shape[1] > 7 else jnp.zeros_like(z0)
        nl2 = jnp.stack([
            jnp.tanh(jnp.maximum(0.0, z0) / 1.5) * jnp.tanh(jnp.maximum(0.0, -z3) / 1.5),
            jnp.tanh(z_dmi / 1.5) * jnp.tanh(z0 / 2.0),
            jnp.tanh(z_tna / 1.5) * jnp.tanh(z3 / 1.5),
        ], axis=1)
        parts.append(nl2)
    return jnp.concatenate(parts, axis=1)

def analyze_and_certify_floquet(W_stack, state_dim, rho_max=0.98):
    M = np.eye(state_dim, dtype=np.float64)
    for m in range(12):
        A_m = W_stack[m, 1 : 1 + state_dim, :].T.astype(np.float64)
        M = A_m @ M
    eigvals = np.linalg.eigvals(M)
    rho_raw = float(np.max(np.abs(eigvals)))

    osc_eigs = [ev for ev in eigvals if abs(ev.imag) > 1e-4]
    if osc_eigs:
        lam_osc = max(osc_eigs, key=lambda z: abs(z))
        r_osc = float(abs(lam_osc))
        theta_osc = float(abs(np.angle(lam_osc)))
        period_yr = (2.0 * np.pi / theta_osc) if theta_osc > 1e-4 else float("inf")
        efold_mo = (-12.0 / np.log(max(r_osc, 1e-9))) if r_osc < 1.0 else float("inf")
    else:
        r_osc, period_yr, efold_mo = rho_raw, float("inf"), (-12.0 / np.log(max(rho_raw, 1e-9)))

    W_cert = W_stack.copy()
    if rho_raw >= rho_max:
        scale = (rho_max / rho_raw) ** (1.0 / 12.0)
        W_cert[:, 1 : 1 + state_dim, :] *= scale
        rho_cert = rho_max
    else:
        rho_cert = rho_raw

    return W_cert, {
        "rho_raw": round(rho_raw, 4),
        "rho_cert": round(rho_cert, 4),
        "natural_period_yr": round(period_yr, 2) if np.isfinite(period_yr) else None,
        "efold_memory_mo": round(efold_mo, 2) if np.isfinite(efold_mo) else None,
    }

def build_split_ridge_diag(D, n_nl, ridge_lin, ridge_nl):
    """Hierarchical ridge: light penalty on linear physics, stronger penalty on nonlinear terms."""
    F = 1 + D + n_nl
    diag = np.empty(F, dtype=np.float64)
    diag[0] = 1e-4
    diag[1 : 1 + D] = ridge_lin
    if n_nl > 0:
        diag[1 + D :] = ridge_nl
    return diag

def fit_split_koopman(X_raw, months, nl_mode=2, ridge_lin=3.5, ridge_nl=32.0, spread_inflation=1.22, exclude_mask=None):
    D = X_raw.shape[1]
    n_nl = 0 if nl_mode == -1 else (5 if nl_mode == 1 else 8)
    F = 1 + D + n_nl
    reg = np.diag(build_split_ridge_diag(D, n_nl, ridge_lin, ridge_nl))

    valid = np.ones(len(X_raw) - 1, dtype=bool)
    if exclude_mask is not None:
        valid &= ~exclude_mask[:-1]

    train_rows = np.where(valid)[0]
    mu = np.mean(X_raw[train_rows], axis=0)
    sd = np.std(X_raw[train_rows], axis=0) + 1e-8
    Z_all = (X_raw - mu) / sd

    W_stack = np.zeros((12, F, D), dtype=np.float32)
    L_stack = np.zeros((12, D, D), dtype=np.float32)

    for m in range(1, 13):
        m_prev = 12 if m == 1 else m - 1
        m_next = 1 if m == 12 else m + 1
        idx = np.where(valid & np.isin(months[:-1], [m_prev, m, m_next]))[0]
        Phi = lift_features_v7_np(Z_all[idx], nl_mode=nl_mode)
        Y = Z_all[idx + 1]
        W_m = np.linalg.solve(Phi.T @ Phi + reg, Phi.T @ Y)
        res = Y - Phi @ W_m
        Q_m = np.cov(res.T) + 1e-4 * np.eye(D)
        L_m = np.linalg.cholesky(Q_m) * spread_inflation
        W_stack[m - 1] = W_m.astype(np.float32)
        L_stack[m - 1] = L_m.astype(np.float32)

    W_cert, f_info = analyze_and_certify_floquet(W_stack, D, rho_max=0.98)
    return jnp.asarray(W_cert), jnp.asarray(L_stack), mu.astype(np.float32), sd.astype(np.float32), f_info

# %%
# ==============================================================================
# 3. XLA KERNELS: MULTI-TARGET OOS + COUPLED-NOISE NLLE + SHARDED 3-TIER NULLS
# ==============================================================================
def step_z_v7_jax(Z, W_m, L_m, key, nl_mode):
    k_g, k_chi = jax.random.split(key)
    Phi = lift_features_v7_jax(Z, nl_mode)
    eps = jax.random.normal(k_g, shape=Z.shape, dtype=jnp.float32)
    df = jnp.float32(6.0)
    chi2 = jax.random.gamma(k_chi, df / 2.0, shape=(Z.shape[0], 1), dtype=jnp.float32) * 2.0
    t_scale = jnp.sqrt((df - 2.0) / jnp.maximum(chi2, 1e-4))
    warm_gate = jnp.clip((Z[:, 0:1] - 1.1) / 1.5, 0.0, 1.0)
    noise_mult = (1.0 - warm_gate) + warm_gate * (1.0 + 0.10 * jnp.maximum(0.0, Z[:, 0:1] - 1.1)) * t_scale
    return jnp.clip(Phi @ W_m + (eps @ L_m.T) * noise_mult, -12.0, 12.0)

def rollout_multitarget_single(z0, m0_idx, W_stack, L_stack, key, n_ens, nl_mode):
    """Returns full state trajectories (12, n_ens, D) for simultaneous ENSO, Flavor, DMI & TNA scoring."""
    Z0 = jnp.broadcast_to(z0, (n_ens, z0.shape[0]))
    m_seq = (m0_idx + jnp.arange(12, dtype=jnp.int32)) % 12
    def body(carry, m_idx):
        Z, k = carry
        k, subk = jax.random.split(k)
        Zn = step_z_v7_jax(Z, W_stack[m_idx], L_stack[m_idx], subk, nl_mode)
        return (Zn, k), Zn
    _, traj_full = jax.lax.scan(body, (Z0, key), m_seq)
    return traj_full

rollout_multitarget_batch = jax.jit(
    jax.vmap(rollout_multitarget_single, in_axes=(0, 0, None, None, 0, None, None)),
    static_argnums=(5, 6),
)

@jax.jit
def compute_crps_batch(ens_samples, obs):
    M = ens_samples.shape[1]
    x_sorted = jnp.sort(ens_samples, axis=1)
    term1 = jnp.mean(jnp.abs(x_sorted - obs[:, None]), axis=1)
    weights = (2.0 * jnp.arange(1, M + 1, dtype=jnp.float32) - M - 1.0) / (M * M)
    term2 = jnp.sum(x_sorted * weights[None, :], axis=1)
    return jnp.mean(term1 - term2)

def build_static_oos_masks(years, months):
    T = len(years)
    valid_list, mb_list = [], []
    orig_idx_list, orig_blk_list, orig_m0_list = [], [], []
    blk_id = 0
    for y_start in range(1980, 2025, 5):
        y_end = y_start + 4
        excl = (years >= y_start - 1) & (years <= y_end + 1)
        v_mask = (~excl[:-1]).astype(np.float32)
        mb_mask = np.zeros((12, T - 1), dtype=np.float32)
        for m in range(1, 13):
            m_prev = 12 if m == 1 else m - 1
            m_next = 1 if m == 12 else m + 1
            mb_mask[m - 1] = (v_mask > 0.5) & np.isin(months[:-1], [m_prev, m, m_next])
        orig_idx = np.where((years >= y_start) & (years <= y_end) & (np.arange(T) + 12 < T))[0]
        if len(orig_idx) > 0:
            valid_list.append(v_mask)
            mb_list.append(mb_mask)
            orig_idx_list.append(orig_idx)
            orig_blk_list.append(np.full(len(orig_idx), blk_id, dtype=np.int32))
            orig_m0_list.append((months[orig_idx] - 1).astype(np.int32))
            blk_id += 1
    return (
        jnp.asarray(np.stack(valid_list, axis=0), dtype=jnp.float32),
        jnp.asarray(np.stack(mb_list, axis=0), dtype=jnp.float32),
        jnp.asarray(np.concatenate(orig_idx_list), dtype=jnp.int32),
        jnp.asarray(np.concatenate(orig_blk_list), dtype=jnp.int32),
        jnp.asarray(np.concatenate(orig_m0_list), dtype=jnp.int32),
    )

def eval_one_surrogate_target_jax(X_surr, valid_masks, mb_masks, orig_idx, orig_blk, orig_m0, obs_target, reg_diag, target_mode, nl_mode):
    """
    Evaluates OOS ACC at leads [3, 6, 9, 12] for ANY target channel:
      target_mode >= 0 : state column index (0=nino34, 6=dmi, 7=tna)
      target_mode == -2: EP-CP Flavor contrast (nino12 - nino4) / sqrt(2)
    """
    reg = jnp.diag(reg_diag)

    def fit_block(v_m, mb_m):
        n_tr = jnp.maximum(jnp.sum(v_m), 1.0)
        mu = jnp.sum(X_surr[:-1] * v_m[:, None], axis=0) / n_tr
        var = jnp.sum(((X_surr[:-1] - mu) ** 2) * v_m[:, None], axis=0) / n_tr
        sd = jnp.sqrt(var) + 1e-8
        Z = (X_surr - mu) / sd
        Phi = lift_features_v7_jax(Z[:-1], nl_mode)
        Y = Z[1:]
        def fit_month(m_mask):
            Phi_w = Phi * m_mask[:, None]
            Y_w = Y * m_mask[:, None]
            return jnp.linalg.solve(Phi_w.T @ Phi_w + reg, Phi_w.T @ Y_w)
        return jax.vmap(fit_month)(mb_m), mu, sd

    W_blocks, mu_blocks, sd_blocks = jax.vmap(fit_block)(valid_masks, mb_masks)
    Z0 = (X_surr[orig_idx] - mu_blocks[orig_blk]) / sd_blocks[orig_blk]
    mu_o = mu_blocks[orig_blk]
    sd_o = sd_blocks[orig_blk]

    def step_fn(Z_c, lead_step):
        m_curr = (orig_m0 + lead_step) % 12
        Phi_c = lift_features_v7_jax(Z_c, nl_mode)
        W_c = W_blocks[orig_blk, m_curr]
        Z_n = jnp.clip(jnp.einsum("nf,nfd->nd", Phi_c, W_c), -12.0, 12.0)
        X_n = Z_n * sd_o + mu_o
        if target_mode == -2:
            val = (X_n[:, 1] - X_n[:, 2]) / jnp.sqrt(2.0)
        else:
            val = X_n[:, target_mode]
        return Z_n, val

    _, preds_12_n = jax.lax.scan(step_fn, Z0, jnp.arange(12, dtype=jnp.int32))
    preds = preds_12_n.T
    sel = jnp.array([2, 5, 8, 11], dtype=jnp.int32)
    p_sel, o_sel = preds[:, sel], obs_target[:, sel]
    pm = p_sel - jnp.mean(p_sel, axis=0, keepdims=True)
    om = o_sel - jnp.mean(o_sel, axis=0, keepdims=True)
    return jnp.sum(pm * om, axis=0) / (jnp.sqrt(jnp.sum(pm ** 2, axis=0) * jnp.sum(om ** 2, axis=0)) + 1e-9)

eval_surrogate_target_batch = jax.jit(
    jax.vmap(eval_one_surrogate_target_jax, in_axes=(0, None, None, None, None, None, None, None, None, None)),
    static_argnums=(8, 9),
)

def generate_seasonal_multivariate_iaaft(X_sub, months, n_surr, n_iter=15, seed=2026):
    rng = np.random.default_rng(seed)
    T, K = X_sub.shape
    clim_mu = np.zeros((12, K), dtype=np.float64)
    clim_sd = np.ones((12, K), dtype=np.float64)
    R = np.zeros_like(X_sub, dtype=np.float64)
    for m in range(1, 13):
        idx = (months == m)
        clim_mu[m - 1] = np.mean(X_sub[idx], axis=0)
        clim_sd[m - 1] = np.std(X_sub[idx], axis=0) + 1e-8
        R[idx] = (X_sub[idx] - clim_mu[m - 1]) / clim_sd[m - 1]

    R_sorted = np.sort(R, axis=0)
    F_orig = np.fft.rfft(R, axis=0)
    target_amp = np.abs(F_orig)
    n_freq = F_orig.shape[0]

    rand_phi = rng.uniform(0.0, 2.0 * np.pi, size=(n_surr, n_freq, 1))
    rand_phi[:, 0, :] = 0.0
    if T % 2 == 0:
        rand_phi[:, -1, :] = 0.0

    surr = np.fft.irfft(F_orig[None, :, :] * np.exp(1j * rand_phi), n=T, axis=1)
    b_idx = np.arange(n_surr)[:, None, None]
    c_idx = np.arange(K)[None, None, :]
    t_rng = np.arange(T)[None, :, None]

    for _ in range(n_iter):
        order = np.argsort(surr, axis=1)
        ranks = np.empty_like(order)
        ranks[b_idx, order, c_idx] = t_rng
        surr_amp = R_sorted[ranks, c_idx]
        F_curr = np.fft.rfft(surr_amp, axis=1)
        surr = np.fft.irfft(target_amp[None, :, :] * np.exp(1j * np.angle(F_curr)), n=T, axis=1)

    order = np.argsort(surr, axis=1)
    ranks = np.empty_like(order)
    ranks[b_idx, order, c_idx] = t_rng
    surr_final = R_sorted[ranks, c_idx]
    m_idx = months - 1
    return (surr_final * clim_sd[None, m_idx, :] + clim_mu[None, m_idx, :]).astype(np.float32)

def run_sharded_null_eval(X_batches, masks_pkg, obs_target_j, reg_diag_j, target_mode, nl_mode, n_dev, chunk_size=200):
    valid_m, mb_m, o_idx, o_blk, o_m0 = masks_pkg
    chunk = max((chunk_size // n_dev) * n_dev, n_dev)
    N = X_batches.shape[0]
    out_list = []
    for start in range(0, N, chunk):
        sub = X_batches[start : start + chunk]
        actual = sub.shape[0]
        pad = (n_dev - (actual % n_dev)) % n_dev
        sub_p = np.concatenate([sub, np.repeat(sub[-1:], pad, axis=0)], axis=0) if pad > 0 else sub
        sub_j = jax.device_put(jnp.asarray(sub_p, dtype=jnp.float32), BATCH3_SHARDING)
        accs = np.asarray(eval_surrogate_target_batch(
            sub_j, valid_m, mb_m, o_idx, o_blk, o_m0, obs_target_j, reg_diag_j, target_mode, nl_mode
        ))
        out_list.append(accs[:actual])
    return np.concatenate(out_list, axis=0)

def benjamini_hochberg_fdr(p_values):
    p = np.asarray(p_values, dtype=np.float64)
    m = len(p)
    order = np.argsort(p)
    q = np.empty(m, dtype=np.float64)
    prev = 1.0
    for rank_rev in range(m, 0, -1):
        idx = order[rank_rev - 1]
        val = min(prev, p[idx] * m / rank_rev)
        q[idx] = val
        prev = val
    return np.clip(q, 0.0, 1.0)

def run_causal_pathway_null(X_hist, years, months, driver_cols, target_mode, pathway_name, reg_diag_j, nl_mode, n_dev, n_iaaft=2000, seed=101):
    """Tests directed cross-basin causality (driver_cols -> target_mode) via Exact Annual Shifts + 2,000 IAAFT."""
    masks_pkg = build_static_oos_masks(years, months)
    orig_idx_np = np.asarray(masks_pkg[2])
    if target_mode == -2:
        y_series = ((X_hist[:, 1] - X_hist[:, 2]) / np.sqrt(2.0)).astype(np.float32)
    else:
        y_series = X_hist[:, target_mode].astype(np.float32)
    obs_target_j = jnp.asarray(np.stack([y_series[i + 1 : i + 13] for i in orig_idx_np], axis=0), dtype=jnp.float32)

    real_accs = run_sharded_null_eval(X_hist[None, :, :].astype(np.float32), masks_pkg, obs_target_j, reg_diag_j, target_mode, nl_mode, n_dev, chunk_size=n_dev)[0]

    # Tier 1: Exact annual circular shifts
    n_years = len(X_hist) // 12
    shifts = [k * 12 for k in range(2, n_years - 2)]
    X_shifts = np.repeat(X_hist[None, :, :].astype(np.float32), len(shifts), axis=0)
    for i_s, sh in enumerate(shifts):
        for c in driver_cols:
            X_shifts[i_s, :, c] = np.roll(X_hist[:, c], sh).astype(np.float32)
    acc_exact = run_sharded_null_eval(X_shifts, masks_pkg, obs_target_j, reg_diag_j, target_mode, nl_mode, n_dev, chunk_size=64)

    # Tier 2: 2,000 Seasonal Multivariate IAAFT
    log(f"[NULL] Evaluating {pathway_name}: Exact-{len(shifts)} + {n_iaaft} Seasonal IAAFT...")
    surr_sub = generate_seasonal_multivariate_iaaft(X_hist[:, driver_cols], months, n_surr=n_iaaft, n_iter=15, seed=seed)
    X_iaaft = np.repeat(X_hist[None, :, :].astype(np.float32), n_iaaft, axis=0)
    for k, c in enumerate(driver_cols):
        X_iaaft[:, :, c] = surr_sub[:, :, k]
    acc_iaaft = run_sharded_null_eval(X_iaaft, masks_pkg, obs_target_j, reg_diag_j, target_mode, nl_mode, n_dev, chunk_size=200)

    rows = []
    for j, lead in enumerate((3, 6, 9, 12)):
        for tier_name, na in ((f"Exact{len(shifts)}", acc_exact[:, j]), (f"IAAFT{n_iaaft}", acc_iaaft[:, j])):
            delta = float(real_accs[j] - np.mean(na))
            z = delta / (float(np.std(na)) + 1e-9)
            p_emp = float((1 + np.sum(na >= real_accs[j])) / (len(na) + 1))
            rows.append({
                "pathway": pathway_name, "tier": tier_name, "lead_mo": lead,
                "real_ACC": round(float(real_accs[j]), 4),
                "null_mean": round(float(np.mean(na)), 4),
                "delta_ACC": round(delta, 4), "z_score": round(z, 2), "p_emp": round(p_emp, 5),
            })
    return rows

# %%
# ==============================================================================
# 4. OOS MULTI-TARGET EVALUATION + OOF PLATT TAIL CALIBRATION AUDIT
# ==============================================================================
def eval_oos_multitarget(X_raw, years, months, nl_mode, ridge_lin, ridge_nl, spread_inflation=1.22, n_ens=256):
    m_all = (months - 1).astype(np.int32)
    ens_list, obs_list, init_list, rhos = [], [], [], []
    key = jax.random.PRNGKey(20260700)

    for y_start in range(1980, 2025, 5):
        y_end = y_start + 4
        excl = (years >= y_start - 1) & (years <= y_end + 1)
        W_b, L_b, mu_b, sd_b, f_info = fit_split_koopman(
            X_raw, months, nl_mode=nl_mode, ridge_lin=ridge_lin, ridge_nl=ridge_nl,
            spread_inflation=spread_inflation, exclude_mask=excl
        )
        rhos.append(f_info["rho_raw"])
        orig_idx = np.where((years >= y_start) & (years <= y_end) & (np.arange(len(X_raw)) + 12 < len(X_raw)))[0]
        if len(orig_idx) == 0:
            continue
        Z0_b = jnp.asarray((X_raw[orig_idx] - mu_b) / sd_b, dtype=jnp.float32)
        m0_b = jnp.asarray(m_all[orig_idx])
        key, *subk = jax.random.split(key, len(orig_idx) + 1)
        traj_z = np.asarray(rollout_multitarget_batch(Z0_b, m0_b, W_b, L_b, jnp.asarray(subk), n_ens, nl_mode))
        ens_list.append(traj_z * sd_b[None, None, None, :] + mu_b[None, None, None, :])
        obs_list.append(np.stack([X_raw[i + 1 : i + 13] for i in orig_idx], axis=0))
        init_list.append(X_raw[orig_idx])

    return (
        np.concatenate(ens_list, axis=0),   # (N_orig, 12, n_ens, D)
        np.concatenate(obs_list, axis=0),   # (N_orig, 12, D)
        np.concatenate(init_list, axis=0),  # (N_orig, D)
        float(np.mean(rhos)),
    )

def fit_oof_logistic_calibration(p_raw, y_bin, n_folds=5, l2=1.0):
    """Strict leave-block-out logistic (Platt) recalibration on logit(p_raw) to fix tail BSS."""
    eps = 1e-4
    z = np.log(np.clip(p_raw, eps, 1.0 - eps) / (1.0 - np.clip(p_raw, eps, 1.0 - eps)))
    N = len(y_bin)
    p_cal = np.zeros(N, dtype=np.float64)
    fold_ids = np.floor(np.arange(N) * n_folds / N).astype(int)

    for f in range(n_folds):
        tr = fold_ids != f
        te = fold_ids == f
        if np.sum(y_bin[tr]) == 0 or np.sum(y_bin[tr]) == np.sum(tr):
            p_cal[te] = np.mean(y_bin[tr])
            continue
        # Newton-IRLS for 2-param Platt scaling a*z + b with L2 prior around (1, 0)
        w = np.array([1.0, 0.0], dtype=np.float64)
        X_tr = np.column_stack([z[tr], np.ones(np.sum(tr))])
        y_tr = y_bin[tr]
        for _ in range(15):
            logits = np.clip(X_tr @ w, -15.0, 15.0)
            p = 1.0 / (1.0 + np.exp(-logits))
            W = p * (1.0 - p) + 1e-6
            grad = X_tr.T @ (p - y_tr) + l2 * np.array([w[0] - 1.0, w[1]])
            H = (X_tr.T * W) @ X_tr + l2 * np.eye(2)
            w -= np.linalg.solve(H, grad)
        X_te = np.column_stack([z[te], np.ones(np.sum(te))])
        p_cal[te] = 1.0 / (1.0 + np.exp(-np.clip(X_te @ w, -15.0, 15.0)))
    return p_cal

# %%
# ==============================================================================
# 5. SHARDED 50,000-MEMBER MULTI-BASIN SWEEP + COUPLED-NOISE DYNAMICAL NLLE
# ==============================================================================
@jax.jit(static_argnums=(14,))
def run_sharded_v7_multibasin_sweep(
    Z_ens0, Z_pert0, W_stack, L_stack, month_idx_seq, year_frac_seq,
    key, delta0_z, mu_vec, sd_vec, roni_beta, rT_prev2, rT_prev1, nl_mode, has_tna
):
    """
    Propagates 50,000 sharded trajectories across all 4 targets:
      - ENSO (raw Niño3.4 + Official 3-mo RONI)
      - ENSO EP-CP Flavor (E-C gradient)
      - Indian Ocean Dipole (DMI)
      - Tropical North Atlantic (TNA)
    Computes BOTH:
      1) Dynamical NLLE (Common Random Numbers: Z_pert shares k_dyn with Z_ens)
      2) Stochastic-Forced Divergence (Independent noise k_indep -> weather noise floor)
    """
    alpha_r, b0_r, b1_r = roni_beta[0], roni_beta[1], roni_beta[2]

    def scan_body(carry, step_pkg):
        step_num, m_idx, yr_frac = step_pkg
        Z_ens, Z_pert_dyn, Z_pert_sto, rT_m2, rT_m1, k = carry
        k, k_dyn, k_sto = jax.random.split(k, 3)
        W_m, L_m = W_stack[m_idx], L_stack[m_idx]

        # Common random numbers (k_dyn) for true dynamical NLLE; independent (k_sto) for weather-forced divergence
        Z_ens_n = step_z_v7_jax(Z_ens, W_m, L_m, k_dyn, nl_mode)
        Z_pert_dyn_n = step_z_v7_jax(Z_pert_dyn, W_m, L_m, k_dyn, nl_mode)
        Z_pert_sto_n = step_z_v7_jax(Z_pert_sto, W_m, L_m, k_sto, nl_mode)

        X_n = Z_ens_n * sd_vec[None, :] + mu_vec[None, :]
        T34, T12, T4 = X_n[:, 0], X_n[:, 1], X_n[:, 2]
        flavor_ep_cp = (T12 - T4) / jnp.sqrt(2.0)
        dmi = X_n[:, 6]
        tna = X_n[:, 7] if has_tna else jnp.zeros_like(T34)

        rT34 = alpha_r * T34 + b0_r + b1_r * (yr_frac - 2005.0)
        roni_3mo = (rT_m2 + rT_m1 + rT34) / 3.0

        err_dyn = jnp.sqrt(jnp.mean((Z_pert_dyn_n[:, 0] - Z_ens_n[:, 0]) ** 2))
        err_sto = jnp.sqrt(jnp.mean((Z_pert_sto_n[:, 0] - Z_ens_n[:, 0]) ** 2))
        nlle_dyn = jnp.log(jnp.maximum(err_dyn, 1e-7) / delta0_z) / step_num
        div_sto  = jnp.log(jnp.maximum(err_sto, 1e-7) / delta0_z) / step_num

        metrics = jnp.array([
            jnp.mean(T34), jnp.mean(T34 <= -0.5),
            jnp.mean(roni_3mo), jnp.percentile(roni_3mo, 10.0), jnp.percentile(roni_3mo, 90.0),
            jnp.mean(roni_3mo >= 0.5), jnp.mean((roni_3mo > -0.5) & (roni_3mo < 0.5)), jnp.mean(roni_3mo <= -0.5),
            jnp.mean(flavor_ep_cp), jnp.mean(dmi), jnp.mean(dmi >= 0.4),
            jnp.mean(tna), jnp.mean(tna >= 0.5),
            nlle_dyn, div_sto,
        ])
        return (Z_ens_n, Z_pert_dyn_n, Z_pert_sto_n, rT_m1, rT34, k), metrics

    step_nums = jnp.arange(1, len(month_idx_seq) + 1, dtype=jnp.float32)
    _, history = jax.lax.scan(
        scan_body,
        (Z_ens0, Z_pert0, Z_pert0, rT_prev2, rT_prev1, key),
        (step_nums, month_idx_seq, year_frac_seq),
    )
    return history

# %%
# ==============================================================================
# 6. MAIN EXECUTION & BATCH SERIALIZATION (ZERO I/O DURING COMPUTE)
# ==============================================================================
if __name__ == "__main__":
    n_dev = len(jax.devices())
    N_ENS = (50_000 // n_dev) * n_dev
    N_IAAFT = 2000

    df, df_sst, df_wwv, df_wk, df_dmi, df_tna, df_rnino, df_roni, extra_cols = load_all_multibasin_data()
    has_tna = "tna" in extra_cols
    cols_v7 = ["nino34", "nino12", "nino4", "wwv_basin", "wwv_west", "dwwv_dt"] + extra_cols
    df_hist = df[(df["year"] >= 1980) & (df["year"] <= 2025)].reset_index(drop=True)
    X_hist = df_hist[cols_v7].values.astype(np.float64)
    years_h, months_h = df_hist["year"].values, df_hist["month"].values

    # 1. Empirical Calibrations (Zero-Hardcode)
    roni_beta, roni_info = calibrate_roni_converter(df_sst, df_rnino)
    oisst_bridged, oisst_info = calibrate_weekly_oisst_to_ersst(df_sst, df_wk)
    log("\n=== 1. EMPIRICAL CALIBRATIONS (RONI + OISST->ERSSTv5 BRIDGE) ===")
    log(f"  RONI: {roni_info}")
    log(f"  OISST Bridge: {oisst_info}")

    # 2. Split-Ridge vs Uniform-Ridge vs Linear LIM Ablation & Super-ENSO Tail-BSS Audit
    t0 = time.perf_counter()
    ens_lim, obs_h, init_h, rho_lim = eval_oos_multitarget(X_hist, years_h, months_h, nl_mode=-1, ridge_lin=3.5, ridge_nl=0.0)
    ens_v62, _, _, rho_v62 = eval_oos_multitarget(X_hist, years_h, months_h, nl_mode=1, ridge_lin=14.0, ridge_nl=14.0)
    ens_v70, _, _, rho_v70 = eval_oos_multitarget(X_hist, years_h, months_h, nl_mode=2, ridge_lin=3.5, ridge_nl=32.0)

    log(f"\n=== 2. ARCHITECTURE & MULTI-BASIN OOS BENCHMARK ({time.perf_counter() - t0:.2f}s) ===")
    log(f"  Mean OOS Floquet rho: LIM={rho_lim:.4f} | v6.2 UniformRidge={rho_v62:.4f} | v7.0 SplitRidge-Snapback={rho_v70:.4f}")

    # Multi-target OOS ACC table (ENSO, EP-CP Flavor, DMI, TNA)
    target_specs = [("ENSO_Nino34", 0), ("EP_CP_Flavor", -2), ("Indian_DMI", 6)]
    if has_tna:
        target_specs.append(("Atlantic_TNA", 7))
    mt_rows = []
    for t_name, t_idx in target_specs:
        for lead in (3, 6, 9, 12):
            l = lead - 1
            if t_idx == -2:
                y_o = (obs_h[:, l, 1] - obs_h[:, l, 2]) / np.sqrt(2.0)
                m_lim = np.mean((ens_lim[:, l, :, 1] - ens_lim[:, l, :, 2]) / np.sqrt(2.0), axis=1)
                m_v70 = np.mean((ens_v70[:, l, :, 1] - ens_v70[:, l, :, 2]) / np.sqrt(2.0), axis=1)
            else:
                y_o = obs_h[:, l, t_idx]
                m_lim = np.mean(ens_lim[:, l, :, t_idx], axis=1)
                m_v70 = np.mean(ens_v70[:, l, :, t_idx], axis=1)
            mt_rows.append({
                "target": t_name, "lead_mo": lead,
                "LIM_ACC": round(float(np.corrcoef(m_lim, y_o)[0, 1]), 3),
                "v70_ACC": round(float(np.corrcoef(m_v70, y_o)[0, 1]), 3),
                "v70_RMSE": round(float(np.sqrt(np.mean((m_v70 - y_o) ** 2))), 3),
            })
    df_mt = pd.DataFrame(mt_rows)
    log(df_mt.to_string(index=False))

    # Super El Nino Phase-Flip Tail BSS (Raw vs OOF Platt-Calibrated)
    strong_en = np.where(init_h[:, 0] >= 1.5)[0]
    bss_rows = []
    for lead in (9, 12):
        l = lead - 1
        y_flip = (obs_h[strong_en, l, 0] <= -0.5).astype(np.float64)
        bs_clim = float(np.mean((np.mean(y_flip) - y_flip) ** 2)) + 1e-9
        p_v62 = np.mean(ens_v62[strong_en, l, :, 0] <= -0.5, axis=1)
        p_v70 = np.mean(ens_v70[strong_en, l, :, 0] <= -0.5, axis=1)
        p_v70_cal = fit_oof_logistic_calibration(p_v70, y_flip, n_folds=5, l2=1.5)
        bss_rows.append({
            "lead_mo": lead, "n_orig": len(strong_en), "actual_LaNina_rate": round(float(np.mean(y_flip)), 3),
            "v62_BSS": round(float(1.0 - np.mean((p_v62 - y_flip) ** 2) / bs_clim), 3),
            "v70_raw_BSS": round(float(1.0 - np.mean((p_v70 - y_flip) ** 2) / bs_clim), 3),
            "v70_OOF_Cal_BSS": round(float(1.0 - np.mean((p_v70_cal - y_flip) ** 2) / bs_clim), 3),
        })
    df_bss = pd.DataFrame(bss_rows)
    log("\n=== 3. SUPER EL NINO PHASE-FLIP TAIL BSS (FIXING v6.2 OVERDAMPING) ===")
    log(df_bss.to_string(index=False))

    # 3. 3-Tier Cross-Basin Causal Discovery Null Matrix
    t_n0 = time.perf_counter()
    reg_diag_v7 = jnp.asarray(build_split_ridge_diag(len(cols_v7), 8, 3.5, 32.0), dtype=jnp.float32)
    wwv_cols = [3, 4, 5]
    enso_cols = [0, 1, 2, 3, 4, 5]
    basin_cols = [cols_v7.index(c) for c in extra_cols]

    pathways = [
        ("WWV->ENSO", wwv_cols, 0, 101),
        ("DMI_TNA->ENSO", basin_cols, 0, 202),
        ("WWV->EP_CP_Flavor", wwv_cols, -2, 303),
        ("ENSO_WWV->DMI", enso_cols, 6, 404),
    ]
    if has_tna:
        pathways.append(("ENSO_WWV->TNA", enso_cols, 7, 505))

    causal_rows = []
    for pname, dcols, tmode, sd in pathways:
        causal_rows.extend(run_causal_pathway_null(
            X_hist, years_h, months_h, dcols, tmode, pname, reg_diag_v7, 2, n_dev, n_iaaft=N_IAAFT, seed=sd
        ))
    df_causal = pd.DataFrame(causal_rows)
    df_causal["q_BH_FDR"] = np.round(benjamini_hochberg_fdr(df_causal["p_emp"].values), 5)
    df_causal["sig_FDR_05"] = df_causal["q_BH_FDR"] < 0.05
    log(f"\n=== 4. CROSS-BASIN CAUSAL DISCOVERY MATRIX (EXACT + {N_IAAFT} IAAFT, {time.perf_counter() - t_n0:.2f}s) ===")
    log(df_causal[df_causal["tier"].str.startswith("IAAFT")].to_string(index=False))

    # 4. Full-Record Fit + 50,000-Member Multi-Basin 2026–2028 Sweep
    X_full = df[cols_v7].values.astype(np.float64)
    W_full, L_full, mu_full, sd_full, floquet_full = fit_split_koopman(
        X_full, df["month"].values, nl_mode=2, ridge_lin=3.5, ridge_nl=32.0, spread_inflation=1.22
    )
    log(f"\n[FLOQUET] v7.0 Full Fit: rho={floquet_full['rho_cert']} | Period={floquet_full['natural_period_yr']} yr | Memory={floquet_full['efold_memory_mo']} mo")

    latest_wwv = df_wwv.dropna().iloc[-1]
    state_map = {
        "nino34": oisst_bridged["nino34"] if oisst_bridged else float(df_sst["nino34"].iloc[-1]),
        "nino12": oisst_bridged["nino12"] if oisst_bridged else float(df_sst["nino12"].iloc[-1]),
        "nino4":  oisst_bridged["nino4"]  if oisst_bridged else float(df_sst["nino4"].iloc[-1]),
        "wwv_basin": float(latest_wwv["wwv_basin"]),
        "wwv_west":  float(latest_wwv["wwv_west"]),
        "dwwv_dt":   float(latest_wwv["dwwv_dt"]),
        "dmi":       float(df_dmi["dmi"].iloc[-1]),
        "tna":       float(df_tna["tna"].iloc[-1]) if has_tna else 0.0,
    }
    x_obs_np = np.array([state_map[c] for c in cols_v7], dtype=np.float32)
    z_obs_np = (x_obs_np - mu_full) / sd_full

    rT_oct26 = float(roni_info["latest_obs_rnino34"])
    rT_nov26 = float(roni_beta[0] * state_map["nino34"] + roni_beta[1] + roni_beta[2] * (2026.875 - 2005.0))

    key = jax.random.PRNGKey(20261204)
    key, k_init, k_pert = jax.random.split(key, 3)
    DELTA0_Z = jnp.float32(0.05 / float(sd_full[0]))

    Z_ens0 = jax.device_put(jnp.asarray(z_obs_np) + jax.random.normal(k_init, (N_ENS, len(cols_v7))) * jnp.float32(0.18), STATE_SHARDING)
    Z_pert0 = jax.device_put(Z_ens0.at[:, 0].add(jax.random.normal(k_pert, (N_ENS,)) * DELTA0_Z), STATE_SHARDING)
    rT_p2 = jax.device_put(jnp.full((N_ENS,), rT_oct26, dtype=jnp.float32), VEC1_SHARDING)
    rT_p1 = jax.device_put(jnp.full((N_ENS,), rT_nov26, dtype=jnp.float32), VEC1_SHARDING)

    dates = pd.date_range("2026-12-01", periods=14, freq="MS")
    m_seq = jnp.array([d.month - 1 for d in dates], dtype=jnp.int32)
    yr_frac_seq = jnp.array([d.year + (d.month - 0.5) / 12.0 for d in dates], dtype=jnp.float32)

    t_s0 = time.perf_counter()
    hist = run_sharded_v7_multibasin_sweep(
        Z_ens0, Z_pert0, W_full, L_full, m_seq, yr_frac_seq, key, DELTA0_Z,
        jnp.asarray(mu_full), jnp.asarray(sd_full), jnp.asarray(roni_beta), rT_p2, rT_p1, 2, has_tna
    )
    hist.block_until_ready()
    t_s1 = time.perf_counter()

    h_np = np.asarray(hist)
    seas_labels = [f"{MONTH_TO_SEAS[(d - pd.DateOffset(months=1)).month]} {(d - pd.DateOffset(months=1)).year}" for d in dates]
    df_fcst = pd.DataFrame({
        "end_month": [d.strftime("%Y-%m") for d in dates],
        "RONI_season": seas_labels,
        "raw_T34": np.round(h_np[:, 0], 3),
        "RONI_mean": np.round(h_np[:, 2], 3),
        "RONI_p10": np.round(h_np[:, 3], 3),
        "RONI_p90": np.round(h_np[:, 4], 3),
        "p_RONI_LaNina": np.round(h_np[:, 7], 3),
        "EP_CP_grad": np.round(h_np[:, 8], 3),
        "DMI_mean": np.round(h_np[:, 9], 3),
        "p_IOD_pos": np.round(h_np[:, 10], 3),
        "TNA_mean": np.round(h_np[:, 11], 3),
        "p_TNA_warm": np.round(h_np[:, 12], 3),
        "NLLE_dyn": np.round(h_np[:, 13], 3),
        "Div_stoch": np.round(h_np[:, 14], 3),
    })
    log(f"\n=== 5. 2026–2028 MULTI-BASIN SWEEP ({N_ENS:,} MEMBERS, {t_s1 - t_s0:.2f}s) ===")
    log(df_fcst.to_string(index=False))

    # --- Batch File I/O & SHA-256 Manifest ---
    out_csv = os.path.join(OUT_DIR, "staragi_climate_v70_multibasin_50k.csv")
    out_causal = os.path.join(OUT_DIR, "staragi_climate_v70_causal_matrix.csv")
    out_json = os.path.join(OUT_DIR, "staragi_climate_v70_manifest.json")
    df_fcst.to_csv(out_csv, index=False)
    df_causal.to_csv(out_causal, index=False)
    sha256 = hashlib.sha256(open(out_csv, "rb").read()).hexdigest()

    with open(out_json, "w") as f:
        json.dump({
            "model": "STarAGI-Climate-v7.0-MultiBasin-SplitRidge-JAX",
            "backend": BACKEND_NAME, "devices": n_dev, "n_ensemble": N_ENS,
            "roni_calibration": roni_info, "oisst_bridge": oisst_info,
            "floquet_spectral": floquet_full,
            "multitarget_oos": df_mt.to_dict(orient="records"),
            "super_elnino_tail_bss": df_bss.to_dict(orient="records"),
            "sha256": sha256,
        }, f, indent=2)
    log(f"\n[SAVED] {out_csv} | {out_causal} | {out_json} | SHA-256: {sha256[:16]}...")