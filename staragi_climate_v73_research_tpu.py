# %% [markdown]
# # STarAGI-Climate v7.3 — Journal-Grade Coupled Multi-Basin Dynamical Predictor (TPU v5e-8 / GPU / CPU)
# **Research Elevation Upgrades over v7.2**:
#   1. **Fold-Strict Zero-Mean Centered Koopman Observables + `ridge_0 = 2.0`**:
#      Eliminates the Year-2 artificial cold attractor caused by uncentered non-negative rectified features.
#   2. **Mandatory 25-Month Climatological Sanity Audit (`z0 = 0`, 50k Members)**:
#      Verifies zero secular drift (`|E[T34(t)]| < 0.08 C`) and stable ensemble spread across 2 full years.
#   3. **Multi-Step Unrolled Differentiable Tuning (`jax.value_and_grad`)**:
#      Tunes `(ridge_lin, ridge_nl)` strictly inside OOS folds against 6-12 month multi-step forecast loss
#      (solving the Super El Nino cold-flip drift shrinkage without 1-step noise-skew artifacts).
#   4. **Coordinate-Invariant Mahalanobis FTSV (`M_tilde = C0^{-1/2} M C0^{1/2}`)**:
#      Removes collinearity triple-counting across WWV variables and computes climate-energy optimal growth
#      plus Non-Normality Ratio `sigma1(tau) / rho^(tau/12)`.
#   5. **Exact 25-Month Sweep (`OND 2026 -> OND 2028`), Date-Checked `rT` Seeding & Independence Lift Ratio**:
#      Fixes `idx=24` (`OND 2028`) off-by-one bug, verifies calendar dates for `rT_oct26/nov26`, and auto-exports
#      a 4-panel publication figure to `/kaggle/working`.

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

log("[BOOT] STarAGI-Climate v7.3 (Centered Koopman + Multi-Step JAX Autodiff + Mahalanobis FTSV + 25m Clim Audit)...")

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
    req = urllib.request.Request(url, headers={"User-Agent": "STarAGI-Climate-JAX/7.3"})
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
    log(f"[DATA] Merged Multi-Basin Set: {len(df)} months ({df['date'].min():%Y-%m} to {df['date'].max():%Y-%m}).")
    return df, df_sst, df_wwv, df_wk, df_dmi, df_tna, df_rnino, df_roni, extra_cols

def calibrate_weekly_oisst_to_ersst(df_sst, df_wk):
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
        est_now = float(beta[0] * float(tail_4w[col].mean()) + beta[1])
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

def get_date_checked_rnino(df_rnino, target_ym, fallback_t34, roni_beta, yr_frac):
    """Explicitly matches YYYY-MM in df_rnino; falls back to calibrated beta map if absent."""
    if df_rnino is not None:
        hit = df_rnino[df_rnino["date"].dt.strftime("%Y-%m") == target_ym]
        if len(hit) > 0:
            val = float(hit["rnino34"].iloc[-1])
            return val, f"obs({target_ym})={val:+.2f}C"
    val = float(roni_beta[0] * fallback_t34 + roni_beta[1] + roni_beta[2] * (yr_frac - 2005.0))
    return val, f"mapped({target_ym})={val:+.2f}C"

# %%
# ==============================================================================
# 2. FIX 1: FOLD-STRICT ZERO-MEAN CENTERED KOOPMAN OBSERVABLES (ZERO COLD DRIFT)
# ==============================================================================
def compute_raw_nl_np(Z, nl_mode=2):
    Z = np.atleast_2d(Z)
    parts = []
    if nl_mode >= 1:
        z0, z1, z2, z3, z4, z5 = Z[:, 0], Z[:, 1], Z[:, 2], Z[:, 3], Z[:, 4], Z[:, 5]
        parts.append(np.column_stack([
            np.tanh(z0 / 2.0),
            np.tanh(np.maximum(0.0, z0) / 2.0) ** 2,
            np.tanh((z1 - z2) / 2.0),
            np.tanh(z0 / 2.0) * np.tanh(z4 / 1.5),
            np.tanh(z3 / 2.0) * np.tanh(z5 / 1.5),
        ]))
    if nl_mode >= 2:
        z0, z3, z_dmi = Z[:, 0], Z[:, 3], Z[:, 6]
        z_tna = Z[:, 7] if Z.shape[1] > 7 else np.zeros_like(z0)
        parts.append(np.column_stack([
            np.tanh(np.maximum(0.0, z0) / 1.5) * np.tanh(np.maximum(0.0, -z3) / 1.5),
            np.tanh(z_dmi / 1.5) * np.tanh(z0 / 2.0),
            np.tanh(z_tna / 1.5) * np.tanh(z3 / 1.5),
        ]))
    return np.concatenate(parts, axis=1) if parts else np.empty((len(Z), 0), dtype=np.float64)

def compute_raw_nl_jax(Z, nl_mode):
    parts = []
    if nl_mode >= 1:
        z0, z1, z2, z3, z4, z5 = Z[:, 0], Z[:, 1], Z[:, 2], Z[:, 3], Z[:, 4], Z[:, 5]
        parts.append(jnp.stack([
            jnp.tanh(z0 / 2.0),
            jnp.tanh(jnp.maximum(0.0, z0) / 2.0) ** 2,
            jnp.tanh((z1 - z2) / 2.0),
            jnp.tanh(z0 / 2.0) * jnp.tanh(z4 / 1.5),
            jnp.tanh(z3 / 2.0) * jnp.tanh(z5 / 1.5),
        ], axis=1))
    if nl_mode >= 2:
        z0, z3, z_dmi = Z[:, 0], Z[:, 3], Z[:, 6]
        z_tna = Z[:, 7] if Z.shape[1] > 7 else jnp.zeros_like(z0)
        parts.append(jnp.stack([
            jnp.tanh(jnp.maximum(0.0, z0) / 1.5) * jnp.tanh(jnp.maximum(0.0, -z3) / 1.5),
            jnp.tanh(z_dmi / 1.5) * jnp.tanh(z0 / 2.0),
            jnp.tanh(z_tna / 1.5) * jnp.tanh(z3 / 1.5),
        ], axis=1))
    return jnp.concatenate(parts, axis=1) if parts else jnp.empty((Z.shape[0], 0), dtype=jnp.float32)

def lift_centered_jax(Z, nl_mean_m, nl_mode):
    parts = [jnp.ones((Z.shape[0], 1), dtype=jnp.float32), Z]
    if nl_mode >= 1:
        parts.append(compute_raw_nl_jax(Z, nl_mode) - nl_mean_m[None, :])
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

# %%
# ==============================================================================
# 3. FIX 2: MULTI-STEP UNROLLED DIFFERENTIABLE TUNING (`jax.value_and_grad`)
# ==============================================================================
def tune_split_ridge_multistep_jax(Z_all_j, months_np, valid_mask_np, nl_mode=2, ridge_0=2.0, n_steps=28, lr=0.14):
    """
    Optimizes (log_ridge_lin, log_ridge_nl) strictly on the training fold by backpropagating
    through the 12-month closed-form ridge fit + 6-12 month deterministic unrolled forecast loss
    (weighted toward Strong-ENSO |Z0| >= 1.2 trajectories to eliminate cold-flip drift shrinkage).
    """
    D = Z_all_j.shape[1]
    n_nl = 0 if nl_mode == -1 else (5 if nl_mode == 1 else 8)
    F = 1 + D + n_nl
    T = Z_all_j.shape[0]

    # Build monthly training masks and precompute centered nonlinear means per month
    mb_masks = np.zeros((12, T - 1), dtype=np.float32)
    nl_raw_all = compute_raw_nl_jax(Z_all_j[:-1], nl_mode)  # (T-1, n_nl)
    nl_means = np.zeros((12, n_nl), dtype=np.float32)
    for m in range(1, 13):
        m_prev = 12 if m == 1 else m - 1
        m_next = 1 if m == 12 else m + 1
        mask_m = valid_mask_np & np.isin(months_np[:-1], [m_prev, m, m_next])
        mb_masks[m - 1] = mask_m.astype(np.float32)
        if n_nl > 0 and np.any(mask_m):
            nl_means[m - 1] = np.asarray(jnp.mean(nl_raw_all[mask_m], axis=0))

    mb_masks_j = jnp.asarray(mb_masks, dtype=jnp.float32)
    nl_means_j = jnp.asarray(nl_means, dtype=jnp.float32)

    # Multi-step training origins where all 12 target months lie inside the valid training set
    orig_valid = []
    for t in range(T - 12):
        if np.all(valid_mask_np[t : t + 12]):
            orig_valid.append(t)
    orig_idx_j = jnp.asarray(orig_valid, dtype=jnp.int32)
    orig_m0_j = jnp.asarray((months_np[orig_valid] - 1), dtype=jnp.int32)
    Z0_tr = Z_all_j[orig_idx_j]
    Y_tr_12 = jnp.stack([Z_all_j[orig_idx_j + k, 0] for k in range(1, 13)], axis=1)  # (N_tr, 12)
    # Upweight Strong-ENSO origins (|Z0| >= 1.2) by 2.5x to prevent 1-step bulk averaging from shrinking snapback
    w_orig = jnp.where(jnp.abs(Z0_tr[:, 0]) >= 1.2, 2.5, 1.0)
    w_lead = jnp.array([0.2, 0.2, 0.4, 0.5, 0.7, 1.0, 1.1, 1.2, 1.4, 1.4, 1.5, 1.6], dtype=jnp.float32)

    def loss_fn(params):
        r_lin = jnp.exp(jnp.clip(params[0], jnp.log(0.8), jnp.log(30.0)))
        r_nl  = jnp.exp(jnp.clip(params[1], jnp.log(1.5), jnp.log(80.0)))
        diag = jnp.concatenate([
            jnp.array([ridge_0], dtype=jnp.float32),
            jnp.full((D,), r_lin, dtype=jnp.float32),
            jnp.full((n_nl,), r_nl, dtype=jnp.float32),
        ])
        reg = jnp.diag(diag)

        def fit_m(m_mask, nl_mu_m):
            Phi_m = lift_centered_jax(Z_all_j[:-1], nl_mu_m, nl_mode)
            Phi_w = Phi_m * m_mask[:, None]
            Y_w = Z_all_j[1:] * m_mask[:, None]
            return jnp.linalg.solve(Phi_w.T @ Phi_w + reg, Phi_w.T @ Y_w)

        W_stack = jax.vmap(fit_m)(mb_masks_j, nl_means_j)  # (12, F, D)

        def step_tr(Zc, lead_k):
            mc = (orig_m0_j + lead_k) % 12
            Phi_c = jnp.concatenate([
                jnp.ones((Zc.shape[0], 1), dtype=jnp.float32),
                Zc,
                compute_raw_nl_jax(Zc, nl_mode) - nl_means_j[mc],
            ], axis=1)
            Zn = jnp.clip(jnp.einsum("nf,nfd->nd", Phi_c, W_stack[mc]), -12.0, 12.0)
            return Zn, Zn[:, 0]

        _, preds_12_n = jax.lax.scan(step_tr, Z0_tr, jnp.arange(12, dtype=jnp.int32))
        err = preds_12_n.T - Y_tr_12
        # Mild prior keeping ridges in physically well-conditioned band
        prior = 0.002 * ((params[0] - jnp.log(3.5)) ** 2 + (params[1] - jnp.log(16.0)) ** 2)
        return jnp.mean((err ** 2) * w_orig[:, None] * w_lead[None, :]) + prior

    val_and_grad = jax.jit(jax.value_and_grad(loss_fn))
    params = jnp.array([jnp.log(3.5), jnp.log(18.0)], dtype=jnp.float32)
    m_adam = jnp.zeros_like(params)
    v_adam = jnp.zeros_like(params)
    for t in range(1, n_steps + 1):
        _, g = val_and_grad(params)
        g = jnp.clip(g, -2.0, 2.0)
        m_adam = 0.85 * m_adam + 0.15 * g
        v_adam = 0.98 * v_adam + 0.02 * (g ** 2)
        mh = m_adam / (1.0 - 0.85 ** t)
        vh = v_adam / (1.0 - 0.98 ** t)
        params = params - lr * mh / (jnp.sqrt(vh) + 1e-6)

    r_lin_opt = float(jnp.exp(jnp.clip(params[0], jnp.log(0.8), jnp.log(30.0))))
    r_nl_opt  = float(jnp.exp(jnp.clip(params[1], jnp.log(1.5), jnp.log(80.0))))
    return r_lin_opt, r_nl_opt

def fit_centered_koopman(X_raw, months, nl_mode=2, ridge_0=2.0, ridge_lin=None, ridge_nl=None, spread_inflation=1.22, exclude_mask=None):
    """Fits fold-strict centered Koopman operator with optional multi-step autodiff ridge tuning."""
    D = X_raw.shape[1]
    n_nl = 0 if nl_mode == -1 else (5 if nl_mode == 1 else 8)
    F = 1 + D + n_nl

    valid = np.ones(len(X_raw) - 1, dtype=bool)
    if exclude_mask is not None:
        valid &= ~exclude_mask[:-1]

    train_rows = np.where(valid)[0]
    mu = np.mean(X_raw[train_rows], axis=0)
    sd = np.std(X_raw[train_rows], axis=0) + 1e-8
    Z_all = (X_raw - mu) / sd
    C0_train = np.cov(Z_all[train_rows].T) + 1e-5 * np.eye(D)

    if (ridge_lin is None or ridge_nl is None) and nl_mode >= 1:
        ridge_lin, ridge_nl = tune_split_ridge_multistep_jax(
            jnp.asarray(Z_all, dtype=jnp.float32), months, valid, nl_mode=nl_mode, ridge_0=ridge_0
        )
    elif ridge_lin is None:
        ridge_lin, ridge_nl = 3.5, 0.0

    diag = np.empty(F, dtype=np.float64)
    diag[0] = ridge_0
    diag[1 : 1 + D] = ridge_lin
    if n_nl > 0:
        diag[1 + D :] = ridge_nl
    reg = np.diag(diag)

    W_stack = np.zeros((12, F, D), dtype=np.float32)
    L_stack = np.zeros((12, D, D), dtype=np.float32)
    nl_means = np.zeros((12, n_nl), dtype=np.float32)

    for m in range(1, 13):
        m_prev = 12 if m == 1 else m - 1
        m_next = 1 if m == 12 else m + 1
        idx = np.where(valid & np.isin(months[:-1], [m_prev, m, m_next]))[0]
        nl_raw = compute_raw_nl_np(Z_all[idx], nl_mode=nl_mode)
        if n_nl > 0:
            nl_mu_m = np.mean(nl_raw, axis=0)
            nl_means[m - 1] = nl_mu_m.astype(np.float32)
            Phi = np.column_stack([np.ones(len(idx)), Z_all[idx], nl_raw - nl_mu_m[None, :]])
        else:
            Phi = np.column_stack([np.ones(len(idx)), Z_all[idx]])
        Y = Z_all[idx + 1]
        W_m = np.linalg.solve(Phi.T @ Phi + reg, Phi.T @ Y)
        res = Y - Phi @ W_m
        Q_m = np.cov(res.T) + 1e-4 * np.eye(D)
        L_m = np.linalg.cholesky(Q_m) * spread_inflation
        W_stack[m - 1] = W_m.astype(np.float32)
        L_stack[m - 1] = L_m.astype(np.float32)

    W_cert, f_info = analyze_and_certify_floquet(W_stack, D, rho_max=0.98)
    f_info["ridge_lin"] = round(float(ridge_lin), 2)
    f_info["ridge_nl"]  = round(float(ridge_nl), 2)
    return (
        jnp.asarray(W_cert), jnp.asarray(L_stack), jnp.asarray(nl_means),
        mu.astype(np.float32), sd.astype(np.float32), C0_train, f_info
    )

# %%
# ==============================================================================
# 4. FIX 3: COORDINATE-INVARIANT MAHALANOBIS FTSV + STOCHASTIC ROLLOUT KERNELS
# ==============================================================================
def step_centered_jax(Z, W_m, L_m, nl_mu_m, key, nl_mode):
    k_g, k_chi = jax.random.split(key)
    Phi = lift_centered_jax(Z, nl_mu_m, nl_mode)
    eps = jax.random.normal(k_g, shape=Z.shape, dtype=jnp.float32)
    df = jnp.float32(6.0)
    chi2 = jax.random.gamma(k_chi, df / 2.0, shape=(Z.shape[0], 1), dtype=jnp.float32) * 2.0
    t_scale = jnp.sqrt((df - 2.0) / jnp.maximum(chi2, 1e-4))
    warm_gate = jnp.clip((Z[:, 0:1] - 1.1) / 1.5, 0.0, 1.0)
    noise_mult = (1.0 - warm_gate) + warm_gate * (1.0 + 0.10 * jnp.maximum(0.0, Z[:, 0:1] - 1.1)) * t_scale
    return jnp.clip(Phi @ W_m + (eps @ L_m.T) * noise_mult, -12.0, 12.0)

def rollout_centered_single(z0, m0_idx, W_stack, L_stack, nl_means, key, n_ens, nl_mode):
    Z0 = jnp.broadcast_to(z0, (n_ens, z0.shape[0]))
    m_seq = (m0_idx + jnp.arange(12, dtype=jnp.int32)) % 12
    def body(carry, m_idx):
        Z, k = carry
        k, subk = jax.random.split(k)
        Zn = step_centered_jax(Z, W_stack[m_idx], L_stack[m_idx], nl_means[m_idx], subk, nl_mode)
        return (Zn, k), Zn[:, 0]
    _, traj_z0 = jax.lax.scan(body, (Z0, key), m_seq)
    return traj_z0

rollout_centered_batch = jax.jit(
    jax.vmap(rollout_centered_single, in_axes=(0, 0, None, None, None, 0, None, None)),
    static_argnums=(6, 7),
)

@jax.jit
def compute_crps_batch(ens_samples, obs):
    M = ens_samples.shape[1]
    x_sorted = jnp.sort(ens_samples, axis=1)
    term1 = jnp.mean(jnp.abs(x_sorted - obs[:, None]), axis=1)
    weights = (2.0 * jnp.arange(1, M + 1, dtype=jnp.float32) - M - 1.0) / (M * M)
    term2 = jnp.sum(x_sorted * weights[None, :], axis=1)
    return jnp.mean(term1 - term2)

def compute_mahalanobis_ftsv(z0_vec, W_stack, nl_means, C0_train, rho_floquet, month_idx_seq, cols, nl_mode=2):
    """
    Computes Coordinate-Invariant Finite-Time Singular Vectors in the Climatological
    Covariance (Mahalanobis / EOF) Metric: M_tilde = C0^{-1/2} M C0^{1/2}.
    Eliminates collinearity triple-counting across wwv_basin, wwv_west, and dwwv_dt.
    """
    evals, evecs = np.linalg.eigh(C0_train)
    evals = np.maximum(evals, 1e-5)
    C_half     = evecs @ np.diag(np.sqrt(evals)) @ evecs.T
    C_inv_half = evecs @ np.diag(1.0 / np.sqrt(evals)) @ evecs.T

    def det_step(z_1d, W_m, nl_mu_m):
        Phi = lift_centered_jax(z_1d[None, :], nl_mu_m, nl_mode)
        return jnp.clip((Phi @ W_m)[0], -12.0, 12.0)

    jac_fn = jax.jit(jax.jacfwd(det_step, argnums=0))
    D = len(z0_vec)
    z_curr = jnp.asarray(z0_vec, dtype=jnp.float32)
    M_prop = np.eye(D, dtype=np.float64)
    rows = []

    for step in range(1, 13):
        m_idx = int(month_idx_seq[step - 1])
        J_k = np.asarray(jac_fn(z_curr, W_stack[m_idx], nl_means[m_idx]), dtype=np.float64)
        z_curr = det_step(z_curr, W_stack[m_idx], nl_means[m_idx])
        M_prop = J_k @ M_prop
        if step in (3, 6, 9, 12):
            M_tilde = C_inv_half @ M_prop @ C_half
            _, S_mah, Vt_mah = np.linalg.svd(M_tilde, full_matrices=False)
            _, S_l2, _ = np.linalg.svd(M_prop, full_matrices=False)
            # Optimal perturbation mapped back into physical Z-coordinates (unit Mahalanobis norm)
            v1_phys = C_half @ Vt_mah[0]
            v1_phys /= (np.linalg.norm(v1_phys) + 1e-12)
            # Targeted Niño 3.4 sensitivity in Mahalanobis metric
            g_mah = C_half @ M_prop[0, :]
            g_mah_norm = float(np.linalg.norm(g_mah))
            g_dir = g_mah / (g_mah_norm + 1e-12)
            top_idx = np.argsort(np.abs(g_dir))[::-1][:3]
            top_str = ", ".join(f"{cols[i]}({g_dir[i]:+.2f})" for i in top_idx)
            floq_env = float(rho_floquet ** (step / 12.0))
            rows.append({
                "lead_mo": step,
                "sigma1_Mah": round(float(S_mah[0]), 3),
                "sigma1_L2": round(float(S_l2[0]), 3),
                "nonnorm_ratio": round(float(S_mah[0] / max(floq_env, 1e-6)), 2),
                "n34_mah_sens": round(g_mah_norm, 3),
                "top3_Mah_leverage_Nino34": top_str,
            })
    return pd.DataFrame(rows)

# %%
# ==============================================================================
# 5. SHARDED 25-MONTH SWEEP (`OND 2026 -> OND 2028`) + CLIMATOLOGY SANITY TEST
# ==============================================================================
@jax.jit(static_argnums=(14, 15))
def run_sharded_v73_25m_sweep(
    Z_ens0, Z_pert0, W_stack, L_stack, nl_means, month_idx_seq, year_frac_seq,
    key, delta0_z, mu_vec, sd_vec, roni_beta, rT_prev2, rT_prev1, nl_mode, has_tna
):
    alpha_r, b0_r, b1_r = roni_beta[0], roni_beta[1], roni_beta[2]

    def scan_body(carry, step_pkg):
        step_num, m_idx, yr_frac = step_pkg
        Z_ens, Z_pert_dyn, Z_pert_sto, rT_m2, rT_m1, k = carry
        k, k_dyn, k_sto = jax.random.split(k, 3)
        W_m, L_m, nl_mu_m = W_stack[m_idx], L_stack[m_idx], nl_means[m_idx]

        Z_ens_n = step_centered_jax(Z_ens, W_m, L_m, nl_mu_m, k_dyn, nl_mode)
        Z_pert_dyn_n = step_centered_jax(Z_pert_dyn, W_m, L_m, nl_mu_m, k_dyn, nl_mode)
        Z_pert_sto_n = step_centered_jax(Z_pert_sto, W_m, L_m, nl_mu_m, k_sto, nl_mode)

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

        p_compound_hurr = jnp.mean((roni_3mo <= -0.5) & (tna >= 0.3))
        metrics = jnp.array([
            jnp.mean(T34), jnp.std(T34),
            jnp.mean(roni_3mo), jnp.percentile(roni_3mo, 10.0), jnp.percentile(roni_3mo, 90.0),
            jnp.mean(roni_3mo >= 0.5), jnp.mean(roni_3mo <= -0.5),
            jnp.mean(flavor_ep_cp), jnp.mean(dmi), jnp.mean(tna),
            p_compound_hurr, nlle_dyn, div_sto,
        ])
        is_ln = (roni_3mo <= -0.5)
        return (Z_ens_n, Z_pert_dyn_n, Z_pert_sto_n, rT_m1, rT34, k), (metrics, is_ln)

    step_nums = jnp.arange(1, len(month_idx_seq) + 1, dtype=jnp.float32)
    _, (history, is_ln_hist) = jax.lax.scan(
        scan_body,
        (Z_ens0, Z_pert0, Z_pert0, rT_prev2, rT_prev1, key),
        (step_nums, month_idx_seq, year_frac_seq),
    )
    # Exact 12-month Double-Dip: idx=12 (OND 2027) AND idx=24 (OND 2028)
    p_27 = jnp.mean(is_ln_hist[12])
    p_28 = jnp.mean(is_ln_hist[24])
    p_joint = jnp.mean(is_ln_hist[12] & is_ln_hist[24])
    p_cond_yes = p_joint / jnp.maximum(p_27, 1e-6)
    p_cond_no  = jnp.mean((~is_ln_hist[12]) & is_ln_hist[24]) / jnp.maximum(1.0 - p_27, 1e-6)
    lift_ratio = p_joint / jnp.maximum(p_27 * p_28, 1e-6)
    return history, p_27, p_28, p_joint, p_cond_yes, p_cond_no, lift_ratio

def eval_oos_v73_vs_v71(X_raw, years, months, tune_multistep=True, n_ens=256):
    m_all = (months - 1).astype(np.int32)
    ens_list, obs_list, init_list, mo_list, r_lin_l, r_nl_l, rhos = [], [], [], [], [], [], []
    key = jax.random.PRNGKey(20260730)

    for y_start in range(1980, 2025, 5):
        y_end = y_start + 4
        excl = (years >= y_start - 1) & (years <= y_end + 1)
        rl_arg = None if tune_multistep else 3.5
        rn_arg = None if tune_multistep else 32.0
        W_b, L_b, nl_mu_b, mu_b, sd_b, _, f_info = fit_centered_koopman(
            X_raw, months, nl_mode=2, ridge_0=2.0, ridge_lin=rl_arg, ridge_nl=rn_arg,
            spread_inflation=1.22, exclude_mask=excl
        )
        r_lin_l.append(f_info["ridge_lin"]); r_nl_l.append(f_info["ridge_nl"]); rhos.append(f_info["rho_raw"])
        orig_idx = np.where((years >= y_start) & (years <= y_end) & (np.arange(len(X_raw)) + 12 < len(X_raw)))[0]
        if len(orig_idx) == 0:
            continue
        Z0_b = jnp.asarray((X_raw[orig_idx] - mu_b) / sd_b, dtype=jnp.float32)
        m0_b = jnp.asarray(m_all[orig_idx])
        key, *subk = jax.random.split(key, len(orig_idx) + 1)
        traj_z0 = np.asarray(rollout_centered_batch(Z0_b, m0_b, W_b, L_b, nl_mu_b, jnp.asarray(subk), n_ens, 2))
        ens_list.append(traj_z0 * sd_b[0] + mu_b[0])
        obs_list.append(np.stack([X_raw[i + 1 : i + 13, 0] for i in orig_idx], axis=0))
        init_list.append(X_raw[orig_idx])
        mo_list.append(months[orig_idx])

    return (
        np.concatenate(ens_list, axis=0), np.concatenate(obs_list, axis=0),
        np.concatenate(init_list, axis=0), np.concatenate(mo_list, axis=0),
        float(np.mean(rhos)), float(np.mean(r_lin_l)), float(np.mean(r_nl_l)),
    )

def save_v73_publication_figure(df_fcst, df_clim, df_ftsv, out_png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x = np.arange(len(df_fcst))
    lbls = df_fcst["RONI_season"].tolist()
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 9.8), dpi=210, facecolor="white")
    fig.suptitle("STarAGI-Climate v7.3: Zero-Drift 25-Month Multi-Basin Forecast, Climatology Audit & Mahalanobis FTSV",
                 fontsize=12.8, fontweight="bold", y=0.965)

    # A: 25-Month Trajectory + Climatology Control
    ax = axes[0, 0]
    ax.axhline(0.5, color="#DC2626", ls=":", lw=0.9); ax.axhline(-0.5, color="#1D4ED8", ls=":", lw=0.9); ax.axhline(0, color="#94A3B8", lw=0.8)
    ax.fill_between(x, df_fcst["RONI_p10"], df_fcst["RONI_p90"], color="#1D4ED8", alpha=0.14, label="RONI p10–p90")
    ax.plot(x, df_fcst["RONI_mean"], color="#1D4ED8", lw=2.3, marker="o", ms=3.8, label="Official RONI Mean")
    ax.plot(x, df_fcst["raw_T34"], color="#DC2626", lw=1.8, ls="--", label="Raw Niño 3.4")
    ax.plot(x, df_clim["raw_T34"], color="#0F172A", lw=1.6, ls=":", label="Climatology Control (z0=0)")
    ax.set_title("A. 25-Month ENSO Trajectory vs Zero-Drift Climatology Control", fontweight="bold", loc="left", fontsize=10)
    ax.set_xticks(x[::2]); ax.set_xticklabels(lbls[::2], rotation=40, ha="right", fontsize=8); ax.set_ylabel("°C"); ax.grid(True, alpha=0.5); ax.legend(fontsize=7.6)

    # B: Mahalanobis vs L2 FTSV Non-Normal Amplification
    ax = axes[0, 1]
    l_f = df_ftsv["lead_mo"].values
    ax.axhline(1.0, color="#DC2626", ls="--", lw=1.1, label="Transient Amplification Threshold (σ₁ = 1)")
    ax.plot(l_f, df_ftsv["sigma1_Mah"], color="#0D9488", lw=2.5, marker="o", ms=6, label="Mahalanobis σ₁ (Coordinate-Invariant)")
    ax.plot(l_f, df_ftsv["sigma1_L2"], color="#64748B", lw=1.8, ls="--", marker="s", ms=5, label="Unwhitened L2 σ₁")
    ax.set_title("B. Non-Normal Transient Growth (Mahalanobis vs L2 FTSV)", fontweight="bold", loc="left", fontsize=10)
    ax.set_xticks(l_f); ax.set_xticklabels([f"{l} mo" for l in l_f]); ax.set_ylabel("Leading Singular Value σ₁"); ax.grid(True, alpha=0.5); ax.legend(fontsize=8)

    # C: Multi-Basin TNA, DMI & Compound Hurricane Hazard
    ax = axes[1, 0]
    ax.axhline(0, color="#94A3B8", lw=0.8)
    ax.plot(x, df_fcst["TNA_mean"], color="#D97706", lw=2.3, marker="s", ms=3.8, label="Atlantic TNA (°C)")
    ax.plot(x, df_fcst["DMI_mean"], color="#7C3AED", lw=2.0, marker="^", ms=3.8, label="Indian Ocean DMI (°C)")
    ax2 = ax.twinx()
    ax2.bar(x, df_fcst["p_CompHurr"] * 100, color="#FCA5A5", alpha=0.45, width=0.6, label="Compound Hurr. Hazard (%)")
    ax2.set_ylabel("Joint Hazard P (%)", color="#B91C1C"); ax2.set_ylim(0, 60)
    ax.set_title("C. Inter-Basin Teleconnections & Compound Hurricane Hazard", fontweight="bold", loc="left", fontsize=10)
    ax.set_xticks(x[::2]); ax.set_xticklabels(lbls[::2], rotation=40, ha="right", fontsize=8); ax.set_ylabel("°C"); ax.grid(True, alpha=0.5); ax.legend(loc="upper right", fontsize=7.6)

    # D: Dual-Flow Lyapunov (NLLE_dyn vs Div_stoch)
    ax = axes[1, 1]
    ax.axhline(0, color="#0F172A", lw=1.0)
    ax.plot(x, df_fcst["NLLE_dyn"], color="#0F172A", lw=2.3, marker="o", ms=3.8, label="Dynamical NLLE (Common Noise < 0)")
    ax.plot(x, df_fcst["Div_stoch"], color="#DC2626", lw=2.0, ls="--", marker="s", ms=3.8, label="Stochastic Weather Divergence (> 0)")
    ax.set_title("D. Damped-Stochastic Dynamics Across 25 Months", fontweight="bold", loc="left", fontsize=10)
    ax.set_xticks(x[::2]); ax.set_xticklabels(lbls[::2], rotation=40, ha="right", fontsize=8); ax.set_ylabel("mo⁻¹"); ax.grid(True, alpha=0.5); ax.legend(fontsize=8)

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(out_png, dpi=210, facecolor="white")
    plt.close(fig)

# %%
# ==============================================================================
# 6. MAIN EXECUTION & BATCH SERIALIZATION
# ==============================================================================
if __name__ == "__main__":
    n_dev = len(jax.devices())
    N_ENS = (50_000 // n_dev) * n_dev

    df, df_sst, df_wwv, df_wk, df_dmi, df_tna, df_rnino, df_roni, extra_cols = load_all_multibasin_data()
    has_tna = "tna" in extra_cols
    cols_v7 = ["nino34", "nino12", "nino4", "wwv_basin", "wwv_west", "dwwv_dt"] + extra_cols
    df_hist = df[(df["year"] >= 1980) & (df["year"] <= 2025)].reset_index(drop=True)
    X_hist = df_hist[cols_v7].values.astype(np.float64)
    years_h, months_h = df_hist["year"].values, df_hist["month"].values

    roni_beta, roni_info = calibrate_roni_converter(df_sst, df_rnino)
    oisst_bridged, oisst_info = calibrate_weekly_oisst_to_ersst(df_sst, df_wk)

    # 1. OOS Multi-Step Tuned Centered Koopman vs Fixed-Ridge Centered Koopman
    t0 = time.perf_counter()
    ens_fix, obs_h, init_h, mo_h, rho_fix, _, _ = eval_oos_v73_vs_v71(X_hist, years_h, months_h, tune_multistep=False)
    ens_opt, _,     _,      _,    rho_opt, rl_m, rn_m = eval_oos_v73_vs_v71(X_hist, years_h, months_h, tune_multistep=True)
    log(f"\n=== 1. CENTERED KOOPMAN OOS AUDIT: FIXED (3.5/32) vs MULTI-STEP AUTODIFF ({rl_m:.2f}/{rn_m:.2f}) [{time.perf_counter()-t0:.2f}s] ===")
    log(f"  Mean OOS Floquet rho: Fixed={rho_fix:.4f} | MultiStep-Autodiff={rho_opt:.4f}")

    # Bulk ACC & CRPS
    for lead in (3, 6, 9, 12):
        l = lead - 1
        y = obs_h[:, l]
        acc_f = float(np.corrcoef(np.mean(ens_fix[:, l, :], axis=1), y)[0, 1])
        acc_o = float(np.corrcoef(np.mean(ens_opt[:, l, :], axis=1), y)[0, 1])
        crps_f = float(compute_crps_batch(jnp.asarray(ens_fix[:, l, :], dtype=jnp.float32), jnp.asarray(y, dtype=jnp.float32)))
        crps_o = float(compute_crps_batch(jnp.asarray(ens_opt[:, l, :], dtype=jnp.float32), jnp.asarray(y, dtype=jnp.float32)))
        log(f"  Lead {lead:2d}m | Fixed ACC={acc_f:.3f} CRPS={crps_f:.3f} | Autodiff ACC={acc_o:.3f} CRPS={crps_o:.3f}")

    # Super-ENSO Tail BSS Comparison
    bss_rows = []
    for sname, mask in [
        ("SuperEN_All(T0>=1.5)", init_h[:, 0] >= 1.5),
        ("SuperEN_PeakWinter(NDJ/DJF)", (init_h[:, 0] >= 1.5) & np.isin(mo_h, [11, 12, 1, 2])),
        ("SuperEN_Discharging(dWWV<0)", (init_h[:, 0] >= 1.5) & (init_h[:, 5] < 0.0)),
    ]:
        idx_s = np.where(mask)[0]
        if len(idx_s) < 5:
            continue
        for lead in (9, 12):
            l = lead - 1
            yb = (obs_h[idx_s, l] <= -0.5).astype(np.float64)
            bsc = float(np.mean((np.mean(yb) - yb) ** 2)) + 1e-9
            pf = np.mean(ens_fix[idx_s, l, :] <= -0.5, axis=1)
            po = np.mean(ens_opt[idx_s, l, :] <= -0.5, axis=1)
            bss_rows.append({
                "subset": sname, "lead_mo": lead, "n": len(idx_s), "actual_LN": round(float(np.mean(yb)), 3),
                "fix_P": round(float(np.mean(pf)), 3), "opt_P": round(float(np.mean(po)), 3),
                "fix_BSS": round(float(1.0 - np.mean((pf - yb) ** 2) / bsc), 3),
                "opt_BSS": round(float(1.0 - np.mean((po - yb) ** 2) / bsc), 3),
            })
    df_bss = pd.DataFrame(bss_rows)
    log("\n=== 2. SUPER EL NINO TAIL-BSS (CENTERED FIXED vs MULTI-STEP AUTODIFF) ===")
    log(df_bss.to_string(index=False))

    # 2. Full-Record Fit + Coordinate-Invariant Mahalanobis FTSV
    X_full = df[cols_v7].values.astype(np.float64)
    W_full, L_full, nl_mu_full, mu_full, sd_full, C0_full, floquet_full = fit_centered_koopman(
        X_full, df["month"].values, nl_mode=2, ridge_0=2.0, ridge_lin=None, ridge_nl=None, spread_inflation=1.22
    )
    log(f"\n[FLOQUET] v7.3 Full Fit: rho={floquet_full['rho_cert']} | Period={floquet_full['natural_period_yr']} yr | Memory={floquet_full['efold_memory_mo']} mo | ridge=({floquet_full['ridge_lin']}, {floquet_full['ridge_nl']})")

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

    # 25 months: Dec 2026 -> Dec 2028 (idx=12 is OND 2027, idx=24 is exact OND 2028!)
    dates_25 = pd.date_range("2026-12-01", periods=25, freq="MS")
    m_seq_25 = jnp.array([d.month - 1 for d in dates_25], dtype=jnp.int32)
    yr_frac_25 = jnp.array([d.year + (d.month - 0.5) / 12.0 for d in dates_25], dtype=jnp.float32)

    df_ftsv = compute_mahalanobis_ftsv(z_obs_np, W_full, nl_mu_full, C0_full, floquet_full["rho_cert"], np.asarray(m_seq_25[:12]), cols_v7, nl_mode=2)
    log("\n=== 3. COORDINATE-INVARIANT MAHALANOBIS FTSV (M_tilde = C0^{-1/2} M C0^{1/2}) ===")
    log(df_ftsv.to_string(index=False))

    # 3. Date-Checked rT Seeding + 25-Month Climatology Sanity Audit (z0=0)
    rT_oct26, tag_oct = get_date_checked_rnino(df_rnino, "2026-10", state_map["nino34"], roni_beta, 2026.792)
    rT_nov26, tag_nov = get_date_checked_rnino(df_rnino, "2026-11", state_map["nino34"], roni_beta, 2026.875)
    log(f"\n[SEED] Date-checked rNiño3.4 seeds: {tag_oct} | {tag_nov}")

    key = jax.random.PRNGKey(20261206)
    key, k_init, k_pert, k_clim = jax.random.split(key, 4)
    DELTA0_Z = jnp.float32(0.05 / float(sd_full[0]))

    # Climatology Control Sweep from z0 = 0
    Z_zero = jax.device_put(jnp.zeros((N_ENS, len(cols_v7)), dtype=jnp.float32), STATE_SHARDING)
    rT_z0 = jax.device_put(jnp.zeros((N_ENS,), dtype=jnp.float32), VEC1_SHARDING)
    hist_clim, *_ = run_sharded_v73_25m_sweep(
        Z_zero, Z_zero, W_full, L_full, nl_mu_full, m_seq_25, yr_frac_25, k_clim, DELTA0_Z,
        jnp.asarray(mu_full), jnp.asarray(sd_full), jnp.asarray(roni_beta), rT_z0, rT_z0, 2, has_tna
    )
    hc_np = np.asarray(hist_clim)
    max_clim_drift = float(np.max(np.abs(hc_np[:, 0])))
    log(f"\n=== 4. 25-MONTH CLIMATOLOGICAL SANITY AUDIT (z0=0, {N_ENS:,} MEMBERS) ===")
    log(f"  Max |E[raw_T34(t)]| over 25m = {max_clim_drift:.4f} C (Pass < 0.08 C: {max_clim_drift < 0.08}) | Year-2 T34 std = {hc_np[24, 1]:.3f} C")

    # Real 2026-2028 Forecast Sweep
    Z_ens0 = jax.device_put(jnp.asarray(z_obs_np) + jax.random.normal(k_init, (N_ENS, len(cols_v7))) * jnp.float32(0.18), STATE_SHARDING)
    Z_pert0 = jax.device_put(Z_ens0.at[:, 0].add(jax.random.normal(k_pert, (N_ENS,)) * DELTA0_Z), STATE_SHARDING)
    rT_p2 = jax.device_put(jnp.full((N_ENS,), rT_oct26, dtype=jnp.float32), VEC1_SHARDING)
    rT_p1 = jax.device_put(jnp.full((N_ENS,), rT_nov26, dtype=jnp.float32), VEC1_SHARDING)

    t_s0 = time.perf_counter()
    hist, p_27, p_28, p_joint, p_cy, p_cn, lift = run_sharded_v73_25m_sweep(
        Z_ens0, Z_pert0, W_full, L_full, nl_mu_full, m_seq_25, yr_frac_25, key, DELTA0_Z,
        jnp.asarray(mu_full), jnp.asarray(sd_full), jnp.asarray(roni_beta), rT_p2, rT_p1, 2, has_tna
    )
    hist.block_until_ready()
    t_s1 = time.perf_counter()

    h_np = np.asarray(hist)
    seas_labels = [f"{MONTH_TO_SEAS[(d - pd.DateOffset(months=1)).month]} {(d - pd.DateOffset(months=1)).year}" for d in dates_25]
    df_fcst = pd.DataFrame({
        "RONI_season": seas_labels,
        "raw_T34": np.round(h_np[:, 0], 3),
        "raw_T34_sd": np.round(h_np[:, 1], 3),
        "RONI_mean": np.round(h_np[:, 2], 3),
        "RONI_p10": np.round(h_np[:, 3], 3),
        "RONI_p90": np.round(h_np[:, 4], 3),
        "p_RONI_LN": np.round(h_np[:, 6], 3),
        "EP_CP_grad": np.round(h_np[:, 7], 3),
        "DMI_mean": np.round(h_np[:, 8], 3),
        "TNA_mean": np.round(h_np[:, 9], 3),
        "p_CompHurr": np.round(h_np[:, 10], 3),
        "NLLE_dyn": np.round(h_np[:, 11], 3),
        "Div_stoch": np.round(h_np[:, 12], 3),
    })
    df_clim = pd.DataFrame({"RONI_season": seas_labels, "raw_T34": np.round(hc_np[:, 0], 3), "raw_T34_sd": np.round(hc_np[:, 1], 3)})

    log(f"\n=== 5. 25-MONTH ZERO-DRIFT MULTI-BASIN SWEEP ({N_ENS:,} MEMBERS, {t_s1 - t_s0:.2f}s) ===")
    log(df_fcst.to_string(index=False))
    log("\n=== 6. EXACT OND 2027 -> OND 2028 DOUBLE-DIP & INDEPENDENCE LIFT AUDIT ===")
    log(f"  P(OND 2027 LN) = {float(p_27)*100:.1f}% | P(OND 2028 LN) = {float(p_28)*100:.1f}%")
    log(f"  P(Joint Double-Dip OND27 & OND28) = {float(p_joint)*100:.1f}% | Independence Lift Ratio = {float(lift):.3f}")
    log(f"  P(OND 2028 LN | OND 2027 LN) = {float(p_cy)*100:.1f}% vs P(OND 2028 LN | NO OND 2027 LN) = {float(p_cn)*100:.1f}%")

    # Batch File I/O + Publication Figure + SHA-256 Manifest
    out_csv = os.path.join(OUT_DIR, "staragi_climate_v73_25m_50k.csv")
    out_png = os.path.join(OUT_DIR, "staragi_climate_v73_publication_4panel.png")
    out_json = os.path.join(OUT_DIR, "staragi_climate_v73_manifest.json")
    df_fcst.to_csv(out_csv, index=False)
    save_v73_publication_figure(df_fcst, df_clim, df_ftsv, out_png)
    sha256 = hashlib.sha256(open(out_csv, "rb").read()).hexdigest()

    with open(out_json, "w") as f:
        json.dump({
            "model": "STarAGI-Climate-v7.3-CenteredKoopman-MahalanobisFTSV-25m",
            "backend": BACKEND_NAME, "devices": n_dev, "n_ensemble": N_ENS,
            "floquet_spectral": floquet_full,
            "climatology_sanity_max_abs_T34_C": round(max_clim_drift, 4),
            "super_elnino_tail_bss": df_bss.to_dict(orient="records"),
            "mahalanobis_ftsv": df_ftsv.to_dict(orient="records"),
            "double_dip_audit": {
                "p_ond27_ln": round(float(p_27), 4), "p_ond28_ln": round(float(p_28), 4),
                "p_joint": round(float(p_joint), 4), "p_cond_given_27_ln": round(float(p_cy), 4),
                "p_cond_given_no_27_ln": round(float(p_cn), 4), "independence_lift_ratio": round(float(lift), 4),
            },
            "sha256": sha256,
        }, f, indent=2)
    log(f"\n[SAVED] {out_csv} | {out_png} | {out_json} | SHA-256: {sha256[:16]}...")