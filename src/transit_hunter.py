"""
Motor de búsqueda y validación automática de tránsitos exoplanetarios para curvas de luz
NASA TESS SPOC (cadencia de 2 minutos) — Astro-Hunt v3.4.

Mejoras metodológicas v3.3 (cosido multisectorial + consistencia entre sectores + test EB 2P vs P):
  1. Búsqueda BLS consciente de huecos grandes entre sectores (`_run_gap_aware_bls`):
       - En 1 sector (línea base <= 60 d) conserva la cuadrícula uniforme de 4,000 frecuencias.
       - En curvas multisectoriales cosidas (línea base > 60 d con huecos de meses o años),
         combina periodogramas coherentes por sector individual + malla gruesa cosida para
         localizar los mejores candidatos sin aliasing de huecos, y luego ejecuta un barrido
         fino de alta resolución con paso df = dur_min / (3 * T_span) alrededor de cada pico
         (y sus armónicos P/2 y 2P) para preservar coherencia de fase a lo largo de varios años.
  2. Desambiguación armónica por ΔBIC consciente de huecos (`_evaluate_harmonic_candidates_bic`):
       - Calcula las épocas esperadas (`expected_epochs`) únicamente sobre segmentos temporales
         realmente observados (separados por huecos > 2.0 d), evitando que huecos inter-sector
         de años distorsionen `obs_epoch_frac`.
  3. Bandera/veto de consistencia de profundidad entre sectores (`evaluate_sector_depth_consistency`):
       - Mide la profundidad del tránsito por separado en cada sector con épocas observadas;
         si la profundidad cambia significativamente al rotar la apertura (ej. EXO-01 pasó de
         4,632 a 1,217 ppm entre sectores), dispara `sector_depth_inconsistency` en lugar de
         promediar silenciosamente la contaminación.
  4. Test físico de binarias de eclipses iguales en 2P frente a planeta en P
     (`evaluate_equal_eb_2p_vs_p_bic`):
       - Compara por ΔBIC un modelo planetario en P (fondo plano, línea base plana fuera de
         tránsito, k=4) contra un modelo físico de binaria eclipsante en 2P (perfil en V rasante,
         profundidades primaria/secundaria libres y modulación elipsoidal/reflexión fuera de
         eclipse en cos(4πφ_2P) y cos(2πφ_2P), k=7).
"""
from __future__ import annotations

from dataclasses import dataclass, asdict, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from astropy.io import fits
from astropy.timeseries import BoxLeastSquares
from scipy.signal import medfilt, savgol_filter

from config_loader import load_config

# Constantes físicas y astronómicas en unidades SI / solares estándar
R_SUN_TO_R_EARTH = 109.076     # Radio solar expresado en radios terrestres
R_SUN_TO_R_JUP = 9.73116       # Radio solar expresado en radios jovianos
G_CONST = 6.67430e-11          # Constante gravitacional universal [m^3 kg^-1 s^-2]
M_SUN_KG = 1.98847e30          # Masa solar [kg]
AU_M = 1.495978707e11          # Unidad astronómica [m]
R_SUN_M = 6.957e8              # Radio solar [m]


@dataclass
class TransitCandidate:
    """Estructura serializable con parámetros orbitales, auditoría ΔBIC, consistencia multisector, test EB 2P y vetos."""
    tic_id: str
    ra: float
    dec: float
    period_days: float
    t0_btjd: float
    duration_hours: float
    depth_ppm: float
    snr: float
    sde: float
    n_transits: int
    odd_depth_ppm: float
    even_depth_ppm: float
    odd_even_sigma: float
    secondary_snr: float
    raw_secondary_snr: float
    box_sin_ratio: float
    oot_flat_ratio: float
    r_star_rsun: float
    t_eff_k: float
    r_planet_rearth: float
    r_planet_rjup: float
    semi_major_axis_au: float
    t_eq_k: float
    period_reliable: bool
    period_alias_flag: str
    delta_bic_harmonic: float
    wing_to_core_ratio: float
    passed_vetting: bool
    vetting_notes: str
    veto_log: List[Dict[str, Any]] = field(default_factory=list)
    informative_flags: List[Dict[str, Any]] = field(default_factory=list)
    harmonic_audit: List[Dict[str, Any]] = field(default_factory=list)
    # Campos v3.3 (con valores por defecto para retrocompatibilidad completa)
    sectors_used: List[int] = field(default_factory=list)
    n_sectors: int = 1
    sector_depth_summary: Dict[str, Any] = field(default_factory=dict)
    sector_depth_inconsistent: bool = False
    eb_2p_delta_bic: float = 0.0
    eb_2p_flagged: bool = False
    # Campos v3.4: pista de detección (PRIMARY vs LONG_PERIOD_1_2_TRANSITS) y candidatos iterativos
    detection_track: str = "PRIMARY"
    additional_candidates: List[Dict[str, Any]] = field(default_factory=list)
    long_period_candidates: List[Dict[str, Any]] = field(default_factory=list)
    # Campos v3.5: profundidades medidas del eclipse secundario (detrended y cruda local) para regla EB sobre el blanco
    secondary_depth_ppm: float = 0.0
    raw_secondary_depth_ppm: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        """Convierte el dataclass a diccionario estándar para exportación JSON."""
        return asdict(self)


# Step: Detrend stellar variability using a rolling median / Savitzky-Golay baseline filter.
# Why: Removes slow starspot rotation and instrumental drifts without distorting
# short-duration transit dips, preventing false BLS peaks on active stars.
def detrend_light_curve(
    time: np.ndarray,
    flux: np.ndarray,
    window_days: float = 0.75,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Normaliza y remueve tendencias lentas de una curva de luz preservando tránsitos cortos.
    Elimina NaNs, flujos no positivos y fulguraciones hacia arriba (> 4.5 MAD), y suaviza
    la modulación rotacional lenta mediante filtro de mediana + Savitzky-Golay.
    """
    mask = np.isfinite(time) & np.isfinite(flux) & (flux > 0)
    t = time[mask].astype(float)
    f = flux[mask].astype(float)
    order = np.argsort(t)
    t, f = t[order], f[order]

    # Normalización relativa a la mediana del sector
    med = np.median(f)
    f = f / med

    # Recorte asimétrico: descarta picos positivos (fulguraciones/rayos cósmicos)
    # pero conserva intactas las caídas negativas donde viven los tránsitos
    mad = np.median(np.abs(f - 1.0)) * 1.4826 + 1e-9
    keep = (f - 1.0) < 4.5 * mad
    t, f = t[keep], f[keep]

    if len(t) < 50:
        return t, f

    # Calcula el tamaño de ventana impar en puntos a partir de la cadencia mediana dt
    dt = np.median(np.diff(t))
    win_pts = max(11, int(round(window_days / max(dt, 1e-5))))
    if win_pts % 2 == 0:
        win_pts += 1
    win_pts = min(win_pts, len(t) if len(t) % 2 == 1 else len(t) - 1)

    # El filtro de mediana ignora caídas estrechas (< ventana/2) mejor que un ajuste polinomial puro
    trend = medfilt(f, kernel_size=win_pts)
    if win_pts >= 15:
        smooth_win = min(win_pts, 51)
        if smooth_win % 2 == 0:
            smooth_win += 1
        trend = savgol_filter(trend, window_length=smooth_win, polyorder=2)
    f_det = f / np.where(trend > 0, trend, 1.0)
    return t, f_det


# Step: Convert transit depth, period, and host stellar parameters into Rp, a, and T_eq.
# Why: Estimating physical planet radius (Rp in R_earth and R_jup) lets the pipeline
# flag unphysical stellar-sized companions (Rp > 2 R_jup) and unvalidated giants (> 8 R_earth).
def estimate_planet_parameters(
    period_days: float,
    depth_frac: float,
    r_star_rsun: float = 1.0,
    m_star_msun: Optional[float] = None,
    t_eff_k: float = 5778.0,
    albedo: float = 0.3,
) -> Dict[str, float]:
    """
    Calcula radio planetario, semieje mayor (3.ª ley de Kepler) y temperatura de equilibrio
    asumiendo redistribución térmica completa y albedo de Bond por defecto A_B = 0.3.
    """
    r_star = r_star_rsun if (r_star_rsun and np.isfinite(r_star_rsun) and r_star_rsun > 0) else 1.0
    m_star = m_star_msun if (m_star_msun and np.isfinite(m_star_msun) and m_star_msun > 0) else (r_star ** 1.15)
    t_eff = t_eff_k if (t_eff_k and np.isfinite(t_eff_k) and t_eff_k > 0) else 5778.0

    rp_over_rs = np.sqrt(max(depth_frac, 0.0))
    rp_rearth = rp_over_rs * r_star * R_SUN_TO_R_EARTH
    rp_rjup = rp_over_rs * r_star * R_SUN_TO_R_JUP

    p_sec = period_days * 86400.0
    a_m = (G_CONST * (m_star * M_SUN_KG) * (p_sec ** 2) / (4.0 * np.pi ** 2)) ** (1.0 / 3.0)
    a_au = a_m / AU_M

    r_star_m = r_star * R_SUN_M
    t_eq = t_eff * ((1.0 - albedo) ** 0.25) * np.sqrt(r_star_m / (2.0 * max(a_m, r_star_m)))
    return {
        "r_planet_rearth": float(rp_rearth),
        "r_planet_rjup": float(rp_rjup),
        "semi_major_axis_au": float(a_au),
        "t_eq_k": float(t_eq),
    }


def _trapezoid_basis(phase_days: np.ndarray, dur_days: float, ingress_frac: float = 0.20) -> np.ndarray:
    """
    Construye el perfil trapezoidal normalizado u(t) ∈ [0, 1] centrado en phase_days = 0
    con rampa lineal de ingreso/egreso configurable (`ingress_frac`).
    """
    half_dur = 0.5 * max(dur_days, 1e-4)
    abs_p = np.abs(phase_days)
    tau = max(ingress_frac * dur_days, 1e-4)
    flat_half = max(half_dur - tau, 0.0)
    u = np.zeros_like(abs_p, dtype=float)
    u[abs_p <= flat_half] = 1.0
    ramp = (abs_p > flat_half) & (abs_p < half_dur)
    if np.any(ramp):
        u[ramp] = (half_dur - abs_p[ramp]) / max(half_dur - flat_half, 1e-6)
    return u


def _find_contiguous_segments(t: np.ndarray, gap_threshold_days: float = 2.0) -> List[Tuple[float, float]]:
    """
    Divide el vector de tiempos en segmentos continuos separados por huecos > `gap_threshold_days`.
    Por qué: en curvas multisectoriales con huecos de meses o años entre sectores TESS,
    solo las épocas cuyos centros caen dentro de un segmento observado deben contarse como
    épocas esperadas (`expected_epochs`) al evaluar ΔBIC armónico.
    """
    if len(t) == 0:
        return []
    dt = np.diff(t)
    splits = np.where(dt > gap_threshold_days)[0] + 1
    starts = np.concatenate(([0], splits))
    ends = np.concatenate((splits - 1, [len(t) - 1]))
    return [(float(t[s]), float(t[e])) for s, e in zip(starts, ends) if e >= s]


def _count_expected_epochs_in_segments(
    segments: List[Tuple[float, float]],
    t0: float,
    period: float,
    margin_days: float = 0.05,
) -> int:
    """Cuenta cuántas épocas k (t0 + k*P) caen efectivamente dentro de los segmentos observados."""
    expected_set = set()
    for seg_start, seg_end in segments:
        k_min = int(np.ceil((seg_start - margin_days - t0) / period))
        k_max = int(np.floor((seg_end + margin_days - t0) / period))
        for k in range(k_min, k_max + 1):
            expected_set.add(k)
    return max(len(expected_set), 1)


def _count_transits_fast(t: np.ndarray, t0: float, period: float, duration: float) -> int:
    """Cuenta cuántas épocas distintas tienen al menos 3 cadencias dentro del tránsito."""
    if period <= 0 or len(t) == 0:
        return 0
    ph = ((t - t0 + 0.5 * period) % period) - 0.5 * period
    in_m = np.abs(ph) <= (0.5 * duration)
    if int(np.sum(in_m)) < 3:
        return 0
    ep = np.round((t[in_m] - t0) / period).astype(int)
    _, cnts = np.unique(ep, return_counts=True)
    return int(np.sum(cnts >= 3))


def _robust_transit_snr_and_count(
    t: np.ndarray, f: np.ndarray, t0: float, period: float, duration: float
) -> Tuple[float, int]:
    """Calcula SNR robusto (mediana) y número de tránsitos observados; inmune a outliers aislados."""
    if period <= 0 or len(t) < 20:
        return 0.0, 0
    dur_use = min(duration, 0.30 * period)
    ph = ((t - t0 + 0.5 * period) % period) - 0.5 * period
    half_d = 0.5 * dur_use
    in_m = np.abs(ph) <= half_d
    n_in = int(np.sum(in_m))
    if n_in < 5:
        return 0.0, 0
    oot_m = np.abs(ph) > (2.0 * half_d)
    if int(np.sum(oot_m)) < 20:
        return 0.0, 0
    oot_med = float(np.median(f[oot_m]))
    sig_oot = float(np.median(np.abs(f[oot_m] - oot_med)) * 1.4826) + 1e-9
    depth = max(float(oot_med - np.median(f[in_m])), 0.0)
    snr_rob = float(depth / (sig_oot / np.sqrt(n_in)))
    ep = np.round((t[in_m] - t0) / period).astype(int)
    _, cnts = np.unique(ep, return_counts=True)
    n_tr = int(np.sum(cnts >= 3))
    return snr_rob, n_tr


def _compute_per_sector_sigma(t: np.ndarray, f: np.ndarray, sector_ids: Optional[np.ndarray]) -> np.ndarray:
    """Estima la dispersión robusta MAD de cada sector para ponderar BLS sin que sectores ruidosos dominen."""
    dy = np.ones_like(f, dtype=float)
    if sector_ids is not None and len(sector_ids) == len(t):
        for s_val in np.unique(sector_ids):
            m = sector_ids == s_val
            if int(np.sum(m)) >= 20:
                med = float(np.median(f[m]))
                sig = float(np.median(np.abs(f[m] - med)) * 1.4826)
                dy[m] = max(sig, 1e-5)
            else:
                dy[m] = max(float(np.median(np.abs(f - np.median(f))) * 1.4826), 1e-5)
    else:
        sig = max(float(np.median(np.abs(f - np.median(f))) * 1.4826), 1e-5)
        dy[:] = sig
    return dy


# Step: Run Box Least Squares (BLS) over a dense frequency grid aware of multi-sector gaps.
# Why: Standard coarse period grids miss narrow transits when sectors are separated by years;
# gap-aware frequency spacing preserves transit coherence across multi-year baselines.
def _run_gap_aware_bls(
    t: np.ndarray,
    f: np.ndarray,
    min_period: float,
    max_period: float,
    sector_ids: Optional[np.ndarray] = None,
    bls_cfg: Optional[Dict[str, Any]] = None,
    primary_min_transits: int = 3,
) -> Tuple[float, float, float, float, np.ndarray, np.ndarray, str, List[Dict[str, Any]]]:
    """
    Ejecuta búsqueda BLS multisectorial consciente de huecos (Astro-Hunt v3.4).

    Qué hace y por qué:
      1. Pondera cada cadencia por la incertidumbre robusta MAD de su propio sector (`dy`),
         evitando que un sector más ruidoso degrade el SNR cosido.
      2. En 1 sector (línea base <= 60 d), usa malla uniforme de 4,000 frecuencias.
      3. En curvas multisectoriales cosidas (línea base > 60 d):
           - Etapa 1a (suma incoherente en cuadratura): evalúa todos los sectores (hasta 12)
             sobre una misma malla de 5,000 frecuencias (paso < ancho de pico de 1 sector) y
             suma SNR_s^2 por frecuencia. Recupera señales cortas/medias sin aliasing de huecos.
           - Etapa 1b (malla cosida coherente escalada para P >= 2.0 d): como el rango de
             frecuencias [1/max_p, 1/2.0] mide solo 0.45 d^-1, barre con paso escalado a
             `dur_min / (2.5 * T_span)` (hasta 18,000 frecuencias), recuperando señales largas
             y débiles en líneas base de varios años (ej. TOI-873.01 en 1,652 d).
           - Etapa 2 (barrido fino coherente): refina los mejores candidatos (y 0.5x, 2x) con
             paso `dur_min / (3.0 * T_span)` sobre la curva cosida completa.
      4. Selección consciente de `primary_min_transits >= 3`: prioriza el pico de mayor SNR con
         al menos 3 tránsitos observados (`PRIMARY`); los picos con 1-2 tránsitos se guardan en
         `long_period_candidates` (pista aparte) para evitar falsos alias de 1 tránsito (TOI-6835.01).
    """
    durations = np.linspace(0.025, 0.16, 12)
    baseline = float(t[-1] - t[0]) if len(t) > 1 else 0.0
    max_p = min(max_period, max(min_period + 0.5, baseline / 1.5))
    dy = _compute_per_sector_sigma(t, f, sector_ids)
    model = BoxLeastSquares(t, f, dy=dy)

    long_period_cands: List[Dict[str, Any]] = []

    # Caso 1 sector (o sectores consecutivos con línea base <= 60 d)
    if baseline <= 60.0:
        n_1s = int((bls_cfg or {}).get("coarse_grid_points", 4000))
        freqs = np.linspace(1.0 / max_p, 1.0 / min_period, n_1s)
        periods = 1.0 / freqs[::-1]
        res = model.power(periods, durations, objective="snr")
        power_arr = np.asarray(res.power, dtype=float)
        p_med = float(np.nanmedian(power_arr))
        p_mad = float(np.nanmedian(np.abs(power_arr - p_med)) * 1.4826) + 1e-9

        # Evalúa los 10 mejores picos distintos respetando primary_min_transits
        top_idx = np.argsort(np.nan_to_num(power_arr, nan=-1.0))[::-1]
        seen_p: List[float] = []
        best_primary = None
        best_any = None
        for idx in top_idx:
            p_c = float(res.period[idx])
            if any(abs(p_c - prev) / max(prev, 1e-6) < 0.02 for prev in seen_p):
                continue
            seen_p.append(p_c)
            t0_c = float(res.transit_time[idx])
            dur_c = float(res.duration[idx])
            pow_c = float(power_arr[idx])
            ntr_c = _count_transits_fast(t, t0_c, p_c, dur_c)
            if best_any is None:
                best_any = (p_c, t0_c, dur_c, pow_c, ntr_c)
            if ntr_c >= primary_min_transits and best_primary is None:
                best_primary = (p_c, t0_c, dur_c, pow_c, ntr_c)
            elif 1 <= ntr_c < primary_min_transits and pow_c >= 7.0:
                long_period_cands.append({
                    "period_days": round(p_c, 6),
                    "t0_btjd": round(t0_c, 6),
                    "duration_hours": round(dur_c * 24.0, 3),
                    "bls_snr": round(pow_c, 2),
                    "n_transits": ntr_c,
                })
            if len(seen_p) >= 10:
                break

        if best_primary is not None:
            bp, bt0, bdur, bpow, _ = best_primary
            track = "PRIMARY"
        else:
            bp, bt0, bdur, bpow, _ = best_any
            track = "LONG_PERIOD_1_2_TRANSITS"
        sde = float((bpow - p_med) / p_mad)
        return bp, bt0, bdur, sde, np.asarray(res.period, dtype=float), power_arr, track, long_period_cands[:3]

    # --- Caso multisectorial con huecos grandes (baseline > 60 d) ---
    cand_periods: List[float] = []

    # 1a. Suma incoherente en cuadratura SNR^2 a través de TODOS los sectores
    inc_n = int((bls_cfg or {}).get("multisector_incoherent_grid_points", 5000))
    freqs_inc = np.linspace(1.0 / max_p, 1.0 / min_period, inc_n)
    periods_inc = 1.0 / freqs_inc[::-1]
    sum_snr2 = np.zeros(len(periods_inc), dtype=float)

    seg_masks: List[np.ndarray] = []
    if sector_ids is not None and len(sector_ids) == len(t):
        for s_val in np.unique(sector_ids):
            m = sector_ids == s_val
            if int(np.sum(m)) >= 300:
                seg_masks.append(m)
    else:
        for seg_s, seg_e in _find_contiguous_segments(t, gap_threshold_days=10.0):
            m = (t >= seg_s) & (t <= seg_e)
            if int(np.sum(m)) >= 300:
                seg_masks.append(m)

    # Usa hasta 12 sectores (todos los disponibles cosidos)
    seg_masks.sort(key=lambda m: int(np.sum(m)), reverse=True)
    dur_inc = np.linspace(0.025, 0.16, 8)
    for m in seg_masks[:12]:
        ts, fs, dys = t[m], f[m], dy[m]
        sb = float(ts[-1] - ts[0])
        if sb < 2.0:
            continue
        valid_p = periods_inc <= min(max_p, max(min_period + 0.5, sb / 1.2))
        if not np.any(valid_p):
            continue
        res_s = BoxLeastSquares(ts, fs, dy=dys).power(periods_inc[valid_p], dur_inc, objective="snr")
        pow_s = np.nan_to_num(np.asarray(res_s.power, dtype=float), nan=0.0)
        pow_s = np.clip(pow_s, 0.0, None)
        sum_snr2[valid_p] += pow_s ** 2

    comb_snr = np.sqrt(sum_snr2)
    p_med = float(np.nanmedian(comb_snr))
    p_mad = float(np.nanmedian(np.abs(comb_snr - p_med)) * 1.4826) + 1e-9

    top_inc_idx = np.argsort(comb_snr)[::-1]
    for idx in top_inc_idx:
        p_c = float(periods_inc[idx])
        if all(abs(p_c - prev) / max(prev, 1e-6) > 0.015 for prev in cand_periods):
            cand_periods.append(p_c)
        if len(cand_periods) >= 8:
            break

    # 1b. Malla cosida coherente escalada a línea base y duración para P >= 2.0 d
    lp_min = float((bls_cfg or {}).get("multisector_long_period_min_days", 2.0))
    lp_max_grid = int((bls_cfg or {}).get("multisector_long_period_max_grid", 18000))
    if max_p > lp_min:
        f_lo_lp = 1.0 / max_p
        f_hi_lp = 1.0 / max(min_period, lp_min)
        df_scaled = max(0.03 / (2.5 * max(baseline, 1.0)), (f_hi_lp - f_lo_lp) / lp_max_grid)
        n_lp = min(lp_max_grid, max(2000, int(np.ceil((f_hi_lp - f_lo_lp) / df_scaled))))
        freqs_lp = np.linspace(f_lo_lp, f_hi_lp, n_lp)
        periods_lp = 1.0 / freqs_lp[::-1]
        res_lp = model.power(periods_lp, np.linspace(0.03, 0.16, 6), objective="snr")
        pow_lp = np.nan_to_num(np.asarray(res_lp.power, dtype=float), nan=-1.0)
        top_lp_idx = np.argsort(pow_lp)[::-1]
        added_lp = 0
        for idx in top_lp_idx:
            p_c = float(res_lp.period[idx])
            if all(abs(p_c - prev) / max(prev, 1e-6) > 0.015 for prev in cand_periods):
                cand_periods.append(p_c)
                added_lp += 1
            if added_lp >= 6:
                break

    # 2. Etapa fina coherente en la curva cosida completa alrededor de cada candidato (y 0.5x, 2x)
    df_fine = max(0.025 / (3.0 * max(baseline, 1.0)), 1.5e-6)
    max_fine_per_cand = int((bls_cfg or {}).get("multisector_fine_points_per_cand", 2500))

    expanded_cands: List[float] = []
    for p_c in cand_periods[:14]:
        for fac in (1.0, 0.5, 2.0):
            pf = p_c * fac
            if min_period <= pf <= max_p:
                if all(abs(pf - prev) / max(prev, 1e-6) > 0.008 for prev in expanded_cands):
                    expanded_cands.append(pf)

    best_primary = None  # (pow, p, t0, dur, ntr)
    best_any = None

    for p_c in expanded_cands:
        f_c = 1.0 / p_c
        half_win = max(0.006 * f_c, 0.0020)
        f_lo = max(1.0 / max_p, f_c - half_win)
        f_hi = min(1.0 / min_period, f_c + half_win)
        if f_hi <= f_lo:
            continue
        n_fine = min(max_fine_per_cand, max(120, int(np.ceil((f_hi - f_lo) / df_fine))))
        fine_freqs = np.linspace(f_lo, f_hi, n_fine)
        fine_periods = 1.0 / fine_freqs[::-1]
        res_f = model.power(fine_periods, np.linspace(0.025, 0.16, 6), objective="snr")
        pow_f = np.nan_to_num(np.asarray(res_f.power, dtype=float), nan=-1.0)
        idx_f = int(np.argmax(pow_f))
        pf_best = float(res_f.period[idx_f])
        t0_best = float(res_f.transit_time[idx_f])
        dur_best = float(res_f.duration[idx_f])
        pw_bls = float(pow_f[idx_f])
        snr_rob, ntr_best = _robust_transit_snr_and_count(t, f, t0_best, pf_best, dur_best)
        # Usa el SNR robusto por mediana como criterio de selección (evita que un outlier aislado
        # infle la potencia media de BLS por encima de un planeta real de decenas de tránsitos)
        pw_best = snr_rob

        if best_any is None or pw_best > best_any[0]:
            best_any = (pw_best, pf_best, t0_best, dur_best, ntr_best)

        if ntr_best >= primary_min_transits:
            if best_primary is None or pw_best > best_primary[0]:
                best_primary = (pw_best, pf_best, t0_best, dur_best, ntr_best)
        elif 1 <= ntr_best < primary_min_transits and max(pw_best, pw_bls) >= 7.0:
            if all(abs(pf_best - c["period_days"]) / max(c["period_days"], 1e-6) > 0.02 for c in long_period_cands):
                long_period_cands.append({
                    "period_days": round(pf_best, 6),
                    "t0_btjd": round(t0_best, 6),
                    "duration_hours": round(dur_best * 24.0, 3),
                    "bls_snr": round(pw_best, 2),
                    "n_transits": ntr_best,
                })

    long_period_cands.sort(key=lambda x: x["bls_snr"], reverse=True)
    if best_primary is not None:
        bpow, bp, bt0, bdur, _ = best_primary
        track = "PRIMARY"
    elif best_any is not None:
        bpow, bp, bt0, bdur, _ = best_any
        track = "LONG_PERIOD_1_2_TRANSITS"
    else:
        idx0 = int(np.argmax(comb_snr))
        bp, bt0, bdur, bpow = float(periods_inc[idx0]), float(t[0]), 0.05, float(comb_snr[idx0])
        track = "PRIMARY"

    sde = float((max(bpow, float(np.nanmax(comb_snr))) - p_med) / p_mad)
    return bp, bt0, bdur, sde, periods_inc, comb_snr, track, long_period_cands[:3]


# Step: Compare candidate period P against harmonics (2P, 0.5P, 3P, 0.33P) via delta-BIC.
# Why: Eclipsing binaries with similar primary/secondary eclipses often fool BLS into
# reporting half the true period (0.5P); unbiased BIC comparison flags harmonic aliases.
def _evaluate_harmonic_candidates_bic(
    t: np.ndarray,
    f: np.ndarray,
    p_base: float,
    t0_base: float,
    dur_base: float,
    min_period: float,
    max_period: float,
    factors: Tuple[float, ...] = (1.0 / 3.0, 0.5, 1.0, 2.0, 3.0),
    min_delta_bic: float = 10.0,
    tie_delta_bic: float = 1.0,
    parity_delta_bic: float = 2.0,
    parity_min_rel_diff: float = 0.20,
) -> Tuple[float, float, str, List[Dict[str, Any]]]:
    """
    Desambiguación armónica cuantitativa basada en ΔBIC (Astro-Hunt v3.3, consciente de huecos):
    Ajusta el modelo trapezoidal plegado en P/3, P/2, P, 2P y 3P sobre el mismo conjunto
    de N puntos y la misma escala de ruido σ_oot.

    En v3.3, `expected_epochs` se calcula únicamente sobre los segmentos temporales realmente
    observados (separados por huecos > 2.0 d), asegurando que la métrica `obs_epoch_frac`
    sea exacta tanto en 1 sector como en curvas multisectoriales con huecos de años.
    """
    n_pts = len(t)
    ph_base = ((t - t0_base + 0.5 * p_base) % p_base) - 0.5 * p_base
    oot_base = np.abs(ph_base) > max(1.5 * dur_base, 0.05)
    if np.sum(oot_base) >= 30:
        sigma_ref = float(np.median(np.abs(f[oot_base] - np.median(f[oot_base]))) * 1.4826) + 1e-9
    else:
        sigma_ref = float(np.median(np.abs(f - np.median(f))) * 1.4826) + 1e-9

    ln_n = float(np.log(max(n_pts, 2)))
    segments = _find_contiguous_segments(t, gap_threshold_days=2.0)
    audit_rows: List[Dict[str, Any]] = []

    for fac in factors:
        p_try = p_base * fac
        if p_try < min_period or p_try > max_period:
            continue
        dur_try = min(dur_base, 0.30 * p_try)
        ph_days = ((t - t0_base + 0.5 * p_try) % p_try) - 0.5 * p_try
        ph_norm = ph_days / p_try
        hd_norm = min(0.20, 0.5 * dur_try / p_try)
        in_m = np.abs(ph_norm) <= hd_norm
        oot_m = np.abs(ph_norm) > (2.0 * hd_norm)
        if np.sum(in_m) < 5 or np.sum(oot_m) < 20:
            continue

        # Ajuste lineal cerrado del modelo trapezoidal f = c0 - depth * u(t)
        u = _trapezoid_basis(ph_days, dur_try, ingress_frac=0.20)
        X = np.column_stack([np.ones(n_pts, dtype=float), -u])
        coef, _, _, _ = np.linalg.lstsq(X, f, rcond=None)
        c0 = float(coef[0])
        depth_fit = max(float(coef[1]), 0.0)
        f_pred = c0 - depth_fit * u
        chi2 = float(np.sum(((f - f_pred) / sigma_ref) ** 2))
        bic_single = chi2 + 4.0 * ln_n

        # Evalúa BIC del modelo de doble paridad (k = 5: δ_impar y δ_par distintos)
        ep = np.round((t - t0_base) / p_try).astype(int)
        u_odd = np.where((ep % 2) != 0, u, 0.0)
        u_even = np.where((ep % 2) == 0, u, 0.0)
        X2 = np.column_stack([np.ones(n_pts, dtype=float), -u_odd, -u_even])
        c2, _, _, _ = np.linalg.lstsq(X2, f, rcond=None)
        d_odd_fit = max(float(c2[1]), 0.0)
        d_even_fit = max(float(c2[2]), 0.0)
        f_pred2 = float(c2[0]) - d_odd_fit * u_odd - d_even_fit * u_even
        chi2_dual = float(np.sum(((f - f_pred2) / sigma_ref) ** 2))
        bic_dual = chi2_dual + 5.0 * ln_n
        delta_bic_parity = bic_single - bic_dual

        # Fracción de épocas esperadas dentro de los segmentos observados que tienen tránsito real
        expected_epochs = _count_expected_epochs_in_segments(
            segments, t0_base, p_try, margin_days=max(0.5 * dur_try, 0.05)
        )
        ep_in, ep_cnt = np.unique(ep[in_m], return_counts=True)
        observed_epochs = int(np.sum(ep_cnt >= 3))
        obs_epoch_frac = float(np.clip(observed_epochs / expected_epochs, 0.0, 1.0))

        # Estadísticas robustas par/impar y profundidad en fase ±0.5
        oot_med = float(np.median(f[oot_m]))
        depth_med = max(float(oot_med - np.median(f[in_m])), 0.0)
        half_m = np.abs(np.abs(ph_norm) - 0.5) <= hd_norm
        half_d = max(float(oot_med - np.median(f[half_m])), 0.0) if np.sum(half_m) >= 3 else 0.0

        odd_m = in_m & ((ep % 2) != 0)
        even_m = in_m & ((ep % 2) == 0)
        odd_d = float(oot_med - np.median(f[odd_m])) if np.sum(odd_m) >= 3 else depth_med
        even_d = float(oot_med - np.median(f[even_m])) if np.sum(even_m) >= 3 else depth_med
        odd_err = sigma_ref / np.sqrt(max(int(np.sum(odd_m)), 1))
        even_err = sigma_ref / np.sqrt(max(int(np.sum(even_m)), 1))
        oe_sig = float(abs(odd_d - even_d) / np.sqrt(odd_err ** 2 + even_err ** 2 + 1e-12))
        rel_parity_diff = float(abs(odd_d - even_d) / max(odd_d, even_d, 1e-9))

        audit_rows.append(
            {
                "factor": round(fac, 4),
                "period_days": round(p_try, 6),
                "depth_ppm": round(depth_med * 1e6, 1),
                "fit_depth_ppm": round(depth_fit * 1e6, 1),
                "odd_depth_ppm": round(odd_d * 1e6, 1),
                "even_depth_ppm": round(even_d * 1e6, 1),
                "rel_parity_diff": round(rel_parity_diff, 4),
                "half_phase_depth_ppm": round(half_d * 1e6, 1),
                "obs_epoch_frac": round(obs_epoch_frac, 3),
                "chi2": round(chi2, 2),
                "bic": round(bic_single, 2),
                "delta_bic_parity": round(delta_bic_parity, 2),
                "odd_even_sigma": round(oe_sig, 2),
            }
        )

    if not audit_rows:
        return p_base, 0.0, "PERIODO_AMBIGUO", []

    min_bic = min(float(r["bic"]) for r in audit_rows)
    tied_best = [r for r in audit_rows if (float(r["bic"]) - min_bic) < tie_delta_bic]
    if len(tied_best) > 1:
        best_row = sorted(tied_best, key=lambda r: (-float(r["obs_epoch_frac"]), float(r["bic"])))[0]
    else:
        best_row = tied_best[0]

    best_bic = float(best_row["bic"])
    others = [r for r in audit_rows if r is not best_row]
    delta_bic_second = (
        min(float(r["bic"]) - best_bic for r in others) if others else 999.0
    )

    for r in audit_rows:
        r["delta_bic_vs_best"] = round(float(r["bic"]) - best_bic, 2)

    chosen_p = float(best_row["period_days"])

    if delta_bic_second < min_delta_bic:
        alias_flag = "PERIODO_AMBIGUO"
    elif (
        float(best_row["delta_bic_parity"]) >= parity_delta_bic
        and float(best_row["rel_parity_diff"]) >= parity_min_rel_diff
    ):
        alias_flag = "PERIODO_AMBIGUO_PARIDAD"
    else:
        alias_flag = "NONE"

    return chosen_p, round(delta_bic_second, 2), alias_flag, audit_rows


# Step: Measure transit depth independently in each TESS sector and check for dispersion.
# Why: Because TESS rotates 90 degrees per year, a nearby contaminating star moves in and
# out of the SPOC aperture, producing large sector-to-sector depth jumps (signature of NEB).
def evaluate_sector_depth_consistency(
    t: np.ndarray,
    f: np.ndarray,
    sector_ids: Optional[np.ndarray],
    period_days: float,
    t0_btjd: float,
    duration_days: float,
    min_sigma_discrepancy: float = 5.0,
    min_depth_ratio: float = 1.60,
) -> Dict[str, Any]:
    """
    Evalúa la consistencia de profundidad de tránsito entre sectores TESS individuales
    (Astro-Hunt v3.3).

    Qué hace y por qué:
      Un planeta genuino sobre el blanco mantiene una profundidad consistente cuando cambia la
      cámara/orientación del CCD entre sectores (una vez corregido CROWDSAP). En cambio, una
      binaria vecina contaminante cambia bruscamente de profundidad al rotar la apertura SPOC
      (por ejemplo, EXO-01 pasó de ~4,632 ppm a ~1,217 ppm entre sectores). Esta prueba mide
      cada sector por separado y dispara `inconsistent = True` cuando la diferencia máxima entre
      sectores supera simultáneamente `min_sigma_discrepancy` y `min_depth_ratio`, sin promediar
      las diferencias.
    """
    if sector_ids is None or len(sector_ids) != len(t):
        return {
            "evaluated": False,
            "n_sectors_with_transits": 0,
            "per_sector_depths_ppm": {},
            "max_min_depth_ratio": 1.0,
            "max_pairwise_sigma": 0.0,
            "inconsistent": False,
        }

    phase = ((t - t0_btjd + 0.5 * period_days) % period_days) / period_days - 0.5
    half_dur_ph = 0.5 * duration_days / max(period_days, 1e-6)
    in_m_all = np.abs(phase) <= half_dur_ph
    oot_m_all = np.abs(phase) > (2.0 * half_dur_ph)

    per_sec: Dict[int, Dict[str, float]] = {}
    for sec in sorted(int(s) for s in np.unique(sector_ids)):
        sm = sector_ids == sec
        in_s = sm & in_m_all
        oot_s = sm & oot_m_all
        n_in_s = int(np.sum(in_s))
        n_oot_s = int(np.sum(oot_s))
        if n_in_s < 5 or n_oot_s < 25:
            continue
        oot_med_s = float(np.median(f[oot_s]))
        sig_s = float(np.median(np.abs(f[oot_s] - oot_med_s)) * 1.4826) + 1e-9
        depth_s = max(float(oot_med_s - np.median(f[in_s])), 0.0)
        err_s = float(sig_s / np.sqrt(n_in_s))
        per_sec[sec] = {
            "depth_ppm": round(depth_s * 1e6, 1),
            "err_ppm": round(err_s * 1e6, 1),
            "n_in": n_in_s,
            "snr": round(depth_s / max(err_s, 1e-9), 2),
        }

    if len(per_sec) < 2:
        return {
            "evaluated": False,
            "n_sectors_with_transits": len(per_sec),
            "per_sector_depths_ppm": {str(k): v for k, v in per_sec.items()},
            "max_min_depth_ratio": 1.0,
            "max_pairwise_sigma": 0.0,
            "inconsistent": False,
        }

    secs = list(per_sec.keys())
    max_sig = 0.0
    max_ratio = 1.0
    for i in range(len(secs)):
        for j in range(i + 1, len(secs)):
            di = per_sec[secs[i]]["depth_ppm"]
            dj = per_sec[secs[j]]["depth_ppm"]
            ei = max(per_sec[secs[i]]["err_ppm"], 1.0)
            ej = max(per_sec[secs[j]]["err_ppm"], 1.0)
            sig_ij = abs(di - dj) / np.sqrt(ei ** 2 + ej ** 2)
            # Evita cocientes artificiales si ambos sectores son ruido cerca de 0 ppm
            hi, lo = max(di, dj), max(min(di, dj), 50.0)
            rat_ij = hi / lo if hi >= 150.0 else 1.0
            if sig_ij > max_sig:
                max_sig = float(sig_ij)
            if rat_ij > max_ratio:
                max_ratio = float(rat_ij)

    inconsistent = (max_sig >= min_sigma_discrepancy) and (max_ratio >= min_depth_ratio)
    return {
        "evaluated": True,
        "n_sectors_with_transits": len(per_sec),
        "per_sector_depths_ppm": {str(k): v for k, v in per_sec.items()},
        "max_min_depth_ratio": round(max_ratio, 3),
        "max_pairwise_sigma": round(max_sig, 2),
        "inconsistent": bool(inconsistent),
    }


# Step: Test whether folding at 2P with alternating depths fits better than a single-depth P model.
# Why: Equal- or near-equal-depth eclipsing binaries show slight odd/even or secondary-phase
# differences that yield a large positive delta-BIC favoring 2P over a planetary orbit at P.
def evaluate_equal_eb_2p_vs_p_bic(
    t: np.ndarray,
    f: np.ndarray,
    period_days: float,
    t0_btjd: float,
    duration_days: float,
    sigma_oot: float,
    delta_bic_threshold: float = 25.0,
) -> Dict[str, Any]:
    """
    Test físico de binaria eclipsante en 2P frente a planeta en P por ΔBIC (Astro-Hunt v3.3).

    Qué hace y por qué:
      Una binaria eclipsante de componentes iguales con periodo real 2P suele detectarse en P
      con profundidades par/impar muy cercanas. Para distinguirla físicamente de un planeta en P
      sin reglas arbitrarias de profundidad, comparamos sobre exactamente los mismos N puntos y
      la misma escala de ruido σ_oot:
        - Modelo A (Planeta en P, k = 4): tránsito trapezoidal de fondo plano (`ingress_frac=0.15`)
          en periodo P con línea base fuera de tránsito plana.
        - Modelo B (Binaria eclipsante en 2P, k = 7): eclipses rasantes en V (`ingress_frac=0.48`)
          en periodo 2P con profundidades primaria y secundaria independientes (δ_1, δ_2) más
          modulación elipsoidal y de reflexión fuera de eclipse en cos(4πφ_2P) y cos(2πφ_2P).
      Calcula ΔBIC = BIC_planeta(P) - BIC_binaria(2P). Un ΔBIC alto positivo indica evidencia
      física fuerte a favor de la hipótesis de binaria eclipsante en 2P.

      Límite físico conocido: en binarias estrictamente circulares, no rasantes, de componentes
      idénticas y sin variación elipsoidal apreciable, ambos modelos son matemáticamente degenerados
      en fotometría 1D y requieren velocidades radiales o fotometría multibanda.
    """
    n_pts = len(t)
    if n_pts < 50 or period_days <= 0 or duration_days <= 0:
        return {"delta_bic_eb_2p": 0.0, "flagged": False, "bic_planet_p": 0.0, "bic_eb_2p": 0.0}

    ln_n = float(np.log(max(n_pts, 2)))
    sig = max(float(sigma_oot), 1e-9)

    # Modelo A: planeta en P (fondo plano, línea base plana fuera de tránsito, k=4)
    ph_p_days = ((t - t0_btjd + 0.5 * period_days) % period_days) - 0.5 * period_days
    u_planet = _trapezoid_basis(ph_p_days, duration_days, ingress_frac=0.15)
    X_p = np.column_stack([np.ones(n_pts, dtype=float), -u_planet])
    c_p, _, _, _ = np.linalg.lstsq(X_p, f, rcond=None)
    f_p = float(c_p[0]) - max(float(c_p[1]), 0.0) * u_planet
    chi2_p = float(np.sum(((f - f_p) / sig) ** 2))
    bic_p = chi2_p + 4.0 * ln_n

    # Modelo B: binaria eclipsante física en 2P (perfil en V rasante + δ1, δ2 + elipsoidal/reflexión, k=7)
    p2 = 2.0 * period_days
    ph_2p_norm = (((t - t0_btjd + 0.5 * p2) % p2) / p2) - 0.5
    ph_pri_days = ph_2p_norm * p2
    ph_sec_days = ((((t - (t0_btjd + period_days) + 0.5 * p2) % p2) / p2) - 0.5) * p2

    u_pri_v = _trapezoid_basis(ph_pri_days, duration_days, ingress_frac=0.48)
    u_sec_v = _trapezoid_basis(ph_sec_days, duration_days, ingress_frac=0.48)
    cos_ell = np.cos(4.0 * np.pi * ph_2p_norm)
    cos_ref = np.cos(2.0 * np.pi * ph_2p_norm)

    X_eb = np.column_stack([np.ones(n_pts, dtype=float), -u_pri_v, -u_sec_v, cos_ell, cos_ref])
    c_eb, _, _, _ = np.linalg.lstsq(X_eb, f, rcond=None)
    d1 = max(float(c_eb[1]), 0.0)
    d2 = max(float(c_eb[2]), 0.0)
    f_eb = float(c_eb[0]) - d1 * u_pri_v - d2 * u_sec_v + float(c_eb[3]) * cos_ell + float(c_eb[4]) * cos_ref
    chi2_eb = float(np.sum(((f - f_eb) / sig) ** 2))
    bic_eb = chi2_eb + 7.0 * ln_n

    delta_bic = float(bic_p - bic_eb)
    return {
        "delta_bic_eb_2p": round(delta_bic, 2),
        "bic_planet_p": round(bic_p, 2),
        "bic_eb_2p": round(bic_eb, 2),
        "flagged": bool(delta_bic >= delta_bic_threshold),
    }


# Step: Execute the complete 1D transit search and astrophysical vetting battery.
# Why: Combines detrending, gap-aware BLS, odd-even parity, secondary-eclipse search,
# V-shape morphology, harmonic BIC audit, and sector-depth consistency into one structured verdict.
def search_and_vet_transits(
    time: np.ndarray,
    flux: np.ndarray,
    tic_id: str = "SYNTH",
    ra: float = 0.0,
    dec: float = 0.0,
    r_star_rsun: float = 1.0,
    t_eff_k: float = 5778.0,
    min_period: Optional[float] = None,
    max_period: Optional[float] = None,
    detrend_window_days: Optional[float] = None,
    config: Optional[Dict[str, Any]] = None,
    sector_ids: Optional[np.ndarray] = None,
    already_detrended: bool = False,
    raw_time: Optional[np.ndarray] = None,
    raw_flux: Optional[np.ndarray] = None,
) -> Tuple[TransitCandidate, Dict[str, Any]]:
    """
    Ejecuta búsqueda BLS (consciente de huecos multisectoriales en v3.3), selección armónica
    por ΔBIC (P/3, P/2, P, 2P, 3P), consistencia de profundidad entre sectores, test físico
    de binaria en 2P vs planeta en P, vetos duros inequívocos y banderas informativas.
    """
    cfg = config if config is not None else load_config()
    bls_cfg = cfg.get("bls", {})
    veto_cfg = cfg.get("vetoes", {})
    survey_cfg = cfg.get("tess_survey", {})

    min_period = float(min_period if min_period is not None else bls_cfg.get("min_period_days", 0.20))
    max_period = float(max_period if max_period is not None else bls_cfg.get("max_period_days", 20.0))
    detrend_window_days = float(
        detrend_window_days if detrend_window_days is not None else survey_cfg.get("detrend_window_days", 0.75)
    )
    harmonic_factors = tuple(float(x) for x in bls_cfg.get("harmonic_factors", [1.0 / 3.0, 0.5, 1.0, 2.0, 3.0]))
    min_delta_bic = float(bls_cfg.get("harmonic_min_delta_bic", 10.0))
    tie_delta_bic = float(bls_cfg.get("harmonic_tie_delta_bic", 1.0))
    parity_delta_bic = float(bls_cfg.get("harmonic_parity_delta_bic", 2.0))
    parity_min_rel_diff = float(bls_cfg.get("harmonic_parity_min_rel_diff", 0.20))

    # Copia cruda normalizada para la verificación dual de eclipse secundario
    if raw_time is not None and raw_flux is not None and len(raw_time) > 0:
        t_raw = np.asarray(raw_time, dtype=float)
        f_raw = np.asarray(raw_flux, dtype=float)
    else:
        raw_mask = np.isfinite(time) & np.isfinite(flux) & (flux > 0)
        t_raw = time[raw_mask].astype(float)
        f_raw = flux[raw_mask].astype(float)
        f_raw = f_raw / np.median(f_raw)

    # Paso 1: si la curva ya fue destendenciada sector por sector (`already_detrended=True`),
    # se preserva intacta para no mezclar bordes entre sectores separados por años.
    if already_detrended:
        valid = np.isfinite(time) & np.isfinite(flux) & (flux > 0)
        t = time[valid].astype(float)
        f = flux[valid].astype(float)
        sec_use = sector_ids[valid].astype(int) if (sector_ids is not None and len(sector_ids) == len(time)) else None
        order = np.argsort(t)
        t, f = t[order], f[order]
        if sec_use is not None:
            sec_use = sec_use[order]
    else:
        t, f = detrend_light_curve(time, flux, window_days=detrend_window_days)
        sec_use = None

    baseline = float(t[-1] - t[0]) if len(t) > 1 else 0.0
    max_p = min(max_period, max(min_period + 0.5, baseline / 1.5))

    # Paso 2: periodograma BLS consciente de huecos inter-sector (v3.4: suma incoherente + malla escalada + n_transits >= 3)
    primary_min_tr = int(bls_cfg.get("primary_min_transits", 3))
    raw_best_period, best_t0, best_dur, sde, periods_arr, power_arr, detection_track, long_period_cands = _run_gap_aware_bls(
        t, f, min_period=min_period, max_period=max_p, sector_ids=sec_use, bls_cfg=bls_cfg,
        primary_min_transits=primary_min_tr,
    )

    # Paso 3: selección armónica cuantitativa por ΔBIC en P/3, P/2, P, 2P y 3P
    best_period, delta_bic_harm, bic_alias_flag, harmonic_audit = _evaluate_harmonic_candidates_bic(
        t,
        f,
        raw_best_period,
        best_t0,
        best_dur,
        min_period=min_period,
        max_period=max_p,
        factors=harmonic_factors,
        min_delta_bic=min_delta_bic,
        tie_delta_bic=tie_delta_bic,
        parity_delta_bic=parity_delta_bic,
        parity_min_rel_diff=parity_min_rel_diff,
    )
    best_dur = min(best_dur, 0.30 * best_period)

    # Paso 4: plegado en fase centrado en el tránsito elegido por ΔBIC
    phase = ((t - best_t0 + 0.5 * best_period) % best_period) / best_period - 0.5
    half_dur_phase = 0.5 * best_dur / best_period
    in_transit = np.abs(phase) <= half_dur_phase
    out_of_transit = np.abs(phase) > (2.0 * half_dur_phase)

    oot_flux = f[out_of_transit]
    in_flux = f[in_transit]
    sigma_oot = float(np.median(np.abs(oot_flux - np.median(oot_flux))) * 1.4826) + 1e-9
    n_in = int(np.sum(in_transit))
    oot_med = float(np.median(oot_flux))
    measured_depth = float(oot_med - np.median(in_flux)) if n_in > 0 else 0.0
    depth_use = max(measured_depth, 0.0)
    snr = float(depth_use / (sigma_oot / np.sqrt(max(n_in, 1))))

    epoch_idx = np.round((t[in_transit] - best_t0) / best_period).astype(int)
    n_transits = int(len(np.unique(epoch_idx)))

    # Métrica par/impar puramente estadística
    ep_all = np.round((t - best_t0) / best_period).astype(int)
    odd_mask = in_transit & ((ep_all % 2) != 0)
    even_mask = in_transit & ((ep_all % 2) == 0)
    odd_depth = float(oot_med - np.median(f[odd_mask])) if np.sum(odd_mask) >= 3 else depth_use
    even_depth = float(oot_med - np.median(f[even_mask])) if np.sum(even_mask) >= 3 else depth_use
    odd_err = sigma_oot / np.sqrt(max(int(np.sum(odd_mask)), 1))
    even_err = sigma_oot / np.sqrt(max(int(np.sum(even_mask)), 1))
    odd_even_sigma = float(abs(odd_depth - even_depth) / np.sqrt(odd_err ** 2 + even_err ** 2 + 1e-12))

    # Evaluación dual de eclipse secundario en fase ±0.5 (curva detrended y cruda local)
    sec_mask = np.abs(np.abs(phase) - 0.5) <= half_dur_phase
    sec_depth = float(oot_med - np.median(f[sec_mask])) if np.sum(sec_mask) >= 3 else 0.0
    sec_snr = float(max(sec_depth, 0.0) / (sigma_oot / np.sqrt(max(int(np.sum(sec_mask)), 1))))

    ph_raw = ((t_raw - best_t0 + 0.5 * best_period) % best_period) / best_period - 0.5
    sec_raw_m = np.abs(np.abs(ph_raw) - 0.5) <= half_dur_phase
    sec_raw_oot = (np.abs(np.abs(ph_raw) - 0.5) >= 1.5 * half_dur_phase) & (np.abs(np.abs(ph_raw) - 0.5) <= 4.0 * half_dur_phase)
    if np.sum(sec_raw_m) >= 3 and np.sum(sec_raw_oot) >= 10:
        r_oot_med = float(np.median(f_raw[sec_raw_oot]))
        r_sig = float(np.median(np.abs(f_raw[sec_raw_oot] - r_oot_med)) * 1.4826) + 1e-9
        raw_sec_depth = max(float(r_oot_med - np.median(f_raw[sec_raw_m])), 0.0)
        raw_sec_snr = float(raw_sec_depth / (r_sig / np.sqrt(int(np.sum(sec_raw_m)))))
    else:
        raw_sec_depth, raw_sec_snr = 0.0, 0.0

    # Métricas morfológicas
    A_sin = np.column_stack([np.ones_like(phase), np.cos(2.0 * np.pi * phase), np.sin(2.0 * np.pi * phase)])
    coef_sin, _, _, _ = np.linalg.lstsq(A_sin, f, rcond=None)
    rss_sin = float(np.sum((f - (A_sin @ coef_sin)) ** 2)) + 1e-12
    box_pred = np.where(in_transit, np.median(in_flux) if n_in > 0 else oot_med, oot_med)
    rss_box = float(np.sum((f - box_pred) ** 2)) + 1e-12
    box_sin_ratio = float(rss_box / rss_sin)

    oot_bins = np.linspace(-0.5, 0.5, 41)
    oot_devs = []
    for j in range(len(oot_bins) - 1):
        bc = 0.5 * (oot_bins[j] + oot_bins[j + 1])
        if abs(bc) <= 2.5 * half_dur_phase:
            continue
        bm = (phase >= oot_bins[j]) & (phase < oot_bins[j + 1])
        if np.sum(bm) >= 5:
            oot_devs.append(abs(float(np.median(f[bm])) - oot_med))
    oot_flat_ratio = float(max(oot_devs) / max(depth_use, 1e-9)) if oot_devs else 1.0

    phys = estimate_planet_parameters(best_period, depth_use, r_star_rsun=r_star_rsun, t_eff_k=t_eff_k)

    # Umbrales leídos estrictamente desde config.yaml
    thr_min_snr = float(veto_cfg.get("min_snr", 8.5))
    thr_max_sec_snr = float(veto_cfg.get("max_secondary_snr", 5.0))
    thr_max_sec_ratio = float(veto_cfg.get("max_secondary_depth_ratio", 0.15))
    thr_max_rp_rjup = float(veto_cfg.get("max_rp_rjup", 2.0))

    thr_min_sde = float(veto_cfg.get("min_sde", 7.0))
    thr_min_transits = int(veto_cfg.get("min_transits", 2))
    thr_long_p_days = float(veto_cfg.get("long_period_days", 7.0))
    thr_long_p_min_tr = int(veto_cfg.get("long_period_min_transits", 3))
    thr_max_odd_even = float(veto_cfg.get("max_odd_even_sigma", 3.5))
    thr_max_box_sin = float(veto_cfg.get("max_box_sin_ratio", 0.98))
    thr_hard_box_sin = float(veto_cfg.get("hard_box_sin_ratio", 0.996))
    thr_max_duty = float(veto_cfg.get("max_duty_cycle", 0.14))
    thr_min_wing_core = float(veto_cfg.get("min_wing_to_core_ratio", 0.45))
    thr_max_dur_kep = float(veto_cfg.get("max_dur_vs_kepler", 1.80))
    thr_alias_parity = float(veto_cfg.get("alias_parity_ratio_max", 0.30))
    thr_alias_halfph = float(veto_cfg.get("alias_halfphase_ratio_min", 0.75))
    thr_max_oot_flat = float(veto_cfg.get("max_oot_flat_ratio", 0.45))

    # Umbrales v3.3: consistencia entre sectores y test físico EB 2P vs P
    thr_sec_depth_sig = float(veto_cfg.get("sector_depth_inconsistency_sigma", 5.0))
    thr_sec_depth_rat = float(veto_cfg.get("sector_depth_inconsistency_ratio", 1.60))
    thr_eb_2p_bic = float(veto_cfg.get("eb_2p_vs_p_delta_bic_threshold", 25.0))

    # Paso 5 (v3.3): consistencia de profundidad entre sectores
    sec_depth_info = evaluate_sector_depth_consistency(
        t, f, sec_use, best_period, best_t0, best_dur,
        min_sigma_discrepancy=thr_sec_depth_sig,
        min_depth_ratio=thr_sec_depth_rat,
    )
    sectors_used = sorted(int(s) for s in np.unique(sec_use)) if (sec_use is not None and len(sec_use) > 0) else []

    # Paso 6 (v3.3): test físico de binaria en 2P frente a planeta en P por ΔBIC
    eb_2p_info = evaluate_equal_eb_2p_vs_p_bic(
        t, f, best_period, best_t0, best_dur, sigma_oot, delta_bic_threshold=thr_eb_2p_bic
    )

    core_mask = np.abs(phase) <= (0.5 * half_dur_phase)
    wing_mask = (np.abs(phase) > (0.5 * half_dur_phase)) & (np.abs(phase) <= half_dur_phase)
    core_depth = max(float(oot_med - np.median(f[core_mask])), 1e-9) if np.sum(core_mask) >= 3 else max(depth_use, 1e-9)
    wing_depth = max(float(oot_med - np.median(f[wing_mask])), 0.0) if np.sum(wing_mask) >= 3 else core_depth
    wing_to_core_ratio = float(np.clip(wing_depth / core_depth, 0.0, 1.5))
    duty_cycle = float(best_dur / max(best_period, 1e-6))
    a_rsun = max(phys["semi_major_axis_au"] * 215.032, max(r_star_rsun, 0.1))
    t_kepler_days = float((best_period / np.pi) * (max(r_star_rsun, 0.1) / a_rsun))
    dur_vs_kepler = float(best_dur / max(t_kepler_days, 1e-4))
    morph_ok = (box_sin_ratio <= thr_max_box_sin) or (
        box_sin_ratio <= thr_hard_box_sin
        and duty_cycle <= thr_max_duty
        and wing_to_core_ratio >= thr_min_wing_core
        and dur_vs_kepler <= thr_max_dur_kep
    )

    # Combina diagnóstico ΔBIC con chequeo directo de paridad vacía y fase ±0.5
    period_alias_flag = bic_alias_flag
    max_par = max(odd_depth, even_depth, 1e-9)
    min_par = max(min(odd_depth, even_depth), 0.0)
    if (
        np.sum(odd_mask) >= 3
        and np.sum(even_mask) >= 3
        and (min_par / max_par) < thr_alias_parity
        and odd_even_sigma > 3.0
    ):
        period_alias_flag = "PERIODO_ALIAS_0.5x"
    elif sec_snr >= 5.0 and (sec_depth / max(depth_use, 1e-9)) >= thr_alias_halfph:
        period_alias_flag = "PERIODO_ALIAS_2x"
    elif period_alias_flag == "NONE" and eb_2p_info["flagged"]:
        period_alias_flag = "POSIBLE_BINARIA_2P_BIC"

    period_reliable = not (best_period > thr_long_p_days and n_transits < thr_long_p_min_tr)

    # Paso 6b (v3.4): enmascarado iterativo de los picos 2-3 tras enmascarar el tránsito principal
    # Qué hace y por qué: permite detectar planetas adicionales en sistemas multiplaneta (ej. TOI-4504.02)
    # sin interferir con la evaluación del candidato principal.
    additional_candidates: List[Dict[str, Any]] = []
    max_iter_peaks = int(bls_cfg.get("iterative_max_peaks", 3))
    if max_iter_peaks > 1 and snr >= thr_min_snr and len(t) > 500:
        mask_keep = np.abs(phase) > (1.25 * half_dur_phase)
        for pk_num in range(2, max_iter_peaks + 1):
            if int(np.sum(mask_keep)) < 400:
                break
            t_m = t[mask_keep]
            f_m = f[mask_keep]
            s_m = sec_use[mask_keep] if sec_use is not None else None
            iter_bls_cfg = dict(bls_cfg)
            iter_bls_cfg["multisector_incoherent_grid_points"] = min(3000, int(bls_cfg.get("multisector_incoherent_grid_points", 5000)))
            iter_bls_cfg["multisector_long_period_max_grid"] = min(6000, int(bls_cfg.get("multisector_long_period_max_grid", 18000)))
            iter_bls_cfg["multisector_fine_points_per_cand"] = min(1000, int(bls_cfg.get("multisector_fine_points_per_cand", 2500)))
            try:
                p_k, t0_k, dur_k, sde_k, _, _, trk_k, _ = _run_gap_aware_bls(
                    t_m, f_m, min_period=min_period, max_period=max_p,
                    sector_ids=s_m, bls_cfg=iter_bls_cfg, primary_min_transits=primary_min_tr,
                )
                ph_k = ((t_m - t0_k + 0.5 * p_k) % p_k) / p_k - 0.5
                hd_k = 0.5 * min(dur_k, 0.30 * p_k) / p_k
                in_k = np.abs(ph_k) <= hd_k
                oot_k = np.abs(ph_k) > (2.0 * hd_k)
                n_in_k = int(np.sum(in_k))
                if n_in_k < 5 or int(np.sum(oot_k)) < 20:
                    break
                sig_k = float(np.median(np.abs(f_m[oot_k] - np.median(f_m[oot_k]))) * 1.4826) + 1e-9
                dep_k = max(float(np.median(f_m[oot_k]) - np.median(f_m[in_k])), 0.0)
                snr_k = float(dep_k / (sig_k / np.sqrt(n_in_k)))
                ntr_k = _count_transits_fast(t_m, t0_k, p_k, min(dur_k, 0.30 * p_k))
                if snr_k < thr_min_snr or ntr_k < primary_min_tr:
                    break
                additional_candidates.append({
                    "peak_rank": pk_num,
                    "period_days": round(float(p_k), 6),
                    "t0_btjd": round(float(t0_k), 6),
                    "duration_hours": round(float(min(dur_k, 0.30 * p_k)) * 24.0, 3),
                    "depth_ppm": round(float(dep_k * 1e6), 1),
                    "snr": round(snr_k, 2),
                    "sde": round(float(sde_k), 2),
                    "n_transits": ntr_k,
                    "detection_track": trk_k,
                })
                # Enmascara también este pico antes de buscar el siguiente
                ph_full_k = ((t - t0_k + 0.5 * p_k) % p_k) / p_k - 0.5
                mask_keep = mask_keep & (np.abs(ph_full_k) > (1.25 * hd_k))
            except Exception:
                break

    # --- VETOS DUROS INEQUÍVOCOS (deciden rechazo inmediato en 1D) ---
    # Revisión v3.4 de secondary_eclipse_dual (calibrada en seed=42):
    # Un eclipse secundario real debe confirmarse tanto en la curva detrended como en la cruda local
    # (>= secondary_dual_confirm_snr = 3.5 en la segunda curva), o bien superar secondary_raw_override_snr = 7.0
    # en la curva cruda local. Esto evita falsos rechazos por artefactos del filtro de destendenciado
    # (ej. TOI-783.01: detrended=5.28, raw=2.43) manteniendo el 100% de rechazo en binarias reales.
    thr_sec_confirm = float(veto_cfg.get("secondary_dual_confirm_snr", 3.5))
    thr_sec_raw_override = float(veto_cfg.get("secondary_raw_override_snr", 7.0))
    eff_sec_snr = max(sec_snr, raw_sec_snr)
    eff_sec_depth = max(sec_depth, raw_sec_depth)
    sec_confirmed = (
        (sec_snr > thr_max_sec_snr and raw_sec_snr >= thr_sec_confirm)
        or (raw_sec_snr > thr_max_sec_snr and sec_snr >= thr_sec_confirm)
        or (raw_sec_snr > thr_sec_raw_override)
    )
    hard_veto_log: List[Dict[str, Any]] = [
        {
            "filter": "min_snr",
            "severity": "HARD_VETO",
            "passed": snr >= thr_min_snr,
            "value": round(snr, 2),
            "threshold": f">= {thr_min_snr}",
            "unit": "sigma",
        },
        {
            "filter": "secondary_eclipse_dual",
            "severity": "HARD_VETO",
            "passed": not (sec_confirmed and eff_sec_depth > thr_max_sec_ratio * max(depth_use, 1e-6)),
            "value": round(eff_sec_snr, 2),
            "threshold": f"<= {thr_max_sec_snr} (confirm>={thr_sec_confirm} o raw>{thr_sec_raw_override}, depth>{int(thr_max_sec_ratio * 100)}%)",
            "unit": "sigma",
            "detail": f"detrended_snr={sec_snr:.2f}, raw_local_snr={raw_sec_snr:.2f}, confirmed={sec_confirmed}",
        },
        {
            "filter": "max_rp_rjup",
            "severity": "HARD_VETO",
            "passed": phys["r_planet_rjup"] <= thr_max_rp_rjup,
            "value": round(phys["r_planet_rjup"], 2),
            "threshold": f"<= {thr_max_rp_rjup}",
            "unit": "R_Jup",
            "detail": f"Rp={phys['r_planet_rearth']:.2f} R_Earth",
        },
    ]

    # --- BANDERAS INFORMATIVAS Y DE CONTAMINACIÓN MULTISECTOR v3.3 ---
    informative_flags: List[Dict[str, Any]] = [
        {
            "flag": "sector_depth_inconsistency",
            "triggered": bool(sec_depth_info["inconsistent"]),
            "value": f"ratio={sec_depth_info['max_min_depth_ratio']}, max_sig={sec_depth_info['max_pairwise_sigma']}",
            "threshold": f"sigma>={thr_sec_depth_sig} y ratio>={thr_sec_depth_rat}",
        },
        {
            "flag": "equal_eb_2p_bic",
            "triggered": bool(eb_2p_info["flagged"]),
            "value": f"dBIC_EB2P={eb_2p_info['delta_bic_eb_2p']}",
            "threshold": f"dBIC_EB2P >= {thr_eb_2p_bic}",
        },
        {
            "flag": "harmonic_ambiguity_bic",
            "triggered": period_alias_flag != "NONE",
            "value": f"{period_alias_flag} (dBIC={delta_bic_harm})",
            "threshold": f"dBIC >= {min_delta_bic} y sin alias",
        },
        {
            "flag": "odd_even_statistical",
            "triggered": odd_even_sigma > thr_max_odd_even,
            "value": round(odd_even_sigma, 2),
            "threshold": f"<= {thr_max_odd_even} sigma (estadístico puro)",
        },
        {
            "flag": "morphology_box_vshape_duration",
            "triggered": not morph_ok,
            "value": round(box_sin_ratio, 3),
            "threshold": f"wing/core>={thr_min_wing_core}, duty<={thr_max_duty}, dur/kep<={thr_max_dur_kep}",
        },
        {
            "flag": "min_sde",
            "triggered": sde < thr_min_sde,
            "value": round(sde, 2),
            "threshold": f">= {thr_min_sde}",
        },
        {
            "flag": "oot_flatness",
            "triggered": oot_flat_ratio > thr_max_oot_flat,
            "value": round(oot_flat_ratio, 3),
            "threshold": f"<= {thr_max_oot_flat}",
        },
        {
            "flag": "long_period_min_transits",
            "triggered": (not period_reliable) or (n_transits < thr_min_transits),
            "value": f"P={best_period:.2f}d, n={n_transits}",
            "threshold": f">= {thr_long_p_min_tr} transits if P > {thr_long_p_days}d",
        },
    ]

    failed_hard = [v for v in hard_veto_log if not v["passed"]]
    active_flags = [fl for fl in informative_flags if fl["triggered"]]
    passed_hard = len(failed_hard) == 0

    if passed_hard:
        if active_flags:
            flag_str = ", ".join(f"{fl['flag']}={fl['value']}" for fl in active_flags)
            vetting_notes = f"PASS_1D_CON_BANDERAS: {flag_str}"
        else:
            vetting_notes = "PASS_1D: Supera vetos duros (SNR, secundario dual, Rp <= 2 R_Jup) sin banderas."
    else:
        vetting_notes = "; ".join(f"{v['filter']}={v['value']} (umbral {v['threshold']})" for v in failed_hard)

    cand = TransitCandidate(
        tic_id=str(tic_id),
        ra=float(ra),
        dec=float(dec),
        period_days=best_period,
        t0_btjd=best_t0,
        duration_hours=best_dur * 24.0,
        depth_ppm=depth_use * 1e6,
        snr=snr,
        sde=sde,
        n_transits=n_transits,
        odd_depth_ppm=odd_depth * 1e6,
        even_depth_ppm=even_depth * 1e6,
        odd_even_sigma=odd_even_sigma,
        secondary_snr=sec_snr,
        raw_secondary_snr=raw_sec_snr,
        box_sin_ratio=box_sin_ratio,
        oot_flat_ratio=oot_flat_ratio,
        r_star_rsun=float(r_star_rsun),
        t_eff_k=float(t_eff_k),
        r_planet_rearth=phys["r_planet_rearth"],
        r_planet_rjup=phys["r_planet_rjup"],
        semi_major_axis_au=phys["semi_major_axis_au"],
        t_eq_k=phys["t_eq_k"],
        period_reliable=period_reliable,
        period_alias_flag=period_alias_flag,
        delta_bic_harmonic=delta_bic_harm,
        wing_to_core_ratio=wing_to_core_ratio,
        passed_vetting=passed_hard,
        vetting_notes=vetting_notes,
        veto_log=hard_veto_log,
        informative_flags=informative_flags,
        harmonic_audit=harmonic_audit,
        sectors_used=sectors_used,
        n_sectors=max(len(sectors_used), 1),
        sector_depth_summary=sec_depth_info,
        sector_depth_inconsistent=bool(sec_depth_info["inconsistent"]),
        eb_2p_delta_bic=float(eb_2p_info["delta_bic_eb_2p"]),
        eb_2p_flagged=bool(eb_2p_info["flagged"]),
        detection_track=detection_track,
        additional_candidates=additional_candidates,
        long_period_candidates=long_period_cands,
        secondary_depth_ppm=max(sec_depth, 0.0) * 1e6,
        raw_secondary_depth_ppm=max(raw_sec_depth, 0.0) * 1e6,
    )

    diag = {
        "time": t,
        "flux": f,
        "phase": phase,
        "periods": periods_arr,
        "power": power_arr,
    }
    return cand, diag


def load_tess_fits_lightcurve(fits_path: str) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """
    Lee el flujo corregido de sistemáticas (`PDCSAP_FLUX`) y los metadatos estelares
    del encabezado primario de un archivo FITS de NASA TESS SPOC, incluyendo `CROWDSAP` y `FLFRCSAP`.
    Filtra estrictamente cadencias con `QUALITY == 0` y valores finitos positivos.
    """
    with fits.open(fits_path) as hdul:
        hdr = hdul[0].header
        hdr1 = hdul[1].header
        data = hdul[1].data
        time = np.asarray(data["TIME"], dtype=float)
        flux = np.asarray(data["PDCSAP_FLUX"], dtype=float)
        qual = np.asarray(data["QUALITY"], dtype=int)
        good = (qual == 0) & np.isfinite(time) & np.isfinite(flux) & (flux > 0)
        meta = {
            "tic_id": str(hdr.get("TICID", "UNKNOWN")),
            "ra": float(hdr.get("RA_OBJ", 0.0)),
            "dec": float(hdr.get("DEC_OBJ", 0.0)),
            "tmag": float(hdr.get("TESSMAG", np.nan)),
            "r_star_rsun": float(hdr.get("RADIUS", np.nan) or np.nan),
            "t_eff_k": float(hdr.get("TEFF", np.nan) or np.nan),
            "sector": int(hdr.get("SECTOR", 0)),
            "crowdsap": float(hdr1.get("CROWDSAP", np.nan)) if hdr1.get("CROWDSAP") is not None else np.nan,
            "flfrcsap": float(hdr1.get("FLFRCSAP", np.nan)) if hdr1.get("FLFRCSAP") is not None else np.nan,
        }
    return time[good], flux[good], meta
