"""
Módulo de verificación de contaminación a nivel de píxel (TPF), centroide con
incertidumbre y análisis automático de dilución fotométrica para Astro-Hunt v3.6.

Capacidades principales:
  1. Construcción de imagen de diferencia local (`OOT - IN`) y mapa SNR por píxel
     a partir de un cubo de flujo TPF (FITS SPOC local, recorte FFI de TessCut o
     cubo sintético en pruebas unitarias).
  2. Sustracción de fondo cielo por cadencia y combinación robusta por mediana entre
     tránsitos (`subtract_background=True`, `use_robust_transit_median=True`) para
     recortes FFI de TessCut, eliminando luz dispersada de Tierra/Luna y glitches
     aislados sin alterar el comportamiento histórico sobre TPFs SPOC ya sustraídos.
  3. Cálculo del centroide ponderado por flujo de la señal de tránsito CON propagación
     formal de incertidumbre (`sigma_col`, `sigma_row` y `sigma_arcsec`).
  4. Comparación cuantitativa entre el centroide observado y las posiciones esperadas
     de Gaia DR3 (incluyendo magnitud `RP`, cercana a la banda roja de TESS) para el
     blanco y todas las estrellas vecinas dentro del cono configurado.
  5. Prueba automática de dilución (`compute_dilution_table`): calcula el aporte de
     flujo de cada vecina dentro de la apertura SPOC (ya sea por aproximación radial
     o integrando directamente la PSF gaussiana 2D de TESS sobre la máscara real de
     apertura SPOC HDU 2 de cada sector) y si dicha vecina puede explicar físicamente
     la profundidad observada.
  6. Compuerta TPF generalizada multisectorial (`audit_tesscut_multisector_tpf`) con
     registro auditable sector por sector (`per_sector_audit`, `n_clear_fp`,
     `n_on_target_strong`, `block_reason`) y umbrales congelados (`18.0″`, `5.0σ`),
     sin decidir a ciegas si no hay TPF disponible o si falla la medición.
"""
from __future__ import annotations

import tempfile
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.wcs import WCS

from catalog_client import query_gaia_tap
from config_loader import BASE_DIR, load_config


def sky_sep_arcsec(ra1: float, dec1: float, ra2: float, dec2: float) -> float:
    """Calcula la separación angular esférica en segundos de arco entre dos coordenadas ICRS."""
    r1, d1 = np.radians(ra1), np.radians(dec1)
    r2, d2 = np.radians(ra2), np.radians(dec2)
    cos_a = np.clip(np.sin(d1) * np.sin(d2) + np.cos(d1) * np.cos(d2) * np.cos(r1 - r2), -1.0, 1.0)
    return float(np.degrees(np.arccos(cos_a)) * 3600.0)


# Step: Query Gaia DR3 around the target coordinates (up to 95 arcsec cone).
# Why: TESS pixels are 21 arcsec wide, so stars up to ~4.2 pixels away can leak flux
# into the SPOC aperture; Gaia RP magnitudes closely match the red TESS bandpass.
def fetch_gaia_neighbors(
    ra: float,
    dec: float,
    radius_arcsec: float = 75.0,
    max_delta_g: float = 6.5,
    timeout: int = 25,
) -> List[Dict[str, Any]]:
    """
    Consulta ESA Gaia DR3 alrededor de (RA, Dec) para recuperar el blanco y todas las
    estrellas vecinas capaces de aportar luz en la estampilla TPF de TESS.
    Incluye `phot_rp_mean_mag` porque la banda roja de Gaia (`RP`, ~630–1050 nm)
    aproxima mucho mejor la banda pasante de TESS (`T`) para binarias rojas M/K.
    """
    adql = (
        f"SELECT source_id, ra, dec, phot_g_mean_mag, phot_rp_mean_mag, bp_rp, ruwe, phot_variable_flag, "
        f"DISTANCE(POINT('ICRS', ra, dec), POINT('ICRS', {ra:.6f}, {dec:.6f})) * 3600.0 AS sep_arcsec "
        f"FROM gaiadr3.gaia_source "
        f"WHERE 1=CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra:.6f}, {dec:.6f}, {radius_arcsec / 3600.0:.6f})) "
        f"ORDER BY sep_arcsec ASC"
    )
    rows = query_gaia_tap(adql, timeout=timeout)
    if not rows:
        return []
    # La fuente más cercana a (ra, dec) define las magnitudes de referencia del blanco
    g_target = float(rows[0].get("phot_g_mean_mag") or 15.0)
    rp_target_raw = rows[0].get("phot_rp_mean_mag")
    rp_target = float(rp_target_raw) if rp_target_raw is not None and np.isfinite(float(rp_target_raw)) else None

    filtered = []
    for idx, r in enumerate(rows):
        g_mag = float(r.get("phot_g_mean_mag") or 99.0)
        rp_raw = r.get("phot_rp_mean_mag")
        rp_mag = float(rp_raw) if rp_raw is not None and np.isfinite(float(rp_raw)) else None
        # Conserva siempre el blanco (idx == 0) y las vecinas dentro de `max_delta_g` en G o en RP
        within_g = (g_mag - g_target) <= max_delta_g
        within_rp = (rp_mag is not None and rp_target is not None and (rp_mag - rp_target) <= max_delta_g)
        if idx == 0 or within_g or within_rp:
            filtered.append({
                "source_id": str(r["source_id"]),
                "is_target": idx == 0,
                "ra": float(r["ra"]),
                "dec": float(r["dec"]),
                "g_mag": g_mag,
                "rp_mag": rp_mag,
                "sep_from_target_arcsec": round(float(r["sep_arcsec"]), 2),
                "ruwe": float(r["ruwe"]) if r.get("ruwe") is not None else None,
                "phot_variable_flag": str(r.get("phot_variable_flag") or "NOT_AVAILABLE"),
            })
    return filtered


# Step: Integrate a 2D Gaussian TESS PSF (sigma=16.5 arcsec) over the real SPOC HDU 2 aperture.
# Why: Computes the exact fraction of a neighbor's light that spills into the target aperture,
# which determines whether a 100% eclipse on that neighbor can explain the observed depth.
def compute_aperture_psf_leak_fraction(
    star_col: float,
    star_row: float,
    aperture_mask: np.ndarray,
    psf_sigma_arcsec: float = 16.5,
    pixel_scale_arcsec: float = 21.0,
) -> Tuple[float, float]:
    """
    Calcula físicamente la fracción de flujo de una estrella en `(star_col, star_row)`
    que cae dentro de la máscara real de apertura SPOC (`aperture_mask`), integrando
    el núcleo PSF gaussiano 2D de TESS sobre los píxeles de apertura y combinándolo
    con el piso empírico de alas de dispersión óptica (`0.06 * (21"/d_edge)^2.2`).

    Devuelve `(psf_leak_fraction, aperture_edge_dist_arcsec)` donde `aperture_edge_dist_arcsec`
    es `0.0"` si la estrella cae dentro de un píxel de la apertura SPOC.
    """
    ap_bool = np.asarray(aperture_mask, dtype=bool)
    ap_rows, ap_cols = np.where(ap_bool)
    if len(ap_rows) == 0:
        return 0.0, 999.0

    # Distancia mínima desde la estrella hasta el centro del píxel de apertura SPOC más cercano
    dists_px = np.hypot(ap_cols.astype(float) - float(star_col), ap_rows.astype(float) - float(star_row))
    min_dist_px = float(np.min(dists_px))
    # Si la estrella cae dentro del píxel de apertura (radio medio <= 0.5 px), la distancia al borde es 0
    edge_px = max(0.0, min_dist_px - 0.5)
    edge_arcsec = edge_px * float(pixel_scale_arcsec)

    # Integración discreta 2D de la PSF gaussiana normalizada sobre una grilla completa [-6, +6] px
    sig_px = max(float(psf_sigma_arcsec) / max(float(pixel_scale_arcsec), 1.0), 0.25)
    r_lo = int(np.floor(star_row)) - 6
    r_hi = int(np.ceil(star_row)) + 7
    c_lo = int(np.floor(star_col)) - 6
    c_hi = int(np.ceil(star_col)) + 7
    rr_full, cc_full = np.mgrid[r_lo:r_hi, c_lo:c_hi]
    total_psf = float(np.sum(np.exp(-0.5 * (((rr_full - star_row) ** 2 + (cc_full - star_col) ** 2) / (sig_px ** 2)))))
    ap_psf = float(np.sum(np.exp(-0.5 * ((dists_px ** 2) / (sig_px ** 2)))))
    gauss_ap_frac = ap_psf / max(total_psf, 1e-12)

    # Piso de alas extendidas de TESS evaluado desde el borde real de la apertura SPOC
    wing_w = float(0.06 * (float(pixel_scale_arcsec) / max(edge_arcsec, float(pixel_scale_arcsec))) ** 2.2)
    return float(min(1.0, max(gauss_ap_frac, wing_w))), round(edge_arcsec, 2)


# Step: Build the per-neighbor dilution table listing which Gaia stars can cause the transit.
# Why: A displaced centroid is only physically confirmed as an NEB when a real cataloged
# neighbor at that location is bright enough (after PSF dilution) to reproduce the depth.
def compute_dilution_table(
    target_g_mag: float,
    neighbors: List[Dict[str, Any]],
    observed_depth_ppm: float,
    psf_sigma_arcsec: float = 16.5,
    eb_max_eclipse_frac: float = 0.50,
    target_rp_mag: Optional[float] = None,
    use_aperture_psf: bool = False,
) -> Dict[str, Any]:
    """
    Prueba automática de dilución fotométrica:
    Estima la fracción de flujo que aporta cada estrella vecina dentro de la apertura
    de TESS y calcula la profundidad máxima diluida que cada vecina podría producir
    si sufriera un eclipse del 50% (binaria de masas iguales) o del 100% (eclipse total).

    Cuando `use_aperture_psf=True`:
      - Si una vecina trae `aperture_psf_leak_fraction` (integrada sobre la máscara SPOC
        HDU 2 real del sector), usa esa fuga física en vez de asumir una apertura puntual.
      - Si el blanco y la vecina traen magnitud Gaia `RP` (`rp_mag`), utiliza la razón
        de flujo más favorable entre `G` y `RP` (`min(ΔG, ΔRP)`), dado que la banda
        de TESS (600–1000 nm) coincide mucho mejor con Gaia `RP` para estrellas frías.
    """
    entries = []
    total_ap_flux = 1.0
    raw_weights = []

    for nb in neighbors:
        if nb.get("is_target", False):
            continue
        sep = float(nb.get("sep_from_target_arcsec", nb.get("sep_arcsec", 0.0)))
        dmag_g = float(nb["g_mag"]) - float(target_g_mag)
        dmag_rp: Optional[float] = None
        if target_rp_mag is not None and nb.get("rp_mag") is not None:
            try:
                rp_v = float(nb["rp_mag"])
                if np.isfinite(rp_v) and np.isfinite(float(target_rp_mag)):
                    dmag_rp = rp_v - float(target_rp_mag)
            except Exception:
                dmag_rp = None

        dmag_eff = min(dmag_g, dmag_rp) if (use_aperture_psf and dmag_rp is not None) else dmag_g
        flux_ratio = float(10.0 ** (-0.4 * dmag_eff))

        ap_edge_as = nb.get("aperture_edge_arcsec")
        if use_aperture_psf and nb.get("aperture_psf_leak_fraction") is not None:
            psf_leak_frac = float(np.clip(float(nb["aperture_psf_leak_fraction"]), 0.0, 1.0))
        else:
            # Aproximación radial respecto al centro del blanco (compatibilidad v3.5 y pruebas sin máscara)
            gauss_w = float(np.exp(-0.5 * (sep / max(psf_sigma_arcsec, 1.0)) ** 2))
            wing_w = float(0.06 * (21.0 / max(sep, 21.0)) ** 2.2)
            psf_leak_frac = min(1.0, max(gauss_w, wing_w))

        contrib = flux_ratio * psf_leak_frac
        total_ap_flux += contrib
        raw_weights.append((nb, dmag_g, dmag_rp, dmag_eff, flux_ratio, psf_leak_frac, ap_edge_as, contrib))

    # Calcula profundidades máximas alcanzables respecto al flujo total en apertura
    potential_culprits = []
    for nb, dmag_g, dmag_rp, dmag_eff, flux_ratio, psf_leak_frac, ap_edge_as, contrib in raw_weights:
        light_frac_in_ap = contrib / total_ap_flux
        # Profundidad máxima diluida si la vecina eclipsa 100% o 50% (EB típica)
        max_depth_100_ppm = light_frac_in_ap * 1e6
        max_depth_eb50_ppm = light_frac_in_ap * eb_max_eclipse_frac * 1e6
        can_explain = max_depth_100_ppm >= observed_depth_ppm
        rec = {
            "source_id": str(nb.get("source_id", "")),
            "g_mag": round(float(nb["g_mag"]), 2),
            "rp_mag": round(float(nb["rp_mag"]), 2) if nb.get("rp_mag") is not None else None,
            "delta_g_mag": round(dmag_g, 2),
            "delta_rp_mag": round(dmag_rp, 2) if dmag_rp is not None else None,
            "delta_mag_effective": round(dmag_eff, 2),
            "sep_arcsec": round(float(nb.get("sep_from_target_arcsec", nb.get("sep_arcsec", 0.0))), 2),
            "aperture_edge_arcsec": round(float(ap_edge_as), 2) if ap_edge_as is not None else None,
            "flux_ratio_vs_target": round(flux_ratio, 4),
            "psf_leak_fraction": round(psf_leak_frac, 4),
            "aperture_light_fraction": round(light_frac_in_ap, 5),
            "max_depth_eb50_ppm": round(max_depth_eb50_ppm, 1),
            "max_depth_100_ppm": round(max_depth_100_ppm, 1),
            "can_explain_observed_depth": bool(can_explain),
        }
        entries.append(rec)
        if can_explain:
            potential_culprits.append(rec["source_id"])

    # Ordena por capacidad de generar profundidad (de mayor a menor riesgo de contaminación)
    entries.sort(key=lambda x: x["max_depth_100_ppm"], reverse=True)
    return {
        "observed_depth_ppm": round(observed_depth_ppm, 1),
        "estimated_crowdsap": round(1.0 / total_ap_flux, 4),
        "use_aperture_psf": bool(use_aperture_psf),
        "n_neighbors_capable_of_depth": len(potential_culprits),
        "capable_neighbor_ids": potential_culprits,
        "neighbors_dilution": entries,
    }


# Step: Build an in-transit minus out-of-transit difference image with FFI sky background subtraction.
# Why: Measuring the difference-image centroid offset (in arcsec and sigma) relative to the
# target star directly localizes which pixel on the detector is actually dimming during transit.
def evaluate_tpf_cube_contamination(
    time: np.ndarray,
    flux_cube: np.ndarray,
    aperture_mask: np.ndarray,
    period_days: float,
    t0_btjd: float,
    duration_days: float,
    star_pixel_positions: List[Dict[str, Any]],
    pixel_scale_arcsec: float = 21.0,
    config: Optional[Dict[str, Any]] = None,
    subtract_background: bool = False,
    use_robust_transit_median: bool = False,
    max_search_radius_px: Optional[float] = None,
    min_transits_required: int = 1,
    wcs: Optional[WCS] = None,
) -> Dict[str, Any]:
    """
    Evalúa la imagen de diferencia local (`OOT - IN`), el mapa de SNR por píxel y el
    centroide con incertidumbre formal propagada sobre cualquier cubo TPF 3D `(N, nrow, ncol)`.

    Parámetros opcionales v3.5 para recortes FFI de TessCut:
      - `subtract_background=True`: sustrae el fondo cielo por cadencia usando el 20% de
        píxeles más débiles de la estampilla y descarta cadencias con luz dispersada (> 5 MAD).
      - `use_robust_transit_median=True`: adapta el mínimo de cadencias por tránsito a la
        cadencia real FFI (30-min, 10-min, 3.3-min o 2-min), balancea OOT pre+post para
        cancelar pendientes lineales, combina tránsitos por mediana (inmune a rayos cósmicos)
        y agrega la dispersión tránsito-a-tránsito al error por píxel.
      - `max_search_radius_px`: limita la búsqueda del pico de SNR a píxeles físicamente
        cercanos al blanco (evita estrellas variables no relacionadas en esquinas extremas).
      - `wcs`: si se entrega, convierte el centroide de diferencia a coordenadas celestes (RA, Dec).
    """
    cfg = (config or load_config()).get("tpf_contamination", {})
    max_on_target_as = float(cfg.get("max_on_target_offset_arcsec", 10.5))
    ambig_as = float(cfg.get("ambiguous_offset_arcsec", 18.0))
    max_on_target_sig = float(cfg.get("max_on_target_sigma", 3.5))

    t_use = np.asarray(time, dtype=float)
    cube_use = np.asarray(flux_cube, dtype=float)
    nrows, ncols = cube_use.shape[1], cube_use.shape[2]

    # Sustracción de fondo cielo por cadencia para cubos FFI de TessCut (no sustraídos por SPOC)
    if subtract_background and len(t_use) > 0:
        med_frame = np.nanmedian(cube_use, axis=0)
        finite_frame = med_frame[np.isfinite(med_frame)]
        if len(finite_frame) < 10:
            return {
                "verdict": "AMBIGUOUS",
                "reason": "Cubo TPF sin píxeles finitos suficientes para estimar fondo cielo.",
                "n_transits_used": 0,
            }
        bkg_thresh = float(np.nanpercentile(finite_frame, 20.0))
        bkg_mask = np.isfinite(med_frame) & (med_frame <= bkg_thresh)
        if int(np.sum(bkg_mask)) < 4:
            bkg_mask = np.isfinite(med_frame)
        bkg_ts = np.nanmedian(cube_use[:, bkg_mask], axis=1)
        bkg_med = float(np.nanmedian(bkg_ts))
        bkg_mad = float(np.nanmedian(np.abs(bkg_ts - bkg_med)) * 1.4826) + 1e-6
        keep = np.isfinite(t_use) & np.isfinite(bkg_ts) & (np.abs(bkg_ts - bkg_med) <= 5.0 * bkg_mad)
        if int(np.sum(keep)) < 30:
            keep = np.isfinite(t_use) & np.isfinite(bkg_ts)
        t_use = t_use[keep]
        cube_use = cube_use[keep] - bkg_ts[keep, None, None]

    if len(t_use) < 20:
        return {
            "verdict": "AMBIGUOUS",
            "reason": "Insuficientes cadencias válidas en el cubo TPF.",
            "n_transits_used": 0,
        }

    # Distancia temporal al centro del tránsito más cercano dentro de [-P/2, +P/2]
    dt = ((t_use - t0_btjd + 0.5 * period_days) % period_days) - 0.5 * period_days
    epochs = np.round((t_use - t0_btjd) / period_days).astype(int)
    unique_epochs = np.unique(epochs[np.abs(dt) <= 0.45 * duration_days])

    # Mínimos de cadencias por tránsito: conserva (5, 10) en modo SPOC clásico o adapta a cadencia FFI
    if use_robust_transit_median:
        dt_cad = float(np.median(np.diff(t_use))) if len(t_use) > 1 else 0.0023
        min_in = max(1, min(5, int(np.floor(0.45 * duration_days / max(dt_cad, 1e-4)))))
        min_side = max(1, min(4, int(np.floor(0.75 * duration_days / max(dt_cad, 1e-4)))))
        min_oot = max(3, min(10, int(np.floor(1.5 * duration_days / max(dt_cad, 1e-4)))))
    else:
        min_in, min_side, min_oot = 5, 5, 10

    # Construye imágenes de diferencia locales tránsito por tránsito (cancela derivas lentas)
    diff_list = []
    oot_list = []
    for ep in unique_epochs:
        m_ep = epochs == ep
        m_in = m_ep & (np.abs(dt) <= 0.45 * duration_days)
        if int(np.sum(m_in)) < min_in:
            continue
        if use_robust_transit_median:
            m_pre = m_ep & (dt <= -1.2 * duration_days) & (dt >= -3.5 * duration_days)
            m_post = m_ep & (dt >= 1.2 * duration_days) & (dt <= 3.5 * duration_days)
            if int(np.sum(m_pre)) >= min_side and int(np.sum(m_post)) >= min_side:
                # Promediar pre y post cancela derivas lineales por píxel (luz dispersada/rotación)
                im_oot = 0.5 * (np.nanmedian(cube_use[m_pre], axis=0) + np.nanmedian(cube_use[m_post], axis=0))
            else:
                m_oot = m_pre | m_post
                if int(np.sum(m_oot)) < min_oot:
                    continue
                im_oot = np.nanmedian(cube_use[m_oot], axis=0)
        else:
            m_oot = m_ep & (np.abs(dt) >= 1.2 * duration_days) & (np.abs(dt) <= 3.5 * duration_days)
            if int(np.sum(m_oot)) < min_oot:
                continue
            im_oot = np.nanmedian(cube_use[m_oot], axis=0)
        im_in = np.nanmedian(cube_use[m_in], axis=0)
        diff_list.append(im_oot - im_in)
        oot_list.append(im_oot)

    n_transits_used = len(diff_list)
    if n_transits_used < max(1, int(min_transits_required)):
        return {
            "verdict": "AMBIGUOUS",
            "reason": f"Insuficientes tránsitos válidos en TPF ({n_transits_used} < {min_transits_required}).",
            "n_transits_used": n_transits_used,
        }

    diff_stack = np.asarray(diff_list, dtype=float)
    oot_mean = np.nanmedian(oot_list, axis=0)
    # En modo FFI robusto usa mediana entre tránsitos para suprimir glitches de un solo tránsito
    diff_mean = np.nanmedian(diff_stack, axis=0) if use_robust_transit_median else np.nanmean(diff_stack, axis=0)

    # Estima el ruido por píxel directamente de la dispersión robusta (MAD) fuera de tránsito
    m_in_all = np.abs(dt) <= 0.45 * duration_days
    m_oot_all = (np.abs(dt) >= 1.2 * duration_days) & (np.abs(dt) <= 3.5 * duration_days)
    n_in_all = max(int(np.sum(m_in_all)), 1)
    n_oot_all = max(int(np.sum(m_oot_all)), 1)
    oot_med_cube = np.nanmedian(cube_use[m_oot_all], axis=0)
    pix_sigma = np.nanmedian(np.abs(cube_use[m_oot_all] - oot_med_cube), axis=0) * 1.4826 + 1e-6
    oot_err = pix_sigma * np.sqrt(1.0 / n_in_all + 1.0 / n_oot_all)

    # En modo FFI robusto agrega el error empírico entre tránsitos (elimina estrellas variables no periódicas)
    if use_robust_transit_median and n_transits_used >= 3:
        tr_mad = np.nanmedian(np.abs(diff_stack - diff_mean[None, :, :]), axis=0) * 1.4826
        tr_err = 1.2533 * tr_mad / np.sqrt(n_transits_used)
        diff_err = np.maximum(oot_err, tr_err)
    else:
        diff_err = oot_err
    snr_map = diff_mean / np.maximum(diff_err, 1e-6)

    # Localiza el píxel pico de la caída de flujo (opcionalmente acotado al radio físico de contaminación)
    tgt_star = next((s for s in star_pixel_positions if s.get("is_target", False)), None)
    if max_search_radius_px is not None and tgt_star is not None:
        rr_all, cc_all = np.mgrid[0:nrows, 0:ncols]
        dist_px = np.hypot(cc_all - float(tgt_star["col"]), rr_all - float(tgt_star["row"]))
        valid_search = (dist_px <= float(max_search_radius_px)) & np.isfinite(snr_map)
        if not np.any(valid_search):
            return {
                "verdict": "AMBIGUOUS",
                "reason": "Sin píxeles válidos dentro del radio físico de búsqueda alrededor del blanco.",
                "n_transits_used": n_transits_used,
            }
        masked_snr = np.where(valid_search, snr_map, -1e9)
        peak_flat = int(np.argmax(masked_snr))
    else:
        peak_flat = int(np.nanargmax(snr_map))
    peak_row, peak_col = divmod(peak_flat, ncols)
    peak_snr = float(snr_map[peak_row, peak_col])
    peak_in_ap = bool(aperture_mask[peak_row, peak_col])
    ap_max_snr = float(np.nanmax(snr_map[aperture_mask])) if np.any(aperture_mask) else 0.0

    # Centroide ponderado por flujo positivo en ventana 3×3 + propagación formal de incertidumbre:
    # sigma_c = (1 / sum(w)) * sqrt(sum((c_i - cent_c)^2 * sigma_diff_i^2))
    r0, r1 = max(0, peak_row - 1), min(nrows, peak_row + 2)
    c0, c1 = max(0, peak_col - 1), min(ncols, peak_col + 2)
    sub_diff = np.clip(diff_mean[r0:r1, c0:c1], 0.0, None)
    sub_err = diff_err[r0:r1, c0:c1]
    rr, cc = np.mgrid[r0:r1, c0:c1]
    w_sum = float(np.sum(sub_diff))

    if w_sum > 0:
        cent_row = float(np.sum(rr * sub_diff) / w_sum)
        cent_col = float(np.sum(cc * sub_diff) / w_sum)
        # Propagación gaussiana de errores de flujo por píxel sobre el centroide de momento
        var_row = float(np.sum(((rr - cent_row) ** 2) * (sub_err ** 2)) / (w_sum ** 2))
        var_col = float(np.sum(((cc - cent_col) ** 2) * (sub_err ** 2)) / (w_sum ** 2))
        # Piso sistemático astrométrico conservador de 0.05 píxeles (~1.05") propio de TESS
        sigma_row = float(np.sqrt(var_row + 0.05 ** 2))
        sigma_col = float(np.sqrt(var_col + 0.05 ** 2))
    else:
        cent_row, cent_col = float(peak_row), float(peak_col)
        sigma_row, sigma_col = 0.5, 0.5

    sigma_radial_px = float(np.hypot(sigma_col, sigma_row) / np.sqrt(2.0))
    sigma_radial_as = sigma_radial_px * pixel_scale_arcsec

    # Coordenadas celestes del centroide (si se dispone de WCS válido) para cruce multisectorial
    cent_ra: Optional[float] = None
    cent_dec: Optional[float] = None
    if wcs is not None:
        try:
            cent_sky = wcs.pixel_to_world(cent_col, cent_row)
            cent_ra = round(float(cent_sky.ra.deg), 6)
            cent_dec = round(float(cent_sky.dec.deg), 6)
        except Exception:
            cent_ra, cent_dec = None, None

    # Comparación observado vs. esperado (en píxeles, arcsec y sigma) para blanco y cada vecina
    comparisons = []
    target_comp = None
    closest_neighbor = None
    for st in star_pixel_positions:
        dcol = cent_col - float(st["col"])
        drow = cent_row - float(st["row"])
        off_px = float(np.hypot(dcol, drow))
        off_as = off_px * pixel_scale_arcsec
        off_sig = float(off_px / max(sigma_radial_px, 1e-6))
        entry = {
            "source_id": str(st.get("source_id", "")),
            "is_target": bool(st.get("is_target", False)),
            "g_mag": st.get("g_mag"),
            "sep_from_target_arcsec": st.get("sep_from_target_arcsec", st.get("sep_arcsec")),
            "expected_col": round(float(st["col"]), 3),
            "expected_row": round(float(st["row"]), 3),
            "offset_px": round(off_px, 3),
            "offset_arcsec": round(off_as, 2),
            "offset_sigma": round(off_sig, 2),
        }
        comparisons.append(entry)
        if entry["is_target"]:
            target_comp = entry
        else:
            if closest_neighbor is None or entry["offset_arcsec"] < closest_neighbor["offset_arcsec"]:
                closest_neighbor = entry

    comparisons.sort(key=lambda x: x["offset_arcsec"])

    # Regla de decisión tri-estado (PASS / FAIL / AMBIGUOUS)
    tgt_as = target_comp["offset_arcsec"] if target_comp else 999.0
    tgt_sig = target_comp["offset_sigma"] if target_comp else 999.0
    nb_closer = (
        closest_neighbor is not None
        and closest_neighbor["offset_arcsec"] < tgt_as * 0.65
        and closest_neighbor["offset_arcsec"] < ambig_as
    )

    if (not peak_in_ap) or (tgt_as > ambig_as) or nb_closer:
        verdict = "FAIL"
        culprit_txt = (
            f"centroide coincide con vecina {closest_neighbor['source_id']} a {closest_neighbor['offset_arcsec']:.1f}\""
            if closest_neighbor and closest_neighbor["offset_arcsec"] < tgt_as
            else "señal desplazada fuera del blanco"
        )
        reason = (
            f"Contaminación fuera de blanco (NEB): pico SNR={peak_snr:.1f}σ en apertura={peak_in_ap}, "
            f"offset vs blanco={tgt_as:.1f}\" ({tgt_sig:.1f}σ); {culprit_txt}."
        )
    elif tgt_as <= max_on_target_as and tgt_sig <= max_on_target_sig:
        verdict = "PASS"
        reason = (
            f"Señal consistente con el blanco (on-target): pico SNR={peak_snr:.1f}σ dentro de apertura SPOC, "
            f"offset={tgt_as:.1f}\" ± {sigma_radial_as:.1f}\" ({tgt_sig:.1f}σ <= {max_on_target_sig}σ)."
        )
    else:
        verdict = "AMBIGUOUS"
        reason = (
            f"Resultado ambiguo en centroide TPF: offset vs blanco={tgt_as:.1f}\" ± {sigma_radial_as:.1f}\" "
            f"({tgt_sig:.1f}σ); requiere fotometría terrestre de mayor resolución angular."
        )

    # Profundidad cruda dentro de la apertura SPOC para cruzarla con la tabla de dilución
    ap_oot = float(np.nansum(oot_mean[aperture_mask]))
    ap_diff = float(np.nansum(diff_mean[aperture_mask]))
    ap_depth_ppm = float(ap_diff / max(ap_oot, 1e-6) * 1e6)

    return {
        "verdict": verdict,
        "reason": reason,
        "n_transits_used": n_transits_used,
        "peak_col": int(peak_col),
        "peak_row": int(peak_row),
        "peak_snr": round(peak_snr, 2),
        "ap_max_snr": round(ap_max_snr, 2),
        "peak_inside_spoc_aperture": peak_in_ap,
        "diff_centroid_col": round(cent_col, 3),
        "diff_centroid_row": round(cent_row, 3),
        "diff_centroid_ra": cent_ra,
        "diff_centroid_dec": cent_dec,
        "centroid_sigma_col_px": round(sigma_col, 3),
        "centroid_sigma_row_px": round(sigma_row, 3),
        "centroid_sigma_arcsec": round(sigma_radial_as, 2),
        "spoc_aperture_depth_ppm": round(ap_depth_ppm, 1),
        "target_offset_arcsec": tgt_as,
        "target_offset_sigma": tgt_sig,
        "closest_neighbor": closest_neighbor,
        "star_comparisons": comparisons,
    }


# Step: Aggregate per-sector TPF centroid measurements into the v3.6 pre-TRICERATOPS gate.
# Why: Requires an anchor sector with >=18 arcsec offset, >=5 sigma significance, peak >=5 sigma,
# and a capable Gaia neighbor, plus multi-sector sky agreement when multiple sectors exist;
# any strong on-target sector blocks FP rejection (fail-closed protection for real planets).
def evaluate_tpf_pre_gate_from_sector_results(
    sector_results: Sequence[Dict[str, Any]],
    dilution_audit: Optional[Dict[str, Any]] = None,
    config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Evalúa la compuerta TPF previa a TRICERATOPS (Astro-Hunt v3.6) a partir de los
    resultados de `evaluate_tpf_cube_contamination` en uno o más sectores del blanco,
    emitiendo el detalle auditable completo sector por sector (`per_sector_audit`,
    `n_clear_fp`, `n_on_target_strong`, `block_reason`).

    Regla física (umbrales congelados de `config.yaml`: offset >= 18.0", sigma >= 5.0):
      Un sector apoya un falso positivo claro fuera del blanco (`clear_fp`) cuando:
        1. La imagen diferencia detecta realmente el tránsito (`n_transits_used >= min_tr`,
           `peak_snr >= min_sig`).
        2. El centroide de la imagen diferencia está desplazado `>= 18.0"` y `>= 5.0σ`.
        3. NO es una columna saturada dentro de la apertura SPOC del propio blanco:
           el pico cae fuera de la apertura SPOC (`not peak_inside_spoc_aperture`) O
           coincide con una vecina Gaia físicamente capaz de explicar la profundidad.
        4. Verificación física contra ruido de cielo vacío:
           (a) El centroide coincide con una vecina Gaia (`nb_offset <= 18.0"` y
               `nb_offset < 0.65 * target_offset_arcsec`) capaz de explicar la profundidad
               observada según la tabla de dilución del sector (o global si no hay por sector), O
           (b) Respaldo multisectorial sin Gaia: al menos 1 sector ancla cumple los umbrales
               congelados (`off >= 18.0"`, `off_sig >= 5.0`, `pk >= 5.0`, `not in_ap`) y al menos
               otro sector independiente confirma en la misma posición celeste (`<= 21.0"`)
               fuera de apertura con `off >= 18.0"`, `pk >= confirm_min_pk` y `off_sig >= confirm_min_sig`
               (en v3.5 ambos exigían `5.0`; en v3.6 el umbral del sector confirmador es
               configurable y se preregistra explícitamente tras medirse en calibración ampliada).
      Protección multisectorial: la compuerta solo dispara `triggered_fp=True` si el número
      de sectores `clear_fp` supera estrictamente al número de sectores con detección sólida
      en el blanco (`peak_snr >= 5.0`, `peak_inside_spoc_aperture=True`, `offset <= 10.5"`).
    """
    cfg = config or load_config()
    pg_cfg = cfg.get("pre_triceratops_gates", {})
    tpf_cfg = cfg.get("tpf_contamination", {})

    min_off = float(pg_cfg.get("tpf_clear_fp_min_offset_arcsec", 18.0))
    min_sig = float(pg_cfg.get("tpf_clear_fp_min_sigma", 5.0))
    nb_max_as = float(pg_cfg.get("tpf_neighbor_match_max_arcsec", 18.0))
    nb_ratio = float(pg_cfg.get("tpf_neighbor_closer_ratio", 0.65))
    sky_agree_as = float(pg_cfg.get("tpf_multisector_sky_agree_arcsec", 21.0))
    confirm_min_sig = float(pg_cfg.get("tpf_multisector_confirm_min_sigma", min_sig))
    confirm_min_pk = float(pg_cfg.get("tpf_multisector_confirm_min_peak_snr", min_sig))
    max_on_tgt_as = float(tpf_cfg.get("max_on_target_offset_arcsec", 10.5))

    global_capable_ids = set(str(x) for x in (dilution_audit or {}).get("capable_neighbor_ids", []))
    global_dil_map = {
        str(x.get("source_id", "")): x
        for x in ((dilution_audit or {}).get("neighbors_dilution") or [])
    }
    has_global_dilution = dilution_audit is not None and isinstance(dilution_audit.get("neighbors_dilution"), list)

    def _sector_dilution_context(sec_dict: Dict[str, Any]) -> Tuple[bool, set[str], Dict[str, Dict[str, Any]]]:
        """Obtiene el mapa de dilución específico del sector si existe; si no, usa el global."""
        sec_dil = sec_dict.get("sector_dilution_audit")
        if isinstance(sec_dil, dict) and isinstance(sec_dil.get("neighbors_dilution"), list):
            c_ids = set(str(x) for x in sec_dil.get("capable_neighbor_ids", []))
            d_map = {str(x.get("source_id", "")): x for x in sec_dil.get("neighbors_dilution", [])}
            return True, c_ids, d_map
        return has_global_dilution, global_capable_ids, global_dil_map

    evaluated_secs = [s for s in sector_results if s.get("n_transits_used", 0) > 0 and s.get("target_offset_arcsec") is not None]
    if not evaluated_secs:
        unusable_audit = []
        reasons = []
        for s in sector_results:
            rsn = str(s.get("reason", "unavailable"))
            if rsn:
                reasons.append(rsn)
            unusable_audit.append({
                "sector": int(s.get("sector", 0)) if s.get("sector") is not None else None,
                "usable": False,
                "n_transits_used": int(s.get("n_transits_used", 0) or 0),
                "reason": rsn,
                "sector_classification": "unusable",
                "classification_reason": rsn,
            })
        detail = f"no_usable_tpf ({'; '.join(reasons[:2])})" if reasons else "no_usable_tpf"
        return {
            "evaluated": False,
            "triggered_fp": False,
            "triggered_review": False,
            "offset_arcsec": None,
            "sigma": None,
            "peak_snr": None,
            "sector_used": None,
            "sectors_evaluated": [],
            "contaminant_gaia_id": "",
            "n_clear_fp": 0,
            "n_on_target_strong": 0,
            "block_reason": "no_usable_tpf",
            "per_sector_audit": unusable_audit,
            "detail": detail,
        }

    gaia_clear_fp_secs: List[Tuple[Dict[str, Any], str]] = []
    off_ap_anchor_secs: List[Dict[str, Any]] = []
    off_ap_confirm_pool: List[Dict[str, Any]] = []
    on_target_strong_secs: List[Dict[str, Any]] = []
    # Registro intermedio para construir `per_sector_audit` con clasificaciones finales
    sec_meta_by_id: Dict[int, Dict[str, Any]] = {}

    for idx_s, s in enumerate(sector_results):
        sec_num = int(s.get("sector", idx_s + 1)) if s.get("sector") is not None else (idx_s + 1)
        if not (s.get("n_transits_used", 0) > 0 and s.get("target_offset_arcsec") is not None):
            rsn = str(s.get("reason", "unavailable"))
            sec_meta_by_id[idx_s] = {
                "sector": sec_num,
                "usable": False,
                "n_transits_used": int(s.get("n_transits_used", 0) or 0),
                "reason": rsn,
                "sector_classification": "unusable",
                "classification_reason": rsn,
            }
            continue

        off_as = float(s["target_offset_arcsec"])
        off_sig = float(s["target_offset_sigma"])
        pk_snr = float(s.get("peak_snr", 0.0))
        in_ap = bool(s.get("peak_inside_spoc_aperture", False))
        nb = s.get("closest_neighbor")

        has_dil, cap_ids, dil_map = _sector_dilution_context(s)
        nb_id = str(nb.get("source_id", "")) if nb is not None else ""
        nb_off = float(nb["offset_arcsec"]) if (nb is not None and nb.get("offset_arcsec") is not None) else None
        nb_sep_tgt = nb.get("sep_from_target_arcsec") if nb is not None else None
        nb_g = nb.get("g_mag") if nb is not None else None
        nb_dil = dil_map.get(nb_id, {}) if nb_id else {}
        nb_capable: Optional[bool] = (nb_id in cap_ids) if (has_dil and nb_id) else (True if (not has_dil and nb_id) else None)

        matched_culprit_id = ""
        is_closer_nb = False
        if nb_id and nb_off is not None:
            is_closer_nb = (nb_off <= nb_max_as) and (nb_off < nb_ratio * off_as)
            if is_closer_nb and (nb_capable is True):
                matched_culprit_id = nb_id

        # Clasificación preliminar del sector (antes de resolver clusters multisectoriales)
        sec_class = "none"
        sec_reason = ""
        is_on_target = pk_snr >= min_sig and in_ap and off_as <= max_on_tgt_as and not matched_culprit_id
        if is_on_target:
            on_target_strong_secs.append(s)
            sec_class = "on_target_strong"
            sec_reason = f"fuerte sobre el blanco (pk={pk_snr:.1f}σ, in_ap=True, off={off_as:.1f}\" <= {max_on_tgt_as:.1f}\")"

        if pk_snr >= min_sig and off_as >= min_off and off_sig >= min_sig:
            if matched_culprit_id:
                gaia_clear_fp_secs.append((s, matched_culprit_id))
                sec_class = "clear_fp_gaia"
                sec_reason = (
                    f"centroide desplazado {off_as:.1f}\" ({off_sig:.1f}σ, pk={pk_snr:.1f}σ) coincide con "
                    f"Gaia DR3 {matched_culprit_id} a {nb_off:.1f}\" (capaz de explicar profundidad)"
                )
            elif not in_ap:
                off_ap_anchor_secs.append(s)
                off_ap_confirm_pool.append(s)
                sec_class = "off_aperture_candidate"
                if nb_id and is_closer_nb and nb_capable is False:
                    sec_reason = (
                        f"pico fuera de apertura ({off_as:.1f}\", {off_sig:.1f}σ, pk={pk_snr:.1f}σ); "
                        f"vecina Gaia {nb_id} a {nb_off:.1f}\" marcada no capaz en dilución "
                        f"(max100={nb_dil.get('max_depth_100_ppm')} ppm); pendiente de concordancia multisectorial"
                    )
                else:
                    sec_reason = (
                        f"pico fuera de apertura ({off_as:.1f}\", {off_sig:.1f}σ, pk={pk_snr:.1f}σ) sin vecina "
                        f"Gaia capaz coincidente; pendiente de concordancia multisectorial"
                    )
            else:
                if nb_id and is_closer_nb and nb_capable is False:
                    sec_reason = (
                        f"pico dentro de apertura SPOC (off={off_as:.1f}\", {off_sig:.1f}σ, pk={pk_snr:.1f}σ) "
                        f"y vecina Gaia {nb_id} a {nb_off:.1f}\" no capaz en dilución "
                        f"(max100={nb_dil.get('max_depth_100_ppm')} ppm)"
                    )
                else:
                    sec_reason = (
                        f"pico dentro de apertura SPOC (off={off_as:.1f}\", {off_sig:.1f}σ, pk={pk_snr:.1f}σ) "
                        f"sin vecina Gaia capaz coincidente (protección contra saturación)"
                    )
        else:
            # Sector elegible como confirmador secundario en cluster multisectorial si cumple confirm_min_*
            if (not in_ap) and (not matched_culprit_id) and off_as >= min_off and pk_snr >= confirm_min_pk and off_sig >= confirm_min_sig:
                off_ap_confirm_pool.append(s)
            if not sec_reason:
                fail_parts = []
                if pk_snr < min_sig:
                    fail_parts.append(f"peak_snr={pk_snr:.2f} < {min_sig:.1f}")
                if off_as < min_off:
                    fail_parts.append(f"offset={off_as:.1f}\" < {min_off:.1f}\"")
                if off_sig < min_sig:
                    fail_parts.append(f"offset_sigma={off_sig:.2f} < {min_sig:.1f}")
                sec_reason = "no alcanza umbrales de sector desplazado (" + ", ".join(fail_parts) + ")"

        sec_meta_by_id[idx_s] = {
            "sector": sec_num,
            "usable": True,
            "n_transits_used": int(s.get("n_transits_used", 0)),
            "target_offset_arcsec": round(off_as, 2),
            "target_offset_sigma": round(off_sig, 2),
            "peak_snr": round(pk_snr, 2),
            "peak_inside_spoc_aperture": in_ap,
            "diff_centroid_ra": s.get("diff_centroid_ra"),
            "diff_centroid_dec": s.get("diff_centroid_dec"),
            "closest_gaia_id": nb_id,
            "closest_gaia_offset_arcsec": round(nb_off, 2) if nb_off is not None else None,
            "closest_gaia_sep_from_target_arcsec": round(float(nb_sep_tgt), 2) if nb_sep_tgt is not None else None,
            "closest_gaia_g_mag": round(float(nb_g), 2) if nb_g is not None else None,
            "closest_gaia_rp_mag": nb_dil.get("rp_mag"),
            "closest_gaia_aperture_edge_arcsec": nb_dil.get("aperture_edge_arcsec"),
            "closest_gaia_max_depth_100_ppm": nb_dil.get("max_depth_100_ppm"),
            "closest_gaia_capable": nb_capable,
            "sector_classification": sec_class,
            "classification_reason": sec_reason,
            "_raw_ref": s,
        }

    # Respaldo multisectorial sin Gaia: requiere al menos 1 sector ANCLA (umbrales congelados 18"/5σ/pk>=5σ)
    # confirmado por >= 1 otro sector independiente fuera de apertura en la misma posición celeste (<= 21")
    sky_consistent_secs: List[Dict[str, Any]] = []
    if len(off_ap_anchor_secs) >= 1 and len(off_ap_confirm_pool) >= 2:
        for si in off_ap_anchor_secs:
            if si.get("diff_centroid_ra") is None or si.get("diff_centroid_dec") is None:
                continue
            cluster = [si]
            si_sec = int(si.get("sector", -1))
            for sj in off_ap_confirm_pool:
                if sj is si or int(sj.get("sector", -2)) == si_sec:
                    continue
                if sj.get("diff_centroid_ra") is None or sj.get("diff_centroid_dec") is None:
                    continue
                if sky_sep_arcsec(si["diff_centroid_ra"], si["diff_centroid_dec"], sj["diff_centroid_ra"], sj["diff_centroid_dec"]) <= sky_agree_as:
                    cluster.append(sj)
            if len(cluster) >= 2 and len(cluster) > len(sky_consistent_secs):
                sky_consistent_secs = cluster

    # Combina sectores confirmados (por vecina Gaia o por concordancia celeste multisectorial)
    confirmed_entries: List[Tuple[Dict[str, Any], str]] = list(gaia_clear_fp_secs)
    seen_sec_nums = {int(s.get("sector", -1)) for s, _ in confirmed_entries}
    sky_sec_nums = {int(s.get("sector", -1)) for s in sky_consistent_secs}
    for s in sky_consistent_secs:
        snum = int(s.get("sector", -1))
        if snum not in seen_sec_nums:
            # Si hay una vecina Gaia coincidente cerca del centroide (aunque sin etiqueta de dilución), la registra solo como info
            confirmed_entries.append((s, ""))
            seen_sec_nums.add(snum)

    # Actualiza la clasificación final de cada sector en `per_sector_audit`
    per_sector_audit: List[Dict[str, Any]] = []
    for idx_s in range(len(sector_results)):
        rec = dict(sec_meta_by_id[idx_s])
        raw_ref = rec.pop("_raw_ref", None)
        if rec.get("usable") and raw_ref is not None:
            snum = int(raw_ref.get("sector", rec["sector"]))
            if rec["sector_classification"] != "clear_fp_gaia" and snum in sky_sec_nums:
                is_anchor = any(raw_ref is a for a in off_ap_anchor_secs)
                rec["sector_classification"] = "clear_fp_off_aperture" if is_anchor else "clear_fp_multisector_confirm"
                rec["classification_reason"] = (
                    f"confirmado por concordancia celeste multisectorial (<= {sky_agree_as:.1f}\") "
                    f"fuera de apertura ({rec['target_offset_arcsec']:.1f}\", {rec['target_offset_sigma']:.1f}σ, pk={rec['peak_snr']:.1f}σ)"
                )
            elif rec["sector_classification"] == "off_aperture_candidate":
                rec["sector_classification"] = "none"
                if len(off_ap_confirm_pool) < 2:
                    rec["classification_reason"] += "; bloqueado: sin segundo sector confirmador fuera de apertura"
                else:
                    rec["classification_reason"] += f"; bloqueado: separación celeste entre sectores > {sky_agree_as:.1f}\""
        per_sector_audit.append(rec)

    n_clear_fp = len(confirmed_entries)
    n_on_tgt = len(on_target_strong_secs)
    secs_eval_nums = [int(s.get("sector", 0)) for s in evaluated_secs]

    if n_clear_fp > 0 and n_clear_fp > n_on_tgt:
        # Elige el sector confirmado ancla de mayor SNR pico para el registro principal del CSV
        anchor_candidates = [
            pair for pair in confirmed_entries
            if float(pair[0].get("target_offset_sigma", 0.0)) >= min_sig and float(pair[0].get("peak_snr", 0.0)) >= min_sig
        ] or confirmed_entries
        best_s, best_culprit = max(anchor_candidates, key=lambda pair: float(pair[0].get("peak_snr", 0.0)))
        culprit_label = f"Gaia DR3 {best_culprit}" if best_culprit else "fuente fuera de apertura (concordancia multisectorial)"
        return {
            "evaluated": True,
            "triggered_fp": True,
            "triggered_review": False,
            "offset_arcsec": round(float(best_s["target_offset_arcsec"]), 2),
            "sigma": round(float(best_s["target_offset_sigma"]), 2),
            "peak_snr": round(float(best_s["peak_snr"]), 2),
            "sector_used": int(best_s.get("sector", 0)),
            "sectors_evaluated": secs_eval_nums,
            "contaminant_gaia_id": best_culprit,
            "n_clear_fp": n_clear_fp,
            "n_on_target_strong": n_on_tgt,
            "block_reason": "",
            "per_sector_audit": per_sector_audit,
            "detail": (
                f"TPF centroide/diferencia desplazado {best_s['target_offset_arcsec']:.1f}\" "
                f"({best_s['target_offset_sigma']:.1f}σ, pk={best_s['peak_snr']:.1f}σ, S{best_s.get('sector', 0)}, "
                f"{n_clear_fp}/{len(evaluated_secs)} sec) hacia {culprit_label}"
            ),
        }

    # Determina el motivo exacto que impidió disparar la compuerta TPF (para auditoría en CSV)
    if n_clear_fp > 0 and n_clear_fp <= n_on_tgt:
        block_reason = f"on_target_guard(clear_fp={n_clear_fp}<=on_target={n_on_tgt})"
    elif not any(float(s.get("peak_snr", 0.0)) >= min_sig for s in evaluated_secs):
        max_pk = max(float(s.get("peak_snr", 0.0)) for s in evaluated_secs)
        block_reason = f"no_sector_peak_snr_ge_{min_sig:.1f}(max={max_pk:.2f})"
    elif not any(float(s.get("target_offset_arcsec", 0.0)) >= min_off and float(s.get("target_offset_sigma", 0.0)) >= min_sig and float(s.get("peak_snr", 0.0)) >= min_sig for s in evaluated_secs):
        block_reason = "no_sector_cleared_offset_and_sigma_thresholds"
    elif len(off_ap_anchor_secs) >= 1:
        if len(off_ap_confirm_pool) < 2:
            block_reason = "single_off_aperture_sector_no_capable_gaia_or_second_sector"
        else:
            block_reason = f"multisector_sky_disagreement_gt_{sky_agree_as:.1f}arcsec"
    else:
        block_reason = "displaced_peak_inside_aperture_without_capable_gaia"

    # No dispara veto FP: reporta el sector representativo de mayor SNR pico para trazabilidad completa en CSV
    rep_s = max(evaluated_secs, key=lambda s: float(s.get("peak_snr", -1e9)))
    nb_rep = rep_s.get("closest_neighbor")
    rep_nb_id = ""
    if nb_rep and nb_rep.get("offset_arcsec") is not None and float(nb_rep["offset_arcsec"]) <= nb_max_as:
        rep_nb_id = str(nb_rep.get("source_id", ""))

    return {
        "evaluated": True,
        "triggered_fp": False,
        "triggered_review": False,
        "offset_arcsec": round(float(rep_s["target_offset_arcsec"]), 2),
        "sigma": round(float(rep_s["target_offset_sigma"]), 2),
        "peak_snr": round(float(rep_s["peak_snr"]), 2),
        "sector_used": int(rep_s.get("sector", 0)),
        "sectors_evaluated": secs_eval_nums,
        "contaminant_gaia_id": rep_nb_id,
        "n_clear_fp": n_clear_fp,
        "n_on_target_strong": n_on_tgt,
        "block_reason": block_reason,
        "per_sector_audit": per_sector_audit,
        "detail": (
            f"TPF evaluado ({len(evaluated_secs)} sec, mejor S{rep_s.get('sector', 0)}: "
            f"off={rep_s['target_offset_arcsec']:.1f}\", {rep_s['target_offset_sigma']:.1f}σ, "
            f"pk={rep_s['peak_snr']:.1f}σ, in_ap={rep_s.get('peak_inside_spoc_aperture')}); sin NEB claro [{block_reason}]"
        ),
    }


def _extract_spoc_aperture_ccd_pixels(fits_path: Optional[str | Path]) -> Optional[np.ndarray]:
    """Extrae píxeles (col_ccd, row_ccd) de la apertura óptima SPOC (HDU 2, bit 1) para proyectarla sobre TessCut."""
    if fits_path is None:
        return None
    p = Path(fits_path)
    if not p.exists():
        return None
    try:
        with fits.open(p) as hdul:
            if len(hdul) < 3 or hdul[2].data is None:
                return None
            ap_data = np.asarray(hdul[2].data, dtype=int)
            hdr2 = hdul[2].header
            crval1p = int(hdr2.get("CRVAL1P", 0))
            crval2p = int(hdr2.get("CRVAL2P", 0))
            rows, cols = np.where((ap_data & 2) > 0)
            if len(rows) == 0:
                return None
            return np.column_stack([cols + crval1p, rows + crval2p]).astype(int)
    except Exception:
        return None


# Step: Download 11x11 TessCut cutouts for the target's SPOC sectors and run TPF vetting.
# Why: Allows the generalized TPF pre-gate to run uniformly on every candidate without
# requiring pre-downloaded local _tp.fits files, logging full per-sector audit details.
def audit_tesscut_multisector_tpf(
    tic_id: str | int,
    ra: float,
    dec: float,
    sectors: Sequence[int],
    period_days: float,
    t0_btjd: float,
    duration_days: float,
    observed_depth_ppm: float,
    fits_by_sector: Optional[Dict[int, Path]] = None,
    tmag_fallback: float = 12.0,
    config: Optional[Dict[str, Any]] = None,
    gaia_stars: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """
    Compuerta TPF generalizada de Astro-Hunt v3.5 para TODOS los blancos:
      1. Usa los sectores ya elegidos por el pipeline con tope `max_triceratops_sectors` (6).
      2. Descarga recortes FFI 11×11 vía `astroquery.mast.Tesscut.download_cutouts` en un
         directorio temporal dentro del workspace (`data/tmp_tesscut/`) con limpieza inmediata.
      3. Proyecta la apertura SPOC real HDU 2 de cada sector al recorte TessCut vía `1CRV4P/2CRV4P`.
      4. Reutiliza `fetch_gaia_neighbors`, `compute_dilution_table` y `evaluate_tpf_cube_contamination`
         (con sustracción de fondo cielo y mediana robusta por tránsito).
      5. Si no hay TPF disponible o falla la descarga/medición, NO decide a ciegas: devuelve
         `evaluated=False, triggered_fp=False` con el motivo exacto para continuar el flujo normal.
    """
    cfg = config or load_config()
    pg_cfg = cfg.get("pre_triceratops_gates", {})
    tpf_cfg = cfg.get("tpf_contamination", {})
    tri_cfg = cfg.get("triceratops", {})

    if not bool(pg_cfg.get("tpf_centroid_veto_enabled", True)):
        return {
            "evaluated": False,
            "triggered_fp": False,
            "triggered_review": False,
            "offset_arcsec": None,
            "sigma": None,
            "peak_snr": None,
            "sector_used": None,
            "sectors_evaluated": [],
            "contaminant_gaia_id": "",
            "n_clear_fp": 0,
            "n_on_target_strong": 0,
            "block_reason": "disabled",
            "per_sector_audit": [],
            "detail": "disabled",
            "per_sector": [],
        }

    if not np.isfinite(ra) or not np.isfinite(dec) or (ra == 0.0 and dec == 0.0):
        return {
            "evaluated": False,
            "triggered_fp": False,
            "triggered_review": False,
            "offset_arcsec": None,
            "sigma": None,
            "peak_snr": None,
            "sector_used": None,
            "sectors_evaluated": [],
            "contaminant_gaia_id": "",
            "n_clear_fp": 0,
            "n_on_target_strong": 0,
            "block_reason": "invalid_coordinates",
            "per_sector_audit": [],
            "detail": "invalid_coordinates",
            "per_sector": [],
        }

    # Aplica el mismo tope y espaciado de sectores que TRICERATOPS (`max_triceratops_sectors: 6`)
    unique_secs = sorted(set(int(s) for s in sectors if int(s) > 0))
    max_sec = int(tri_cfg.get("max_triceratops_sectors", 6))
    if len(unique_secs) > max_sec:
        idxs = np.linspace(0, len(unique_secs) - 1, max_sec).round().astype(int)
        unique_secs = [unique_secs[int(i)] for i in sorted(set(idxs))]

    if not unique_secs:
        return {
            "evaluated": False,
            "triggered_fp": False,
            "triggered_review": False,
            "offset_arcsec": None,
            "sigma": None,
            "peak_snr": None,
            "sector_used": None,
            "sectors_evaluated": [],
            "contaminant_gaia_id": "",
            "n_clear_fp": 0,
            "n_on_target_strong": 0,
            "block_reason": "no_sectors_available",
            "per_sector_audit": [],
            "detail": "no_sectors_available",
            "per_sector": [],
        }

    cutout_size = int(pg_cfg.get("tpf_cutout_size_pixels", 11))
    max_rad_px = float(pg_cfg.get("tpf_max_search_radius_px", 4.2))
    min_tr_sec = int(pg_cfg.get("tpf_min_transits_per_sector", 2))
    pix_scale = float(tpf_cfg.get("tess_pixel_scale_arcsec", 21.0))
    psf_sig_as = float(tpf_cfg.get("psf_sigma_arcsec", 16.5))
    eb_max_frac = float(tpf_cfg.get("eb_max_eclipse_frac", 0.50))
    use_ap_psf = bool(pg_cfg.get("tpf_use_aperture_psf_dilution", False))
    gaia_cone = float(pg_cfg.get("tpf_gaia_cone_arcsec", tpf_cfg.get("gaia_cone_arcsec", 75.0)))

    # Consulta Gaia DR3 una sola vez por blanco (con respaldo silencioso si TAP no responde)
    gaia_queried_ok = False
    if gaia_stars is not None:
        stars = list(gaia_stars)
        gaia_queried_ok = len(stars) > 0
    else:
        try:
            stars = fetch_gaia_neighbors(
                ra, dec, radius_arcsec=gaia_cone, timeout=25
            )
            gaia_queried_ok = len(stars) > 0
        except Exception:
            stars = []

    if not stars:
        stars = [{
            "source_id": f"TIC_{str(tic_id).replace('TIC', '').strip()}",
            "is_target": True,
            "ra": float(ra),
            "dec": float(dec),
            "g_mag": float(tmag_fallback if np.isfinite(tmag_fallback) else 12.0),
            "rp_mag": None,
            "sep_from_target_arcsec": 0.0,
        }]

    # Calcula tabla de dilución global de respaldo (aproximación radial clásica) si se recuperó catálogo Gaia
    target_g = float(stars[0].get("g_mag", tmag_fallback))
    target_rp = stars[0].get("rp_mag")
    dilution: Optional[Dict[str, Any]] = None
    if gaia_queried_ok:
        dilution = compute_dilution_table(
            target_g_mag=target_g,
            neighbors=stars,
            observed_depth_ppm=float(observed_depth_ppm),
            psf_sigma_arcsec=psf_sig_as,
            eb_max_eclipse_frac=eb_max_frac,
            target_rp_mag=target_rp,
            use_aperture_psf=False,
        )

    from astroquery.mast import Tesscut

    coord = SkyCoord(float(ra), float(dec), unit="deg")
    tmp_root = BASE_DIR / "data" / "tmp_tesscut"
    tmp_root.mkdir(parents=True, exist_ok=True)
    tic_clean = str(tic_id).replace("TIC", "").strip()

    per_sector_results: List[Dict[str, Any]] = []
    for sec_num in unique_secs:
        try:
            with tempfile.TemporaryDirectory(prefix=f"tpf_{tic_clean}_S{sec_num}_", dir=str(tmp_root)) as tmpd:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    tbl = Tesscut.download_cutouts(
                        coordinates=coord,
                        size=cutout_size,
                        sector=int(sec_num),
                        path=tmpd,
                    )
                if tbl is None or len(tbl) == 0:
                    per_sector_results.append({"sector": int(sec_num), "n_transits_used": 0, "reason": "empty_tesscut"})
                    continue
                fpath = str(tbl["Local Path"][0])
                with fits.open(fpath, memmap=False) as hdul:
                    dat = hdul[1].data
                    hdr1 = hdul[1].header
                    wcs = WCS(hdul[2].header)
                    t_arr = np.asarray(dat["TIME"], dtype=float)
                    q_arr = np.asarray(dat["QUALITY"], dtype=int)
                    cube = np.asarray(dat["FLUX"], dtype=float)
                    crv1 = hdr1.get("1CRV4P", hdr1.get("CRVAL1P"))
                    crv2 = hdr1.get("2CRV4P", hdr1.get("CRVAL2P"))

            good = (q_arr == 0) & np.isfinite(t_arr)
            t_arr = t_arr[good]
            cube = cube[good]
            if len(t_arr) < 30:
                per_sector_results.append({"sector": int(sec_num), "n_transits_used": 0, "reason": "too_few_cadences"})
                continue

            nrows, ncols = cube.shape[1], cube.shape[2]
            # Proyecta el blanco y las vecinas Gaia DR3 al plano del detector vía WCS
            star_px = []
            for st in stars:
                c_px, r_px = wcs.world_to_pixel_values(st["ra"], st["dec"])
                item = dict(st)
                item["col"] = float(c_px)
                item["row"] = float(r_px)
                star_px.append(item)

            # Proyecta la apertura SPOC real HDU 2 al recorte TessCut usando 1CRV4P/2CRV4P
            ap_mask = np.zeros((nrows, ncols), dtype=bool)
            lc_fp = (fits_by_sector or {}).get(int(sec_num))
            if lc_fp is not None and crv1 is not None and crv2 is not None:
                spoc_ap = _extract_spoc_aperture_ccd_pixels(lc_fp)
                if spoc_ap is not None:
                    for c_ccd, r_ccd in spoc_ap:
                        lc_x = int(c_ccd) - int(crv1)
                        lr_y = int(r_ccd) - int(crv2)
                        if 0 <= lr_y < nrows and 0 <= lc_x < ncols:
                            ap_mask[lr_y, lc_x] = True
            if not np.any(ap_mask):
                rc = int(np.clip(round(star_px[0]["row"]), 0, nrows - 1))
                cc = int(np.clip(round(star_px[0]["col"]), 0, ncols - 1))
                ap_mask[max(0, rc - 1):min(nrows, rc + 2), max(0, cc - 1):min(ncols, cc + 2)] = True

            # Calcula la fuga PSF exacta sobre la apertura SPOC real de este sector para cada vecina Gaia
            for item in star_px:
                if not item.get("is_target", False):
                    leak_f, edge_as = compute_aperture_psf_leak_fraction(
                        star_col=item["col"],
                        star_row=item["row"],
                        aperture_mask=ap_mask,
                        psf_sigma_arcsec=psf_sig_as,
                        pixel_scale_arcsec=pix_scale,
                    )
                    item["aperture_psf_leak_fraction"] = leak_f
                    item["aperture_edge_arcsec"] = edge_as

            sec_res = evaluate_tpf_cube_contamination(
                time=t_arr,
                flux_cube=cube,
                aperture_mask=ap_mask,
                period_days=float(period_days),
                t0_btjd=float(t0_btjd),
                duration_days=float(duration_days),
                star_pixel_positions=star_px,
                pixel_scale_arcsec=pix_scale,
                config=cfg,
                subtract_background=True,
                use_robust_transit_median=True,
                max_search_radius_px=max_rad_px,
                min_transits_required=min_tr_sec,
                wcs=wcs,
            )
            sec_res["sector"] = int(sec_num)
            if gaia_queried_ok:
                # Adjunta tabla de dilución específica del sector (tanto clásica como integrada sobre apertura SPOC)
                sec_res["sector_dilution_audit_aperture"] = compute_dilution_table(
                    target_g_mag=target_g,
                    neighbors=star_px,
                    observed_depth_ppm=float(observed_depth_ppm),
                    psf_sigma_arcsec=psf_sig_as,
                    eb_max_eclipse_frac=eb_max_frac,
                    target_rp_mag=target_rp,
                    use_aperture_psf=True,
                )
                sec_res["sector_dilution_audit_point"] = dilution
                if use_ap_psf:
                    sec_res["sector_dilution_audit"] = sec_res["sector_dilution_audit_aperture"]
            per_sector_results.append(sec_res)
        except Exception as exc:
            per_sector_results.append({
                "sector": int(sec_num),
                "n_transits_used": 0,
                "reason": f"tesscut_error:{type(exc).__name__}:{str(exc)[:60]}",
            })

    summary = evaluate_tpf_pre_gate_from_sector_results(
        sector_results=per_sector_results,
        dilution_audit=dilution,
        config=cfg,
    )
    summary["per_sector"] = per_sector_results
    return summary


# Step: Run TPF centroid and Gaia dilution vetting directly on a local SPOC _tp.fits file.
# Why: Used by the CLI audit-target command and offline FITS regression tests (e.g. EXO-01).
def audit_tpf_fits_file(
    tpf_path: str | Path,
    period_days: float,
    t0_btjd: float,
    duration_days: float,
    observed_depth_ppm: float,
    gaia_stars: Optional[List[Dict[str, Any]]] = None,
    config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Ejecuta la auditoría completa de contaminación + dilución sobre un archivo FITS `_tp.fits`
    real de NASA TESS SPOC, proyectando automáticamente las posiciones de Gaia DR3 vía WCS.
    """
    cfg = config or load_config()
    tpf_cfg = cfg.get("tpf_contamination", {})
    pix_scale = float(tpf_cfg.get("tess_pixel_scale_arcsec", 21.0))

    with fits.open(str(tpf_path)) as hdul:
        hdr = hdul[0].header
        dat = hdul[1].data
        ap_mask = (np.asarray(hdul[2].data, dtype=int) & 2) > 0
        wcs = WCS(hdul[2].header)
        t = np.asarray(dat["TIME"], dtype=float)
        q = np.asarray(dat["QUALITY"], dtype=int)
        cube = np.asarray(dat["FLUX"], dtype=float)
        ra = float(hdr.get("RA_OBJ", 0.0))
        dec = float(hdr.get("DEC_OBJ", 0.0))
        sector = int(hdr.get("SECTOR", 0))

    good = (q == 0) & np.isfinite(t)
    t = t[good]
    cube = cube[good]

    # Si no se pasaron estrellas Gaia pre-cargadas, las consulta en vivo dentro de 75"
    stars = gaia_stars if gaia_stars is not None else fetch_gaia_neighbors(
        ra, dec, radius_arcsec=float(tpf_cfg.get("gaia_cone_arcsec", 75.0))
    )
    if not stars:
        # Respaldo mínimo con la posición nominal del encabezado FITS si Gaia no responde
        stars = [{"source_id": "HEADER_TARGET", "is_target": True, "ra": ra, "dec": dec, "g_mag": float(hdr.get("TESSMAG", 12.0)), "sep_from_target_arcsec": 0.0}]

    # Proyecta cada estrella de Gaia DR3 a coordenadas (col, row) de píxel en este sector
    star_px = []
    for st in stars:
        col, row = wcs.world_to_pixel_values(st["ra"], st["dec"])
        item = dict(st)
        item["col"] = float(col)
        item["row"] = float(row)
        star_px.append(item)

    # 1. Prueba de centroide e imagen de diferencia
    tpf_res = evaluate_tpf_cube_contamination(
        time=t,
        flux_cube=cube,
        aperture_mask=ap_mask,
        period_days=period_days,
        t0_btjd=t0_btjd,
        duration_days=duration_days,
        star_pixel_positions=star_px,
        pixel_scale_arcsec=pix_scale,
        config=cfg,
        wcs=wcs,
    )
    tpf_res["sector"] = sector

    # 2. Prueba automática de dilución por vecinas
    target_g = float(stars[0]["g_mag"])
    dilution = compute_dilution_table(
        target_g_mag=target_g,
        neighbors=stars,
        observed_depth_ppm=observed_depth_ppm,
        psf_sigma_arcsec=float(tpf_cfg.get("psf_sigma_arcsec", 16.5)),
        eb_max_eclipse_frac=float(tpf_cfg.get("eb_max_eclipse_frac", 0.50)),
    )
    tpf_res["dilution_audit"] = dilution
    return tpf_res
