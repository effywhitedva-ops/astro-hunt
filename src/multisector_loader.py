"""
Cargador y cosido multisectorial de curvas de luz NASA TESS SPOC (2 minutos)
para Astro-Hunt v3.3.

Qué hace este módulo y por qué:
  1. Descubre y descarga todos los sectores SPOC de cadencia de 2 minutos disponibles
     en MAST para un blanco TIC, almacenándolos en caché local para reproducibilidad.
  2. Para cada sector de forma independiente:
       - Lee `TIME`, `PDCSAP_FLUX` (con respaldo a `SAP_FLUX` si `PDCSAP_FLUX` no es válido),
         `QUALITY == 0` y los metadatos de contaminación de apertura `CROWDSAP` y `FLFRCSAP`
         del encabezado FITS (HDU 1).
       - Cuando se usa `SAP_FLUX`, aplica la corrección explícita de dilución y fracción de flujo
         con `CROWDSAP` y `FLFRCSAP` propios del sector; cuando se usa `PDCSAP_FLUX`, registra
         ambos valores (ya aplicados por el pipeline SPOC PDC-MAP) evitando doble corrección.
       - Normaliza y destendencia cada sector por separado antes de unirlos, evitando que
         saltos de nivel entre cámaras/sectores o derivas instrumentales generen falsos tránsitos.
  3. Devuelve tanto la curva cosida multisectorial (con el vector `sector_ids` por cadencia)
     como el subconjunto de 1 sector de referencia para comparar directamente SNR(1 sector)
     frente a SNR(cosido multisectorial).
"""
from __future__ import annotations

import os
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from astropy.io import fits

from config_loader import BASE_DIR
from transit_hunter import detrend_light_curve


# Step: Search local FITS cache directories for previously downloaded SPOC 2-minute files.
# Why: Reusing validated local FITS files avoids redundant MAST downloads and ensures
# reproducible offline execution when working with archived sector light curves.
def _find_local_fits_for_tic(tic_id: str, extra_dirs: Optional[List[Path]] = None) -> Dict[int, Path]:
    """
    Busca archivos FITS SPOC de 2 minutos ya descargados localmente para un TIC.
    Evita descargas redundantes desde MAST y garantiza reutilización determinista.
    """
    tic_clean = str(tic_id).replace("TIC", "").strip()
    tic_padded = f"{int(tic_clean):016d}"
    found: Dict[int, Path] = {}
    search_dirs = [
        BASE_DIR / "data" / "multisector_lcs" / f"TIC_{tic_clean}",
        BASE_DIR / "data" / "validation_lcs",
        BASE_DIR / "data",
    ]
    if extra_dirs:
        search_dirs.extend(extra_dirs)

    for d in search_dirs:
        if not d.exists():
            continue
        for p in sorted(d.rglob("*_lc.fits")):
            name = p.name
            if (tic_clean not in name) and (tic_padded not in name):
                continue
            try:
                sec = int(fits.getval(p, "SECTOR", ext=0))
                if sec not in found:
                    found[sec] = p
            except Exception:
                continue
    return found


# Step: Query MAST for all available SPOC 2-minute cadence light curves of a TIC target.
# Why: Restricting to official 2-minute SPOC PDCSAP products guarantees consistent
# crowding correction (CROWDSAP), quality flags, and HDU 2 optimal aperture bitmasks.
def fetch_all_spoc_2min_sectors(
    tic_id: str | int,
    cache_root: Optional[Path] = None,
    max_sectors: Optional[int] = None,
    offline_only: bool = False,
) -> List[Tuple[int, Path]]:
    """
    Obtiene todos los sectores TESS SPOC de 2 minutos disponibles en MAST para `tic_id`.

    Parámetros:
      - `tic_id`: identificador numérico TIC.
      - `cache_root`: directorio base donde se guardan los FITS por blanco.
      - `max_sectors`: límite opcional de sectores más recientes (si None, usa todos).
      - `offline_only`: si True, devuelve solo los sectores ya presentes en disco.

    Devuelve lista ordenada por número de sector: `[(sector_int, Path_al_fits), ...]`.
    """
    tic_clean = str(tic_id).replace("TIC", "").strip()
    target_dir = (cache_root or (BASE_DIR / "data" / "multisector_lcs")) / f"TIC_{tic_clean}"
    target_dir.mkdir(parents=True, exist_ok=True)

    sector_map = _find_local_fits_for_tic(tic_clean, extra_dirs=[target_dir])
    sync_marker = target_dir / ".sectors_synced"

    # Si ya se sincronizó este TIC con MAST previamente y hay FITS en disco, evita re-consultar MAST
    if (not offline_only) and (not (sync_marker.exists() and len(sector_map) > 0)):
        ca_bundle = "/etc/ssl/certs/ca-certificates.crt"
        if os.path.exists(ca_bundle):
            os.environ.setdefault("REQUESTS_CA_BUNDLE", ca_bundle)
            os.environ.setdefault("SSL_CERT_FILE", ca_bundle)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                import lightkurve as lk

                sr = lk.search_lightcurve(f"TIC {tic_clean}", author="SPOC", exptime=120)
                if sr is not None and len(sr) > 0:
                    # Extrae el número de sector de la columna `mission` (ej. "TESS Sector 90")
                    indices_to_get: List[Tuple[int, int]] = []
                    for idx in range(len(sr)):
                        mission_str = str(sr.table["mission"][idx])
                        sec_num = -1
                        for tok in mission_str.split():
                            if tok.isdigit():
                                sec_num = int(tok)
                        if sec_num > 0:
                            indices_to_get.append((sec_num, idx))
                    # Ordena por sector ascendente; si se fijó max_sectors, conserva los más recientes
                    indices_to_get.sort(key=lambda x: x[0])
                    if max_sectors is not None and len(indices_to_get) > int(max_sectors):
                        indices_to_get = indices_to_get[-int(max_sectors):]

                    for sec_num, idx in indices_to_get:
                        if sec_num in sector_map and sector_map[sec_num].exists():
                            continue
                        try:
                            lc_obj = sr[idx].download(download_dir=str(target_dir))
                            if lc_obj is not None and hasattr(lc_obj, "filename") and lc_obj.filename:
                                fpath = Path(lc_obj.filename)
                                if fpath.exists():
                                    sector_map[sec_num] = fpath
                        except Exception:
                            # Si un sector individual falla al descargar, continúa con los demás
                            continue
                    if len(sector_map) > 0:
                        sync_marker.write_text("ok\n", encoding="utf-8")
        except Exception:
            pass

    ordered = sorted(sector_map.items(), key=lambda x: x[0])
    if max_sectors is not None and len(ordered) > int(max_sectors):
        ordered = ordered[-int(max_sectors):]
    return ordered


# Step: Load one SPOC FITS light curve, filter quality flags, and record crowding metadata.
# Why: PDCSAP_FLUX removes systematic instrumental trends while CROWDSAP/FLFRCSAP
# preserve the exact crowding context needed for sector-depth and TRICERATOPS vetting.
def load_single_sector_with_crowding(
    fits_path: str | Path,
    detrend_window_days: float = 0.75,
) -> Dict[str, Any]:
    """
    Carga un único sector SPOC FITS, registra `CROWDSAP` y `FLFRCSAP` desde HDU 1,
    aplica corrección de dilución si se recurre a `SAP_FLUX`, y normaliza + destendencia
    este sector de forma aislada antes de cualquier cosido multisectorial.
    """
    p = Path(fits_path)
    with fits.open(p) as hdul:
        hdr0 = hdul[0].header
        hdr1 = hdul[1].header
        data = hdul[1].data

        time = np.asarray(data["TIME"], dtype=float)
        qual = np.asarray(data["QUALITY"], dtype=int)
        crowdsap = hdr1.get("CROWDSAP", np.nan)
        flfrcsap = hdr1.get("FLFRCSAP", np.nan)
        crowdsap_f = float(crowdsap) if (crowdsap is not None and np.isfinite(float(crowdsap))) else np.nan
        flfrcsap_f = float(flfrcsap) if (flfrcsap is not None and np.isfinite(float(flfrcsap))) else np.nan

        # Prefiere PDCSAP_FLUX (ya corregido por SPOC con CROWDSAP y FLFRCSAP).
        # Si PDCSAP_FLUX no tiene cadencias útiles, recurre a SAP_FLUX y aplica explícitamente
        # la corrección por CROWDSAP y FLFRCSAP del propio sector.
        pdc = np.asarray(data["PDCSAP_FLUX"], dtype=float) if "PDCSAP_FLUX" in data.names else np.full_like(time, np.nan)
        good_pdc = (qual == 0) & np.isfinite(time) & np.isfinite(pdc) & (pdc > 0)

        if int(np.sum(good_pdc)) >= 100:
            t_use = time[good_pdc]
            f_use = pdc[good_pdc]
            flux_source = "PDCSAP_SPOC_CROWDSAP_CORRECTED"
        else:
            sap = np.asarray(data["SAP_FLUX"], dtype=float)
            good_sap = (qual == 0) & np.isfinite(time) & np.isfinite(sap) & (sap > 0)
            t_use = time[good_sap]
            f_sap = sap[good_sap]
            if len(f_sap) > 0 and np.isfinite(crowdsap_f) and 0.05 < crowdsap_f <= 1.0:
                med_sap = float(np.median(f_sap))
                flf = flfrcsap_f if (np.isfinite(flfrcsap_f) and 0.05 < flfrcsap_f <= 1.0) else 1.0
                # Corrección física de contaminación de apertura:
                # F_target = (F_sap - (1 - CROWDSAP) * F_med) / (CROWDSAP * FLFRCSAP)
                f_use = (f_sap - (1.0 - crowdsap_f) * med_sap) / (crowdsap_f * flf)
                pos = np.isfinite(f_use) & (f_use > 0)
                t_use, f_use = t_use[pos], f_use[pos]
                flux_source = "SAP_MANUAL_CROWDSAP_FLFRCSAP_CORRECTED"
            else:
                f_use = f_sap
                flux_source = "SAP_RAW"

        meta = {
            "tic_id": str(hdr0.get("TICID", "UNKNOWN")),
            "ra": float(hdr0.get("RA_OBJ", 0.0) or 0.0),
            "dec": float(hdr0.get("DEC_OBJ", 0.0) or 0.0),
            "tmag": float(hdr0.get("TESSMAG", np.nan)) if hdr0.get("TESSMAG") is not None else np.nan,
            "r_star_rsun": float(hdr0.get("RADIUS", np.nan)) if hdr0.get("RADIUS") is not None else np.nan,
            "t_eff_k": float(hdr0.get("TEFF", np.nan)) if hdr0.get("TEFF") is not None else np.nan,
            "sector": int(hdr0.get("SECTOR", 0)),
            "crowdsap": round(crowdsap_f, 5) if np.isfinite(crowdsap_f) else None,
            "flfrcsap": round(flfrcsap_f, 5) if np.isfinite(flfrcsap_f) else None,
            "flux_source": flux_source,
            "fits_path": str(p),
        }

    # Normalización y destendenciado individual por sector (preserva tránsitos, remueve derivas)
    if len(t_use) < 50:
        return {
            "time_det": np.asarray([], dtype=float),
            "flux_det": np.asarray([], dtype=float),
            "time_raw": np.asarray([], dtype=float),
            "flux_raw": np.asarray([], dtype=float),
            "meta": {**meta, "n_cadences": 0, "mad_ppm": None},
        }

    t_raw_norm = t_use.astype(float)
    f_raw_norm = (f_use / float(np.median(f_use))).astype(float)
    t_det, f_det = detrend_light_curve(t_use, f_use, window_days=detrend_window_days)
    mad_ppm = float(np.median(np.abs(f_det - np.median(f_det))) * 1.4826 * 1e6) if len(f_det) > 0 else np.nan

    meta["n_cadences"] = int(len(t_det))
    meta["mad_ppm"] = round(mad_ppm, 1) if np.isfinite(mad_ppm) else None
    return {
        "time_det": t_det,
        "flux_det": f_det,
        "time_raw": t_raw_norm,
        "flux_raw": f_raw_norm,
        "meta": meta,
    }


# Step: Normalize each sector independently and stitch them into one continuous time series.
# Why: Per-sector median normalization removes inter-sector zero-point jumps caused by
# TESS camera rotations, preserving true transit depths across multi-year baselines.
def load_and_stitch_multisector(
    sector_fits_list: List[Tuple[int, Path]],
    detrend_window_days: float = 0.75,
) -> Dict[str, Any]:
    """
    Normaliza, verifica/aplica CROWDSAP y FLFRCSAP y destendencia cada sector por separado,
    y los une en una sola serie temporal ordenada con etiqueta de sector por punto.

    Por qué destendenciar antes de coser:
      Cada sector TESS cambia de cámara/CCD y apertura fotométrica; destendenciar después de
      unir mezclaría bordes de sectores separados por meses o años y alteraría el nivel base.
    """
    t_det_parts: List[np.ndarray] = []
    f_det_parts: List[np.ndarray] = []
    sec_parts: List[np.ndarray] = []
    t_raw_parts: List[np.ndarray] = []
    f_raw_parts: List[np.ndarray] = []
    per_sector_meta: List[Dict[str, Any]] = []
    valid_fits: List[Tuple[int, Path]] = []

    for sec_num, fpath in sorted(sector_fits_list, key=lambda x: x[0]):
        try:
            sd = load_single_sector_with_crowding(fpath, detrend_window_days=detrend_window_days)
        except Exception:
            continue
        if len(sd["time_det"]) < 50:
            continue
        s_real = int(sd["meta"]["sector"] or sec_num)
        t_det_parts.append(sd["time_det"])
        f_det_parts.append(sd["flux_det"])
        sec_parts.append(np.full(len(sd["time_det"]), s_real, dtype=int))
        t_raw_parts.append(sd["time_raw"])
        f_raw_parts.append(sd["flux_raw"])
        per_sector_meta.append(sd["meta"])
        valid_fits.append((s_real, Path(fpath)))

    if not t_det_parts:
        return {
            "time_det": np.asarray([], dtype=float),
            "flux_det": np.asarray([], dtype=float),
            "sector_ids": np.asarray([], dtype=int),
            "time_raw": np.asarray([], dtype=float),
            "flux_raw": np.asarray([], dtype=float),
            "sectors_used": [],
            "n_sectors": 0,
            "per_sector_meta": [],
            "sector_fits_used": [],
            "meta": {},
        }

    t_det_all = np.concatenate(t_det_parts)
    f_det_all = np.concatenate(f_det_parts)
    sec_all = np.concatenate(sec_parts)
    order = np.argsort(t_det_all)
    t_det_all, f_det_all, sec_all = t_det_all[order], f_det_all[order], sec_all[order]

    t_raw_all = np.concatenate(t_raw_parts)
    f_raw_all = np.concatenate(f_raw_parts)
    order_r = np.argsort(t_raw_all)
    t_raw_all, f_raw_all = t_raw_all[order_r], f_raw_all[order_r]

    # Metadatos estelares consolidados (toma el primer valor finito entre sectores)
    base_meta = dict(per_sector_meta[-1])
    for key in ("r_star_rsun", "t_eff_k", "tmag"):
        vals = [m[key] for m in per_sector_meta if m.get(key) is not None and np.isfinite(m[key])]
        base_meta[key] = float(np.median(vals)) if vals else np.nan

    sectors_used = [int(m["sector"]) for m in per_sector_meta]
    return {
        "time_det": t_det_all,
        "flux_det": f_det_all,
        "sector_ids": sec_all,
        "time_raw": t_raw_all,
        "flux_raw": f_raw_all,
        "sectors_used": sectors_used,
        "n_sectors": len(sectors_used),
        "per_sector_meta": per_sector_meta,
        "sector_fits_used": valid_fits,
        "meta": base_meta,
    }
