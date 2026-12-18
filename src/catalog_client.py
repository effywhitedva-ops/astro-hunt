"""
Clientes de acceso a archivos astronómicos públicos:
  - ESA Gaia DR3 (servicio TAP/ADQL)
  - NASA Exoplanet Archive (tablas `pscomppars` y `toi`)
  - NASA/IPAC IRSA (catálogo infrarrojo AllWISE)
  - NASA/IPAC NED (verificación de fuentes extragalácticas)
  - NASA MAST (descubrimiento de curvas de luz FITS de TESS SPOC)
  - DESI Legacy Survey DR10 y CDS HiPS2FITS (recortes de cielo multibanda)
"""
from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlencode

import numpy as np
import requests
from PIL import Image, ImageDraw, ImageFont

# Identificador HTTP requerido para consultas automatizadas a archivos públicos
USER_AGENT = (
    "Mozilla/5.0 (compatible; Google-Agent; "
    "+https://developers.google.com/crawling/docs/crawlers-fetchers/google-agent)"
)
# Ruta al almacén de certificados TLS del sistema para conexiones HTTPS seguras
CA_BUNDLE = "/etc/ssl/certs/ca-certificates.crt"


def _get_session() -> requests.Session:
    """Crea una sesión HTTP persistente con User-Agent institucional y verificación TLS."""
    sess = requests.Session()
    sess.headers.update({"User-Agent": USER_AGENT})
    if os.path.exists(CA_BUNDLE):
        sess.verify = CA_BUNDLE
    return sess


def query_gaia_tap(adql: str, timeout: int = 45) -> List[Dict[str, Any]]:
    """Ejecuta una consulta ADQL síncrona contra el servidor TAP de ESA Gaia DR3."""
    sess = _get_session()
    url = "https://gea.esac.esa.int/tap-server/tap/sync"
    resp = sess.post(
        url,
        data={
            "REQUEST": "doQuery",
            "LANG": "ADQL",
            "FORMAT": "json",
            "QUERY": adql,
        },
        timeout=timeout,
    )
    resp.raise_for_status()
    payload = resp.json()
    # Reconstruye cada fila como diccionario {nombre_columna: valor} usando los metadatos TAP
    cols = [m["name"] for m in payload["metadata"]]
    return [dict(zip(cols, row)) for row in payload["data"]]


def query_exoplanet_archive(adql: str, timeout: int = 30) -> List[Dict[str, Any]]:
    """Ejecuta una consulta TAP síncrona contra el NASA Exoplanet Archive (Caltech/IPAC)."""
    sess = _get_session()
    url = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"
    resp = sess.get(url, params={"query": adql, "format": "json"}, timeout=timeout)
    resp.raise_for_status()
    return resp.json()


def check_exoplanet_archive_cone(ra: float, dec: float, radius_arcsec: float = 30.0) -> Dict[str, Any]:
    """
    Verifica si unas coordenadas (RA, Dec) coinciden con algún planeta confirmado (`pscomppars`)
    o candidato oficial TESS (`toi`) dentro de una caja angular aproximada de radio `radius_arcsec`.
    """
    # Conversión de radio en segundos de arco a grados y corrección esférica por cos(Dec)
    deg = radius_arcsec / 3600.0
    cos_dec = max(np.cos(np.radians(dec)), 0.1)
    dra = deg / cos_dec

    # Consulta a tabla de planetas confirmados (parámetros compuestos)
    q_ps = (
        f"select pl_name,hostname,ra,dec,pl_orbper,pl_rade from pscomppars "
        f"where ra between {ra - dra:.6f} and {ra + dra:.6f} "
        f"and dec between {dec - deg:.6f} and {dec + deg:.6f}"
    )
    # Consulta a tabla de TESS Objects of Interest (TOIs)
    q_toi = (
        f"select toi,tid,tfopwg_disp,ra,dec,pl_orbper,pl_rade from toi "
        f"where ra between {ra - dra:.6f} and {ra + dra:.6f} "
        f"and dec between {dec - deg:.6f} and {dec + deg:.6f}"
    )
    ps_hits = query_exoplanet_archive(q_ps)
    toi_hits = query_exoplanet_archive(q_toi)
    return {
        "confirmed_planets": ps_hits,
        "tess_tois": toi_hits,
        "is_known_exoplanet_or_toi": bool(ps_hits or toi_hits),
    }


# Step: Perform a cone search against the NASA/IPAC Extragalactic Database (NED).
# Why: Identifies known background galaxies or AGN near the target coordinates that
# could contaminate photometric apertures or mimic transient variability.
def query_ned_cone(ra: float, dec: float, radius_arcmin: float = 0.25) -> Dict[str, Any]:
    """Consulta NASA/IPAC NED alrededor de (RA, Dec) para descartar galaxias o cuásares conocidos."""
    sess = _get_session()
    url = (
        "https://ned.ipac.caltech.edu/cgi-bin/objsearch?"
        + urlencode(
            {
                "search_type": "Near Position Search",
                "in_csys": "Equatorial",
                "in_equinox": "J2000.0",
                "lon": f"{ra:.6f}d",
                "lat": f"{dec:.6f}d",
                "radius": f"{radius_arcmin:.3f}",
                "of": "ascii_tab",
            }
        )
    )
    try:
        resp = sess.get(url, timeout=20)
        resp.raise_for_status()
        # Filtra comentarios '#' y líneas vacías de la tabla tabulada devuelta por NED
        lines = [ln for ln in resp.text.splitlines() if ln and not ln.startswith("#")]
        hits = []
        for ln in lines:
            parts = ln.split("\t")
            # Las filas de datos en ascii_tab comienzan con el índice numérico entero del objeto
            if len(parts) >= 5 and parts[0].strip().isdigit():
                hits.append(
                    {
                        "name": parts[1].strip(),
                        "ra": parts[2].strip(),
                        "dec": parts[3].strip(),
                        "type": parts[4].strip(),
                    }
                )
        return {"ned_hits": hits, "has_ned_match": len(hits) > 0}
    except Exception as exc:
        # Degrada con elegancia si NED tiene latencia o falla temporalmente
        return {"ned_hits": [], "has_ned_match": False, "error": str(exc)}


def query_allwise_cone(ra: float, dec: float, radius_arcsec: float = 5.0) -> List[Dict[str, Any]]:
    """Consulta fotometría infrarroja AllWISE (W1–W4) en NASA/IPAC IRSA mediante búsqueda cónica ADQL."""
    sess = _get_session()
    deg = radius_arcsec / 3600.0
    # Selecciona las 5 fuentes más cercanas con magnitudes de perfil, errores y banderas de calidad
    adql = (
        "SELECT TOP 5 designation, ra, dec, w1mpro, w1sigmpro, w2mpro, w2sigmpro, "
        "w3mpro, w3sigmpro, w4mpro, w4sigmpro, ph_qual, cc_flags "
        "FROM allwise_p3as_psd "
        f"WHERE CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra:.6f}, {dec:.6f}, {deg:.6f})) = 1"
    )
    url = "https://irsa.ipac.caltech.edu/TAP/sync"
    resp = sess.post(
        url,
        data={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": adql},
        timeout=30,
    )
    resp.raise_for_status()
    lines = [l for l in resp.text.strip().splitlines() if l.strip()]
    if len(lines) < 2:
        return []
    # Parsea el CSV devuelto por IRSA en una lista de diccionarios
    headers = [h.strip() for h in lines[0].split(",")]
    rows = []
    for line in lines[1:]:
        vals = [v.strip() for v in line.split(",")]
        rows.append(dict(zip(headers, vals)))
    return rows


# Step: Download archival optical/IR sky survey cutouts (DSS/Pan-STARRS) around the target.
# Why: Visual inspection of high-resolution ground-based imaging resolves faint blends
# that are completely unresolved inside TESS's 21-arcsecond pixels.
def fetch_sky_cutouts(
    ra: float,
    dec: float,
    out_dir: str | Path,
    prefix: str,
    fov_arcmin: float = 1.5,
) -> Dict[str, str]:
    """
    Descarga recortes astronómicos reales multibanda (DESI Legacy DR10, Pan-STARRS DR1,
    DSS2 Color y AllWISE Color) centrados en (RA, Dec) y descarta mosaicos vacíos/negros.
    """
    sess = _get_session()
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    saved: Dict[str, str] = {}
    # Campo de visión en grados para CDS HiPS2FITS (proyección tangencial TAN)
    fov_deg = fov_arcmin / 60.0

    # Catálogo de servidores de imágenes públicas con resolución óptica e infrarroja
    sources = [
        (
            "legacy_dr10",
            f"https://www.legacysurvey.org/viewer/jpeg-cutout?ra={ra:.6f}&dec={dec:.6f}&size=256&layer=ls-dr10&pixscale=0.35",
        ),
        (
            "panstarrs_dr1",
            "https://alasky.cds.unistra.fr/hips-image-services/hips2fits?"
            + urlencode(
                {
                    "hips": "CDS/P/PanSTARRS/DR1/color-z-zg-g",
                    "width": 256,
                    "height": 256,
                    "fov": f"{fov_deg:.5f}",
                    "projection": "TAN",
                    "ra": f"{ra:.6f}",
                    "dec": f"{dec:.6f}",
                    "format": "jpg",
                }
            ),
        ),
        (
            "dss2_color",
            "https://alasky.cds.unistra.fr/hips-image-services/hips2fits?"
            + urlencode(
                {
                    "hips": "CDS/P/DSS2/color",
                    "width": 256,
                    "height": 256,
                    "fov": f"{fov_deg:.5f}",
                    "projection": "TAN",
                    "ra": f"{ra:.6f}",
                    "dec": f"{dec:.6f}",
                    "format": "jpg",
                }
            ),
        ),
        (
            "allwise_color",
            "https://alasky.cds.unistra.fr/hips-image-services/hips2fits?"
            + urlencode(
                {
                    "hips": "CDS/P/allWISE/color",
                    "width": 256,
                    "height": 256,
                    # Doble campo de visión para AllWISE debido a su PSF más ancha (~6 arcsec)
                    "fov": f"{fov_deg * 2.0:.5f}",
                    "projection": "TAN",
                    "ra": f"{ra:.6f}",
                    "dec": f"{dec:.6f}",
                    "format": "jpg",
                }
            ),
        ),
    ]

    for key, url in sources:
        try:
            r = sess.get(url, timeout=20)
            # Valida código HTTP 200, tamaño mínimo y cabecera MIME de imagen
            if r.status_code == 200 and len(r.content) > 1200 and r.headers.get("content-type", "").startswith("image"):
                fpath = out_path / f"{prefix}_{key}.jpg"
                fpath.write_bytes(r.content)
                # Verifica desviación estándar RGB > 3.0 para descartar regiones fuera de huella (negras)
                img = Image.open(fpath).convert("RGB")
                arr = np.asarray(img)
                if arr.std() > 3.0:
                    saved[key] = str(fpath)
                else:
                    fpath.unlink(missing_ok=True)
        except Exception:
            continue

    return saved


# Step: Retrieve direct MAST download URLs for SPOC light-curve products of a TIC target.
# Why: Enables scripted, deterministic fetching of official SPOC FITS files.
def list_tess_spoc_urls(sector_prefix: str = "s0070", limit: int = 30) -> List[Tuple[str, str]]:
    """
    Recorre el árbol de directorios de MAST (`archive.stsci.edu/missions/tess/tid/`)
    para descubrir URLs directas de curvas de luz SPOC de 2 minutos (`_lc.fits`).
    Devuelve una lista de tuplas `(tic_id, fits_url)`.
    """
    sess = _get_session()
    base = f"https://archive.stsci.edu/missions/tess/tid/{sector_prefix}/"
    r = sess.get(base, timeout=20)
    r.raise_for_status()
    # La jerarquía MAST divide el TIC de 16 dígitos en 4 subdirectorios de 4 dígitos
    lvl1 = re.findall(r'href="(\d{4}/)"', r.text)
    results: List[Tuple[str, str]] = []
    for d1 in lvl1[:4]:
        r1 = sess.get(base + d1, timeout=20)
        lvl2 = re.findall(r'href="(\d{4}/)"', r1.text)
        for d2 in lvl2[:4]:
            r2 = sess.get(base + d1 + d2, timeout=20)
            lvl3 = re.findall(r'href="(\d{4}/)"', r2.text)
            for d3 in lvl3[:4]:
                r3 = sess.get(base + d1 + d2 + d3, timeout=20)
                lvl4 = re.findall(r'href="(\d{4}/)"', r3.text)
                for d4 in lvl4[:3]:
                    r4 = sess.get(base + d1 + d2 + d3 + d4, timeout=20)
                    fits_files = re.findall(r'href="(tess[^"]+_lc\.fits)"', r4.text)
                    for fn in fits_files:
                        # Extrae el TIC ID sin ceros a la izquierda desde el nombre estándar FITS
                        m = re.search(r"-(\d{16})-", fn)
                        tic_id = str(int(m.group(1))) if m else fn
                        results.append((tic_id, base + d1 + d2 + d3 + d4 + fn))
                        if len(results) >= limit:
                            return results
    return results
