"""
Módulo de auditoría y cruce automático contra catálogos astronómicos públicos
para Astro-Hunt v3.0.

Catálogos consultados en paralelo antes de clasificar cualquier candidato:
  1. AAVSO VSX (International Variable Star Index) — API oficial JSON.
  2. CDS SIMBAD — consulta TAP/ADQL por cono (objetos y tipos espectrales/variabilidad).
  3. ASAS-SN Variable Stars (VizieR `II/366/catv2021`) — consulta TAP/ADQL.
  4. NASA Exoplanet Archive (`pscomppars` + `toi`) — planetas confirmados y TOIs.
  5. MIT TEV (TESS Exoplanet Vetter) — verificación de TCEs automáticos por TIC.
  6. ESA Gaia DR3 Variabilidad (`gaia_source` + `vari_classifier_result` + `vari_eclipsing_binary`).

Regla triestado de integridad:
  Cada catálogo devuelve estrictamente uno de tres estados:
    - "MATCH": se encontraron una o más coincidencias dentro del radio configurado.
    - "NO_MATCH": la consulta respondió HTTP 200 con estructura válida y 0 coincidencias.
    - "NOT_CONSULTED": hubo timeout, error de red, fallo HTTP o respuesta malformada;
      NUNCA se reporta como sin coincidencias.
"""
from __future__ import annotations

import concurrent.futures
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import numpy as np

from catalog_client import _get_session, query_exoplanet_archive, query_gaia_tap
from config_loader import load_config


def _utc_now_iso() -> str:
    """Devuelve la marca de tiempo UTC actual en formato ISO-8601 para trazabilidad."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sky_sep_arcsec(ra1: float, dec1: float, ra2: float, dec2: float) -> float:
    """Calcula la separación angular esférica en segundos de arco entre dos coordenadas ICRS."""
    # Convierte grados decimales a radianes para aplicar la ley esférica de cosenos
    r1, d1 = np.radians(ra1), np.radians(dec1)
    r2, d2 = np.radians(ra2), np.radians(dec2)
    # Acota el coseno a [-1, 1] para evitar NaNs por redondeo numérico cuando la distancia es ~0
    cos_a = np.clip(np.sin(d1) * np.sin(d2) + np.cos(d1) * np.cos(d2) * np.cos(r1 - r2), -1.0, 1.0)
    return float(np.degrees(np.arccos(cos_a)) * 3600.0)


def _make_record(
    catalog: str,
    status: str,
    radius_arcsec: float,
    matches: Optional[List[Dict[str, Any]]] = None,
    error: Optional[str] = None,
) -> Dict[str, Any]:
    """Construye un registro uniforme auditable para el resultado de un catálogo individual."""
    # Mantiene el mismo esquema JSON en los 6 catálogos para facilitar reportes y pruebas unitarias
    return {
        "catalog": catalog,
        "status": status,  # Estrictamente "MATCH", "NO_MATCH" o "NOT_CONSULTED"
        "queried_at_utc": _utc_now_iso(),
        "radius_arcsec": radius_arcsec,
        "n_matches": len(matches) if matches else 0,
        "matches": matches or [],
        "error": error,
    }


def query_vsx_catalog(ra: float, dec: float, radius_arcsec: float = 60.0, timeout: int = 20) -> Dict[str, Any]:
    """
    Consulta la API oficial de AAVSO VSX alrededor de (RA, Dec).
    Nota técnica: el parámetro `radius` de la API VSX está expresado en grados decimales.
    """
    # Usa la sesión TLS verificada del proyecto (bundle CA del sistema y User-Agent estándar)
    sess = _get_session()
    radius_deg = radius_arcsec / 3600.0
    url = (
        f"https://www.aavso.org/vsx/index.php?view=api.list"
        f"&ra={ra:.6f}&dec={dec:.6f}&radius={radius_deg:.5f}&format=json"
    )
    try:
        r = sess.get(url, timeout=timeout)
        r.raise_for_status()
        # Verifica que la respuesta no sea una página HTML de error servida con HTTP 200;
        # sin esta comprobación una caída de VSX se confundiría con un falso NO_MATCH
        body_strip = (r.text or "").lstrip()
        if not body_strip or body_strip.startswith("<") or "html" in r.headers.get("Content-Type", "").lower():
            return _make_record(
                "AAVSO_VSX",
                "NOT_CONSULTED",
                radius_arcsec,
                error="Respuesta HTML o cuerpo vacío inesperado desde AAVSO VSX",
            )
        payload = r.json()
        # Exige estrictamente la clave raíz `VSXObjects` para evitar clasificar un JSON de error como NO_MATCH
        if not isinstance(payload, dict) or "VSXObjects" not in payload or "Error" in payload:
            return _make_record(
                "AAVSO_VSX",
                "NOT_CONSULTED",
                radius_arcsec,
                error=f"Respuesta JSON sin estructura VSXObjects válida: {str(payload)[:120]}",
            )
        raw_objs = payload["VSXObjects"]
        # Solo cuando `VSXObjects` existe explícitamente y viene vacío (`[]` o `{}`) es un NO_MATCH real
        if isinstance(raw_objs, list):
            if len(raw_objs) == 0:
                return _make_record("AAVSO_VSX", "NO_MATCH", radius_arcsec)
        elif not isinstance(raw_objs, dict):
            return _make_record(
                "AAVSO_VSX",
                "NOT_CONSULTED",
                radius_arcsec,
                error=f"Tipo inesperado en VSXObjects: {type(raw_objs).__name__}",
            )
        elif len(raw_objs) == 0:
            return _make_record("AAVSO_VSX", "NO_MATCH", radius_arcsec)

        # La API VSX devuelve un dict en vez de lista cuando solo hay 1 objeto; se normaliza a lista
        objs = raw_objs.get("VSXObject", [])
        if isinstance(objs, dict):
            objs = [objs]

        matches = []
        for obj in objs:
            # Calcula la separación angular exacta respecto a las coordenadas solicitadas
            try:
                o_ra = float(obj.get("RA2000", "nan"))
                o_dec = float(obj.get("Declination2000", "nan"))
                sep = _sky_sep_arcsec(ra, dec, o_ra, o_dec)
            except Exception:
                sep = float("nan")
            oid = obj.get("OID", "")
            # Construye enlace directo al registro OID en VSX para verificación reproducible
            matches.append({
                "name": obj.get("Name", ""),
                "type": obj.get("VariabilityType", ""),
                "period_days": obj.get("Period", None),
                "sep_arcsec": round(sep, 2) if np.isfinite(sep) else None,
                "url": f"https://www.aavso.org/vsx/index.php?view=detail.top&oid={oid}" if oid else "",
            })
        # Ordena por separación angular ascendente para priorizar la contraparte más cercana
        matches.sort(key=lambda x: x["sep_arcsec"] if x["sep_arcsec"] is not None else 9999.0)
        status = "MATCH" if matches else "NO_MATCH"
        return _make_record("AAVSO_VSX", status, radius_arcsec, matches)
    except Exception as exc:
        # Cualquier error de red, timeout o JSON corrupto se marca como NOT_CONSULTED
        return _make_record("AAVSO_VSX", "NOT_CONSULTED", radius_arcsec, error=str(exc))


def query_simbad_catalog(ra: float, dec: float, radius_arcsec: float = 30.0, timeout: int = 20) -> Dict[str, Any]:
    """Consulta CDS SIMBAD vía TAP/ADQL para recuperar identificadores y tipos astrofísicos conocidos."""
    sess = _get_session()
    radius_deg = radius_arcsec / 3600.0
    # Consulta ADQL con búsqueda de cono en ICRS ordenada por distancia angular
    adql = (
        f"SELECT TOP 10 main_id, otype, ra, dec, "
        f"DISTANCE(POINT('ICRS', ra, dec), POINT('ICRS', {ra:.6f}, {dec:.6f})) * 3600.0 AS sep_arcsec "
        f"FROM basic "
        f"WHERE CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra:.6f}, {dec:.6f}, {radius_deg:.6f})) = 1 "
        f"ORDER BY sep_arcsec ASC"
    )
    try:
        # Envía la consulta TAP síncrona solicitando salida JSON estructurada
        r = sess.post(
            "https://simbad.cds.unistra.fr/simbad/sim-tap/sync",
            data={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "json", "QUERY": adql},
            timeout=timeout,
        )
        r.raise_for_status()
        payload = r.json()
        # Mapea los nombres de columna desde `metadata` sobre cada fila de `data`
        cols = [m["name"] for m in payload["metadata"]]
        matches = []
        for row in payload["data"]:
            rec = dict(zip(cols, row))
            matches.append({
                "name": rec.get("main_id", ""),
                "type": rec.get("otype", ""),
                "sep_arcsec": round(float(rec["sep_arcsec"]), 2) if rec.get("sep_arcsec") is not None else None,
            })
        status = "MATCH" if matches else "NO_MATCH"
        return _make_record("CDS_SIMBAD", status, radius_arcsec, matches)
    except Exception as exc:
        # Si SIMBAD responde 404/503 o timeout, se preserva el estado NOT_CONSULTED
        return _make_record("CDS_SIMBAD", "NOT_CONSULTED", radius_arcsec, error=str(exc))


def query_asassn_catalog(ra: float, dec: float, radius_arcsec: float = 30.0, timeout: int = 20) -> Dict[str, Any]:
    """Consulta el catálogo de estrellas variables ASAS-SN (VizieR `II/366/catv2021`) vía TAP."""
    sess = _get_session()
    radius_deg = radius_arcsec / 3600.0
    # Busca variables ópticas brillantes/intermedias catalogadas por ASAS-SN alrededor del blanco
    adql = (
        f'SELECT TOP 5 Name, Type, Per, RAJ2000, DEJ2000, '
        f"DISTANCE(POINT('ICRS', RAJ2000, DEJ2000), POINT('ICRS', {ra:.6f}, {dec:.6f})) * 3600.0 AS sep_arcsec "
        f'FROM "II/366/catv2021" '
        f"WHERE 1=CONTAINS(POINT('ICRS', RAJ2000, DEJ2000), CIRCLE('ICRS', {ra:.6f}, {dec:.6f}, {radius_deg:.6f}))"
    )
    try:
        # VizieR TAP usa el mismo estándar ADQL/JSON que SIMBAD
        r = sess.post(
            "https://tapvizier.cds.unistra.fr/TAPVizieR/tap/sync",
            data={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "json", "QUERY": adql},
            timeout=timeout,
        )
        r.raise_for_status()
        payload = r.json()
        cols = [m["name"] for m in payload["metadata"]]
        matches = []
        for row in payload["data"]:
            rec = dict(zip(cols, row))
            matches.append({
                "name": rec.get("Name", ""),
                "type": rec.get("Type", ""),
                "period_days": rec.get("Per", None),
                "sep_arcsec": round(float(rec["sep_arcsec"]), 2) if rec.get("sep_arcsec") is not None else None,
            })
        status = "MATCH" if matches else "NO_MATCH"
        return _make_record("ASAS_SN", status, radius_arcsec, matches)
    except Exception as exc:
        # VizieR puede experimentar timeouts intermitentes; se registra explícitamente como NOT_CONSULTED
        return _make_record("ASAS_SN", "NOT_CONSULTED", radius_arcsec, error=str(exc))


def query_exoplanet_and_toi(ra: float, dec: float, tic_id: Optional[str] = None, radius_arcsec: float = 30.0, timeout: int = 20) -> Dict[str, Any]:
    """Consulta el NASA Exoplanet Archive (`pscomppars` y `toi`) por coordenadas y/o TIC ID."""
    # Convierte el radio angular en caja (ΔRA, ΔDec) compensando el factor cos(Dec) cerca de los polos
    deg = radius_arcsec / 3600.0
    cos_dec = max(float(np.cos(np.radians(dec))), 0.1)
    dra = deg / cos_dec
    try:
        # Consulta 1: tabla `pscomppars` de planetas confirmados publicados en la literatura
        q_ps = (
            f"select pl_name,hostname,ra,dec,pl_orbper,pl_rade from pscomppars "
            f"where ra between {ra - dra:.6f} and {ra + dra:.6f} "
            f"and dec between {dec - deg:.6f} and {dec + deg:.6f}"
        )
        # Consulta 2: tabla `toi` de TESS Objects of Interest (incluye búsqueda exacta por TIC ID)
        tic_clause = f" or tid = {int(tic_id)}" if (tic_id and str(tic_id).isdigit()) else ""
        q_toi = (
            f"select toi,tid,tfopwg_disp,ra,dec,pl_orbper,pl_rade from toi "
            f"where (ra between {ra - dra:.6f} and {ra + dra:.6f} "
            f"and dec between {dec - deg:.6f} and {dec + deg:.6f}){tic_clause}"
        )
        ps_hits = query_exoplanet_archive(q_ps, timeout=timeout)
        toi_hits = query_exoplanet_archive(q_toi, timeout=timeout)

        # Unifica coincidencias de ambas tablas preservando el origen y disposición TFOPWG
        matches = []
        for h in ps_hits:
            matches.append({
                "source_table": "pscomppars",
                "name": h.get("pl_name", ""),
                "type": "Confirmed_Planet",
                "period_days": h.get("pl_orbper"),
                "r_planet_rearth": h.get("pl_rade"),
            })
        for h in toi_hits:
            matches.append({
                "source_table": "toi",
                "name": f"TOI-{h.get('toi', '')}",
                "type": f"TOI ({h.get('tfopwg_disp', 'PC')})",
                "period_days": h.get("pl_orbper"),
                "r_planet_rearth": h.get("pl_rade"),
            })
        status = "MATCH" if matches else "NO_MATCH"
        return _make_record("NASA_EXOPLANET_TOI", status, radius_arcsec, matches)
    except Exception as exc:
        return _make_record("NASA_EXOPLANET_TOI", "NOT_CONSULTED", radius_arcsec, error=str(exc))


def query_mit_tev(tic_id: Optional[str], timeout: int = 15) -> Dict[str, Any]:
    """
    Consulta el portal público MIT TEV (`tev.mit.edu`) para detectar si el TIC posee
    un Threshold Crossing Event (TCE) automático previo aunque no haya sido promovido a TOI.
    """
    # MIT TEV indexa por TIC ID numérico; si no existe, no puede consultarse
    if not tic_id or not str(tic_id).isdigit():
        return _make_record("MIT_TEV", "NOT_CONSULTED", 0.0, error="TIC ID no numérico o ausente")
    sess = _get_session()
    url = f"https://tev.mit.edu/api/items/?search={int(tic_id)}"
    try:
        r = sess.get(url, timeout=timeout)
        if r.status_code != 200:
            return _make_record("MIT_TEV", "NOT_CONSULTED", 0.0, error=f"HTTP {r.status_code}")
        # Rechaza respuestas HTML de mantenimiento para no reportar falsos NO_MATCH
        if (r.text or "").lstrip().startswith("<"):
            return _make_record("MIT_TEV", "NOT_CONSULTED", 0.0, error="Respuesta HTML inesperada desde MIT TEV")
        payload = r.json()
        rows = payload.get("results", payload) if isinstance(payload, dict) else payload
        matches = []
        # Filtra coincidencia exacta de TIC ID para evitar falsos aciertos por subcadena
        for item in rows if isinstance(rows, list) else []:
            if str(item.get("tic", "")) == str(int(tic_id)):
                iid = item.get("id", "")
                matches.append({
                    "name": f"TEV-{iid}",
                    "type": "TESS_TCE",
                    "period_days": item.get("period"),
                    "url": f"https://tev.mit.edu/items/{iid}/" if iid else "",
                })
        status = "MATCH" if matches else "NO_MATCH"
        return _make_record("MIT_TEV", status, 0.0, matches)
    except Exception as exc:
        return _make_record("MIT_TEV", "NOT_CONSULTED", 0.0, error=str(exc))


def query_gaia_variability(ra: float, dec: float, radius_arcsec: float = 15.0, timeout: int = 25) -> Dict[str, Any]:
    """
    Consulta las tablas de variabilidad de ESA Gaia DR3 (`gaia_source` + `vari_classifier_result`
    + `vari_eclipsing_binary`) para identificar si el blanco o una fuente inmediata está
    etiquetada como variable, binaria eclipsante o sistema no simple (NSS).
    """
    radius_deg = radius_arcsec / 3600.0
    # LEFT JOIN con tablas de clasificación de variabilidad y binarias eclipsantes de Gaia DR3
    adql = (
        f"SELECT TOP 5 g.source_id, g.ra, g.dec, g.phot_g_mean_mag, g.non_single_star, "
        f"g.phot_variable_flag, vc.best_class_name, vc.best_class_score, "
        f"eb.frequency AS eb_freq, "
        f"DISTANCE(POINT('ICRS', g.ra, g.dec), POINT('ICRS', {ra:.6f}, {dec:.6f})) * 3600.0 AS sep_arcsec "
        f"FROM gaiadr3.gaia_source AS g "
        f"LEFT JOIN gaiadr3.vari_classifier_result AS vc ON g.source_id = vc.source_id "
        f"LEFT JOIN gaiadr3.vari_eclipsing_binary AS eb ON g.source_id = eb.source_id "
        f"WHERE 1=CONTAINS(POINT('ICRS', g.ra, g.dec), CIRCLE('ICRS', {ra:.6f}, {dec:.6f}, {radius_deg:.6f})) "
        f"ORDER BY sep_arcsec ASC"
    )
    try:
        rows = query_gaia_tap(adql, timeout=timeout)
        matches = []
        for row in rows:
            # Solo cuenta como coincidencia de variabilidad si posee bandera VARIABLE, NSS o clase asignada
            is_var = (
                str(row.get("phot_variable_flag", "")).upper() == "VARIABLE"
                or int(row.get("non_single_star") or 0) != 0
                or row.get("best_class_name") is not None
                or row.get("eb_freq") is not None
            )
            if is_var:
                # Convierte frecuencia de binaria eclipsante (1/días) a periodo orbital en días
                eb_period = (1.0 / float(row["eb_freq"])) if row.get("eb_freq") else None
                matches.append({
                    "name": f"Gaia DR3 {row['source_id']}",
                    "type": row.get("best_class_name") or row.get("phot_variable_flag") or "NSS",
                    "non_single_star": row.get("non_single_star"),
                    "period_days": round(eb_period, 6) if eb_period else None,
                    "sep_arcsec": round(float(row["sep_arcsec"]), 2),
                })
        status = "MATCH" if matches else "NO_MATCH"
        return _make_record("GAIA_DR3_VARI", status, radius_arcsec, matches)
    except Exception as exc:
        return _make_record("GAIA_DR3_VARI", "NOT_CONSULTED", radius_arcsec, error=str(exc))


def audit_all_catalogs(
    ra: float,
    dec: float,
    tic_id: Optional[str] = None,
    config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Ejecuta el cruce completo contra los 6 catálogos obligatorios en paralelo y devuelve
    un registro consolidado con el estado individual de cada catálogo, el veredicto global
    y la frase estandarizada para informes.
    """
    cfg = (config or load_config()).get("catalog_audit", {})
    timeout = int(cfg.get("timeout_seconds", 20))

    # Prepara las 6 consultas con sus radios de cono respectivos leídos desde config.yaml
    tasks = {
        "AAVSO_VSX": lambda: query_vsx_catalog(ra, dec, radius_arcsec=float(cfg.get("vsx_radius_arcsec", 60.0)), timeout=timeout),
        "CDS_SIMBAD": lambda: query_simbad_catalog(ra, dec, radius_arcsec=float(cfg.get("simbad_radius_arcsec", 30.0)), timeout=timeout),
        "ASAS_SN": lambda: query_asassn_catalog(ra, dec, radius_arcsec=float(cfg.get("asassn_radius_arcsec", 30.0)), timeout=timeout),
        "NASA_EXOPLANET_TOI": lambda: query_exoplanet_and_toi(ra, dec, tic_id=tic_id, radius_arcsec=float(cfg.get("exoplanet_radius_arcsec", 30.0)), timeout=timeout),
        "MIT_TEV": (lambda: query_mit_tev(tic_id, timeout=timeout)) if cfg.get("tev_enabled", True) else (lambda: _make_record("MIT_TEV", "NOT_CONSULTED", 0.0, error="Deshabilitado en config")),
        "GAIA_DR3_VARI": lambda: query_gaia_variability(ra, dec, radius_arcsec=float(cfg.get("gaia_var_radius_arcsec", 15.0)), timeout=timeout),
    }
    # Ejecuta los 6 servicios en paralelo para que un servidor lento no bloquee a los demás
    records: Dict[str, Dict[str, Any]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        futs = {k: pool.submit(fn) for k, fn in tasks.items()}
        for k, fut in futs.items():
            records[k] = fut.result()

    # Clasifica los 6 resultados en tres listas disjuntas para trazabilidad y reportes
    matched = [k for k, v in records.items() if v["status"] == "MATCH"]
    consulted = [k for k, v in records.items() if v["status"] in ("MATCH", "NO_MATCH")]
    not_consulted = [k for k, v in records.items() if v["status"] == "NOT_CONSULTED"]

    summary_phrase = format_catalog_status_phrase(records)
    return {
        "tic_id": str(tic_id) if tic_id else None,
        "ra": ra,
        "dec": dec,
        "audited_at_utc": _utc_now_iso(),
        "has_known_match": len(matched) > 0,
        "matched_catalogs": matched,
        "consulted_catalogs": consulted,
        "not_consulted_catalogs": not_consulted,
        "report_phrase": summary_phrase,
        "catalogs": records,
    }


def format_catalog_status_phrase(catalog_records: Dict[str, Dict[str, Any]], date_str: Optional[str] = None) -> str:
    """
    Genera una redacción científica sobria y auditable:
    especifica exactamente en qué catálogos se buscó, cuáles arrojaron coincidencia,
    cuáles no respondieron ("no consultados") y la fecha exacta de la consulta.
    """
    fecha = date_str or datetime.now(timezone.utc).strftime("%Y-%m-%d")
    matched = [k for k, v in catalog_records.items() if v.get("status") == "MATCH"]
    no_match = [k for k, v in catalog_records.items() if v.get("status") == "NO_MATCH"]
    not_cons = [k for k, v in catalog_records.items() if v.get("status") == "NOT_CONSULTED"]

    # Redacta el resultado principal distinguiendo entre coincidencia, ausencia verificada y fallo total
    parts: List[str] = []
    if matched:
        parts.append(f"Coincidencias registradas en {', '.join(matched)} al {fecha}")
    elif no_match:
        parts.append(f"No encontrado en los catálogos consultados ({', '.join(no_match)}) al {fecha}")
    else:
        parts.append(f"Sin verificación de catálogos completada al {fecha}")

    # Anexa explícitamente los catálogos indisponibles para que nunca se confundan con NO_MATCH
    if not_cons:
        parts.append(f"no consultados por indisponibilidad: {', '.join(not_cons)}")
    return "; ".join(parts) + "."
