"""
Bilingual command-line interface (CLI) for astro_hunt v1.0.0 (v3.6 validated).
Interfaz de línea de comandos (CLI) bilingüe para astro_hunt v1.0.0 (validado v3.6).

Centralizes reproducible pipeline operations / Centraliza las operaciones reproducibles:
  - test: runs the full unit and FITS regression test suite with pytest.
  - audit-target: audits a single TESS target (SPOC FITS light curve + optional TPF +
    6-catalog cross-match + Gaia dilution table + centroid offset with uncertainty).
  - build-summary: consolidates analyzed objects into a unified disposition table and
    writes a reproducible run manifest (run_manifest.json).

Why this module exists:
  Prevents running ad-hoc scripts with duplicated thresholds; every invocation reads
  config.yaml, fixes the global random seed, supports English (--lang en) and
  Spanish (--lang es), and records exact software versions and provenance hashes.
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

# Ensure src/ is importable when running the CLI from the repository root
SRC_DIR = Path(__file__).resolve().parent
ROOT_DIR = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from catalog_auditor import audit_all_catalogs
from config_loader import load_config, save_run_manifest, set_global_seed
from tpf_vetting import audit_tpf_fits_file
from transit_hunter import load_tess_fits_lightcurve, search_and_vet_transits

CLI_VERSION = "v1.0.0 (v3.6 validated)"
SUPPORTED_LANGS = ("es", "en")

# Localized CLI text dictionary (Spanish and English) so help text and runtime summaries
# stay clean, consistent, and free of hardcoded duplicate parser logic.
_I18N: Dict[str, Dict[str, str]] = {
    "es": {
        "version_label": "v1.0.0 (validado v3.6)",
        "desc": "Interfaz CLI de astro_hunt v1.0.0 (validado v3.6): pruebas, auditoría de objetivos TESS y tabla consolidada.",
        "opt_lang": "Idioma de la interfaz y mensajes de salida: 'es' (español, por defecto) o 'en' (inglés).",
        "opt_config": "Ruta al archivo YAML de configuración central (por defecto: config.yaml).",
        "opt_version": "Muestra la versión de astro_hunt y termina.",
        "sub_test": "Ejecuta la suite completa de pruebas unitarias y de regresión.",
        "sub_test_extra": "Argumentos adicionales para pytest.",
        "sub_audit": "Ejecuta la auditoría completa v1.0.0 (validado v3.6) sobre un objetivo TESS.",
        "opt_lc_fits": "Ruta al archivo FITS de curva de luz SPOC (_lc.fits).",
        "opt_tpf_fits": "Ruta opcional al Target Pixel File (_tp.fits).",
        "opt_tic_id": "Identificador TIC (si se omite, se lee del encabezado FITS).",
        "opt_ra": "Ascensión recta en grados (opcional).",
        "opt_dec": "Declinación en grados (opcional).",
        "opt_skip_cat": "Omite consultas remotas de catálogos.",
        "opt_output": "Ruta de salida para el reporte JSON.",
        "sub_summary": "Genera la tabla única de candidatos y descartados + manifiesto reproducible.",
        "cat_skipped": "Consulta de catálogos omitida por flag --skip-catalogs.",
        "cat_match_default": "Coincidencia en catálogo",
        "tpf_fail_default": "Contaminación TPF confirmada",
        "tpf_ambig_default": "Centroide TPF ambiguo",
        "audit_done": "Auditoría completada para TIC {tic} -> {disp}",
        "audit_metrics": "  Periodo: {period:.6f} d | Profundidad: {depth:.1f} ppm | SNR: {snr:.2f}",
        "audit_catalogs": "  Catálogos: {phrase}",
        "audit_tpf": "  TPF: {verdict} ({reason})",
        "audit_outputs": "  Salida JSON: {out} | Manifiesto: {manifest}",
        "summary_done": "Tabla única generada con {n} objetos consolidados:",
        "summary_csv": "  CSV: {name}",
        "summary_md": "  Markdown: {name}",
        "summary_manifest": "  Manifiesto: {name}",
    },
    "en": {
        "version_label": "v1.0.0 (v3.6 validated)",
        "desc": "astro_hunt v1.0.0 (v3.6 validated) CLI: unit tests, single-target TESS vetting, and unified summary.",
        "opt_lang": "Interface and output language: 'es' (Spanish, default) or 'en' (English).",
        "opt_config": "Path to the central YAML configuration file (default: config.yaml).",
        "opt_version": "Show astro_hunt version and exit.",
        "sub_test": "Run the full unit and FITS regression test suite via pytest.",
        "sub_test_extra": "Additional arguments forwarded to pytest.",
        "sub_audit": "Run the full v1.0.0 (v3.6 validated) audit on a single TESS target.",
        "opt_lc_fits": "Path to a SPOC light-curve FITS file (_lc.fits).",
        "opt_tpf_fits": "Optional path to a Target Pixel File (_tp.fits).",
        "opt_tic_id": "TIC identifier (if omitted, read from the FITS header).",
        "opt_ra": "Right ascension in degrees (optional).",
        "opt_dec": "Declination in degrees (optional).",
        "opt_skip_cat": "Skip remote catalog cross-match queries.",
        "opt_output": "Output path for the JSON audit report.",
        "sub_summary": "Build the unified candidate/discarded table and reproducible run manifest.",
        "cat_skipped": "Catalog cross-match skipped via --skip-catalogs.",
        "cat_match_default": "Catalog match found",
        "tpf_fail_default": "Confirmed TPF pixel contamination",
        "tpf_ambig_default": "Ambiguous TPF centroid offset",
        "audit_done": "Audit complete for TIC {tic} -> {disp}",
        "audit_metrics": "  Period: {period:.6f} d | Depth: {depth:.1f} ppm | SNR: {snr:.2f}",
        "audit_catalogs": "  Catalogs: {phrase}",
        "audit_tpf": "  TPF: {verdict} ({reason})",
        "audit_outputs": "  JSON output: {out} | Manifest: {manifest}",
        "summary_done": "Unified summary generated with {n} consolidated objects:",
        "summary_csv": "  CSV: {name}",
        "summary_md": "  Markdown: {name}",
        "summary_manifest": "  Manifest: {name}",
    },
}


def _normalize_lang(lang: Optional[str]) -> str:
    """Validate and normalize the requested CLI language code ('es' or 'en')."""
    code = (lang or "es").strip().lower()
    if code not in SUPPORTED_LANGS:
        raise ValueError(f"Unsupported language '{lang}'. Choose from: {', '.join(SUPPORTED_LANGS)}.")
    return code


def _detect_lang_from_argv(argv: Optional[List[str]]) -> str:
    """
    Pre-scan CLI arguments for --lang before constructing argparse help strings.

    Why: argparse builds its help messages when build_parser() runs; detecting --lang
    ahead of time allows 'astro_hunt_cli.py --lang en --help' to render localized help.
    """
    tokens = list(sys.argv[1:] if argv is None else argv)
    for idx, tok in enumerate(tokens):
        if tok == "--lang" and idx + 1 < len(tokens):
            cand = tokens[idx + 1].strip().lower()
            if cand in SUPPORTED_LANGS:
                return cand
        elif tok.startswith("--lang="):
            cand = tok.split("=", 1)[1].strip().lower()
            if cand in SUPPORTED_LANGS:
                return cand
    return "es"


def _safe_load_json(path: Path) -> Any:
    """Load a JSON file from disk if present; return None otherwise."""
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def _normalize_tic(tic_val: Any) -> str:
    """Standardize TIC identifiers by stripping redundant prefixes and leading zeros."""
    s = str(tic_val).strip()
    return s.replace("TIC ", "").replace("TIC_", "").lstrip("0") or s


def cmd_test(args: argparse.Namespace) -> int:
    """Run the complete unit and FITS regression test suite using the active Python interpreter."""
    # Step: Invoke pytest via sys.executable so pinned environment dependencies are guaranteed.
    cmd = [sys.executable, "-m", "pytest", "-v", str(ROOT_DIR / "tests")]
    if args.extra:
        cmd.extend(args.extra)
    proc = subprocess.run(cmd, cwd=str(ROOT_DIR))
    return int(proc.returncode)


def cmd_audit_target(args: argparse.Namespace) -> int:
    """
    Run the full v1.0.0 (v3.6 validated) audit on a single TESS target:
      1. Load central config.yaml and fix the global random seed for reproducibility.
      2. Run 1D transit search (>= 0.20 d, harmonic BIC audit, odd-even, secondary, V-shape).
      3. Cross-match 6 astrophysical catalogs (VSX, SIMBAD, ASAS-SN, TOI/Exoplanet Archive,
         TEV, Gaia Variability) unless --skip-catalogs is set.
      4. If a local TPF (_tp.fits) is provided, compute difference-image centroid offset
         and Gaia DR3 aperture dilution table.
      5. Write the structured JSON report and provenance manifest, and print a localized summary.
    """
    lang = _normalize_lang(getattr(args, "lang", "es"))
    msg = _I18N[lang]

    # Step 1: Load central configuration and pin random seed so vetting is reproducible.
    cfg = load_config(args.config)
    set_global_seed(int(cfg["project"]["random_seed"]))

    # Step 2: Load SPOC light curve FITS and extract stellar/target metadata from header.
    lc_path = Path(args.lc_fits).resolve()
    time, flux, meta = load_tess_fits_lightcurve(str(lc_path))

    tic_id = str(args.tic_id or meta.get("tic_id", "UNKNOWN"))
    ra = float(args.ra if args.ra is not None else meta.get("ra", 0.0))
    dec = float(args.dec if args.dec is not None else meta.get("dec", 0.0))
    r_star = float(meta.get("r_star_rsun") or 1.0)
    t_eff = float(meta.get("t_eff_k") or 5778.0)

    # Step 3: Run 1D BLS transit search and astrophysical vetting using config.yaml thresholds.
    bls_cfg = cfg["bls"]
    survey_cfg = cfg["tess_survey"]
    cand, _ = search_and_vet_transits(
        time=time,
        flux=flux,
        tic_id=tic_id,
        ra=ra,
        dec=dec,
        r_star_rsun=r_star,
        t_eff_k=t_eff,
        min_period=float(bls_cfg["min_period_days"]),
        max_period=float(bls_cfg["max_period_days"]),
        detrend_window_days=float(survey_cfg["detrend_window_days"]),
    )

    # Step 4: Automatic 6-catalog cross-match (VSX, SIMBAD, ASAS-SN, TOI/Exoplanet, TEV, Gaia Vari).
    # Why: Prevents reporting known eclipsing binaries or cataloged variables as new candidates.
    catalog_audit = (
        {"skipped": True, "summary_phrase": msg["cat_skipped"]}
        if args.skip_catalogs
        else audit_all_catalogs(ra=ra, dec=dec, tic_id=tic_id, config=cfg)
    )

    # Step 5: Pixel-level TPF centroid and Gaia dilution vetting if a local _tp.fits cube is provided.
    # Why: Detects nearby eclipsing binaries (NEBs) whose flux leaks into the SPOC aperture.
    tpf_audit: Optional[Dict[str, Any]] = None
    if args.tpf_fits:
        tpf_audit = audit_tpf_fits_file(
            tpf_path=Path(args.tpf_fits).resolve(),
            period_days=cand.period_days,
            t0_btjd=cand.t0_btjd,
            duration_days=cand.duration_hours / 24.0,
            observed_depth_ppm=cand.depth_ppm,
            gaia_stars=None,
            config=cfg,
        )

    # Step 6: Consolidate final disposition following the strict fail-closed veto hierarchy.
    final_disposition = "CANDIDATE_PENDING_FOLLOWUP"
    reasons: List[str] = []
    if not cand.passed_vetting:
        final_disposition = "DISCARDED_VETTING"
        reasons.append(cand.vetting_notes)
    if not args.skip_catalogs and catalog_audit.get("has_known_match"):
        final_disposition = "KNOWN_CATALOG_OBJECT"
        reasons.append(catalog_audit.get("report_phrase", msg["cat_match_default"]))
    if tpf_audit is not None:
        if tpf_audit.get("verdict") == "FAIL":
            final_disposition = "DISCARDED_NEB_TPF"
            reasons.append(tpf_audit.get("verdict_reason", msg["tpf_fail_default"]))
        elif tpf_audit.get("verdict") == "AMBIGUOUS" and final_disposition == "CANDIDATE_PENDING_FOLLOWUP":
            final_disposition = "AMBIGUOUS_TPF_NEEDS_FOLLOWUP"
            reasons.append(tpf_audit.get("verdict_reason", msg["tpf_ambig_default"]))

    # Step 7: Save full JSON audit report and provenance manifest for reproducibility.
    result_payload = {
        "pipeline_version": CLI_VERSION,
        "language": lang,
        "tic_id": tic_id,
        "ra": ra,
        "dec": dec,
        "final_disposition": final_disposition,
        "disposition_reasons": reasons,
        "transit_candidate": cand.to_dict(),
        "veto_log": cand.veto_log,
        "harmonic_audit": cand.harmonic_audit,
        "catalog_audit": catalog_audit,
        "tpf_audit": tpf_audit,
    }

    out_path = Path(args.output) if args.output else (ROOT_DIR / "data" / f"audit_TIC_{_normalize_tic(tic_id)}.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(result_payload, fh, indent=2, ensure_ascii=False)

    manifest_path = save_run_manifest(
        run_name=f"audit_TIC_{_normalize_tic(tic_id)}",
        config=cfg,
        input_targets=[f"TIC {_normalize_tic(tic_id)}"],
        output_files=[str(out_path.relative_to(ROOT_DIR)) if out_path.is_relative_to(ROOT_DIR) else str(out_path)],
        extra_metrics={"final_disposition": final_disposition, "period_days": cand.period_days},
        out_dir=ROOT_DIR / "data" / "manifests",
    )

    print(msg["audit_done"].format(tic=_normalize_tic(tic_id), disp=final_disposition))
    print(msg["audit_metrics"].format(period=cand.period_days, depth=cand.depth_ppm, snr=cand.snr))
    if not args.skip_catalogs:
        print(msg["audit_catalogs"].format(phrase=catalog_audit.get("summary_phrase")))
    if tpf_audit is not None:
        print(msg["audit_tpf"].format(verdict=tpf_audit.get("verdict"), reason=tpf_audit.get("verdict_reason")))
    print(msg["audit_outputs"].format(out=out_path.name, manifest=manifest_path.name))
    return 0


def build_unified_summary(cfg: Dict[str, Any], root_dir: Path = ROOT_DIR) -> Dict[str, Any]:
    """
    Construye la tabla única consolidada de candidatos y descartados (Requisito #14)
    a partir de todos los resultados históricos (Gaia DR3 + TESS Rondas 1, 2 y 3 + TPF EXO-01).

    Deduplica objetos repetidos entre sub-rondas conservando el registro más profundo
    y aplicando las resoluciones forenses verificadas (OBJ-06 en VSX y EXO-01 en TPF).
    """
    data_dir = root_dir / "data"
    rows: List[Dict[str, Any]] = []
    input_targets_all: List[str] = []

    # 1. Anomalías estelares de Gaia DR3 (Ronda 1 — 9 objetos priorizados del pool de 1,093)
    gaia_anomalies = _safe_load_json(data_dir / "stellar_anomalies_candidates.json") or []
    for idx, item in enumerate(gaia_anomalies, start=1):
        sid = str(item.get("source_id", f"GAIA_{idx}"))
        input_targets_all.append(f"GaiaDR3:{sid}")
        # Ninguna anomalía Gaia fue descartada como falso positivo instrumental; son objetos peculiares catalogados
        rows.append(
            {
                "object_id": f"Gaia DR3 {sid}",
                "alias_reporte": f"OBJ-0{idx}" if idx <= 5 else f"GAIA-{idx:02d}",
                "domain": "Gaia_DR3_Stellar_Anomaly",
                "round_origin": "Ronda_1_Gaia",
                "ra": round(float(item.get("ra", 0.0)), 6),
                "dec": round(float(item.get("dec", 0.0)), 6),
                "period_days": "",
                "depth_ppm": "",
                "snr": "",
                "disposition": "CATALOGED_ABERRANT_STAR",
                "reason": str(item.get("diagnosis", "Outlier astrométrico/fotométrico Gaia DR3")).replace("\n", " "),
            }
        )

    # 2. Recopila todos los objetivos TESS de Rondas 1, 2 (v1/v2/v3) y 3 deduplicados por TIC
    #    Prioridad de registro: Ronda 3 > Ronda 2 v3 > Ronda 2 v2 > Ronda 2 v1 > Ronda 1
    tess_records: Dict[str, Dict[str, Any]] = {}

    def _register_tess(items: List[Dict[str, Any]], round_label: str) -> None:
        for rec in items:
            tic_norm = _normalize_tic(rec.get("tic_id", ""))
            if not tic_norm:
                continue
            input_targets_all.append(f"TIC:{tic_norm}")
            passed = bool(rec.get("passed_vetting", False))
            notes = str(rec.get("vetting_notes", "")).strip() or ("Aprobó vetos automáticos" if passed else "Rechazado en vetos")
            disposition = "PENDING_TPF_CATALOG_AUDIT" if passed else "DISCARDED_VETTING"
            tess_records[tic_norm] = {
                "object_id": f"TIC {tic_norm}",
                "alias_reporte": "",
                "domain": "TESS_Transit_Search",
                "round_origin": round_label,
                "ra": round(float(rec.get("ra", 0.0)), 6) if rec.get("ra") is not None else "",
                "dec": round(float(rec.get("dec", 0.0)), 6) if rec.get("dec") is not None else "",
                "period_days": round(float(rec.get("period_days", 0.0)), 6) if rec.get("period_days") is not None else "",
                "depth_ppm": round(float(rec.get("depth_ppm", 0.0)), 1) if rec.get("depth_ppm") is not None else "",
                "snr": round(float(rec.get("snr", 0.0)), 2) if rec.get("snr") is not None else "",
                "disposition": disposition,
                "reason": notes,
            }

    _register_tess(_safe_load_json(data_dir / "tess_transit_candidates.json") or [], "Ronda_1_TESS")
    _register_tess(_safe_load_json(data_dir / "tess_mdwarf_round2_results.json") or [], "Ronda_2_v1")
    _register_tess(_safe_load_json(data_dir / "tess_mdwarf_round2_v2_results.json") or [], "Ronda_2_v2")
    _register_tess(_safe_load_json(data_dir / "tess_round2_v3_prewhitened.json") or [], "Ronda_2_v3")

    r3_data = _safe_load_json(data_dir / "tess_round3_massive_results.json") or {}
    if isinstance(r3_data, dict) and isinstance(r3_data.get("stage2_hits"), list):
        _register_tess(r3_data["stage2_hits"], "Ronda_3_Massive")

    # 3. Integra dinámicamente los resultados calculados en vivo por `run_validation_suite.py`
    #    (sin escribir periodos ni textos de catálogo a mano en el código fuente)
    val_report = _safe_load_json(data_dir / "validation_suite_report.json") or {}
    reg = val_report.get("test1_regressions", {})

    # Si existe salida calculada para OBJ-06 en validation_suite_report.json, la incorpora automáticamente
    if "394006749" in tess_records and isinstance(reg.get("OBJ-06"), dict):
        r06 = reg["OBJ-06"]
        vsx_list = r06.get("vsx_matches") or []
        vsx_first = vsx_list[0] if vsx_list else {}
        tess_records["394006749"]["alias_reporte"] = "OBJ-06"
        tess_records["394006749"]["period_days"] = round(float(r06.get("period_days", 0.0)), 6)
        if vsx_first:
            tess_records["394006749"]["disposition"] = "DISCARDED_KNOWN_VSX_EB"
            tess_records["394006749"]["reason"] = (
                f"[Calculado en validation_suite_report.json] Coincidencia VSX: {vsx_first.get('name')} "
                f"(tipo={vsx_first.get('type')}, P_vsx={vsx_first.get('period_days')} d, sep={vsx_first.get('sep_arcsec')} arcsec)."
            )

    # Si existe salida calculada para EXO-01 en validation_suite_report.json, la incorpora automáticamente
    if "141708335" in tess_records and isinstance(reg.get("EXO-01"), dict):
        re01 = reg["EXO-01"]
        src_star = re01.get("closest_gaia_source") or {}
        tess_records["141708335"]["alias_reporte"] = "EXO-01"
        tess_records["141708335"]["period_days"] = round(float(re01.get("period_days", 0.0)), 6)
        if re01.get("tpf_verdict") == "FAIL":
            tess_records["141708335"]["disposition"] = "DISCARDED_NEB_TPF"
            tess_records["141708335"]["reason"] = (
                f"[Calculado en validation_suite_report.json] TPF={re01.get('tpf_verdict')}: "
                f"fuente Gaia DR3 {src_star.get('source_id')} (G={src_star.get('g_mag')}, "
                f"offset_centroide={src_star.get('offset_arcsec')} arcsec, pico_SNR={re01.get('peak_snr')} sigma)."
            )

    # Ordena los registros TESS: primero los de alias destacado, luego candidatos, luego descartados por SNR descendente
    sorted_tess = sorted(
        tess_records.values(),
        key=lambda r: (
            0 if r["alias_reporte"] else 1,
            0 if "CANDIDATE" in r["disposition"] else 1,
            -(float(r["snr"]) if r["snr"] != "" else -1.0),
        ),
    )
    rows.extend(sorted_tess)

    # Guarda la tabla única en formato CSV (para análisis programático)
    csv_path = data_dir / "unified_audit_table.csv"
    fieldnames = [
        "object_id",
        "alias_reporte",
        "domain",
        "round_origin",
        "ra",
        "dec",
        "period_days",
        "depth_ppm",
        "snr",
        "disposition",
        "reason",
    ]
    with open(csv_path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    # Conteo por categoría de disposición para trazabilidad exacta (Requisito #7 y #14)
    counts_by_disposition: Dict[str, int] = {}
    for r in rows:
        disp = r["disposition"]
        counts_by_disposition[disp] = counts_by_disposition.get(disp, 0) + 1

    # Guarda también un resumen legible en Markdown con el desglose y los primeros 35 registros clave
    md_path = data_dir / "unified_audit_table.md"
    md_lines = [
        "# Tabla Única Consolidada de Candidatos y Descartados — Astro-Hunt v2.0",
        "",
        f"Total de objetos únicos consolidados en la tabla: **{len(rows)}**",
        "",
        "## Resumen de Disposiciones",
        "",
        "| Disposición | Conteo |",
        "| :--- | ---: |",
    ]
    for disp, cnt in sorted(counts_by_disposition.items()):
        md_lines.append(f"| `{disp}` | {cnt} |")

    md_lines.extend(
        [
            "",
            "## Objetos Destacados y Muestra Principal (ver `unified_audit_table.csv` para el listado completo)",
            "",
            "| Objeto | Alias | Ronda | Periodo (d) | Prof. (ppm) | SNR | Disposición | Motivo |",
            "| :--- | :--- | :--- | ---: | ---: | ---: | :--- | :--- |",
        ]
    )
    for r in rows[:35]:
        md_lines.append(
            f"| {r['object_id']} | {r['alias_reporte'] or '-'} | {r['round_origin']} | "
            f"{r['period_days']} | {r['depth_ppm']} | {r['snr']} | `{r['disposition']}` | {r['reason']} |"
        )

    with open(md_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(md_lines) + "\n")

    # Genera el manifiesto reproducible con los conteos y lista de entradas (Requisitos #7 y #8)
    manifest_path = save_run_manifest(
        run_name="unified_summary_rondas_1_2_3",
        config=cfg,
        input_targets=sorted(set(input_targets_all)),
        output_files=[
            str(csv_path.relative_to(root_dir)),
            str(md_path.relative_to(root_dir)),
        ],
        extra_metrics={
            "total_unified_rows": len(rows),
            "gaia_anomalies_count": len(gaia_anomalies),
            "unique_tess_objects_count": len(tess_records),
            "counts_by_disposition": counts_by_disposition,
        },
        out_dir=data_dir / "manifests",
    )

    return {
        "csv_path": str(csv_path),
        "md_path": str(md_path),
        "manifest_path": str(manifest_path),
        "total_rows": len(rows),
        "counts_by_disposition": counts_by_disposition,
    }



def cmd_build_summary(args: argparse.Namespace) -> int:
    """CLI subcommand to regenerate the unified candidate/discarded table and run manifest."""
    lang = _normalize_lang(getattr(args, "lang", "es"))
    msg = _I18N[lang]
    cfg = load_config(args.config)
    set_global_seed(int(cfg["project"]["random_seed"]))
    summary = build_unified_summary(cfg, root_dir=ROOT_DIR)
    print(msg["summary_done"].format(n=summary["total_rows"]))
    for disp, cnt in sorted(summary["counts_by_disposition"].items()):
        print(f"  - {disp}: {cnt}")
    print(msg["summary_csv"].format(name=Path(summary["csv_path"]).name))
    print(msg["summary_md"].format(name=Path(summary["md_path"]).name))
    print(msg["summary_manifest"].format(name=Path(summary["manifest_path"]).name))
    return 0


def build_parser(lang: str = "es") -> argparse.ArgumentParser:
    """
    Build the localized CLI argument parser for astro_hunt v1.0.0 (v3.6 validated).

    Parameters
    ----------
    lang : str
        Output/help language code: 'es' (Spanish, default) or 'en' (English).
    """
    lang_code = _normalize_lang(lang)
    msg = _I18N[lang_code]

    parser = argparse.ArgumentParser(
        prog="astro_hunt_cli",
        description=msg["desc"],
    )
    parser.add_argument(
        "--lang",
        choices=list(SUPPORTED_LANGS),
        default=lang_code,
        help=msg["opt_lang"],
    )
    parser.add_argument(
        "--config",
        default=str(ROOT_DIR / "config.yaml"),
        help=msg["opt_config"],
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"astro_hunt {msg['version_label']}",
        help=msg["opt_version"],
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # Subcommand 1: test
    p_test = sub.add_parser("test", help=msg["sub_test"])
    p_test.add_argument("extra", nargs="*", help=msg["sub_test_extra"])
    p_test.set_defaults(func=cmd_test)

    # Subcommand 2: audit-target
    p_audit = sub.add_parser("audit-target", help=msg["sub_audit"])
    p_audit.add_argument("--lc-fits", required=True, help=msg["opt_lc_fits"])
    p_audit.add_argument("--tpf-fits", default=None, help=msg["opt_tpf_fits"])
    p_audit.add_argument("--tic-id", default=None, help=msg["opt_tic_id"])
    p_audit.add_argument("--ra", type=float, default=None, help=msg["opt_ra"])
    p_audit.add_argument("--dec", type=float, default=None, help=msg["opt_dec"])
    p_audit.add_argument("--skip-catalogs", action="store_true", help=msg["opt_skip_cat"])
    p_audit.add_argument("--output", default=None, help=msg["opt_output"])
    p_audit.set_defaults(func=cmd_audit_target)

    # Subcommand 3: build-summary
    p_sum = sub.add_parser("build-summary", help=msg["sub_summary"])
    p_sum.set_defaults(func=cmd_build_summary)

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    """Main CLI entry point supporting --lang es|en for help and runtime output."""
    lang = _detect_lang_from_argv(argv)
    parser = build_parser(lang=lang)
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
