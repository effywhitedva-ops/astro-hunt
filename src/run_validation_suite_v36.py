"""
Suite completa de calibración (seed=42 + calibración ampliada seed=142), auditoría de
preregistro, compuerta TPF generalizada auditable sector por sector, rescate 1D fuerte
ante inconsistencia de profundidad entre sectores, regla propia fail-closed de binarias
eclipsantes sobre el blanco, cierre de la grieta PROBABLE + eb_2p y 8.º conjunto ciego
independiente para Astro-Hunt v3.6.

Cambios y garantías metodológicas v3.6:
  - Tarea 1 (TPF auditable sector por sector + refinamiento físico):
      Guarda `tpf_per_sector_json`, `tpf_n_clear_fp`, `tpf_n_on_target_strong` y
      `tpf_block_reason` en el CSV y escribe un JSON dedicado con el detalle por sector.
      Integra la PSF 2D de TESS sobre la máscara real de apertura SPOC HDU 2 y utiliza
      la banda Gaia `RP` (~banda TESS) junto al cono `95″`, manteniendo intactos los
      umbrales congelados (`18.0″`, `5.0σ`) en el sector ancla y el guardián on-target.
  - Tarea 2 (Rescate 1D fuerte en compuerta de profundidad entre sectores):
      `evaluate_sector_depth_eb_rescue_v36()` evalúa, antes de enviar a `NECESITA_REVISION`
      por inconsistencia de profundidad entre sectores, señales 1D inequívocas de binaria
      (`PERIODO_AMBIGUO_PARIDAD` con `odd_even_sigma >= 5.0`, `eb_2p_delta_bic >= 100.0`
      excluyendo explícitamente `PERIODO_ALIAS_0.5x`, o eclipse secundario dual confirmado
      `>= 3.5σ` con profundidad `> 15%`), sin depender de TRICERATOPS. Calibrado en 60
      blancos (`0/30` costo CP/KP, `2/30` FP rescatados; `0/209` FPR en inyecciones 1D).
  - Tarea 3 (Calibración ampliada, fail-closed en `fpp_q25` y profundidades secundarias):
      `apply_on_target_eb_rule_v36()` exige `fpp_q25` finito y `>= min_fpp_q25` (si falta,
      es `None`, vacío o `NaN` se cierra fail-closed y registra `eb_rule_block_reason`).
      Guarda `secondary_depth_ppm` y `raw_secondary_depth_ppm` en el CSV. Excluye
      `PERIODO_ALIAS_0.5x` del disparador `eb_2p` para proteger planetas en mitad de periodo.
  - Tarea 4 (Cierre de la grieta PROBABLE + eb_2p_flagged y guarda de secundario dual):
      `apply_post_triceratops_guards_v36()` envía a `NECESITA_REVISION` (NUNCA a
      `FALSO_POSITIVO`) cualquier blanco en `PLANETA_PROBABLE` con `eb_2p_flagged=True`
      (regla 100% observable, sin leer `p_ref_days`, válida tanto en validación como en
      búsqueda ciega real) o con secundario dual fuerte `>= 4.5σ` y profundidad `> 3%` a
      `P >= 2.0 d` (guarda de pureza calibrada en `seed=142`, `0/30` CP/KP afectados).
  - Tarea 5 (Preregistro congelado, exclusiones completas v2–v3.5 y 8.º ciego):
      `verify_frozen_preregistration_v36()` comprueba `sha256_hashes` y `created_utc` de
      `validation_targets_v3.6.yaml` (falla con código != 0 ante lista vacía, archivo faltante
      o hash alterado) y escribe `validation_targets_v3.6.sha256.json`. Las exclusiones
      incluyen explícitamente `blind_set_v3.5_seed2032.json` y `calibration_extended_v3.6_seed142.json`
      en `data/excluded_prior_targets_v2_to_v35.json`.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import yaml

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from config_loader import (
    BASE_DIR,
    DEFAULT_CONFIG_PATH,
    collect_environment_versions,
    compute_file_sha256,
    load_config,
)
from multisector_loader import fetch_all_spoc_2min_sectors, load_and_stitch_multisector
from tpf_vetting import audit_tesscut_multisector_tpf, sky_sep_arcsec
from transit_hunter import load_tess_fits_lightcurve, search_and_vet_transits
from triceratops_vetter import run_triceratops_vetting

DATA_DIR = BASE_DIR / "data"
CACHE_V36_DIR = DATA_DIR / "triceratops_cache_v36"
RUN_LOG_V36 = DATA_DIR / "run_log_v3.6.txt"
PREREG_V36_YAML = BASE_DIR / "validation_targets_v3.6.yaml"
PREREG_V36_SHA_MANIFEST = BASE_DIR / "validation_targets_v3.6.sha256.json"
EXCLUDED_PRIOR_V34_PATH = DATA_DIR / "excluded_prior_targets_v2_to_v34.json"
EXCLUDED_PRIOR_V35_PATH = DATA_DIR / "excluded_prior_targets_v2_to_v35.json"
BLIND_V33_PATH = DATA_DIR / "blind_set_v3.3_seed2030.json"
BLIND_V34_PATH = DATA_DIR / "blind_set_v3.4_seed2031.json"
BLIND_V35_PATH = DATA_DIR / "blind_set_v3.5_seed2032.json"
CAL_EXT_V36_PATH = DATA_DIR / "calibration_extended_v3.6_seed142.json"
BLIND_V36_PATH = DATA_DIR / "blind_set_v3.6_seed2033.json"
V32_REPORT_PATH = DATA_DIR / "validation_suite_v3.2_report.json"
EXOFOP_SNAPSHOT_PATH = DATA_DIR / "exofop_toi_snapshot.csv"


def _log(msg: str, mode: str = "general", log_path: Optional[Path] = None) -> None:
    """Registra cada evento con hora UTC, PID y modo en consola y en `data/run_log_v3.6.txt`."""
    ts = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    line = f"[{ts}] [PID={os.getpid()}] [MODE={mode}] {msg}"
    print(line, flush=True)
    lp = log_path or RUN_LOG_V36
    lp.parent.mkdir(parents=True, exist_ok=True)
    with open(lp, "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


# Step: Safely parse any scalar or string value into a finite Python float (or None).
# Why: CSV/JSON fields can contain None, empty strings, or NaN; fail-closed guards rely
# on distinguishing valid finite numbers from missing/corrupt values.
def _parse_finite_float(val: Any) -> Optional[float]:
    """
    Convierte `val` a float finito o devuelve `None` si falta, es `None`, cadena vacía o `NaN`.
    Utilizado para garantizar evaluación fail-closed (ej. `fpp_q25` en Tarea 3).
    """
    if val is None:
        return None
    if isinstance(val, str) and val.strip() == "":
        return None
    try:
        f = float(val)
        return f if np.isfinite(f) else None
    except (TypeError, ValueError):
        return None


# Step: Extract the catalog reference period from a target dict across naming conventions.
# Why: Prior sets used p_true, p_ref_days, or period_ref_days; normalizing here
# eliminates silent 0.0 fallbacks during period-recovery auditing.
def extract_reference_period(item: Dict[str, Any]) -> float:
    """
    Extrae el periodo de referencia del blanco de forma unificada (`p_ref_days`, `p_true`,
    `period_ref_days` o `period_days`). Conserva la corrección del bug `p_ref_days` vs `p_true`.
    """
    for key in ("p_ref_days", "p_true", "period_ref_days", "period_days"):
        val = item.get(key)
        fval = _parse_finite_float(val)
        if fval is not None and fval > 0.0:
            return fval
    return 0.0


# Step: Classify whether the recovered BLS period matches the reference period or a harmonic.
# Why: Distinguishes exact recovery (within 3%) from 2x/0.5x/3x/0.33x aliases so audit
# metrics honestly separate exact period recovery from harmonic detections.
def check_period_match(p_meas: float, p_ref: float, tol: float = 0.03) -> str:
    """Clasifica coincidencia del periodo medido contra `p_ref`: EXACTO, ALIAS_0.5x/2x/3x o NO_RECUPERADO."""
    if p_ref <= 0 or p_meas <= 0 or not (np.isfinite(p_meas) and np.isfinite(p_ref)):
        return "SIN_REFERENCIA"
    ratio = p_meas / p_ref
    if abs(ratio - 1.0) <= tol:
        return "EXACTO"
    for fac, label in ((0.5, "ALIAS_0.5x"), (2.0, "ALIAS_2x"), (1.0 / 3.0, "ALIAS_0.33x"), (3.0, "ALIAS_3x")):
        if abs(ratio - fac) <= tol * max(fac, 0.5):
            return label
    return "NO_RECUPERADO"


def period_ok_or_flagged(p_class_ms: str, period_alias_flag: str) -> bool:
    """Criterio oficial de periodo recuperado o alias explícitamente señalizado por el pipeline."""
    pc = str(p_class_ms or "NO_RECUPERADO")
    flag = str(period_alias_flag or "NONE")
    if pc == "EXACTO":
        return True
    if pc.startswith("ALIAS_") and flag != "NONE":
        return True
    return False


def _first_failed_filter(veto_log: Sequence[Dict[str, Any]]) -> Tuple[str, str]:
    """Devuelve el nombre y detalle del primer veto duro 1D fallado."""
    for v in veto_log:
        if not v.get("passed", True):
            return str(v.get("filter", "unknown")), str(v.get("detail", v.get("value", "")))
    return "NONE", ""


def _load_calibration_items() -> List[Dict[str, Any]]:
    """Carga los 20 blancos de calibración de referencia (`seed=42`) desde `validation_suite_v3.2_report.json`."""
    rep = json.loads(V32_REPORT_PATH.read_text(encoding="utf-8"))
    return list(rep["calibration_cp_kp"]["items"]) + list(rep["calibration_fp_eb"]["items"])


def _load_extended_calibration_items() -> List[Dict[str, Any]]:
    """Carga los 40 blancos nuevos de calibración ampliada (`seed=142`, 0 solapamiento v2–v3.5)."""
    doc = json.loads(CAL_EXT_V36_PATH.read_text(encoding="utf-8"))
    return list(doc["cp_kp"]) + list(doc["fp_eb"])


# ==============================================================================
# TAREA 5 (heredada y endurecida de v3.5): Verificador real de preregistro v3.6
# ==============================================================================

# Step: Cryptographically verify all 22 frozen code/config/data SHA-256 hashes before running.
# Why: Enforces preregistration integrity by refusing to run a blind validation if any
# code, threshold, or exclusion list was modified after the preregistration timestamp.
def verify_frozen_preregistration_v36(
    prereg_path: Optional[Path] = None,
    base_dir: Optional[Path] = None,
    mode: str = "verify-prereg",
    write_log: bool = True,
) -> Dict[str, Any]:
    """
    Verifica criptográficamente (SHA-256) todos los archivos listados bajo `sha256_hashes`
    en `validation_targets_v3.6.yaml`, leyendo también la marca temporal real `created_utc`.

    Falla explícitamente (lanza excepción) si:
      1. El archivo YAML no existe o está mal formado.
      2. `sha256_hashes` falta, no es diccionario o está vacío (`len == 0`).
      3. Falta cualquier archivo listado en disco.
      4. Algún SHA-256 no coincide byte a byte.
    """
    yaml_path = Path(prereg_path) if prereg_path is not None else PREREG_V36_YAML
    root = Path(base_dir) if base_dir is not None else BASE_DIR

    if not yaml_path.exists():
        raise FileNotFoundError(f"Falta archivo de preregistro congelado: {yaml_path}")

    doc = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    if not isinstance(doc, dict):
        raise ValueError(f"Archivo de preregistro YAML inválido o vacío: {yaml_path}")

    hashes = doc.get("sha256_hashes")
    if not isinstance(hashes, dict) or len(hashes) == 0:
        raise ValueError(
            f"Violación de preregistro v3.6: `sha256_hashes` ausente o vacío en {yaml_path.name} "
            f"(se requieren >= 1 archivos con hash SHA-256)."
        )

    created_utc = doc.get("created_utc")
    missing_files: List[str] = []
    mismatches: List[Dict[str, str]] = []
    verified_files: List[str] = []

    for rel, expected in hashes.items():
        rel_str = str(rel).strip()
        exp_str = str(expected or "").strip().lower()
        fp = root / rel_str
        if not fp.exists() or not fp.is_file():
            missing_files.append(rel_str)
            continue
        actual = compute_file_sha256(fp).lower()
        if actual != exp_str:
            mismatches.append({"file": rel_str, "expected": exp_str, "actual": actual})
        else:
            verified_files.append(rel_str)

    if missing_files or mismatches:
        parts = []
        if missing_files:
            parts.append(f"archivos faltantes ({len(missing_files)}): {missing_files}")
        if mismatches:
            parts.append(f"hashes alterados ({len(mismatches)}): {mismatches}")
        raise RuntimeError(f"Violación de preregistro v3.6 en {yaml_path.name}: {'; '.join(parts)}")

    prereg_sha = compute_file_sha256(yaml_path)
    result = {
        "verified": True,
        "n_files": len(verified_files),
        "created_utc": created_utc,
        "prereg_timestamp": created_utc,
        "prereg_file": yaml_path.name,
        "prereg_sha256": prereg_sha,
        "verified_files": sorted(verified_files),
    }

    if write_log:
        _log(
            f"Preregistro SHA-256 VERIFICADO ({yaml_path.name}, created_utc={created_utc}, "
            f"n_files={len(verified_files)}, yaml_sha256={prereg_sha[:16]}...): "
            f"{', '.join(sorted(verified_files))}",
            mode=mode,
        )
    return result


def write_prereg_sha256_manifest(
    prereg_path: Optional[Path] = None,
    manifest_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Guarda el SHA-256 del propio `validation_targets_v3.6.yaml` en `validation_targets_v3.6.sha256.json`."""
    yaml_path = Path(prereg_path) if prereg_path is not None else PREREG_V36_YAML
    out_path = Path(manifest_path) if manifest_path is not None else PREREG_V36_SHA_MANIFEST
    if not yaml_path.exists():
        raise FileNotFoundError(f"No existe {yaml_path} para generar su manifiesto SHA-256.")

    doc = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
    sha = compute_file_sha256(yaml_path)
    manifest = {
        "file": yaml_path.name,
        "sha256": sha,
        "size_bytes": int(yaml_path.stat().st_size),
        "prereg_created_utc": doc.get("created_utc"),
        "n_hashed_files_inside_yaml": len(doc.get("sha256_hashes") or {}),
        "manifest_created_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    out_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest


# ==============================================================================
# TAREA 2: Rescate 1D fuerte ante inconsistencia de profundidad entre sectores
# ==============================================================================

# Step: Evaluate strong 1D eclipsing-binary evidence when sector-to-sector depth varies.
# Why: A blended or eccentric EB can trigger sector-depth inconsistency; checking for
# strong odd-even asymmetry (>=5 sigma), 2P BIC preference (>=100), or dual secondary
# eclipse rescues clear FPs instead of leaving them stuck in NECESITA_REVISION.
def evaluate_sector_depth_eb_rescue_v36(
    period_alias_flag: str,
    odd_even_sigma: float,
    eb_2p_delta_bic: float,
    secondary_snr: float,
    raw_secondary_snr: float,
    secondary_depth_ppm: float,
    raw_secondary_depth_ppm: float,
    primary_depth_ppm: float,
    cfg: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Evalúa, cuando un blanco va a ser enviado a `NECESITA_REVISION` por inconsistencia de
    profundidad entre sectores (después de TPF y antes de TRICERATOPS), si ya existe
    evidencia física 1D inequívoca de binaria eclipsante.

    DECLARACION EXPLICITA DE ORIGEN:
      Regla propia preregistrada de Astro-Hunt v3.6 (`PROPRIETARY_SECTOR_DEPTH_EB_RESCUE_V36`),
      independiente de TRICERATOPS y validada en calibración ampliada (`0/30` costo CP/KP,
      `2/30` FP rescatados) y en 209 inyecciones estándar v3.4 (`0/209` FPR).

    Protección física crítica:
      Excluye explícitamente `period_alias_flag == "PERIODO_ALIAS_0.5x"` del criterio
      `eb_2p_delta_bic >= 100.0`, ya que un planeta real detectado en `0.5 * P_true` tiene
      épocas impares vacías (profundidad ~0) y dispara artificialmente `eb_2p_delta_bic`
      (verificado en calibración ampliada sobre `TOI-1283.01` / HAT-P-17 b).
    """
    pg_cfg = cfg.get("pre_triceratops_gates", {})
    veto_cfg = cfg.get("vetoes", {})
    if not bool(pg_cfg.get("sector_depth_eb_rescue_enabled", True)):
        return {"evaluated": False, "triggered": False, "new_box": None, "rule_origin": "", "reasons": []}

    oe_min = float(pg_cfg.get("sector_depth_eb_odd_even_min_sigma", 5.0))
    eb2p_min = float(pg_cfg.get("sector_depth_eb_2p_min_delta_bic", 100.0))
    sec_min = float(pg_cfg.get("sector_depth_eb_sub_sec_min_snr", 3.5))
    sec_ratio_min = float(veto_cfg.get("max_secondary_depth_ratio", 0.15))

    flag = str(period_alias_flag or "NONE")
    is_half_alias = (flag == "PERIODO_ALIAS_0.5x")
    oe_val = float(odd_even_sigma or 0.0)
    eb2p_val = float(eb_2p_delta_bic or 0.0)
    sec_val = float(secondary_snr or 0.0)
    raw_sec_val = float(raw_secondary_snr or 0.0)
    prim_d = float(primary_depth_ppm or 0.0)
    eff_sec_d = max(float(secondary_depth_ppm or 0.0), float(raw_secondary_depth_ppm or 0.0))

    reasons: List[str] = []
    if flag == "PERIODO_AMBIGUO_PARIDAD" and oe_val >= oe_min:
        reasons.append(f"sd_1d_parity(oe={oe_val:.1f}s)")
    if (not is_half_alias) and eb2p_val >= eb2p_min:
        reasons.append(f"sd_1d_eb2p(dBIC={eb2p_val:.1f})")
    if sec_val >= sec_min and raw_sec_val >= sec_min and prim_d > 0.0 and (eff_sec_d > sec_ratio_min * prim_d):
        reasons.append(f"sd_1d_dual_secondary(det={sec_val:.1f}s,raw={raw_sec_val:.1f}s,ratio={eff_sec_d/prim_d:.3f})")

    if reasons:
        return {
            "evaluated": True,
            "triggered": True,
            "new_box": "FALSO_POSITIVO",
            "rule_origin": str(pg_cfg.get("sector_depth_eb_rescue_rule_origin", "PROPRIETARY_SECTOR_DEPTH_EB_RESCUE_V36")),
            "reasons": reasons,
        }
    return {"evaluated": True, "triggered": False, "new_box": None, "rule_origin": "", "reasons": []}


# ==============================================================================
# TAREA 3: Regla propia de binarias sobre el blanco (con fail-closed en fpp_q25)
# ==============================================================================

# Step: Proprietary Astro-Hunt v3.6 rule for on-target eclipsing binaries (NOT Giacalone 2021).
# Why: TRICERATOPS alone leaves high-FPP on-target EBs (FPP >= 0.50, NFPP <= 0.10) in
# NECESITA_REVISION; combining stable high FPP (median and q25 >= 0.50) with independent
# 1D EB morphology flags safely rejects them as FALSO_POSITIVO without hurting planets.
def apply_on_target_eb_rule_v36(
    tri_res: Dict[str, Any],
    period_alias_flag: str,
    odd_even_sigma: float,
    eb_2p_delta_bic: float,
    eb_2p_flagged: bool,
    secondary_snr: float,
    raw_secondary_snr: float,
    secondary_depth_ppm: float,
    raw_secondary_depth_ppm: float,
    primary_depth_ppm: float,
    cfg: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Aplica la regla propia preregistrada de Astro-Hunt v3.6 para binarias eclipsantes
    sobre el propio blanco (calibrada EXCLUSIVAMENTE en `seed=42` + `seed=142`, n=60).

    DECLARACION EXPLICITA DE ORIGEN:
      Regla PROPIA de Astro-Hunt v3.6 (`PROPRIETARY_ON_TARGET_EB_V36` y
      `PROPRIETARY_DEGEN_EB_RESCUE_V36`), NO un criterio publicado de Giacalone et al. (2021).

    Endurecimientos v3.6:
      - Fail-closed en `fpp_q25`: si `fpp_q25` falta, es `None`, vacío o `NaN`, la regla
        NO se activa y registra `block_reason = "missing_or_invalid_fpp_q25"`.
      - Protección física contra `PERIODO_ALIAS_0.5x`: nunca dispara el criterio `eb_2p`
        cuando la bandera armónica indica un alias de mitad de periodo con épocas impares vacías.
    """
    eb_cfg = cfg.get("on_target_eb_rule", {})
    veto_cfg = cfg.get("vetoes", {})
    if not bool(eb_cfg.get("enabled", True)):
        return {"triggered": False, "new_box": None, "rule_origin": "", "reasons": [], "block_reason": "disabled"}

    flag = str(period_alias_flag or "NONE")
    excl_half = bool(eb_cfg.get("exclude_half_period_alias_from_eb2p", True))
    is_half_alias = excl_half and (flag == "PERIODO_ALIAS_0.5x")

    sec_ratio_min = float(veto_cfg.get("max_secondary_depth_ratio", 0.15))
    sub_sec_min = float(eb_cfg.get("subthreshold_secondary_min_snr", 3.5))
    prim_d = float(primary_depth_ppm or 0.0)
    eff_sec_depth = max(float(secondary_depth_ppm or 0.0), float(raw_secondary_depth_ppm or 0.0))
    has_sub_sec = (
        float(secondary_snr or 0.0) >= sub_sec_min
        and float(raw_secondary_snr or 0.0) >= sub_sec_min
        and prim_d > 0.0
        and (eff_sec_depth > sec_ratio_min * prim_d)
    )

    status = str(tri_res.get("status", ""))
    curr_box = str(tri_res.get("triage_box", "NECESITA_REVISION"))

    # Caso 1: salida TRICERATOPS válida en zona de revisión con FPP alto estable sobre el blanco
    if status == "OK" and curr_box == "NECESITA_REVISION":
        if bool(tri_res.get("seed_disagreement", False)):
            return {"triggered": False, "new_box": None, "rule_origin": "", "reasons": [], "block_reason": "seed_disagreement"}

        fpp_val = _parse_finite_float(tri_res.get("fpp"))
        nfpp_val = _parse_finite_float(tri_res.get("nfpp"))
        q25_val = _parse_finite_float(tri_res.get("fpp_q25"))

        if fpp_val is None or nfpp_val is None:
            return {"triggered": False, "new_box": None, "rule_origin": "", "reasons": [], "block_reason": "missing_or_invalid_fpp_nfpp"}

        # Tarea 3 v3.6: cierre fail-closed obligatorio si fpp_q25 falta, es None, vacío o NaN
        if q25_val is None:
            return {"triggered": False, "new_box": None, "rule_origin": "", "reasons": [], "block_reason": "missing_or_invalid_fpp_q25"}

        min_fpp = float(eb_cfg.get("min_fpp_median", 0.50))
        min_q25 = float(eb_cfg.get("min_fpp_q25", 0.50))
        max_nfpp = float(eb_cfg.get("max_nfpp_median", 0.10))
        oe_min = float(eb_cfg.get("odd_even_min_sigma", 3.5))
        use_eb2p = bool(eb_cfg.get("use_eb_2p_flagged", True))

        if fpp_val < min_fpp or q25_val < min_q25 or nfpp_val > max_nfpp:
            return {"triggered": False, "new_box": None, "rule_origin": "", "reasons": [], "block_reason": "triceratops_outside_eb_zone"}

        reasons: List[str] = []
        if flag == "PERIODO_AMBIGUO_PARIDAD" and float(odd_even_sigma or 0.0) >= oe_min:
            reasons.append(f"odd_even_parity(oe={float(odd_even_sigma):.1f}s)")
        if use_eb2p and (not is_half_alias) and bool(eb_2p_flagged):
            reasons.append(f"eb_2p_bic(dBIC={float(eb_2p_delta_bic):.1f})")
        if has_sub_sec:
            reasons.append(f"dual_secondary_subthreshold(det={float(secondary_snr):.1f}s,raw={float(raw_secondary_snr):.1f}s)")
        if reasons:
            return {
                "triggered": True,
                "new_box": "FALSO_POSITIVO",
                "rule_origin": str(eb_cfg.get("rule_origin", "PROPRIETARY_ON_TARGET_EB_V36")),
                "reasons": reasons,
                "block_reason": "",
            }
        return {"triggered": False, "new_box": None, "rule_origin": "", "reasons": [], "block_reason": "no_1d_eb_evidence"}

    # Caso 2: salida TRICERATOPS degenerada -> rescate estricto 1D sin usar el FPP degenerado
    if status == "DEGENERADO" and bool(eb_cfg.get("degenerate_eb_rescue_enabled", True)):
        deg_oe_min = float(eb_cfg.get("degenerate_odd_even_min_sigma", 5.0))
        deg_eb2p_min = float(eb_cfg.get("degenerate_eb_2p_min_delta_bic", 100.0))
        reasons = []
        if flag == "PERIODO_AMBIGUO_PARIDAD" and float(odd_even_sigma or 0.0) >= deg_oe_min:
            reasons.append(f"degen_1d_parity(oe={float(odd_even_sigma):.1f}s)")
        if (not is_half_alias) and float(eb_2p_delta_bic or 0.0) >= deg_eb2p_min:
            reasons.append(f"degen_1d_eb2p(dBIC={float(eb_2p_delta_bic):.1f})")
        if has_sub_sec:
            reasons.append(f"degen_1d_dual_secondary(det={float(secondary_snr):.1f}s,raw={float(raw_secondary_snr):.1f}s)")
        if reasons:
            return {
                "triggered": True,
                "new_box": "FALSO_POSITIVO",
                "rule_origin": str(eb_cfg.get("degenerate_rule_origin", "PROPRIETARY_DEGEN_EB_RESCUE_V36")),
                "reasons": reasons,
                "block_reason": "",
            }
        return {"triggered": False, "new_box": None, "rule_origin": "", "reasons": [], "block_reason": "degenerate_no_strict_1d_eb"}

    return {"triggered": False, "new_box": None, "rule_origin": "", "reasons": [], "block_reason": f"not_applicable({status}:{curr_box})"}


# ==============================================================================
# TAREA 4: Guardas posteriores a TRICERATOPS (cierre de grieta PROBABLE + eb_2p)
# ==============================================================================

# Step: Post-TRICERATOPS purity guards that demote suspicious PLANETA_PROBABLE cases to review.
# Why: Prevents equal-depth 2P binaries or strong dual-secondary EBs from slipping into
# PLANETA_PROBABLE (never promotes to FALSO_POSITIVO; strictly conservative demotion).
def apply_post_triceratops_guards_v36(
    triage_box: str,
    decided_by: str,
    eb_2p_flagged: bool,
    eb_2p_delta_bic: float,
    period_days: float,
    secondary_snr: float,
    raw_secondary_snr: float,
    secondary_depth_ppm: float,
    raw_secondary_depth_ppm: float,
    primary_depth_ppm: float,
    cfg: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Aplica guardas de seguridad posteriores a TRICERATOPS sobre blancos clasificados como
    `PLANETA_PROBABLE` (NUNCA rechaza a `FALSO_POSITIVO`; únicamente enruta a `NECESITA_REVISION`):

      1. Guarda Tarea 4 (`PROPRIETARY_PROBABLE_EB2P_GUARD_V36`):
         Si `triage_box == "PLANETA_PROBABLE"` y `eb_2p_flagged == True`, reclasifica a
         `NECESITA_REVISION`. Esta condición es 100% observable (NO lee `p_ref_days` ni
         `p_class_ms`, evitando cualquier fuga de etiquetas de verdad de campo) y cierra la
         grieta de `TOI-2449.01` (periodo erróneo + `eb_2p_flagged=True` -> `PLANETA_PROBABLE`)
         tanto en validación como en búsquedas ciegas de cielo real (`0/30` CP/KP afectados
         en los 60 blancos de calibración).
      2. Guarda astrofísica de secundario dual en `P >= 2.0 d` (`PROPRIETARY_PROBABLE_SEC_GUARD_V36`):
         Si `triage_box == "PLANETA_PROBABLE"`, `period_days >= 2.0`, `secondary_snr >= 4.5`,
         `raw_secondary_snr >= 4.5` y `max(sec_depth, raw_sec_depth) > 3% * depth`, enruta a
         `NECESITA_REVISION` (protege Júpiteres ultracalientes `P < 2.0 d` como WASP-18 b y
         evita promover binarias SB1 como `TOI-1645.01` a `PLANETA_PROBABLE`; `0/30` CP/KP
         movidos en los 60 blancos de calibración).
    """
    g_cfg = cfg.get("post_triceratops_guards", {})
    out = {
        "triage_box": triage_box,
        "decided_by": decided_by,
        "t4_eb2p_triggered": False,
        "sec_guard_triggered": False,
    }
    if triage_box != "PLANETA_PROBABLE":
        return out

    # 1. Tarea 4: PLANETA_PROBABLE + eb_2p_flagged -> NECESITA_REVISION (sin fuga de p_ref)
    if bool(g_cfg.get("probable_eb2p_to_review_enabled", True)) and bool(eb_2p_flagged):
        origin = str(g_cfg.get("probable_eb2p_rule_origin", "PROPRIETARY_PROBABLE_EB2P_GUARD_V36"))
        out["triage_box"] = "NECESITA_REVISION"
        out["decided_by"] = f"post_triceratops:probable_with_eb_2p_flagged(dBIC={float(eb_2p_delta_bic or 0.0):.1f}) [{origin}]"
        out["t4_eb2p_triggered"] = True
        return out

    # 2. Guarda de pureza ante eclipse secundario dual fuerte con P >= 2.0 d -> NECESITA_REVISION
    if bool(g_cfg.get("probable_dual_secondary_to_review_enabled", True)):
        min_p = float(g_cfg.get("probable_dual_secondary_min_period_days", 2.0))
        min_snr = float(g_cfg.get("probable_dual_secondary_min_snr", 4.5))
        min_rat = float(g_cfg.get("probable_dual_secondary_min_depth_ratio", 0.03))
        prim_d = float(primary_depth_ppm or 0.0)
        eff_sec_d = max(float(secondary_depth_ppm or 0.0), float(raw_secondary_depth_ppm or 0.0))
        if (
            float(period_days or 0.0) >= min_p
            and float(secondary_snr or 0.0) >= min_snr
            and float(raw_secondary_snr or 0.0) >= min_snr
            and prim_d > 0.0
            and (eff_sec_d > min_rat * prim_d)
        ):
            origin = str(g_cfg.get("probable_dual_secondary_rule_origin", "PROPRIETARY_PROBABLE_SEC_GUARD_V36"))
            out["triage_box"] = "NECESITA_REVISION"
            out["decided_by"] = (
                f"post_triceratops:probable_dual_secondary_p_ge_{min_p:.1f}d("
                f"det={float(secondary_snr):.1f}s,raw={float(raw_secondary_snr):.1f}s,"
                f"ratio={eff_sec_d / prim_d:.3f}) [{origin}]"
            )
            out["sec_guard_triggered"] = True
            return out

    return out


# ==============================================================================
# Evaluación por blanco v3.6 y resumen de métricas
# ==============================================================================

def _flatten_per_seed_columns(tri_res: Dict[str, Any], max_slots: int = 5) -> Dict[str, Any]:
    """Expande los valores por semilla corrida (`offset`, `fpp`, `nfpp`, `box`) a columnas planas de CSV."""
    per_seed = tri_res.get("per_seed_results") or []
    cols: Dict[str, Any] = {
        "triceratops_per_seed_json": json.dumps(per_seed, ensure_ascii=False) if per_seed else "",
    }
    for idx in range(max_slots):
        k = idx + 1
        if idx < len(per_seed):
            entry = per_seed[idx]
            cols[f"seed_{k}_offset"] = entry.get("offset")
            cols[f"seed_{k}_fpp"] = entry.get("fpp")
            cols[f"seed_{k}_nfpp"] = entry.get("nfpp")
            cols[f"seed_{k}_box"] = entry.get("box")
        else:
            cols[f"seed_{k}_offset"] = None
            cols[f"seed_{k}_fpp"] = None
            cols[f"seed_{k}_nfpp"] = None
            cols[f"seed_{k}_box"] = ""
    return cols


# Step: End-to-end single-target evaluation pipeline executed in parallel workers.
# Why: Runs the exact frozen sequence: SPOC 2-min download -> 1-sector baseline ->
# multi-sector stitching -> 1D BLS + vetting -> TPF centroid pre-gate -> sector-depth
# rescue -> TRICERATOPS multi-seed validation -> proprietary EB rule -> purity guards.
def _evaluate_single_target_v36(args: tuple) -> Dict[str, Any]:
    """
    Evalúa un blanco TOI con Astro-Hunt v3.6 completo:
      1. Descarga y cosido multisectorial SPOC 2-min (hasta 12 sectores).
      2. BLS cosido + ΔBIC armónico + vetos duros 1D + banderas físicas y profundidades secundarias.
      3. Compuerta TPF generalizada vía TessCut (auditable sector por sector, dilución PSF en apertura SPOC).
      4. Compuerta de inconsistencia de profundidad entre sectores con rescate 1D fuerte (Tarea 2).
      5. Pista de periodo largo (1-2 tránsitos) -> NECESITA_REVISION.
      6. TRICERATOPS multisectorial (detección de degenerados en todas las semillas + adaptive_iqr 3->5).
      7. Regla propia de binarias sobre el blanco con fail-closed en `fpp_q25` (Tarea 3).
      8. Guardas posteriores a TRICERATOPS sobre `PLANETA_PROBABLE` (Tarea 4 + guarda secundario dual).
    """
    item, cfg, run_triceratops, use_cache = args
    tic_id = str(item["tic_id"]).replace("TIC", "").strip()
    toi = str(item.get("toi", f"TIC-{tic_id}"))
    disp = str(item.get("tfopwg_disp", item.get("disp", "UNK")))
    p_ref = extract_reference_period(item)
    ref_sector = int(item.get("sector", 0) or 0)

    max_sec_stitch = int(cfg.get("tess_survey", {}).get("max_sectors_to_stitch", 12))
    det_win = float(cfg.get("tess_survey", {}).get("detrend_window_days", 0.75))
    pg_cfg = cfg.get("pre_triceratops_gates", {})

    sec_fits = fetch_all_spoc_2min_sectors(tic_id, max_sectors=max_sec_stitch)
    # Step: Handle targets with no available 2-minute SPOC light curves on MAST.
    # Why: Returns a structured SIN_DATOS row so the target is still accounted for in
    # completeness tallies rather than silently dropped.
    if not sec_fits:
        base_empty = {
            "toi": toi, "tic_id": tic_id, "tfopwg_disp": disp, "p_ref_days": p_ref,
            "status": "NO_SPOC_DATA", "triage_box": "NECESITA_REVISION",
            "seed_disagreement": False, "triceratops_degenerate": False,
            "changed_vs_v33_unanimity": False, "sectors_used": "", "n_sectors": 0,
            "secondary_depth_ppm": 0.0, "raw_secondary_depth_ppm": 0.0,
            "tpf_gate_evaluated": False, "pre_gate_tpf_fp": False,
            "tpf_offset_arcsec": None, "tpf_offset_sigma": None, "tpf_peak_snr": None,
            "tpf_sector_used": None, "tpf_sectors_evaluated": "", "tpf_contaminant_gaia_id": "",
            "tpf_n_clear_fp": 0, "tpf_n_on_target_strong": 0,
            "tpf_block_reason": "no_spoc_data", "tpf_per_sector_json": "[]",
            "tpf_gate_detail": "no_spoc_data",
            "sector_depth_rescue_evaluated": False, "sector_depth_rescue_triggered": False,
            "sector_depth_rescue_reason": "",
            "eb_rule_triggered": False, "eb_rule_origin": "", "eb_rule_reason": "",
            "eb_rule_block_reason": "no_spoc_data",
            "t4_probable_eb2p_guard_triggered": False, "probable_sec_guard_triggered": False,
            "decided_by": "no_spoc_data",
        }
        base_empty.update(_flatten_per_seed_columns({}))
        return base_empty

    # Step: Run 1D transit search on a single reference sector first.
    # Why: Provides a 1-sector SNR baseline to measure the multi-sector SNR gain achieved
    # by stitching all available SPOC sectors.
    # Referencia 1 sector
    ref_pair = next(((s, fp) for s, fp in sec_fits if s == ref_sector), sec_fits[-1])
    t_1s, f_1s, m_1s = load_tess_fits_lightcurve(str(ref_pair[1]))
    cand_1s, _ = search_and_vet_transits(
        t_1s, f_1s, tic_id=tic_id,
        ra=float(m_1s.get("ra", 0.0)), dec=float(m_1s.get("dec", 0.0)),
        r_star_rsun=float(m_1s.get("r_star_rsun", 1.0)) if np.isfinite(m_1s.get("r_star_rsun", np.nan)) else 1.0,
        t_eff_k=float(m_1s.get("t_eff_k", 5778.0)) if np.isfinite(m_1s.get("t_eff_k", np.nan)) else 5778.0,
        config=cfg,
    )

    # Step: Stitch all available SPOC 2-minute sectors and run the primary 1D BLS + vetting search.
    # Why: Combining sectors boosts transit SNR, resolves long-period aliases, and enables
    # sector-to-sector depth consistency checks against aperture-orientation contamination.
    # Cosido multisectorial
    stitched = load_and_stitch_multisector(sec_fits, detrend_window_days=det_win)
    meta = stitched["meta"]
    ra_val = float(meta.get("ra", 0.0))
    dec_val = float(meta.get("dec", 0.0))
    r_star = float(meta.get("r_star_rsun", 1.0)) if np.isfinite(meta.get("r_star_rsun", np.nan)) else 1.0
    t_eff = float(meta.get("t_eff_k", 5778.0)) if np.isfinite(meta.get("t_eff_k", np.nan)) else 5778.0
    tmag_val = float(meta.get("tmag", 12.0)) if np.isfinite(meta.get("tmag", np.nan)) else 12.0

    cand_ms, _ = search_and_vet_transits(
        stitched["time_det"], stitched["flux_det"],
        tic_id=tic_id,
        ra=ra_val, dec=dec_val,
        r_star_rsun=r_star, t_eff_k=t_eff,
        config=cfg,
        sector_ids=stitched["sector_ids"],
        already_detrended=True,
        raw_time=stitched["time_raw"],
        raw_flux=stitched["flux_raw"],
    )

    p_class_1s = check_period_match(cand_1s.period_days, p_ref)
    p_class_ms = check_period_match(cand_ms.period_days, p_ref)
    iter_matched = False
    # Step: Audit whether the reference period appeared among secondary iterative BLS peaks.
    # Why: Recorded purely as a diagnostic metric (never used to alter the classification)
    # to distinguish multi-planet systems or stellar rotation masking from true misses.
    if p_class_ms == "NO_RECUPERADO" and cand_ms.additional_candidates:
        for ac in cand_ms.additional_candidates:
            if check_period_match(float(ac["period_days"]), p_ref) == "EXACTO":
                iter_matched = True
                break

    hard_fail_filter, hard_fail_detail = _first_failed_filter(cand_ms.veto_log)
    best_harm = min(cand_ms.harmonic_audit, key=lambda r: float(r.get("bic", 1e30))) if cand_ms.harmonic_audit else {}

    secs_list = [s for s, _ in stitched["sector_fits_used"]]
    fits_list = [fp for _, fp in stitched["sector_fits_used"]]
    fits_by_sec = dict(stitched["sector_fits_used"])

    # Step: Initialize pre-gate, TPF, TRICERATOPS, and post-gate audit containers.
    # Why: Guarantees every CSV row has a complete, deterministic schema regardless of
    # which early veto or pre-gate terminates the evaluation.
    # Compuertas previas a TRICERATOPS
    sec_gate_review = bool(pg_cfg.get("sector_depth_inconsistency_to_review", True)) and bool(cand_ms.sector_depth_inconsistent)
    long_track_review = (cand_ms.detection_track == "LONG_PERIOD_1_2_TRANSITS")

    tpf_gate: Dict[str, Any] = {
        "evaluated": False, "triggered_fp": False, "triggered_review": False,
        "offset_arcsec": None, "sigma": None, "peak_snr": None,
        "sector_used": None, "sectors_evaluated": [], "contaminant_gaia_id": "",
        "n_clear_fp": 0, "n_on_target_strong": 0,
        "block_reason": "skipped_hard_1d", "per_sector_audit": [],
        "detail": "skipped_hard_1d",
    }
    sd_rescue_res: Dict[str, Any] = {"evaluated": False, "triggered": False, "new_box": None, "rule_origin": "", "reasons": []}
    tri_res: Dict[str, Any] = {"status": "SKIPPED"}
    eb_rule_res: Dict[str, Any] = {"triggered": False, "new_box": None, "rule_origin": "", "reasons": [], "block_reason": "skipped"}
    post_guard_res: Dict[str, Any] = {"t4_eb2p_triggered": False, "sec_guard_triggered": False}
    pre_gate_tpf_fp = False
    pre_gate_sec_rev = False

    # Step: Stage 1 veto - hard 1D astrophysical rejection (V-shape, deep secondary, Rp > 2 Rjup).
    # Why: Candidates that fail hard 1D checks are clear non-planets and skip TPF/TRICERATOPS
    # to save compute and avoid wasting MCMC calls on obvious eclipsing binaries.
    if not cand_ms.passed_vetting:
        triage_box = "FALSO_POSITIVO"
        decided_by = f"hard_1d:{hard_fail_filter}"
        tri_res = {"status": "SKIPPED_HARD_1D"}
    else:
        # Tarea 1: Compuerta TPF generalizada auditable sector por sector vía TessCut
        tpf_gate = audit_tesscut_multisector_tpf(
            tic_id=tic_id,
            ra=ra_val,
            dec=dec_val,
            sectors=secs_list,
            period_days=cand_ms.period_days,
            t0_btjd=cand_ms.t0_btjd,
            duration_days=cand_ms.duration_hours / 24.0,
            observed_depth_ppm=cand_ms.depth_ppm,
            fits_by_sector=fits_by_sec,
            tmag_fallback=tmag_val,
            config=cfg,
        )
        # Step: Stage 2 veto - generalized per-sector TPF centroid & Gaia dilution pre-gate.
        # Why: If the difference-image centroid shifts >= 18 arcsec (>= 5 sigma) onto a Gaia
        # neighbor bright enough to cause the transit depth, it is a confirmed NEB (FALSO_POSITIVO).
        if tpf_gate.get("triggered_fp", False):
            triage_box = "FALSO_POSITIVO"
            pre_gate_tpf_fp = True
            decided_by = f"pre_gate:tpf_centroid ({tpf_gate['detail']})"
            tri_res = {"status": "SKIPPED_PRE_GATE_TPF"}
        # Step: Stage 3 gate - sector-to-sector depth inconsistency check with strong 1D EB rescue.
        # Why: Depth varying across TESS camera rotations suggests crowding; if independent 1D EB
        # evidence is overwhelming, reject as FP; otherwise route conservatively to NECESITA_REVISION.
        elif sec_gate_review:
            # Tarea 2: antes de enviar a REVISION por profundidad entre sectores, evalúa evidencia 1D fuerte de EB
            sd_rescue_res = evaluate_sector_depth_eb_rescue_v36(
                period_alias_flag=cand_ms.period_alias_flag,
                odd_even_sigma=cand_ms.odd_even_sigma,
                eb_2p_delta_bic=cand_ms.eb_2p_delta_bic,
                secondary_snr=cand_ms.secondary_snr,
                raw_secondary_snr=cand_ms.raw_secondary_snr,
                secondary_depth_ppm=cand_ms.secondary_depth_ppm,
                raw_secondary_depth_ppm=cand_ms.raw_secondary_depth_ppm,
                primary_depth_ppm=cand_ms.depth_ppm,
                cfg=cfg,
            )
            if sd_rescue_res.get("triggered", False):
                triage_box = str(sd_rescue_res["new_box"])
                decided_by = (
                    f"pre_gate:sector_depth_eb_rescue({','.join(sd_rescue_res['reasons'])}) "
                    f"[{sd_rescue_res['rule_origin']}]"
                )
                tri_res = {"status": "SKIPPED_PRE_GATE_SECTOR_DEPTH_EB"}
            else:
                triage_box = "NECESITA_REVISION"
                pre_gate_sec_rev = True
                decided_by = "pre_gate:sector_depth_inconsistency"
                tri_res = {"status": "SKIPPED_PRE_GATE_SECTOR_DEPTH"}
        # Step: Stage 4 gate - long-period track with fewer than 3 observed transits.
        # Why: Fewer than 3 transits cannot reliably constrain odd-even parity or period uniqueness,
        # so the target is sent to NECESITA_REVISION instead of trusting TRICERATOPS blindly.
        elif long_track_review:
            triage_box = "NECESITA_REVISION"
            decided_by = "long_period_track_1_2_transits"
            tri_res = {"status": "SKIPPED_LONG_PERIOD_TRACK"}
        # Step: Stage 5 - full multi-seed TRICERATOPS statistical validation (Giacalone et al. 2021).
        # Why: Evaluates physical planet vs. EB/NEB/BEB scenarios using the folded light curve
        # and real SPOC pixel apertures across 3 to 5 independent random seeds.
        elif run_triceratops:
            tri_res = run_triceratops_vetting(
                tic_id=tic_id,
                sector=secs_list[-1],
                time=stitched["time_det"],
                flux=stitched["flux_det"],
                period_days=cand_ms.period_days,
                t0_btjd=cand_ms.t0_btjd,
                duration_days=cand_ms.duration_hours / 24.0,
                depth_frac=cand_ms.depth_ppm * 1e-6,
                r_planet_rearth=cand_ms.r_planet_rearth,
                cfg=cfg,
                cache_dir=(CACHE_V36_DIR if use_cache else None),
                seed=42,
                sectors=secs_list,
                fits_paths=fits_list,
            )
            triage_box = str(tri_res.get("triage_box", "NECESITA_REVISION"))
            decided_by = f"triceratops:{tri_res.get('classification', triage_box)} [{tri_res.get('rule_origin', '')}]"

            # Tarea 3: Regla propia preregistrada para binarias sobre el blanco (fail-closed en fpp_q25)
            eb_rule_res = apply_on_target_eb_rule_v36(
                tri_res=tri_res,
                period_alias_flag=cand_ms.period_alias_flag,
                odd_even_sigma=cand_ms.odd_even_sigma,
                eb_2p_delta_bic=cand_ms.eb_2p_delta_bic,
                eb_2p_flagged=cand_ms.eb_2p_flagged,
                secondary_snr=cand_ms.secondary_snr,
                raw_secondary_snr=cand_ms.raw_secondary_snr,
                secondary_depth_ppm=cand_ms.secondary_depth_ppm,
                raw_secondary_depth_ppm=cand_ms.raw_secondary_depth_ppm,
                primary_depth_ppm=cand_ms.depth_ppm,
                cfg=cfg,
            )
            # Step: Apply Stage 6 proprietary on-target EB rejection when triggered.
            # Why: Upgrades NECESITA_REVISION to FALSO_POSITIVO only when high stable FPP (median & q25)
            # is corroborated by independent 1D binary indicators.
            if eb_rule_res.get("triggered", False):
                triage_box = str(eb_rule_res["new_box"])
                decided_by = f"on_target_eb:{','.join(eb_rule_res['reasons'])} [{eb_rule_res['rule_origin']}]"

            # Tarea 4 + guarda de pureza: nunca promueve a PLANETA_PROBABLE si eb_2p_flagged o secundario dual a P >= 2 d
            post_guard_res = apply_post_triceratops_guards_v36(
                triage_box=triage_box,
                decided_by=decided_by,
                eb_2p_flagged=cand_ms.eb_2p_flagged,
                eb_2p_delta_bic=cand_ms.eb_2p_delta_bic,
                period_days=cand_ms.period_days,
                secondary_snr=cand_ms.secondary_snr,
                raw_secondary_snr=cand_ms.raw_secondary_snr,
                secondary_depth_ppm=cand_ms.secondary_depth_ppm,
                raw_secondary_depth_ppm=cand_ms.raw_secondary_depth_ppm,
                primary_depth_ppm=cand_ms.depth_ppm,
                cfg=cfg,
            )
            triage_box = str(post_guard_res["triage_box"])
            decided_by = str(post_guard_res["decided_by"])
        else:
            triage_box = "NECESITA_REVISION"
            decided_by = "triceratops_disabled"

    per_sector_audit = tpf_gate.get("per_sector_audit") or []
    row: Dict[str, Any] = {
        "toi": toi,
        "tic_id": tic_id,
        "tfopwg_disp": disp,
        "p_ref_days": round(p_ref, 6),
        "n_sectors": len(stitched["sector_fits_used"]),
        "sectors_used": ",".join(str(s) for s, _ in stitched["sector_fits_used"]),
        "p_1sec": round(cand_1s.period_days, 6),
        "p_class_1sec": p_class_1s,
        "snr_1sec": round(cand_1s.snr, 2),
        "p_ms": round(cand_ms.period_days, 6),
        "p_class_ms": p_class_ms,
        "snr_ms": round(cand_ms.snr, 2),
        "depth_ppm_ms": round(cand_ms.depth_ppm, 1),
        "n_transits_ms": int(cand_ms.n_transits),
        "detection_track": cand_ms.detection_track,
        "iterative_peak_matched_p_ref": iter_matched,
        "n_additional_candidates": len(cand_ms.additional_candidates),
        "n_long_period_candidates": len(cand_ms.long_period_candidates),
        "period_alias_flag": cand_ms.period_alias_flag,
        "odd_even_sigma": round(cand_ms.odd_even_sigma, 2),
        "rel_parity_diff": best_harm.get("rel_parity_diff"),
        "delta_bic_parity": best_harm.get("delta_bic_parity"),
        "secondary_snr": round(cand_ms.secondary_snr, 2),
        "raw_secondary_snr": round(cand_ms.raw_secondary_snr, 2),
        # Tarea 3 v3.6: profundidades exactas del secundario para auditoría directa en CSV
        "secondary_depth_ppm": round(cand_ms.secondary_depth_ppm, 1),
        "raw_secondary_depth_ppm": round(cand_ms.raw_secondary_depth_ppm, 1),
        "passed_hard_1d": bool(cand_ms.passed_vetting),
        "hard_fail_filter": hard_fail_filter,
        "hard_fail_detail": hard_fail_detail,
        "sector_depth_inconsistent": bool(cand_ms.sector_depth_inconsistent),
        "pre_gate_sector_depth_review": pre_gate_sec_rev,
        # Tarea 2 v3.6: rescate 1D fuerte ante inconsistencia de profundidad
        "sector_depth_rescue_evaluated": bool(sd_rescue_res.get("evaluated", False)),
        "sector_depth_rescue_triggered": bool(sd_rescue_res.get("triggered", False)),
        "sector_depth_rescue_reason": ",".join(sd_rescue_res.get("reasons") or []),
        # Tarea 1 v3.6: compuerta TPF auditable sector por sector
        "tpf_gate_evaluated": bool(tpf_gate.get("evaluated", False)),
        "pre_gate_tpf_fp": pre_gate_tpf_fp,
        "tpf_offset_arcsec": tpf_gate.get("offset_arcsec"),
        "tpf_offset_sigma": tpf_gate.get("sigma"),
        "tpf_peak_snr": tpf_gate.get("peak_snr"),
        "tpf_sector_used": tpf_gate.get("sector_used"),
        "tpf_sectors_evaluated": ",".join(str(s) for s in (tpf_gate.get("sectors_evaluated") or [])),
        "tpf_contaminant_gaia_id": str(tpf_gate.get("contaminant_gaia_id") or ""),
        "tpf_n_clear_fp": int(tpf_gate.get("n_clear_fp", 0) or 0),
        "tpf_n_on_target_strong": int(tpf_gate.get("n_on_target_strong", 0) or 0),
        "tpf_block_reason": str(tpf_gate.get("block_reason") or ""),
        "tpf_per_sector_json": json.dumps(per_sector_audit, ensure_ascii=False),
        "tpf_gate_detail": str(tpf_gate.get("detail") or ""),
        # Tarea 3 v3.6: regla propia de binarias sobre el blanco
        "eb_2p_delta_bic": round(cand_ms.eb_2p_delta_bic, 2),
        "eb_2p_flagged": bool(cand_ms.eb_2p_flagged),
        "eb_rule_triggered": bool(eb_rule_res.get("triggered", False)),
        "eb_rule_origin": str(eb_rule_res.get("rule_origin") or ""),
        "eb_rule_reason": ",".join(eb_rule_res.get("reasons") or []),
        "eb_rule_block_reason": str(eb_rule_res.get("block_reason") or ""),
        # Tarea 4 v3.6: guardas posteriores a TRICERATOPS
        "t4_probable_eb2p_guard_triggered": bool(post_guard_res.get("t4_eb2p_triggered", False)),
        "probable_sec_guard_triggered": bool(post_guard_res.get("sec_guard_triggered", False)),
        # TRICERATOPS y coherencia de semillas
        "triceratops_status": str(tri_res.get("status", "NONE")),
        "triceratops_degenerate": bool(tri_res.get("is_degenerate", False)),
        "degenerate_reasons": ",".join(tri_res.get("degenerate_reasons", [])),
        "triceratops_n_seeds_used": int(tri_res.get("n_seeds_used", 0)),
        "triceratops_fpp": tri_res.get("fpp"),
        "triceratops_nfpp": tri_res.get("nfpp"),
        "triceratops_fpp_q25": tri_res.get("fpp_q25"),
        "triceratops_fpp_q75": tri_res.get("fpp_q75"),
        "triceratops_nfpp_q25": tri_res.get("nfpp_q25"),
        "triceratops_nfpp_q75": tri_res.get("nfpp_q75"),
        "seed_disagreement": bool(tri_res.get("seed_disagreement", False)),
        "box_if_v33_unanimity": str(tri_res.get("box_if_v33_unanimity", triage_box)),
        "changed_vs_v33_unanimity": bool(tri_res.get("changed_vs_v33_unanimity", False)),
        "triage_box": triage_box,
        "decided_by": decided_by,
    }
    row.update(_flatten_per_seed_columns(tri_res))
    return row


# Step: Aggregate per-target CSV rows into the preregistered blind-validation metrics.
# Why: Computes CP/KP retention, FP rejection, review fraction, and FP-in-probable counts
# directly from the raw output rows to prevent manual transcription errors.
def summarize_set_v36(rows: List[Dict[str, Any]], set_name: str, independence_status: str) -> Dict[str, Any]:
    """Calcula todas las métricas oficiales de v3.6 directamente desde las filas del CSV/pipeline."""
    cp = [r for r in rows if r.get("tfopwg_disp") in ("CP", "KP")]
    fp = [r for r in rows if r.get("tfopwg_disp") not in ("CP", "KP")]

    def _p_ok(r: Dict[str, Any]) -> bool:
        return period_ok_or_flagged(str(r.get("p_class_ms", "NO_RECUPERADO")), str(r.get("period_alias_flag", "NONE")))

    cp_not_rej_ok = [r for r in cp if r.get("triage_box") in ("PLANETA_PROBABLE", "NECESITA_REVISION") and _p_ok(r)]
    cp_not_rej_any = [r for r in cp if r.get("triage_box") in ("PLANETA_PROBABLE", "NECESITA_REVISION")]
    cp_prob = [r for r in cp if r.get("triage_box") == "PLANETA_PROBABLE"]
    cp_prob_wrong_p = [r for r in cp_prob if not _p_ok(r)]
    cp_rev = [r for r in cp if r.get("triage_box") == "NECESITA_REVISION"]
    cp_fp = [r for r in cp if r.get("triage_box") == "FALSO_POSITIVO"]
    cp_iter_matched = [r for r in cp if r.get("iterative_peak_matched_p_ref", False)]

    fp_rej = [r for r in fp if r.get("triage_box") == "FALSO_POSITIVO"]
    fp_rev = [r for r in fp if r.get("triage_box") == "NECESITA_REVISION"]
    fp_prob = [r for r in fp if r.get("triage_box") == "PLANETA_PROBABLE"]

    rev_all = [r for r in rows if r.get("triage_box") == "NECESITA_REVISION"]
    degen_all = [r for r in rows if r.get("triceratops_degenerate", False)]
    seed_dis = [r for r in rows if r.get("seed_disagreement", False)]
    changed_v33 = [r for r in rows if r.get("changed_vs_v33_unanimity", False)]
    pre_sec_rev = [r for r in rows if r.get("pre_gate_sector_depth_review", False)]
    sd_rescue_all = [r for r in rows if r.get("sector_depth_rescue_triggered", False)]
    tpf_eval = [r for r in rows if r.get("tpf_gate_evaluated", False)]
    pre_tpf_fp = [r for r in rows if r.get("pre_gate_tpf_fp", False)]
    eb_rule_all = [r for r in rows if r.get("eb_rule_triggered", False)]
    t4_all = [r for r in rows if r.get("t4_probable_eb2p_guard_triggered", False)]
    sec_guard_all = [r for r in rows if r.get("probable_sec_guard_triggered", False)]
    prob_wrong_p_all = [r for r in rows if r.get("triage_box") == "PLANETA_PROBABLE" and not _p_ok(r)]

    snr_1s = [float(r["snr_1sec"]) for r in rows if r.get("snr_1sec") is not None and pd.notna(r.get("snr_1sec"))]
    snr_ms = [float(r["snr_ms"]) for r in rows if r.get("snr_ms") is not None and pd.notna(r.get("snr_ms"))]
    nsec = [int(r["n_sectors"]) for r in rows if r.get("n_sectors")]

    return {
        "set_name": set_name,
        "independence_status": independence_status,
        "total_stars": len(rows),
        "median_sectors_used": round(float(np.median(nsec)), 1) if nsec else 0.0,
        "median_snr_1sec": round(float(np.median(snr_1s)), 2) if snr_1s else 0.0,
        "median_snr_multisec": round(float(np.median(snr_ms)), 2) if snr_ms else 0.0,
        "cp_kp_total": len(cp),
        "cp_kp_no_rechazados": len(cp_not_rej_ok),
        "cp_kp_no_rechazados_pct": round(100.0 * len(cp_not_rej_ok) / max(len(cp), 1), 1),
        "cp_kp_no_rechazados_cualquier_periodo": len(cp_not_rej_any),
        "cp_kp_planeta_probable": len(cp_prob),
        "cp_kp_probable_periodo_erroneo": len(cp_prob_wrong_p),
        "cp_kp_necesita_revision": len(cp_rev),
        "cp_kp_falso_positivo": len(cp_fp),
        "cp_kp_pico_iterativo_coincidio_p_ref": len(cp_iter_matched),
        "fp_total": len(fp),
        "fp_rechazados": len(fp_rej),
        "fp_rechazados_pct": round(100.0 * len(fp_rej) / max(len(fp), 1), 1),
        "fp_necesita_revision": len(fp_rev),
        "fp_planeta_probable": len(fp_prob),
        "necesita_revision_total": len(rev_all),
        "necesita_revision_pct": round(100.0 * len(rev_all) / max(len(rows), 1), 1),
        "probable_periodo_erroneo_total": len(prob_wrong_p_all),
        "degenerados_total": len(degen_all),
        "seed_disagreement_to_review": len(seed_dis),
        "changed_vs_v33_unanimity_total": len(changed_v33),
        "pre_gate_sector_depth_review_total": len(pre_sec_rev),
        "sector_depth_eb_rescue_total": len(sd_rescue_all),
        "sector_depth_eb_rescue_cp": sum(1 for r in sd_rescue_all if r.get("tfopwg_disp") in ("CP", "KP")),
        "sector_depth_eb_rescue_fp": sum(1 for r in sd_rescue_all if r.get("tfopwg_disp") not in ("CP", "KP")),
        "tpf_gate_evaluated_total": len(tpf_eval),
        "pre_gate_tpf_fp_total": len(pre_tpf_fp),
        "pre_gate_tpf_fp_cp": sum(1 for r in pre_tpf_fp if r.get("tfopwg_disp") in ("CP", "KP")),
        "pre_gate_tpf_fp_fp": sum(1 for r in pre_tpf_fp if r.get("tfopwg_disp") not in ("CP", "KP")),
        "on_target_eb_rule_total": len(eb_rule_all),
        "on_target_eb_rule_cp": sum(1 for r in eb_rule_all if r.get("tfopwg_disp") in ("CP", "KP")),
        "on_target_eb_rule_fp": sum(1 for r in eb_rule_all if r.get("tfopwg_disp") not in ("CP", "KP")),
        "t4_probable_eb2p_guard_total": len(t4_all),
        "t4_probable_eb2p_guard_cp": sum(1 for r in t4_all if r.get("tfopwg_disp") in ("CP", "KP")),
        "t4_probable_eb2p_guard_fp": sum(1 for r in t4_all if r.get("tfopwg_disp") not in ("CP", "KP")),
        "probable_sec_guard_total": len(sec_guard_all),
        "probable_sec_guard_cp": sum(1 for r in sec_guard_all if r.get("tfopwg_disp") in ("CP", "KP")),
        "probable_sec_guard_fp": sum(1 for r in sec_guard_all if r.get("tfopwg_disp") not in ("CP", "KP")),
        "triceratops_errors": sum(1 for r in rows if r.get("triceratops_status") == "TRICERATOPS_ERROR"),
    }


def _export_tpf_per_sector_json(rows: List[Dict[str, Any]], out_path: Path) -> None:
    """Guarda un archivo JSON dedicado y legible por máquina con el detalle TPF sector por sector."""
    payload = []
    for r in rows:
        raw_ps = r.get("tpf_per_sector_json", "[]")
        try:
            ps_list = json.loads(raw_ps) if isinstance(raw_ps, str) and raw_ps.strip() else []
        except Exception:
            ps_list = []
        payload.append({
            "toi": r.get("toi"),
            "tic_id": r.get("tic_id"),
            "tfopwg_disp": r.get("tfopwg_disp"),
            "triage_box": r.get("triage_box"),
            "tpf_gate_evaluated": bool(r.get("tpf_gate_evaluated", False)),
            "pre_gate_tpf_fp": bool(r.get("pre_gate_tpf_fp", False)),
            "tpf_n_clear_fp": int(r.get("tpf_n_clear_fp", 0) or 0),
            "tpf_n_on_target_strong": int(r.get("tpf_n_on_target_strong", 0) or 0),
            "tpf_block_reason": str(r.get("tpf_block_reason") or ""),
            "tpf_contaminant_gaia_id": str(r.get("tpf_contaminant_gaia_id") or ""),
            "per_sector": ps_list,
        })
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


# Step: Execute target evaluations across a process pool inside a single parent PID.
# Why: Keeps the entire blind run inside one auditable process tree while parallelizing
# MAST downloads and TRICERATOPS MCMC workloads.
def _run_set_parallel_v36(
    items: List[Dict[str, Any]],
    cfg: Dict[str, Any],
    set_name: str,
    independence_status: str,
    csv_out: Path,
    tpf_json_out: Path,
    mode: str,
    run_triceratops: bool = True,
    use_cache: bool = True,
    max_workers: int = 2,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Ejecuta un conjunto de blancos en paralelo (o secuencial si workers=1) y escribe CSV y JSON TPF originales."""
    t0 = time.time()
    _log(f"Iniciando evaluación de {set_name} ({len(items)} blancos, workers={max_workers}, cache={use_cache})", mode=mode)
    tasks = [(it, cfg, run_triceratops, use_cache) for it in items]
    rows: List[Dict[str, Any]] = []
    if max_workers <= 1:
        for tk in tasks:
            r = _evaluate_single_target_v36(tk)
            rows.append(r)
            _log(
                f"  {r['toi']:12s} ({r['tfopwg_disp']:2s}) -> P={r.get('p_ms')} ({r.get('p_class_ms')}), "
                f"SNR={r.get('snr_ms')}, TPF_FP={r.get('pre_gate_tpf_fp')}, SD_EB={r.get('sector_depth_rescue_triggered')}, "
                f"EB={r.get('eb_rule_triggered')}, T4={r.get('t4_probable_eb2p_guard_triggered')}, "
                f"box={r['triage_box']} [seeds={r.get('triceratops_n_seeds_used',0)}]",
                mode=mode,
            )
    else:
        with ProcessPoolExecutor(max_workers=max_workers) as ex:
            fut_map = {ex.submit(_evaluate_single_target_v36, tk): i for i, tk in enumerate(tasks)}
            ordered: Dict[int, Dict[str, Any]] = {}
            for fut in as_completed(fut_map):
                idx = fut_map[fut]
                r = fut.result()
                ordered[idx] = r
                _log(
                    f"  {r['toi']:12s} ({r['tfopwg_disp']:2s}) -> P={r.get('p_ms')} ({r.get('p_class_ms')}), "
                    f"SNR={r.get('snr_ms')}, TPF_FP={r.get('pre_gate_tpf_fp')}, SD_EB={r.get('sector_depth_rescue_triggered')}, "
                    f"EB={r.get('eb_rule_triggered')}, T4={r.get('t4_probable_eb2p_guard_triggered')}, "
                    f"box={r['triage_box']} [seeds={r.get('triceratops_n_seeds_used',0)}]",
                    mode=mode,
                )
            rows = [ordered[i] for i in range(len(items))]

    pd.DataFrame(rows).to_csv(csv_out, index=False)
    _export_tpf_per_sector_json(rows, tpf_json_out)
    summary = summarize_set_v36(rows, set_name, independence_status)
    summary["runtime_seconds"] = round(time.time() - t0, 1)
    _log(
        f"Fin {set_name} en {summary['runtime_seconds']}s: "
        f"CP_no_rej={summary['cp_kp_no_rechazados']}/{summary['cp_kp_total']} ({summary['cp_kp_no_rechazados_pct']}%), "
        f"FP_rej={summary['fp_rechazados']}/{summary['fp_total']} ({summary['fp_rechazados_pct']}%), "
        f"REV={summary['necesita_revision_total']}/{summary['total_stars']} ({summary['necesita_revision_pct']}%), "
        f"FP_en_PROB={summary['fp_planeta_probable']}, degen={summary['degenerados_total']}, "
        f"TPF_FP={summary['pre_gate_tpf_fp_total']} (CP={summary['pre_gate_tpf_fp_cp']}, FP={summary['pre_gate_tpf_fp_fp']}), "
        f"SD_EB={summary['sector_depth_eb_rescue_total']} (CP={summary['sector_depth_eb_rescue_cp']}, FP={summary['sector_depth_eb_rescue_fp']}), "
        f"EB={summary['on_target_eb_rule_total']} (CP={summary['on_target_eb_rule_cp']}, FP={summary['on_target_eb_rule_fp']}), "
        f"T4={summary['t4_probable_eb2p_guard_total']}, SEC_G={summary['probable_sec_guard_total']}, "
        f"seed_dis={summary['seed_disagreement_to_review']}, PROB_p_err={summary['probable_periodo_erroneo_total']}",
        mode=mode,
    )
    return rows, summary


def run_exo01_regression_v36(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Verifica que EXO-01 (TIC 141708335) sea detenido ANTES de TRICERATOPS vía compuerta TPF generalizada."""
    _log("Ejecutando regresión EXO-01 (TIC 141708335) con compuerta TPF generalizada v3.6", mode="calibrate")
    item = {"toi": "EXO-01", "tic_id": "141708335", "tfopwg_disp": "FP", "p_ref_days": 4.7606, "sector": 94}
    res = _evaluate_single_target_v36((item, cfg, True, True))
    passed = (
        res["triage_box"] == "FALSO_POSITIVO"
        and bool(res.get("pre_gate_tpf_fp", False))
        and str(res.get("triceratops_status", "")) == "SKIPPED_PRE_GATE_TPF"
    )
    res["passed_regression"] = bool(passed)
    _log(
        f"  EXO-01 -> box={res['triage_box']}, TPF_off={res.get('tpf_offset_arcsec')}\" "
        f"({res.get('tpf_offset_sigma')}σ, S{res.get('tpf_sector_used')}, n_clear={res.get('tpf_n_clear_fp')}, "
        f"contam={res.get('tpf_contaminant_gaia_id')}), passed_regression={passed}",
        mode="calibrate",
    )
    return res


# ==============================================================================
# TAREA 5: Exclusiones exhaustivas v2–v3.5 (+ cal_ext) y selección del 8.º ciego
# ==============================================================================

# Step: Collect every TIC, TOI, and base-star ID used in all prior sets (v2 through v3.5 + cal_ext).
# Why: Guarantees zero target leakage between calibration/prior blind runs and the new
# independent blind set.
def _load_all_prior_exclusions_v36(include_cal_ext: bool = True) -> Tuple[set[str], set[str], set[str]]:
    """
    Reúne el conjunto exhaustivo de TICs, TOIs y estrellas base excluidas de TODAS las
    versiones previas (v2 a v3.5), incluyendo explícitamente:
      - `excluded_prior_targets_v2_to_v35.json` (si existe) y `v2_to_v34.json`
      - `validation_suite_v3.2_report.json`
      - `blind_set_v3.3_seed2030.json`
      - `blind_set_v3.4_seed2031.json`
      - `blind_set_v3.5_seed2032.json`  (explícito en v3.6, corrigiendo omisión de v3.5)
      - `calibration_extended_v3.6_seed142.json` (explícito para el 8.º ciego)
      - todos los CSV `results_v3.*.csv` y `validation_injections*.csv`
    """
    tics: set[str] = set()
    tois: set[str] = set()
    toi_stars: set[str] = set()

    for excl_p in (EXCLUDED_PRIOR_V35_PATH, EXCLUDED_PRIOR_V34_PATH):
        if excl_p.exists():
            doc = json.loads(excl_p.read_text(encoding="utf-8"))
            tics.update(str(x).strip() for x in doc.get("excluded_tics", []))
            tois.update(str(x).strip() for x in doc.get("excluded_tois", []))
            toi_stars.update(str(x).strip() for x in doc.get("excluded_toi_stars", []))

    json_sources: List[Path] = [V32_REPORT_PATH, BLIND_V33_PATH, BLIND_V34_PATH, BLIND_V35_PATH]
    if include_cal_ext:
        json_sources.append(CAL_EXT_V36_PATH)

    for p in json_sources:
        if not p.exists():
            continue
        raw = json.loads(p.read_text(encoding="utf-8"))

        def _walk(obj: Any) -> None:
            if isinstance(obj, dict):
                for k, v in obj.items():
                    kl = str(k).lower()
                    if kl in ("tic", "tic_id", "baseline_tic") and isinstance(v, (str, int, float)):
                        s = str(v).replace("TIC", "").replace(".0", "").strip()
                        if s.isdigit():
                            tics.add(s)
                    elif kl == "toi" and isinstance(v, (str, int, float)):
                        ts = str(v).strip()
                        if ts.startswith("TOI-"):
                            tois.add(ts)
                            toi_stars.add(ts.replace("TOI-", "").split(".")[0])
                    else:
                        _walk(v)
            elif isinstance(obj, list):
                for el in obj:
                    _walk(el)

        _walk(raw)

    for csv_p in list(DATA_DIR.glob("results_v3.*.csv")) + list(DATA_DIR.glob("validation_injections*.csv")):
        try:
            df = pd.read_csv(csv_p)
            for col in ("tic_id", "baseline_tic"):
                if col in df.columns:
                    for val in df[col].dropna():
                        tics.add(str(int(float(val))))
            if "toi" in df.columns:
                for val in df["toi"].dropna():
                    ts = str(val).strip()
                    if ts.startswith("TOI-"):
                        tois.add(ts)
                        toi_stars.add(ts.replace("TOI-", "").split(".")[0])
        except Exception:
            continue

    # Blancos históricos de regresión y casos difíciles (EXO-01, OBJ-06, TICs de prueba)
    tics.update({"141708335", "394006749", "102086756", "101220876"})
    return tics, tois, toi_stars


def build_excluded_prior_v2_to_v35_file() -> Dict[str, Any]:
    """Construye y guarda `data/excluded_prior_targets_v2_to_v35.json` antes de congelar el preregistro v3.6."""
    tics, tois, stars = _load_all_prior_exclusions_v36(include_cal_ext=True)
    payload = {
        "created_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "description": (
            "Lista exhaustiva de TICs, TOIs y estrellas base excluidas de TODAS las versiones "
            "v2–v3.5, incluyendo explícitamente el 7.º ciego v3.5 (seed=2032), la calibración "
            "seed=42, la calibración ampliada v3.6 (seed=142) y las bases de inyecciones."
        ),
        "includes_blind_v35_seed2032": BLIND_V35_PATH.exists(),
        "includes_calibration_extended_v36_seed142": CAL_EXT_V36_PATH.exists(),
        "n_excluded_tics": len(tics),
        "n_excluded_tois": len(tois),
        "n_excluded_toi_stars": len(stars),
        "excluded_tics": sorted(tics, key=lambda x: int(x) if x.isdigit() else 0),
        "excluded_tois": sorted(tois),
        "excluded_toi_stars": sorted(stars, key=lambda x: int(x) if x.isdigit() else 0),
    }
    EXCLUDED_PRIOR_V35_PATH.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return payload


# Step: Deterministically sample 15 CP/KP + 15 FP unseen TOIs with fixed seed=2033.
# Why: Enforces strict eligibility (>=2 SPOC 2-min sectors, P in [0.25, 20] d, depth >= 300 ppm)
# and 0 overlap by TIC, TOI, base star, and <15 arcsec sky separation against all prior targets.
def select_blind_set_v36(seed: int = 2033) -> Dict[str, Any]:
    """
    Selecciona el 8.º conjunto ciego independiente (`seed=2033`, distinto de 42, 142, 2029,
    2030, 2031 y 2032): 15 CP/KP + 15 FP de ExoFOP con P in [0.25, 20.0] d, depth >= 300 ppm,
    >= 2 sectores SPOC 2-min y CERO solapamiento por TIC, TOI, estrella base y coordenadas
    (< 15") con todos los conjuntos v2–v3.5 y la calibración ampliada v3.6.
    """
    _log(f"Seleccionando 8.º conjunto ciego independiente (seed={seed})", mode="select-blind-v36")
    used_tics, used_tois, used_stars = _load_all_prior_exclusions_v36(include_cal_ext=True)
    _log(
        f"  Exclusiones previas v2–v3.5 (+cal_ext) cargadas: {len(used_tics)} TICs, "
        f"{len(used_tois)} TOIs, {len(used_stars)} estrellas base",
        mode="select-blind-v36",
    )

    exo = pd.read_csv(EXOFOP_SNAPSHOT_PATH, comment="#")
    exo["tic_str"] = exo["TIC ID"].astype(str).str.replace(".0", "", regex=False).str.strip()
    exo["toi_str"] = "TOI-" + exo["TOI"].astype(str).str.strip()
    exo["toi_star"] = exo["TOI"].astype(str).str.split(".").str[0].str.strip()
    exo["disp"] = exo["TFOPWG Disposition"].astype(str).str.strip()
    exo["p_days"] = pd.to_numeric(exo["Period (days)"], errors="coerce")
    exo["depth_ppm"] = pd.to_numeric(exo["Depth (ppm)"], errors="coerce")

    from astropy.coordinates import SkyCoord
    import astropy.units as u

    excl_rows = exo[exo["tic_str"].isin(used_tics) | exo["toi_str"].isin(used_tois) | exo["toi_star"].isin(used_stars)]
    excl_coords: List[Tuple[float, float]] = []
    if "RA" in exo.columns and "Dec" in exo.columns:
        for _, er in excl_rows.iterrows():
            try:
                sc = SkyCoord(f"{er['RA']} {er['Dec']}", unit=(u.hourangle, u.deg))
                excl_coords.append((float(sc.ra.deg), float(sc.dec.deg)))
            except Exception:
                continue

    elig = exo[
        (~exo["tic_str"].isin(used_tics))
        & (~exo["toi_str"].isin(used_tois))
        & (~exo["toi_star"].isin(used_stars))
        & (exo["p_days"] >= 0.25) & (exo["p_days"] <= 20.0)
        & (exo["depth_ppm"] >= 300.0)
    ].drop_duplicates(subset=["tic_str"]).drop_duplicates(subset=["toi_star"]).reset_index(drop=True)

    rng = np.random.default_rng(seed)
    import lightkurve as lk

    chosen_stars_set: set[str] = set()
    chosen_tics_set: set[str] = set()
    chosen_coords: List[Tuple[float, float]] = []

    def _too_close_to_prior(ra_str: Any, dec_str: Any) -> Tuple[bool, Optional[float], Optional[float]]:
        try:
            sc = SkyCoord(f"{ra_str} {dec_str}", unit=(u.hourangle, u.deg))
            ra_d, dec_d = float(sc.ra.deg), float(sc.dec.deg)
            for era, edec in excl_coords + chosen_coords:
                if abs(dec_d - edec) < 0.01 and sky_sep_arcsec(ra_d, dec_d, era, edec) < 15.0:
                    return True, ra_d, dec_d
            return False, ra_d, dec_d
        except Exception:
            return False, None, None

    def _pick(disps: List[str], n_want: int) -> List[Dict[str, Any]]:
        sub = elig[elig["disp"].isin(disps)].reset_index(drop=True)
        perm = rng.permutation(len(sub))
        chosen: List[Dict[str, Any]] = []
        for idx in perm:
            if len(chosen) >= n_want:
                break
            row = sub.iloc[int(idx)]
            tic_s = str(row["tic_str"])
            star_s = str(row["toi_star"])
            if tic_s in chosen_tics_set or star_s in chosen_stars_set:
                continue
            close, ra_d, dec_d = _too_close_to_prior(row.get("RA"), row.get("Dec"))
            if close:
                continue
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    sr = lk.search_lightcurve(f"TIC {tic_s}", author="SPOC", exptime=120)
                if sr is None or len(sr) < 2:
                    continue
                secs = sorted({int(tok) for m in sr.table["mission"] for tok in str(m).split() if tok.isdigit()})
                if len(secs) < 2:
                    continue
                chosen_tics_set.add(tic_s)
                chosen_stars_set.add(star_s)
                if ra_d is not None and dec_d is not None:
                    chosen_coords.append((ra_d, dec_d))
                chosen.append({
                    "toi": str(row["toi_str"]),
                    "toi_star": star_s,
                    "tic_id": tic_s,
                    "tfopwg_disp": str(row["disp"]),
                    "p_ref_days": round(float(row["p_days"]), 6),
                    "depth_ref_ppm": round(float(row["depth_ppm"]), 1),
                    "sector": int(secs[-1]),
                    "available_spoc_sectors": secs,
                    "n_available_sectors": len(secs),
                })
                _log(f"  Elegido {row['toi_str']} (TIC {tic_s}, {row['disp']}, P={float(row['p_days']):.3f}d, {len(secs)} sec)", mode="select-blind-v36")
            except Exception:
                continue
        if len(chosen) < n_want:
            raise RuntimeError(f"Solo se hallaron {len(chosen)}/{n_want} blancos para {disps}")
        return chosen

    cp_kp = _pick(["CP", "KP"], 15)
    fp_eb = _pick(["FP"], 15)
    all_sel = cp_kp + fp_eb
    sel_tics = {x["tic_id"] for x in all_sel}
    sel_tois = {x["toi"] for x in all_sel}
    sel_stars = {x["toi_star"] for x in all_sel}

    assert len(sel_tics & used_tics) == 0, "Solapamiento por TIC detectado!"
    assert len(sel_tois & used_tois) == 0, "Solapamiento por TOI detectado!"
    assert len(sel_stars & used_stars) == 0, "Solapamiento por estrella base detectado!"
    assert len(sel_tics) == 30 and len(sel_stars) == 30, "TIC o estrella duplicada en el conjunto ciego!"

    payload = {
        "seed": seed,
        "created_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "criteria": (
            f"15 CP/KP + 15 FP, P in [0.25, 20.0] d, depth >= 300 ppm, >= 2 sectores SPOC 2-min, "
            f"0 solapamiento por TIC ({len(used_tics)}), TOI ({len(used_tois)}), estrella ({len(used_stars)}) "
            f"y cielo <15\" con v2-v3.5 y calibracion ampliada seed=142"
        ),
        "overlap_with_prior_tic": 0,
        "overlap_with_prior_toi": 0,
        "overlap_with_prior_star": 0,
        "overlap_with_prior_sky_15arcsec": 0,
        "prior_tics_excluded": len(used_tics),
        "prior_tois_excluded": len(used_tois),
        "prior_stars_excluded": len(used_stars),
        "excluded_list_file": EXCLUDED_PRIOR_V35_PATH.name,
        "cp_kp": cp_kp,
        "fp_eb": fp_eb,
    }
    BLIND_V36_PATH.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    _log(f"8.º conjunto ciego guardado en {BLIND_V36_PATH.name} (30 blancos, 0 solapamiento TIC/TOI/estrella/<15\").", mode="select-blind-v36")
    return payload


# Step: Cross-check every disposition in the output CSV against the frozen ExoFOP TOI snapshot.
# Why: Independently verifies that no ground-truth label was altered or misjoined during execution.
def verify_results_against_exofop(csv_path: Path, set_name: str, independence_status: str) -> Dict[str, Any]:
    """
    Audita un CSV de resultados original contra `data/exofop_toi_snapshot.csv`:
      - Verifica que cada TOI y TIC coincida con su disposición TFOPWG en ExoFOP.
      - Recalcula todas las métricas oficiales directamente desde el CSV original sin ajustes.
    """
    df = pd.read_csv(csv_path)
    exo = pd.read_csv(EXOFOP_SNAPSHOT_PATH, comment="#")
    exo["toi_str"] = "TOI-" + exo["TOI"].astype(str).str.strip()
    exo["tic_str"] = exo["TIC ID"].astype(str).str.replace(".0", "", regex=False).str.strip()
    exo_map = {str(r["toi_str"]): (str(r["tic_str"]), str(r["TFOPWG Disposition"]).strip()) for _, r in exo.iterrows()}

    disp_mismatches = []
    for _, r in df.iterrows():
        toi_s = str(r["toi"]).strip()
        tic_s = str(int(float(r["tic_id"])))
        disp_csv = str(r["tfopwg_disp"]).strip()
        if toi_s not in exo_map:
            disp_mismatches.append({"toi": toi_s, "error": "not_in_exofop_snapshot"})
        else:
            exo_tic, exo_disp = exo_map[toi_s]
            if exo_tic != tic_s or exo_disp != disp_csv:
                disp_mismatches.append({
                    "toi": toi_s, "csv_tic": tic_s, "exo_tic": exo_tic,
                    "csv_disp": disp_csv, "exo_disp": exo_disp,
                })

    rows = df.to_dict(orient="records")
    recalc = summarize_set_v36(rows, set_name, independence_status)
    return {
        "csv_file": csv_path.name,
        "exofop_snapshot_verified": len(disp_mismatches) == 0,
        "exofop_mismatches": disp_mismatches,
        "recalculated_metrics": recalc,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Astro-Hunt v3.6 Validation Suite")
    parser.add_argument(
        "--mode",
        choices=["verify-prereg", "build-exclusions", "calibrate", "select-blind-v36", "blind-v36", "audit-csv"],
        required=True,
    )
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=2033)
    parser.add_argument("--csv", type=str, default="")
    args = parser.parse_args()

    cfg = load_config()
    _log(f"=== START mode={args.mode} workers={args.workers} ===", mode=args.mode)

    if args.mode == "verify-prereg":
        ver = verify_frozen_preregistration_v36(mode=args.mode)
        print(json.dumps(ver, indent=2, ensure_ascii=False))
    elif args.mode == "build-exclusions":
        payload = build_excluded_prior_v2_to_v35_file()
        _log(
            f"Exclusiones v2–v3.5 (+cal_ext) guardadas en {EXCLUDED_PRIOR_V35_PATH.name}: "
            f"{payload['n_excluded_tics']} TICs, {payload['n_excluded_tois']} TOIs, {payload['n_excluded_toi_stars']} estrellas",
            mode=args.mode,
        )
    elif args.mode == "calibrate":
        cal42_items = _load_calibration_items()
        cal142_items = _load_extended_calibration_items()
        exo_res = run_exo01_regression_v36(cfg)

        csv_42 = DATA_DIR / "results_v3.6_calibracion_seed42.csv"
        tpf_42 = DATA_DIR / "tpf_per_sector_calibracion_seed42_v3.6.json"
        rows_42, sum_42 = _run_set_parallel_v36(
            cal42_items, cfg, "calibration_seed42_v3.6", "CALIBRACION_REF (seed=42)",
            csv_42, tpf_42, mode=args.mode,
            run_triceratops=True, use_cache=True, max_workers=args.workers,
        )
        exo_check_42 = verify_results_against_exofop(csv_42, "calibration_seed42_v3.6", "CALIBRACION_REF (seed=42)")

        csv_142 = DATA_DIR / "results_v3.6_calibracion_ampliada_seed142.csv"
        tpf_142 = DATA_DIR / "tpf_per_sector_calibracion_ampliada_seed142_v3.6.json"
        rows_142, sum_142 = _run_set_parallel_v36(
            cal142_items, cfg, "calibration_extended_seed142_v3.6", "CALIBRACION_AMPLIADA (seed=142, 0 solapamiento v2-v3.5)",
            csv_142, tpf_142, mode=args.mode,
            run_triceratops=True, use_cache=True, max_workers=args.workers,
        )
        exo_check_142 = verify_results_against_exofop(
            csv_142, "calibration_extended_seed142_v3.6", "CALIBRACION_AMPLIADA (seed=142, 0 solapamiento v2-v3.5)"
        )

        sum_60 = summarize_set_v36(rows_42 + rows_142, "calibration_combined_60_v3.6", "CALIBRACION_COMBINADA (seed=42+142, n=60)")
        out = {
            "version": "3.6.0",
            "timestamp_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "exo01_regression": exo_res,
            "calibration_seed42": sum_42,
            "calibration_extended_seed142": sum_142,
            "calibration_combined_60": sum_60,
            "exofop_verification_seed42": exo_check_42,
            "exofop_verification_seed142": exo_check_142,
        }
        (DATA_DIR / "calibration_v3.6_summary.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    elif args.mode == "select-blind-v36":
        verify_frozen_preregistration_v36(mode=args.mode)
        select_blind_set_v36(seed=int(args.seed))
    elif args.mode == "blind-v36":
        ver = verify_frozen_preregistration_v36(mode=args.mode)
        b36 = json.loads(BLIND_V36_PATH.read_text(encoding="utf-8"))
        items = list(b36["cp_kp"]) + list(b36["fp_eb"])
        # Corrida ÚNICA en un solo PID, SIN caché previa (`use_cache=False`) y sin reintentos post-hoc
        csv_blind = DATA_DIR / "results_v3.6_validacion_ciega_v36.csv"
        tpf_blind = DATA_DIR / "tpf_per_sector_validacion_ciega_v3.6.json"
        rows, b36_sum = _run_set_parallel_v36(
            items, cfg, "validation_blind_v3.6", f"INDEPENDIENTE_CORRIDA_UNICA (seed={b36['seed']})",
            csv_blind, tpf_blind, mode=args.mode,
            run_triceratops=True, use_cache=False, max_workers=args.workers,
        )
        exofop_check = verify_results_against_exofop(
            csv_blind, "validation_blind_v3.6", f"INDEPENDIENTE_CORRIDA_UNICA (seed={b36['seed']})"
        )
        report = {
            "version": "3.6.0",
            "timestamp_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "single_run_pid": os.getpid(),
            "preregistration_verified": ver,
            "environment_versions": collect_environment_versions(),
            "validation_blind_v3.6": b36_sum,
            "exofop_verification": exofop_check,
        }
        (DATA_DIR / "validation_suite_v3.6_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    elif args.mode == "audit-csv":
        p = Path(args.csv)
        res = verify_results_against_exofop(p, p.stem, "AUDIT")
        print(json.dumps(res, indent=2, ensure_ascii=False))

    _log(f"=== END mode={args.mode} ===", mode=args.mode)


if __name__ == "__main__":
    main()
