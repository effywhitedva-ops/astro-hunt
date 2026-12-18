"""
Módulo de evaluación bayesiana multisectorial y triage en tres cajas mediante TRICERATOPS
para Astro-Hunt v3.5.

Referencia científica publicada (umbrales SIN CAMBIOS respecto a v3.2–v3.4):
  - Giacalone, S., & Dressing, C. D. (2020), ASCL 2002.004 (software TRICERATOPS).
  - Giacalone, S., Dressing, C. D., Jensen, E. L. N., et al. (2021),
    "Vetting of 384 TESS Objects of Interest with TRICERATOPS and Statistical
    Validation of 12 Planet Candidates", The Astronomical Journal, 161, 24.
    DOI: 10.3847/1538-3881/abc6af (arXiv:2002.00691; VizieR J/AJ/161/24).

Mejoras de coherencia e integridad v3.5 (Tarea 4, sin tocar umbrales publicados):
  1. Detección de salidas degeneradas en TODAS las semillas corridas (`detect_degenerate_triceratops`):
     corrige el bug de v3.4 donde `top_scenarios_last` sobrescribía semillas previas. Ahora
     inspecciona los escenarios y probabilidades de CADA semilla ejecutada.
  2. Criterio unificado de uniformidad de probabilidades: `max(prob) - min(prob) <= 1e-4`
     y `max(prob) < 0.25` en `n >= 3` escenarios (leído desde `config.yaml`, idéntico en
     código, docstring, preregistro YAML y README).
  3. Umbrales "lejos" de REVISION unificados: `adaptive_far_review_min_fpp = 0.75` y
     `adaptive_far_review_max_nfpp = 0.04` (sin mínimo artificial de NFPP, pues para
     `FPP >= 0.50` cualquier `NFPP <= 0.10`, incluido `0.0`, cae en `NECESITA_REVISION`).
  4. Política de semillas `adaptive_iqr` con base fija de 3 semillas (`offsets [0, 1000, 2000]`)
     y escalado a 5 semillas (`[0, 1000, 2000, 3000, 4000]`) en frontera:
       - Garantiza que `box_if_v33_unanimity` se calcule SIEMPRE de forma exacta sobre las
         3 semillas fijas `[0, 1000, 2000]` de v3.3.
       - Corrige el modo `strict_unanimity` para que aplique SIEMPRE unanimidad obligatoria
         aunque `require_seed_unanimity` figure como `false` en `config.yaml`.
       - Guarda por cada semilla ejecutada su `offset`, `seed`, `fpp`, `nfpp` y `box`.
  5. Adaptador directo a TESScut (`astroquery.mast.Tesscut`) guardando temporales únicamente
     dentro del workspace (`data/tmp_tesscut/`) con limpieza inmediata.
"""
from __future__ import annotations

import json
import os
import tempfile
import time as _time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from astropy.io import fits

from config_loader import (
    BASE_DIR,
    DEFAULT_CONFIG_PATH,
    collect_environment_versions,
    compute_file_sha256,
    load_config,
)

THIS_FILE_PATH = Path(__file__).resolve()
TRANSIT_HUNTER_PATH = THIS_FILE_PATH.parent / "transit_hunter.py"
MULTISECTOR_LOADER_PATH = THIS_FILE_PATH.parent / "multisector_loader.py"

_TESSCUT_PATCHED = False


def _install_direct_tesscut_patch() -> None:
    """
    Reemplaza `lightkurve.search_tesscut` por una llamada directa a la API oficial
    `astroquery.mast.Tesscut.download_cutouts` (https://mast.stsci.edu/tesscut/api/v0.1/astrocut).
    Por qué: `lightkurve.search_tesscut` consulta el servicio CAOM de MAST que puede colgarse
    indefinidamente, mientras que la API oficial TESScut descarga el mismo recorte FITS en ~2 s.
    Los FITS temporales se crean dentro de `data/tmp_tesscut/`, se leen con `memmap=False`
    y se eliminan de inmediato.
    """
    global _TESSCUT_PATCHED
    if _TESSCUT_PATCHED:
        return
    try:
        import lightkurve as lk
        from astropy.coordinates import SkyCoord
        from astroquery.mast import Tesscut

        tmp_root = BASE_DIR / "data" / "tmp_tesscut"
        tmp_root.mkdir(parents=True, exist_ok=True)

        # Step: Lightweight TESSCut cutout entry bypassing Lightkurve's slow MAST metadata search.
        # Why: Standard lightkurve.search_tesscut triggers extra MAST queries that time out in batch runs;
        # calling Astroquery's Tesscut.get_cutouts directly is faster and deterministic for a known sector.
        class _DirectTESSCutEntry:
            def __init__(self, target_str: str, sector_num: int):
                self._target = target_str
                self._sector = int(sector_num)

            def download(self, cutout_size=11, download_dir=None, **kwargs):
                coord = SkyCoord.from_name(self._target) if not isinstance(self._target, SkyCoord) else self._target
                with tempfile.TemporaryDirectory(prefix="tesscut_v35_", dir=str(tmp_root)) as tmpd:
                    tbl = Tesscut.download_cutouts(
                        coordinates=coord,
                        size=cutout_size,
                        sector=self._sector,
                        path=tmpd,
                    )
                    if tbl is None or len(tbl) == 0:
                        raise RuntimeError(f"TESScut no devolvió recorte para {self._target} S{self._sector}")
                    fpath = str(tbl["Local Path"][0])
                    with fits.open(fpath, memmap=False) as hdul:
                        hdul_mem = fits.HDUList([h.copy() for h in hdul])
                    return lk.TessTargetPixelFile(hdul_mem)

        class _DirectSearchResult:
            def __init__(self, entries):
                self._entries = entries

            def __len__(self):
                return len(self._entries)

            def __getitem__(self, idx):
                return self._entries[idx]

            def download_all(self, cutout_size=11, download_dir=None, **kwargs):
                return [e.download(cutout_size=cutout_size, download_dir=download_dir, **kwargs) for e in self._entries]

            def download(self, cutout_size=11, download_dir=None, **kwargs):
                return self._entries[0].download(cutout_size=cutout_size, download_dir=download_dir, **kwargs)

        _orig_search = lk.search_tesscut

        # Step: Replace lightkurve.search_tesscut with a direct sector-level wrapper.
        # Why: TRICERATOPS queries TESSCut internally to build pixel apertures; this patch keeps
        # the exact same interface while preventing MAST search bottlenecks.
        def _fast_search_tesscut(target, sector=None):
            if sector is None:
                return _orig_search(target, sector=sector)
            sec_list = [int(sector)] if np.isscalar(sector) else [int(s) for s in sector]
            return _DirectSearchResult([_DirectTESSCutEntry(target, s) for s in sec_list])

        lk.search_tesscut = _fast_search_tesscut
        _TESSCUT_PATCHED = True
    except Exception:
        pass


# Step: Extract the official SPOC optimal aperture pixel coordinates from FITS HDU 2.
# Why: Bit 1 (value 2) in the SPOC APERTURE bitmask marks pixels used to sum the target flux.
# Passing the exact SPOC mask to TRICERATOPS ensures dilution matches the actual light curve.
def extract_spoc_aperture_pixels(fits_path: str | Path) -> Optional[np.ndarray]:
    """
    Extrae las coordenadas exactas `(columna, fila)` en píxeles de CCD TESS de la apertura
    óptima utilizada por SPOC en el sector (extensión HDU 2 `APERTURE`, bit 1).
    """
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
            ap_pixels = np.column_stack([cols + crval1p, rows + crval2p]).astype(int)
            return ap_pixels
    except Exception:
        return None


# Step: Read CROWDSAP and FLFRCSAP contamination metrics from the SPOC FITS header.
# Why: These header keywords quantify how much flux in the aperture comes from the target
# versus background stars, providing an independent diagnostic of crowding.
def _extract_sector_crowding(fits_path: str | Path) -> Dict[str, Any]:
    """Lee `SECTOR`, `CROWDSAP` y `FLFRCSAP` desde un FITS SPOC para registro por sector."""
    p = Path(fits_path)
    out: Dict[str, Any] = {"sector": 0, "crowdsap": None, "flfrcsap": None}
    if not p.exists():
        return out
    try:
        with fits.open(p) as hdul:
            out["sector"] = int(hdul[0].header.get("SECTOR", 0))
            cs = hdul[1].header.get("CROWDSAP", None)
            fl = hdul[1].header.get("FLFRCSAP", None)
            if cs is not None and np.isfinite(float(cs)):
                out["crowdsap"] = round(float(cs), 5)
            if fl is not None and np.isfinite(float(fl)):
                out["flfrcsap"] = round(float(fl), 5)
    except Exception:
        pass
    return out


def detect_degenerate_triceratops(
    fpp_runs: Sequence[Optional[float]],
    nfpp_runs: Sequence[Optional[float]],
    top_scenarios: Optional[Sequence[Dict[str, Any]]] = None,
    all_probs: Optional[Sequence[float]] = None,
    top_scenarios_per_seed: Optional[Sequence[Sequence[Dict[str, Any]]]] = None,
    all_probs_per_seed: Optional[Sequence[Sequence[float]]] = None,
    cfg: Optional[Dict[str, Any]] = None,
) -> Tuple[bool, List[str]]:
    """
    Detecta salidas degeneradas de TRICERATOPS en TODAS las semillas ejecutadas ANTES
    de aplicar cualquier política de semillas (Astro-Hunt v3.5).

    Criterios unificados (cualquiera dispara `DEGENERADO` -> fail-closed `NECESITA_REVISION`):
      1. En CUALQUIER semilla corrida, `top_scenarios` vacío o con `id` igual a `'0'`/vacío
         o `scenario` vacío (síntoma de `Insufficient information to validate` en TRICERATOPS).
      2. En CUALQUIER semilla corrida, probabilidades uniformes entre escenarios con criterio
         unificado `max(prob) - min(prob) <= 1e-4` y `max(prob) < 0.25` en `n >= 3` escenarios
         (justificación: `top_scenarios` se redondea a 5 decimales, error <= 1e-5; el umbral
         1e-4 captura toda distribución uniforme `1/N` con `N >= 12` sin falsos positivos).
      3. `FPP` y `NFPP` exactamente idénticos entre `>= 2` semillas distintas en zona interior
         no saturada (`0.001 < fpp < 0.999` o `0.001 < nfpp < 0.999`), preservando casos
         legítimos saturados en `0.0` o `1.0`.
    """
    tc = (cfg or {}).get("triceratops", {}) if isinstance(cfg, dict) else {}
    unif_span = float(tc.get("degenerate_uniform_max_span", 1e-4))
    unif_max = float(tc.get("degenerate_uniform_max_prob", 0.25))
    unif_min_n = int(tc.get("degenerate_uniform_min_scenarios", 3))

    reasons: List[str] = []

    def _add_reason(tag: str) -> None:
        if tag not in reasons:
            reasons.append(tag)

    # Construye la lista de listas de escenarios por semilla (retrocompatible con lista única)
    # Step: Inspect top astrophysical scenarios across every Monte Carlo seed.
    # Why: When TRICERATOPS fails silently (e.g. broken query or numerical underflow), it can return
    # placeholder IDs ('0'), empty scenario names, or flat uniform probabilities across all hypotheses.
    if top_scenarios_per_seed is not None:
        scen_lists: List[Sequence[Dict[str, Any]]] = list(top_scenarios_per_seed)
    elif top_scenarios is not None:
        scen_lists = [top_scenarios]
    else:
        scen_lists = []

    if not scen_lists:
        _add_reason("top_scenarios_empty")
    else:
        # Inspecciona TODAS las semillas: basta que una semilla anterior sea degenerada
        for s_idx, scen_s in enumerate(scen_lists):
            if not scen_s:
                _add_reason("top_scenarios_empty")
                _add_reason(f"seed_{s_idx}:top_scenarios_empty")
                continue
            for sc in scen_s:
                sc_id = str(sc.get("id", "")).strip()
                sc_name = str(sc.get("scenario", "")).strip()
                if sc_id in ("0", "", "None", "nan") or sc_name == "":
                    _add_reason("invalid_id_or_empty_scenario")
                    _add_reason(f"seed_{s_idx}:invalid_id_or_empty_scenario")
                    break
            sc_probs = [float(sc.get("prob", 0.0)) for sc in scen_s if sc.get("prob") is not None]
            if (
                len(sc_probs) >= unif_min_n
                and (max(sc_probs) - min(sc_probs) <= unif_span)
                and (max(sc_probs) < unif_max)
            ):
                _add_reason("uniform_top_scenario_probs")
                _add_reason(f"seed_{s_idx}:uniform_top_scenario_probs")

    # Inspecciona el vector completo de probabilidades en TODAS las semillas corridas
    # Step: Check the full scenario probability vector per seed for uniform/flat distributions.
    # Why: Checking every seed (not just the last) guarantees that an earlier degenerate seed
    # cannot be masked by a normal later seed (fail-closed policy).
    if all_probs_per_seed is not None:
        probs_lists: List[Sequence[float]] = list(all_probs_per_seed)
    elif all_probs is not None:
        probs_lists = [all_probs]
    else:
        probs_lists = []

    for s_idx, probs_s in enumerate(probs_lists):
        arr_p = np.asarray([float(x) for x in probs_s if np.isfinite(x)], dtype=float)
        if (
            len(arr_p) >= unif_min_n
            and (float(np.max(arr_p) - np.min(arr_p)) <= unif_span)
            and (float(np.max(arr_p)) < unif_max)
        ):
            _add_reason("uniform_all_scenario_probs")
            _add_reason(f"seed_{s_idx}:uniform_all_scenario_probs")

    # Detecta salidas deterministas idénticas entre semillas en zona interior no saturada
    valid_pairs = [
        (float(a), float(b))
        for a, b in zip(fpp_runs, nfpp_runs)
        if (a is not None and b is not None and np.isfinite(float(a)) and np.isfinite(float(b)))
    ]
    if len(valid_pairs) >= 2:
        fpps = np.asarray([x[0] for x in valid_pairs], dtype=float)
        nfpps = np.asarray([x[1] for x in valid_pairs], dtype=float)
        same_fpp = float(np.ptp(fpps)) == 0.0
        same_nfpp = float(np.ptp(nfpps)) == 0.0
        interior_fpp = 0.001 < float(fpps[0]) < 0.999
        interior_nfpp = 0.001 < float(nfpps[0]) < 0.999
        # Step: Flag identical non-trivial (FPP, NFPP) pairs repeated across independent random seeds.
        # Why: Genuine Monte Carlo runs vary slightly unless saturated at 0 or 1; exact interior
        # equality across seeds indicates a frozen or degenerate solver output.
        if same_fpp and same_nfpp and (interior_fpp or interior_nfpp):
            _add_reason("identical_nontrivial_fpp_nfpp_across_seeds")

    return (len(reasons) > 0), reasons


def classify_triceratops_result(
    fpp: float,
    nfpp: float,
    r_planet_rearth: float,
    cfg: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Clasifica `(FPP, NFPP)` en el triage de tres cajas usando ESTRICTAMENTE los umbrales
    publicados de Giacalone et al. (2021, AJ, 161, 24), sin cambios en v3.5.
    """
    tc = (cfg or load_config()).get("triceratops", {})
    val_fpp = float(tc.get("validated_max_fpp", 0.015))
    val_nfpp = float(tc.get("validated_max_nfpp", 0.001))
    val_max_rp = float(tc.get("validated_max_rp_rearth", 8.0))
    lp_fpp = float(tc.get("likely_planet_max_fpp", 0.50))
    lp_nfpp = float(tc.get("likely_planet_max_nfpp", 0.001))
    nfp_min = float(tc.get("likely_nfp_min_nfpp", 0.10))

    # Step: Fail-closed guard for NaN or infinite TRICERATOPS probabilities.
    # Why: Non-finite outputs must never be promoted to a planet or rejected as FP;
    # routing them to NECESITA_REVISION protects purity and completeness.
    if not (np.isfinite(fpp) and np.isfinite(nfpp)):
        return {
            "triage_box": "NECESITA_REVISION",
            "classification": "NECESITA_REVISION",
            "is_validated": False,
            "validated_tag": "",
            "rule_origin": "FAIL_CLOSED_TRIAGE",
            "is_false_positive": False,
            "needs_review": True,
            "note": "Fail-closed: FPP/NFPP no finitos; asignado a NECESITA_REVISION.",
        }

    # Caja 1 (PUBLICADA): FALSO_POSITIVO por estrella vecina (NFPP > 10^-1)
    # Step: Apply Giacalone et al. (2021) Nearby False Positive criterion (NFPP > 0.10).
    # Why: High NFPP means a nearby resolved star in the TESS aperture is the most likely
    # source of the transit signal, justifying classification as FALSO_POSITIVO.
    if nfpp > nfp_min:
        return {
            "triage_box": "FALSO_POSITIVO",
            "classification": "FALSO_POSITIVO_NFP",
            "is_validated": False,
            "validated_tag": "",
            "rule_origin": "PUBLISHED_GIACALONE_2021",
            "is_false_positive": True,
            "needs_review": False,
            "note": (
                f"NFPP={nfpp:.4f} > {nfp_min} (criterio publicado Giacalone et al. 2021, AJ 161, 24: "
                f"Likely Nearby False Positive)."
            ),
        }

    # Caja 2 (PUBLICADA): PLANETA_PROBABLE (FPP < 0.50 y NFPP < 10^-3)
    # Step: Apply Giacalone et al. (2021) likely/validated planet thresholds (FPP < 0.50, NFPP < 0.001).
    # Why: Only candidates below both FPP and NFPP cutoffs enter PLANETA_PROBABLE; giant
    # candidates (Rp > 8 R_earth) are still flagged [GIGANTE_SIN_VALIDAR] because brown dwarfs
    # and low-mass stars share the same radius regime and need radial-velocity follow-up.
    if fpp < lp_fpp and nfpp < lp_nfpp:
        if fpp < val_fpp and nfpp < val_nfpp:
            if r_planet_rearth < val_max_rp:
                return {
                    "triage_box": "PLANETA_PROBABLE",
                    "classification": "PLANETA_PROBABLE [VALIDADO]",
                    "is_validated": True,
                    "validated_tag": "VALIDADO",
                    "rule_origin": "PUBLISHED_GIACALONE_2021",
                    "is_false_positive": False,
                    "needs_review": False,
                    "note": (
                        f"FPP={fpp:.4f} < {val_fpp}, NFPP={nfpp:.4e} < {val_nfpp} y Rp={r_planet_rearth:.1f} < {val_max_rp} R_Earth "
                        f"(criterio publicado Giacalone et al. 2021, AJ 161, 24: Validated Planet)."
                    ),
                }
            return {
                "triage_box": "PLANETA_PROBABLE",
                "classification": "PLANETA_PROBABLE [GIGANTE_SIN_VALIDAR]",
                "is_validated": False,
                "validated_tag": "GIGANTE_SIN_VALIDAR",
                "rule_origin": "PUBLISHED_GIACALONE_2021",
                "is_false_positive": False,
                "needs_review": False,
                "note": (
                    f"FPP={fpp:.4f} < {val_fpp} y NFPP={nfpp:.4e} < {val_nfpp}, pero Rp={r_planet_rearth:.1f} >= {val_max_rp} R_Earth "
                    f"(Likely Planet publicado; sin etiqueta VALIDADO por degeneración BD/enana M en Giacalone et al. 2021)."
                ),
            }
        return {
            "triage_box": "PLANETA_PROBABLE",
            "classification": "PLANETA_PROBABLE",
            "is_validated": False,
            "validated_tag": "",
            "rule_origin": "PUBLISHED_GIACALONE_2021",
            "is_false_positive": False,
            "needs_review": False,
            "note": (
                f"FPP={fpp:.4f} < {lp_fpp} y NFPP={nfpp:.4e} < {lp_nfpp} "
                f"(criterio publicado Giacalone et al. 2021, AJ 161, 24: Likely Planet)."
            ),
        }

    # Caja 3: NECESITA_REVISION
    # Step: Candidates with FPP >= 0.50 and NFPP <= 0.10 remain in NECESITA_REVISION here.
    # Why: Giacalone et al. (2021) does not define high FPP with low NFPP as an automatic FP
    # without additional 1D binary evidence; any further rejection is handled explicitly downstream.
    if fpp >= lp_fpp:
        reason = (
            f"FPP={fpp:.4f} >= {lp_fpp} con NFPP={nfpp:.4f} <= {nfp_min}: sin evidencia de vecina "
            f"(NFPP > 0.10) ni veto duro 1D; pasa a NECESITA_REVISION."
        )
    else:
        reason = (
            f"FPP={fpp:.4f} < {lp_fpp} pero {lp_nfpp} <= NFPP={nfpp:.4f} <= {nfp_min}: zona intermedia "
            f"de contaminación vecina; pasa a NECESITA_REVISION."
        )
    return {
        "triage_box": "NECESITA_REVISION",
        "classification": "NECESITA_REVISION",
        "is_validated": False,
        "validated_tag": "",
        "rule_origin": "PUBLISHED_GIACALONE_2021",
        "is_false_positive": False,
        "needs_review": True,
        "note": reason,
    }


def _far_region_label(fpp: float, nfpp: float, cfg: Dict[str, Any]) -> Optional[str]:
    """
    Determina si un par `(fpp, nfpp)` cae LEJOS de todas las fronteras publicadas de
    Giacalone et al. (2021), según los márgenes unificados de v3.5 (`config.yaml` y YAML):
      - `PLANETA_PROBABLE`: `fpp < 0.15` y `nfpp < 0.0002`
      - `FALSO_POSITIVO`: `nfpp > 0.25`
      - `NECESITA_REVISION`: `fpp > 0.75` y `nfpp < 0.04` (sin mínimo de NFPP porque con
        `fpp >= 0.50` cualquier `nfpp <= 0.10`, incluido `0.0`, pertenece a `NECESITA_REVISION`).
    Devuelve la etiqueta de caja si está lejos, o `None` si está cerca de alguna frontera.
    """
    if not (np.isfinite(fpp) and np.isfinite(nfpp)):
        return None
    tc = cfg.get("triceratops", {})
    far_lp_fpp = float(tc.get("adaptive_far_probable_max_fpp", 0.15))
    far_lp_nfpp = float(tc.get("adaptive_far_probable_max_nfpp", 0.0002))
    far_nfp_nfpp = float(tc.get("adaptive_far_nfp_min_nfpp", 0.25))
    far_rev_fpp = float(tc.get("adaptive_far_review_min_fpp", 0.75))
    far_rev_nfpp = float(tc.get("adaptive_far_review_max_nfpp", 0.04))

    # Step: Check whether a single Monte Carlo seed falls deep inside a 'far' decision region.
    # Why: Seeds far from the published decision boundaries (e.g. NFPP >> 0.10 or FPP << 0.50)
    # have negligible boundary-crossing variance, allowing safe early stopping after 3 seeds.
    if nfpp > far_nfp_nfpp:
        return "FALSO_POSITIVO"
    if fpp < far_lp_fpp and nfpp < far_lp_nfpp:
        return "PLANETA_PROBABLE"
    if fpp > far_rev_fpp and nfpp < far_rev_nfpp:
        return "NECESITA_REVISION"
    return None


def _apply_seed_unanimity_policy(
    cls: Dict[str, Any],
    boxes_per_seed: List[str],
    require_unanimity: bool = True,
) -> Dict[str, Any]:
    """Política v3.3 de unanimidad estricta (si `require_unanimity=True`, cualquier desacuerdo -> `NECESITA_REVISION`)."""
    out = dict(cls)
    unanimous = (len(boxes_per_seed) > 0) and (len(set(boxes_per_seed)) == 1)
    out["median_triage_box_raw"] = cls["triage_box"]
    out["box_unanimous"] = unanimous
    out["seed_disagreement"] = not unanimous
    # Step: Enforce strict cross-seed unanimity on the triage box.
    # Why: If independent random seeds disagree on the classification, the candidate sits near
    # a probabilistic boundary and must be routed to NECESITA_REVISION rather than guessed.
    if require_unanimity and (not unanimous) and len(boxes_per_seed) > 1:
        out["triage_box"] = "NECESITA_REVISION"
        out["classification"] = "NECESITA_REVISION_DESACUERDO_SEMILLAS"
        out["is_validated"] = False
        out["validated_tag"] = ""
        out["is_false_positive"] = False
        out["needs_review"] = True
        out["rule_origin"] = "PREREGISTERED_SEED_UNANIMITY_V33"
        out["note"] = (
            f"Desacuerdo entre semillas ({boxes_per_seed}): por unanimidad estricta "
            f"el blanco pasa a NECESITA_REVISION (mediana bruta: {cls['triage_box']})."
        )
    return out


# Step: Compute the legacy v3.3 3-seed unanimity box for audit comparison.
# Why: Recording how the adaptive 3-to-5 seed IQR policy compares against fixed-3 unanimity
# lets auditors verify that adaptive stopping never inflates false positives.
def compute_v33_fixed3_unanimity_box(
    fpp_runs: Sequence[Optional[float]],
    nfpp_runs: Sequence[Optional[float]],
    boxes_per_seed: Sequence[str],
    r_planet_rearth: float,
    cfg: Dict[str, Any],
) -> str:
    """
    Calcula `box_if_v33_unanimity` ESTRICTAMENTE sobre las 3 semillas fijas de v3.3
    (offsets 0, 1000 y 2000, es decir, los índices `[0, 1, 2]`).
    Por qué: en v3.4 cuando `adaptive_iqr` escalaba a 5 semillas o paraba en 2, comparar
    contra `len(set(boxes_per_seed)) == 1` mezclaba semillas adicionales o faltantes.
    """
    n_base = min(3, len(fpp_runs), len(nfpp_runs), len(boxes_per_seed))
    if n_base == 0:
        return "NECESITA_REVISION"
    valid_3 = [
        (float(fpp_runs[i]), float(nfpp_runs[i]), str(boxes_per_seed[i]))
        for i in range(n_base)
        if (
            fpp_runs[i] is not None
            and nfpp_runs[i] is not None
            and np.isfinite(float(fpp_runs[i]))
            and np.isfinite(float(nfpp_runs[i]))
        )
    ]
    if len(valid_3) < n_base:
        return "NECESITA_REVISION"
    boxes_3 = [x[2] for x in valid_3]
    if len(set(boxes_3)) != 1:
        return "NECESITA_REVISION"
    fpp_med_3 = float(np.median([x[0] for x in valid_3]))
    nfpp_med_3 = float(np.median([x[1] for x in valid_3]))
    return str(classify_triceratops_result(fpp_med_3, nfpp_med_3, r_planet_rearth, cfg)["triage_box"])


# Step: Aggregate multi-seed FPP/NFPP distributions using median and interquartile range (IQR).
# Why: Using the robust median + IQR prevents a single outlier Monte Carlo seed from
# flipping the verdict, while checking if the IQR crosses a threshold enforces fail-closed review.
def apply_adaptive_iqr_policy(
    fpp_runs: Sequence[Optional[float]],
    nfpp_runs: Sequence[Optional[float]],
    boxes_per_seed: List[str],
    r_planet_rearth: float,
    cfg: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Aplica la política adaptativa de semillas v3.5 (`adaptive_iqr`):
      - Corre siempre las 3 semillas base (offsets 0, 1000, 2000); si las 3 caen lejos
        de fronteras en la misma región, adopta el consenso.
      - Si alguna de las 3 semillas base cae cerca de una frontera o discrepan, escala a
        5 semillas (offsets 0, 1000, 2000, 3000, 4000) y calcula `[Q25, Q75]` de FPP y NFPP:
          * Si la caja `[Q25, Q75] × [Q25, Q75]` cruza algún umbral publicado -> `NECESITA_REVISION`
            (`seed_disagreement=True`).
          * De lo contrario, clasifica por mediana `(FPP_med, NFPP_med)` con umbrales publicados.
      - Calcula `box_if_v33_unanimity` ESTRICTAMENTE sobre las 3 semillas fijas (offsets 0, 1000, 2000)
        para medir exactamente cuántos blancos cambian de caja frente a la unanimidad v3.3.
    """
    valid = [
        (float(a), float(b))
        for a, b in zip(fpp_runs, nfpp_runs)
        if (a is not None and b is not None and np.isfinite(float(a)) and np.isfinite(float(b)))
    ]
    if not valid:
        cls_fail = classify_triceratops_result(float("nan"), float("nan"), r_planet_rearth, cfg)
        cls_fail.update({
            "fpp_q25": None, "fpp_q75": None, "nfpp_q25": None, "nfpp_q75": None,
            "iqr_crosses_boundary": True, "box_unanimous": False,
            "seed_disagreement": False, "box_if_v33_unanimity": "NECESITA_REVISION",
            "changed_vs_v33_unanimity": False, "median_triage_box_raw": "NECESITA_REVISION",
        })
        return cls_fail

    fpps = np.asarray([x[0] for x in valid], dtype=float)
    nfpps = np.asarray([x[1] for x in valid], dtype=float)
    fpp_med = float(np.median(fpps))
    nfpp_med = float(np.median(nfpps))
    fpp_q25, fpp_q75 = float(np.percentile(fpps, 25)), float(np.percentile(fpps, 75))
    nfpp_q25, nfpp_q75 = float(np.percentile(nfpps, 25)), float(np.percentile(nfpps, 75))

    cls_med = classify_triceratops_result(fpp_med, nfpp_med, r_planet_rearth, cfg)
    unanimous_all = (len(boxes_per_seed) > 0) and (len(set(boxes_per_seed)) == 1)
    # `box_if_v33_unanimity` usa estrictamente las 3 semillas fijas (offsets 0, 1000 y 2000)
    v33_box = compute_v33_fixed3_unanimity_box(fpp_runs, nfpp_runs, boxes_per_seed, r_planet_rearth, cfg)

    # Verifica si la caja intercuartílica [Q25, Q75] × [Q25, Q75] cruza alguna frontera publicada
    corner_boxes = {
        classify_triceratops_result(fpp_q25, nfpp_q25, r_planet_rearth, cfg)["triage_box"],
        classify_triceratops_result(fpp_q25, nfpp_q75, r_planet_rearth, cfg)["triage_box"],
        classify_triceratops_result(fpp_q75, nfpp_q25, r_planet_rearth, cfg)["triage_box"],
        classify_triceratops_result(fpp_q75, nfpp_q75, r_planet_rearth, cfg)["triage_box"],
    }
    iqr_crosses = len(corner_boxes) > 1

    out = dict(cls_med)
    out["median_triage_box_raw"] = cls_med["triage_box"]
    out["fpp_q25"] = round(fpp_q25, 6)
    out["fpp_q75"] = round(fpp_q75, 6)
    out["nfpp_q25"] = round(nfpp_q25, 6)
    out["nfpp_q75"] = round(nfpp_q75, 6)
    out["iqr_crosses_boundary"] = bool(iqr_crosses)
    out["box_unanimous"] = bool(unanimous_all)
    out["box_if_v33_unanimity"] = v33_box
    out["changed_vs_v33_unanimity"] = False

    # Step: Route to NECESITA_REVISION if the FPP or NFPP interquartile range straddles a threshold.
    # Why: Even when the median sits on one side of a cutoff, an IQR spanning the boundary
    # signals high Monte Carlo uncertainty that warrants human inspection.
    if iqr_crosses:
        out["triage_box"] = "NECESITA_REVISION"
        out["classification"] = "NECESITA_REVISION_IQR_FRONTERA"
        out["is_validated"] = False
        out["validated_tag"] = ""
        out["is_false_positive"] = False
        out["needs_review"] = True
        out["seed_disagreement"] = True
        out["rule_origin"] = "PREREGISTERED_ADAPTIVE_IQR_V35"
        out["note"] = (
            f"Intervalo [Q25, Q75] cruza umbral publicado (FPP=[{fpp_q25:.4f}, {fpp_q75:.4f}], "
            f"NFPP=[{nfpp_q25:.4f}, {nfpp_q75:.4f}], cajas={sorted(corner_boxes)}): pasa a NECESITA_REVISION."
        )
    else:
        out["seed_disagreement"] = False
        out["changed_vs_v33_unanimity"] = (out["triage_box"] != v33_box)

    return out


# Step: Phase-fold the detrended light curve around T0 within +/- 2 transit durations.
# Why: TRICERATOPS fits transit shapes strictly inside the local transit window; binning
# above max_points preserves ingress/egress morphology while keeping MCMC runtime bounded.
def _prepare_folded_lightcurve(
    time: np.ndarray,
    flux: np.ndarray,
    period_days: float,
    t0_btjd: float,
    duration_days: float,
    max_points: int = 180,
) -> tuple[np.ndarray, np.ndarray, float]:
    """
    Pliega la curva de luz detrended alrededor del tránsito central en días [-w, +w]
    y estima la incertidumbre fotométrica por punto fuera de tránsito mediante MAD robusto.
    """
    ph_days = ((time - t0_btjd + 0.5 * period_days) % period_days) - 0.5 * period_days
    half_win = min(0.45 * period_days, max(2.5 * duration_days, 0.12))
    sel = np.abs(ph_days) <= half_win
    t_fold = ph_days[sel]
    f_fold = flux[sel]
    order = np.argsort(t_fold)
    t_fold, f_fold = t_fold[order], f_fold[order]

    # Step: Downsample densely sampled multi-sector folded light curves into uniform phase bins.
    # Why: Averaging flux in phase bins reduces point-to-point scatter and prevents TRICERATOPS
    # likelihood evaluations from becoming prohibitively slow on 10+ sector targets.
    if len(t_fold) > max_points:
        edges = np.linspace(-half_win, half_win, max_points + 1)
        b_idx = np.digitize(t_fold, edges) - 1
        tb, fb = [], []
        for k in range(max_points):
            m = b_idx == k
            if np.any(m):
                tb.append(float(np.median(t_fold[m])))
                fb.append(float(np.median(f_fold[m])))
        t_fold = np.asarray(tb, dtype=float)
        f_fold = np.asarray(fb, dtype=float)

    oot = np.abs(t_fold) > (0.65 * duration_days)
    if np.sum(oot) >= 6:
        oot_med = float(np.median(f_fold[oot]))
        f_fold = f_fold / max(oot_med, 1e-6)
        flux_err = float(np.median(np.abs(f_fold[oot] - 1.0)) * 1.4826)
    else:
        flux_err = float(np.median(np.abs(f_fold - np.median(f_fold))) * 1.4826)

    flux_err = float(np.clip(flux_err, 5e-5, 0.05))
    return t_fold, f_fold, flux_err


# Step: Build a strict provenance fingerprint for TRICERATOPS cache entries.
# Why: Caching is only valid when TIC ID, period, T0, duration, depth, sectors, aperture,
# seeds, and library versions match exactly; any mismatch forces a fresh computation.
def _current_cache_metadata(
    n_draws: int,
    seed_base: int,
    seed_policy_mode: str,
    sectors_used: List[int],
    aperture_source: str,
    n_ap_pixels_total: int,
    config_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Construye la firma criptográfica completa que controla la validez de la caché v3.5."""
    env = collect_environment_versions()
    cfg_file = config_path if config_path is not None else DEFAULT_CONFIG_PATH
    ms_sha = compute_file_sha256(MULTISECTOR_LOADER_PATH) if MULTISECTOR_LOADER_PATH.exists() else "NONE"
    return {
        "code_sha256": compute_file_sha256(THIS_FILE_PATH),
        "transit_hunter_sha256": compute_file_sha256(TRANSIT_HUNTER_PATH),
        "multisector_loader_sha256": ms_sha,
        "config_sha256": compute_file_sha256(cfg_file),
        "triceratops_version": env.get("triceratops", "unknown"),
        "numpy_version": env.get("numpy", "unknown"),
        "setuptools_version": env.get("setuptools", "unknown"),
        "pytransit_version": env.get("pytransit", "unknown"),
        "n_mc_draws": int(n_draws),
        "seed_base": int(seed_base),
        "seed_policy_mode": str(seed_policy_mode),
        "sectors_used": [int(s) for s in sectors_used],
        "aperture_source": str(aperture_source),
        "n_ap_pixels": int(n_ap_pixels_total),
    }


def _cache_entry_is_valid(cached: Dict[str, Any], expected_meta: Dict[str, Any]) -> bool:
    """Valida que la entrada de caché coincida en código, configuración, sectores, N y política."""
    # Step: Reject incomplete or errored cache files before reusing them.
    # Why: Prevents transient network or solver failures from poisoning subsequent runs.
    if cached.get("status") not in ("OK", "DEGENERADO"):
        return False
    required_keys = [
        "code_sha256",
        "transit_hunter_sha256",
        "multisector_loader_sha256",
        "config_sha256",
        "triceratops_version",
        "n_mc_draws",
        "seed_base",
        "seed_policy_mode",
        "sectors_used",
        "aperture_source",
    ]
    for k in required_keys:
        if cached.get(k) != expected_meta.get(k):
            return False
    for opt_k in ("n_seeds", "seeds", "require_seed_unanimity"):
        if opt_k in expected_meta and cached.get(opt_k) != expected_meta.get(opt_k):
            return False
    return True


# Step: Select up to max_sectors SPOC sectors with the cleanest crowding and exact apertures.
# Why: Prioritizing sectors with high CROWDSAP and valid HDU 2 pixel masks gives TRICERATOPS
# the sharpest background-star dilution constraints without exceeding runtime limits.
def _select_sectors_and_apertures(
    sector: int,
    fits_path: Optional[str | Path],
    sectors: Optional[Sequence[int]],
    fits_paths: Optional[Sequence[str | Path]],
    use_spoc_ap: bool,
    max_sectors: int = 6,
) -> tuple[List[int], Optional[List[np.ndarray]], List[Dict[str, Any]], str, int]:
    """
    Construye la lista paralela de sectores, aperturas SPOC reales (HDU 2) y metadatos
    `CROWDSAP`/`FLFRCSAP` para alimentar TRICERATOPS multisectorial.
    """
    pairs: List[tuple[int, Optional[Path]]] = []
    if fits_paths is not None and len(fits_paths) > 0:
        sec_seq = list(sectors) if (sectors is not None and len(sectors) == len(fits_paths)) else [0] * len(fits_paths)
        for s_in, fp in zip(sec_seq, fits_paths):
            p = Path(fp)
            crow = _extract_sector_crowding(p)
            s_real = int(crow["sector"] or s_in or sector or 94)
            pairs.append((s_real, p))
    elif sectors is not None and len(sectors) > 0:
        for s_in in sectors:
            pairs.append((int(s_in), Path(fits_path) if (fits_path and len(sectors) == 1) else None))
    else:
        s_real = int(sector) if (sector and int(sector) > 0) else 94
        pairs.append((s_real, Path(fits_path) if fits_path is not None else None))

    seen: Dict[int, Optional[Path]] = {}
    for s_val, p_val in sorted(pairs, key=lambda x: x[0]):
        if s_val not in seen:
            seen[s_val] = p_val
    ordered = sorted(seen.items(), key=lambda x: x[0])

    # Step: Cap the number of sectors passed to TRICERATOPS to max_triceratops_sectors.
    # Why: Beyond ~6 sectors, marginal statistical gain is small while TessCut download time
    # and memory usage grow linearly.
    if len(ordered) > max_sectors:
        idxs = np.linspace(0, len(ordered) - 1, max_sectors).round().astype(int)
        ordered = [ordered[int(i)] for i in sorted(set(idxs))]

    sec_list: List[int] = []
    ap_list: List[np.ndarray] = []
    crowding_list: List[Dict[str, Any]] = []
    all_have_spoc = True

    for s_val, p_val in ordered:
        sec_list.append(int(s_val))
        if p_val is not None:
            crow = _extract_sector_crowding(p_val)
            crow["sector"] = int(s_val)
            crowding_list.append(crow)
            ap = extract_spoc_aperture_pixels(p_val) if use_spoc_ap else None
        else:
            crowding_list.append({"sector": int(s_val), "crowdsap": None, "flfrcsap": None})
            ap = None
        if ap is not None:
            ap_list.append(ap)
        else:
            all_have_spoc = False

    if all_have_spoc and len(ap_list) == len(sec_list) and len(ap_list) > 0:
        ap_source = "SPOC_HDU2_MULTISECTOR" if len(sec_list) > 1 else "SPOC_HDU2_OPTIMAL"
        n_pix = int(sum(len(a) for a in ap_list))
        return sec_list, ap_list, crowding_list, ap_source, n_pix

    return sec_list, None, crowding_list, "DEFAULT_5x5", 25 * len(sec_list)


def run_triceratops_vetting(
    tic_id: int | str,
    sector: int,
    time: np.ndarray,
    flux: np.ndarray,
    period_days: float,
    t0_btjd: float,
    duration_days: float,
    depth_frac: float,
    r_planet_rearth: float = 4.0,
    cfg: Optional[Dict[str, Any]] = None,
    cache_dir: Optional[Path] = None,
    seed: int = 42,
    fits_path: Optional[str | Path] = None,
    config_path: Optional[Path] = None,
    sectors: Optional[Sequence[int]] = None,
    fits_paths: Optional[Sequence[str | Path]] = None,
) -> Dict[str, Any]:
    """
    Ejecuta TRICERATOPS multisectorial v3.5 con:
      - Detección de salidas DEGENERADO revisando los escenarios de TODAS las semillas corridas.
      - Política `adaptive_iqr` con 3 semillas base fijas `[0, 1000, 2000]` -> 5 semillas en
        frontera (`[0, 1000, 2000, 3000, 4000]`) y cálculo exacto de `box_if_v33_unanimity`
        sobre las 3 semillas fijas `[0, 1000, 2000]`.
      - Modo `strict_unanimity` corregido: aplica unanimidad obligatoria SIEMPRE.
      - Registro detallado por semilla (`offset`, `seed`, `fpp`, `nfpp`, `box`).
      - Política preregistrada de reintentos ante `TRICERATOPS_ERROR` (fail-closed).
    """
    cfg_use = cfg if cfg is not None else load_config(config_path)
    tc = cfg_use.get("triceratops", {})
    tic_int = int(str(tic_id).replace("TIC", "").strip())
    search_rad = int(tc.get("search_radius_pixels", 6))
    n_draws = int(tc.get("n_mc_draws", 100000))
    seed_policy_mode = str(tc.get("seed_policy_mode", "adaptive_iqr"))
    adaptive_offsets = [int(o) for o in tc.get("adaptive_seed_offsets", [0, 1000, 2000, 3000, 4000])]
    fixed_offsets = [int(o) for o in tc.get("seed_offsets", [0, 1000, 2000])]
    exptime = float(tc.get("exptime_days", 0.00139))
    nsamples = int(tc.get("nsamples", 10))
    use_spoc_ap = bool(tc.get("use_spoc_aperture", True))
    max_tri_sectors = int(tc.get("max_triceratops_sectors", 6))
    detect_degen = bool(tc.get("detect_degenerate_output", True))

    retry_cfg = tc.get("retry_policy", {})
    max_retries = int(retry_cfg.get("max_retries", 2))
    retry_backoff_s = float(retry_cfg.get("retry_backoff_seconds", 3.0))

    sec_list, ap_list, crowding_list, aperture_source, n_ap_pixels = _select_sectors_and_apertures(
        sector=sector,
        fits_path=fits_path,
        sectors=sectors,
        fits_paths=fits_paths,
        use_spoc_ap=use_spoc_ap,
        max_sectors=max_tri_sectors,
    )
    sec_int = int(sec_list[-1])

    expected_meta = _current_cache_metadata(
        n_draws=n_draws,
        seed_base=int(seed),
        seed_policy_mode=seed_policy_mode,
        sectors_used=sec_list,
        aperture_source=aperture_source,
        n_ap_pixels_total=n_ap_pixels,
        config_path=config_path,
    )

    cache_path: Optional[Path] = None
    # Step: Optional deterministic cache lookup (strictly disabled during blind validations).
    # Why: Speeds up local regression testing while use_cache=False guarantees cold-start
    # independence on preregistered blind runs.
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        p_tag = f"{period_days:.4f}".replace(".", "p")
        sec_tag = "S" + "-".join(str(s) for s in sec_list)
        cache_path = cache_dir / f"triceratops_v35_TIC{tic_int}_{sec_tag}_P{p_tag}.json"
        if cache_path.exists():
            try:
                cached = json.loads(cache_path.read_text(encoding="utf-8"))
                if _cache_entry_is_valid(cached, expected_meta):
                    cached["cache_hit"] = True
                    return cached
            except Exception:
                pass

    ca_bundle = "/etc/ssl/certs/ca-certificates.crt"
    if os.path.exists(ca_bundle):
        os.environ.setdefault("REQUESTS_CA_BUNDLE", ca_bundle)
        os.environ.setdefault("SSL_CERT_FILE", ca_bundle)

    max_pts = int(tc.get("max_folded_points", 180))
    t_fold, f_fold, flux_err = _prepare_folded_lightcurve(
        time, flux, period_days, t0_btjd, duration_days, max_points=max_pts
    )
    # Step: Abort TRICERATOPS cleanly if fewer than 12 phase-folded points or non-positive depth.
    # Why: Fitting a physical transit model requires adequate in-transit sampling; fewer points
    # produce unconstrained or numerically unstable likelihoods.
    if len(t_fold) < 12 or depth_frac <= 0:
        return {
            "status": "SKIPPED_INSUFFICIENT_DATA",
            "tic_id": str(tic_int),
            "sector": sec_int,
            "fpp": None, "nfpp": None, "fpp_std": None, "fpp_iqr": None, "nfpp_std": None,
            "fpp_per_seed": [], "nfpp_per_seed": [], "boxes_per_seed": [], "seeds_used": [],
            "seed_offsets_used": [], "per_seed_results": [],
            "n_seeds_used": 0, "is_degenerate": False, "degenerate_reasons": [],
            "box_unanimous": False, "seed_disagreement": False, "changed_vs_v33_unanimity": False,
            "box_if_v33_unanimity": "NECESITA_REVISION",
            "triage_box": "NECESITA_REVISION", "classification": "NECESITA_REVISION",
            "is_validated": False, "validated_tag": "", "rule_origin": "FAIL_CLOSED_TRIAGE",
            "is_false_positive": False, "needs_review": True, "dominant_scenario": "NONE",
            "n_nearby_stars": 0, "per_sector_crowding": crowding_list,
            "attempts_used": 0, "retry_errors": [], "cache_hit": False,
            **expected_meta,
            "note": "Fail-closed: muy pocos puntos plegados o profundidad nula para evaluar TRICERATOPS.",
        }

    lk_cache = str(BASE_DIR / "data" / "lk_triceratops_cache")
    os.makedirs(lk_cache, exist_ok=True)
    _install_direct_tesscut_patch()

    retry_errors: List[str] = []
    last_exc: Optional[Exception] = None
    total_attempts = 1 + max(0, max_retries)

    for attempt in range(1, total_attempts + 1):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                import triceratops.triceratops as tr

                targ = tr.target(
                    ID=tic_int,
                    sectors=np.array(sec_list, dtype=int),
                    search_radius=search_rad,
                    lightkurve_cache_dir=lk_cache,
                )
                targ.calc_depths(
                    tdepth=float(depth_frac),
                    all_ap_pixels=ap_list,
                    dilution_corrected=True,
                )

                fpp_runs: List[float] = []
                nfpp_runs: List[float] = []
                boxes_runs: List[str] = []
                seeds_used: List[int] = []
                seed_offsets_used: List[int] = []
                per_seed_results: List[Dict[str, Any]] = []
                top_scenarios_per_seed: List[List[Dict[str, Any]]] = []
                all_probs_per_seed: List[List[float]] = []

                def _run_one_seed(offset_val: int) -> Tuple[float, float, str, List[Dict[str, Any]], List[float]]:
                    sd_val = int(seed) + int(offset_val)
                    np.random.seed(int(sd_val) + (tic_int % 10000))
                    targ.calc_probs(
                        time=t_fold,
                        flux_0=f_fold,
                        flux_err_0=flux_err,
                        P_orb=float(period_days),
                        N=n_draws,
                        exptime=exptime,
                        nsamples=nsamples,
                        verbose=0,
                        dilution_corrected=True,
                    )
                    fi_raw = float(targ.FPP)
                    ni_raw = float(targ.NFPP)
                    fi = round(fi_raw, 6) if np.isfinite(fi_raw) else float("nan")
                    ni = round(ni_raw, 6) if np.isfinite(ni_raw) else float("nan")
                    bi = classify_triceratops_result(fi, ni, r_planet_rearth, cfg_use)["triage_box"]
                    tops: List[Dict[str, Any]] = []
                    ap: List[float] = []
                    if hasattr(targ, "probs") and targ.probs is not None and len(targ.probs) > 0:
                        ap = [float(x) for x in targ.probs["prob"].values]
                        df_p = targ.probs.sort_values("prob", ascending=False).head(3)
                        tops = [
                            {"id": str(pr["ID"]), "scenario": str(pr["scenario"]), "prob": round(float(pr["prob"]), 5)}
                            for _, pr in df_p.iterrows()
                        ]
                    fpp_runs.append(fi)
                    nfpp_runs.append(ni)
                    boxes_runs.append(bi)
                    seeds_used.append(sd_val)
                    seed_offsets_used.append(int(offset_val))
                    top_scenarios_per_seed.append(tops)
                    all_probs_per_seed.append(ap)
                    per_seed_results.append({
                        "offset": int(offset_val),
                        "seed": int(sd_val),
                        "fpp": None if not np.isfinite(fi) else float(fi),
                        "nfpp": None if not np.isfinite(ni) else float(ni),
                        "box": bi,
                    })
                    return fi, ni, bi, tops, ap

                if seed_policy_mode == "adaptive_iqr":
                    # Corre siempre las 3 semillas base [0, 1000, 2000] salvo detención temprana por DEGENERADO.
                    # Esto garantiza que `box_if_v33_unanimity` se calcule exactamente con [0, 1000, 2000].
                    base_offsets = adaptive_offsets[:3] if len(adaptive_offsets) >= 3 else list(fixed_offsets)
                    far_labels_base: List[Optional[str]] = []
                    stopped_degen = False
                    for off in base_offsets:
                        fk, nk, _, _, _ = _run_one_seed(off)
                        far_labels_base.append(_far_region_label(fk, nk, cfg_use))
                        if detect_degen:
                            is_deg_now, _ = detect_degenerate_triceratops(
                                fpp_runs,
                                nfpp_runs,
                                top_scenarios_per_seed=top_scenarios_per_seed,
                                all_probs_per_seed=all_probs_per_seed,
                                cfg=cfg_use,
                            )
                            if is_deg_now:
                                stopped_degen = True
                                break

                    # Si no es degenerado y NO caen las 3 semillas base en la misma región "lejos",
                    # escala a las semillas adicionales [3000, 4000] (5 semillas en total).
                    all_far_agree = (
                        len(far_labels_base) == len(base_offsets)
                        and far_labels_base[0] is not None
                        and len(set(far_labels_base)) == 1
                    )
                    if (not stopped_degen) and (not all_far_agree):
                        for off in adaptive_offsets[3:5]:
                            _run_one_seed(off)
                            if detect_degen:
                                is_deg_now, _ = detect_degenerate_triceratops(
                                    fpp_runs,
                                    nfpp_runs,
                                    top_scenarios_per_seed=top_scenarios_per_seed,
                                    all_probs_per_seed=all_probs_per_seed,
                                    cfg=cfg_use,
                                )
                                if is_deg_now:
                                    break
                else:
                    # Modo v3.3 de unanimidad estricta (3 semillas fijas [0, 1000, 2000])
                    for off in fixed_offsets:
                        _run_one_seed(off)

                # 1. Detección de salida degenerada sobre TODAS las semillas corridas
                is_degen, degen_reasons = (
                    detect_degenerate_triceratops(
                        fpp_runs,
                        nfpp_runs,
                        top_scenarios_per_seed=top_scenarios_per_seed,
                        all_probs_per_seed=all_probs_per_seed,
                        cfg=cfg_use,
                    )
                    if detect_degen
                    else (False, [])
                )

                fpp_arr = np.asarray(fpp_runs, dtype=float)
                nfpp_arr = np.asarray(nfpp_runs, dtype=float)
                valid_mask = np.isfinite(fpp_arr) & np.isfinite(nfpp_arr)
                if not np.any(valid_mask):
                    fpp_med = nfpp_med = fpp_std = fpp_iqr = nfpp_std = float("nan")
                else:
                    fpp_v, nfpp_v = fpp_arr[valid_mask], nfpp_arr[valid_mask]
                    fpp_med = float(np.median(fpp_v))
                    nfpp_med = float(np.median(nfpp_v))
                    fpp_std = float(np.std(fpp_v))
                    fpp_iqr = float(np.percentile(fpp_v, 75) - np.percentile(fpp_v, 25))
                    nfpp_std = float(np.std(nfpp_v))

                n_stars = int(len(targ.stars)) if hasattr(targ, "stars") else 0
                top_scenarios_last = top_scenarios_per_seed[-1] if top_scenarios_per_seed else []
                dom_scen = top_scenarios_last[0]["scenario"] if top_scenarios_last else "UNKNOWN"

                if is_degen:
                    status_final = "DEGENERADO"
                    cls = {
                        "triage_box": "NECESITA_REVISION",
                        "classification": "NECESITA_REVISION_DEGENERADO",
                        "is_validated": False,
                        "validated_tag": "",
                        "rule_origin": "FAIL_CLOSED_DEGENERADO",
                        "is_false_positive": False,
                        "needs_review": True,
                        "box_unanimous": False,
                        "seed_disagreement": False,
                        "iqr_crosses_boundary": False,
                        "fpp_q25": None,
                        "fpp_q75": None,
                        "nfpp_q25": None,
                        "nfpp_q75": None,
                        "box_if_v33_unanimity": "NECESITA_REVISION",
                        "changed_vs_v33_unanimity": False,
                        "median_triage_box_raw": "DEGENERADO",
                        "note": (
                            f"Fail-closed (DEGENERADO -> NECESITA_REVISION): salida degenerada de TRICERATOPS "
                            f"detectada ({', '.join(degen_reasons)})."
                        ),
                    }
                else:
                    status_final = "OK"
                    if seed_policy_mode == "adaptive_iqr":
                        cls = apply_adaptive_iqr_policy(fpp_runs, nfpp_runs, boxes_runs, r_planet_rearth, cfg_use)
                    else:
                        # En `strict_unanimity` se fuerza SIEMPRE `require_unanimity=True` (corrige bug v3.4)
                        cls_raw = classify_triceratops_result(fpp_med, nfpp_med, r_planet_rearth, cfg_use)
                        enforce_unan = True if seed_policy_mode == "strict_unanimity" else bool(tc.get("require_seed_unanimity", True))
                        cls = _apply_seed_unanimity_policy(cls_raw, boxes_runs, require_unanimity=enforce_unan)
                        cls["fpp_q25"] = round(float(np.percentile(fpp_v, 25)), 6) if np.any(valid_mask) else None
                        cls["fpp_q75"] = round(float(np.percentile(fpp_v, 75)), 6) if np.any(valid_mask) else None
                        cls["nfpp_q25"] = round(float(np.percentile(nfpp_v, 25)), 6) if np.any(valid_mask) else None
                        cls["nfpp_q75"] = round(float(np.percentile(nfpp_v, 75)), 6) if np.any(valid_mask) else None
                        cls["iqr_crosses_boundary"] = False
                        cls["box_if_v33_unanimity"] = compute_v33_fixed3_unanimity_box(
                            fpp_runs, nfpp_runs, boxes_runs, r_planet_rearth, cfg_use
                        )
                        cls["changed_vs_v33_unanimity"] = (cls["triage_box"] != cls["box_if_v33_unanimity"])

                result = {
                    "status": status_final,
                    "is_degenerate": bool(is_degen),
                    "degenerate_reasons": degen_reasons,
                    "tic_id": str(tic_int),
                    "sector": sec_int,
                    "period_days": round(float(period_days), 6),
                    "depth_ppm": round(float(depth_frac * 1e6), 1),
                    "flux_err_ppm": round(float(flux_err * 1e6), 1),
                    "n_folded_points": int(len(t_fold)),
                    "n_nearby_stars": n_stars,
                    "fpp": round(fpp_med, 6) if np.isfinite(fpp_med) else None,
                    "nfpp": round(nfpp_med, 6) if np.isfinite(nfpp_med) else None,
                    "fpp_std": round(fpp_std, 6) if np.isfinite(fpp_std) else None,
                    "fpp_iqr": round(fpp_iqr, 6) if np.isfinite(fpp_iqr) else None,
                    "nfpp_std": round(nfpp_std, 6) if np.isfinite(nfpp_std) else None,
                    "fpp_per_seed": [None if not np.isfinite(v) else float(v) for v in fpp_runs],
                    "nfpp_per_seed": [None if not np.isfinite(v) else float(v) for v in nfpp_runs],
                    "boxes_per_seed": boxes_runs,
                    "seeds_used": seeds_used,
                    "seed_offsets_used": seed_offsets_used,
                    "per_seed_results": per_seed_results,
                    "n_seeds_used": len(seeds_used),
                    "dominant_scenario": dom_scen,
                    "top_scenarios": top_scenarios_last,
                    "top_scenarios_per_seed": top_scenarios_per_seed,
                    "per_sector_crowding": crowding_list,
                    "attempts_used": attempt,
                    "retry_errors": retry_errors,
                    "reference": "Giacalone et al. (2021), AJ, 161, 24",
                    "cache_hit": False,
                    **expected_meta,
                    **cls,
                }
                if cache_path is not None:
                    cache_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
                return result
        except Exception as exc:
            last_exc = exc
            retry_errors.append(f"attempt_{attempt}: {type(exc).__name__}: {str(exc)[:140]}")
            if attempt < total_attempts and retry_backoff_s > 0:
                _time.sleep(retry_backoff_s)

    return {
        "status": "TRICERATOPS_ERROR",
        "is_degenerate": False,
        "degenerate_reasons": [],
        "tic_id": str(tic_int),
        "sector": sec_int,
        "fpp": None, "nfpp": None, "fpp_std": None, "fpp_iqr": None, "nfpp_std": None,
        "fpp_per_seed": [], "nfpp_per_seed": [], "boxes_per_seed": [], "seeds_used": [],
        "seed_offsets_used": [], "per_seed_results": [],
        "n_seeds_used": 0, "box_unanimous": False, "seed_disagreement": False,
        "changed_vs_v33_unanimity": False, "box_if_v33_unanimity": "NECESITA_REVISION",
        "triage_box": "NECESITA_REVISION", "classification": "NECESITA_REVISION",
        "is_validated": False, "validated_tag": "", "rule_origin": "FAIL_CLOSED_TRIAGE",
        "is_false_positive": False, "needs_review": True, "dominant_scenario": "ERROR",
        "n_nearby_stars": 0, "per_sector_crowding": crowding_list,
        "attempts_used": total_attempts, "retry_errors": retry_errors, "cache_hit": False,
        **expected_meta,
        "error": str(last_exc)[:240] if last_exc else "unknown",
        "note": (
            f"Fail-closed (NECESITA_REVISION): fallo persistente tras {total_attempts} intentos "
            f"preregistrados ({type(last_exc).__name__ if last_exc else 'Error'})."
        ),
    }
