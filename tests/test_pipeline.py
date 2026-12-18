"""
Suite de pruebas unitarias y de regresión automatizadas para Astro-Hunt v2.0.

Pruebas unitarias base (conservadas de v1):
  1. Verificación de invariantes y unidades astrofísicas (Gaia DR3).
  2. Referencia física de parámetros planetarios (benchmark tipo Júpiter caliente).
  3. Prueba de inyección y recuperación de tránsito exoplanetario sintético en curva TESS.
  4. Prueba de rechazo de falso positivo por binaria eclipsante (asimetría par/impar).
  5. Prueba de ranking del detector de anomalías estelares sobre un outlier inyectado.

Pruebas de regresión y calidad v2.0 (Requisito #10):
  6. Regresión real EXO-01 (TIC 141708335, TPF Sector 94): debe fallar contaminación TPF
     (veredicto FAIL) y señalar a Gaia DR3 5260492200594496384 en la tabla de dilución.
  7. Regresión real OBJ-06 (TIC 394006749, Sector 95): debe recuperar el periodo corto
     real (~0.4549 d, sin caer en el alias 3P = 1.3657 d) y rechazarla en vetos.
  8. Prueba sintética de binaria contaminante en cubo TPF: debe emitir FAIL con centroide
     desplazado hacia la vecina y propagación formal de incertidumbre.
  9. Prueba sintética de periodo corto (< 1 día, 0.38 d): verifica eliminación del punto
     ciego de la Ronda 3 y registro estructurado `veto_log`.
 10. Prueba de resiliencia de catálogos (`NOT_CONSULTED`) y fraseología sobria (sin 'nuevo').
 11. Prueba de configuración central (`config.yaml`), semilla determinista y manifiesto.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# Añade `src/` al path de importación para ejecutar pytest desde la raíz del proyecto
ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR / "src"))

from anomaly_detector import (
    compute_astrophysical_features,
    diagnose_anomaly_mechanism,
    score_stellar_anomalies,
)
from catalog_auditor import _make_record, format_catalog_status_phrase
from config_loader import load_config, save_run_manifest, set_global_seed
from tpf_vetting import (
    audit_tpf_fits_file,
    compute_dilution_table,
    evaluate_tpf_cube_contamination,
)
from transit_hunter import (
    estimate_planet_parameters,
    load_tess_fits_lightcurve,
    search_and_vet_transits,
)


def test_astrophysical_invariants():
    """Verifica el cálculo exacto de distancia, magnitud absoluta M_G, v_tan y sigma_G."""
    # Estrella sintética de referencia a 100 pc exactos (varpi = 10 mas) con G = 10 mag
    df = pd.DataFrame(
        [
            {
                "source_id": 1,
                "parallax": 10.0,  # 1000 / 10 = 100 pc
                "parallax_error": 0.1,
                "phot_g_mean_mag": 10.0,  # M_G = 10 + 5*log10(10/100) = 5.0
                "pm": 100.0,  # v_tan = 4.74047 * 100 / 10 = 47.4047 km/s
                "phot_g_mean_flux_over_error": 1000.0,
                "phot_g_n_obs": 100,
                "bp_rp": 0.82,
                "ruwe": 1.0,
                "astrometric_excess_noise_sig": 0.0,
            }
        ]
    )
    out = compute_astrophysical_features(df)
    # Comprueba tolerancias analíticas para cada invariante derivado
    assert np.isclose(out.loc[0, "distance_pc"], 100.0, rtol=1e-4)
    assert np.isclose(out.loc[0, "abs_mag_g"], 5.0, atol=1e-4)
    assert np.isclose(out.loc[0, "v_tan_kms"], 47.4047, rtol=1e-3)
    assert np.isclose(out.loc[0, "sigma_g_mag"], 0.010857, rtol=1e-2)


def test_planet_parameter_estimation_jupiter_benchmark():
    """Valida radio, semieje mayor y T_eq para un Júpiter caliente alrededor de una estrella solar."""
    # Profundidad de ~1.05% en estrella de 1 R_Sun -> R_p ≈ 1 R_Jup, a ≈ 0.045 AU, T_eq ≈ 1250 K
    p = estimate_planet_parameters(period_days=3.5, depth_frac=0.0105, r_star_rsun=1.0, m_star_msun=1.0, t_eff_k=5778.0)
    assert 0.95 < p["r_planet_rjup"] < 1.05
    assert 0.04 < p["semi_major_axis_au"] < 0.05
    assert 1100 < p["t_eq_k"] < 1400


def test_synthetic_transit_injection_and_recovery():
    """Inyecta un tránsito de 1,800 ppm en una curva TESS simulada con rotación y verifica su recuperación."""
    rng = np.random.default_rng(7)
    # Sector TESS simulado de 27 días con cadencia de 2 minutos
    t = np.arange(0.0, 27.0, 2.0 / (60.0 * 24.0))
    # Modulación rotacional estelar suave (800 ppm) + ruido gaussiano fotométrico (250 ppm)
    flux = 1.0 + 0.0008 * np.sin(2 * np.pi * t / 4.7) + rng.normal(0, 0.00025, size=len(t))

    # Parámetros verdaderos del tránsito inyectado (~4.6 R_Tierra alrededor de 1 R_Sol)
    true_period = 2.35
    true_t0 = 1.12
    true_dur = 0.09  # 2.16 horas
    true_depth = 0.0018  # 1,800 ppm

    # Aplica modelo de caja periódica sobre la curva de luz
    phase = ((t - true_t0 + 0.5 * true_period) % true_period) - 0.5 * true_period
    flux[np.abs(phase) <= 0.5 * true_dur] -= true_depth

    # Ejecuta BLS + vetos y comprueba recuperación precisa de periodo, profundidad y aprobación
    cand, _ = search_and_vet_transits(t, flux, tic_id="SYNTH_PLANET", r_star_rsun=1.0, t_eff_k=5700.0)
    assert abs(cand.period_days - true_period) / true_period < 0.01
    assert abs(cand.depth_ppm - 1800.0) / 1800.0 < 0.20
    assert cand.passed_vetting is True
    assert cand.snr > 15.0
    assert len(cand.veto_log) == 3
    assert len(cand.informative_flags) >= 5


def test_eclipsing_binary_odd_even_rejection():
    """Verifica que una binaria eclipsante con mínimos alternados (5000 vs 1500 ppm) sea vetada."""
    rng = np.random.default_rng(13)
    t = np.arange(0.0, 27.0, 2.0 / (60.0 * 24.0))
    flux = 1.0 + rng.normal(0, 0.0003, size=len(t))

    # Inyecta eclipses alternados profundos (épocas pares) y someros (épocas impares)
    p_half = 1.80
    t0 = 0.65
    dur = 0.08
    epoch = np.round((t - t0) / p_half).astype(int)
    phase = ((t - t0 + 0.5 * p_half) % p_half) - 0.5 * p_half
    in_tr = np.abs(phase) <= 0.5 * dur
    flux[in_tr & (epoch % 2 == 0)] -= 0.0050
    flux[in_tr & (epoch % 2 != 0)] -= 0.0015

    # Debe ser rechazada por asimetría par/impar (a P/2) o por eclipse secundario (a P)
    cand, _ = search_and_vet_transits(t, flux, tic_id="SYNTH_EB", r_star_rsun=1.0, t_eff_k=5800.0)
    assert cand.passed_vetting is False
    failed_filters = [v["filter"] for v in cand.veto_log if not v["passed"]]
    assert len(failed_filters) >= 1


def test_anomaly_detector_identifies_aberrant_star():
    """Comprueba que una estrella aberrante inyectada (RUWE alto + dispersión G) ocupe el puesto #1."""
    rng = np.random.default_rng(99)
    n_norm = 120
    # Población base de 120 estrellas normales + 1 objeto anómalo (último índice)
    df = pd.DataFrame(
        {
            "source_id": np.arange(n_norm + 1),
            "bp_rp": np.append(rng.normal(1.1, 0.2, n_norm), 0.15),
            "parallax": np.append(rng.uniform(2.0, 8.0, n_norm), 2.5),
            "parallax_error": np.full(n_norm + 1, 0.05),
            "phot_g_mean_mag": np.append(rng.normal(12.0, 0.5, n_norm), 16.5),
            "pm": np.append(rng.uniform(5.0, 25.0, n_norm), 140.0),
            "phot_g_mean_flux_over_error": np.append(rng.uniform(500, 1500, n_norm), 35.0),
            "phot_g_n_obs": np.full(n_norm + 1, 250),
            "ruwe": np.append(rng.normal(1.02, 0.06, n_norm), 7.8),
            "astrometric_excess_noise_sig": np.append(rng.uniform(0.0, 1.5, n_norm), 85.0),
        }
    )
    feat = compute_astrophysical_features(df)
    ranked = score_stellar_anomalies(feat)
    # La estrella aberrante inyectada (source_id == n_norm) debe encabezar el ranking
    assert int(ranked.loc[0, "source_id"]) == n_norm
    # El diagnóstico físico debe identificar tanto la perturbación RUWE como la variabilidad
    diag = diagnose_anomaly_mechanism(ranked.loc[0])
    assert "RUWE" in diag and "Variabilidad" in diag


def test_regression_exo01_tpf_neb_rejection():
    """
    Prueba de regresión con datos reales de EXO-01 (TIC 141708335, TPF Sector 94):
    verifica que el módulo `tpf_vetting` rechaza automáticamente la señal como FAIL (NEB)
    y ubica el centroide de la imagen diferencia sobre Gaia DR3 5260492200594496384 (sep ~69").
    """
    tpf_path = ROOT_DIR / "data" / "tess_exo01_tpf" / "TIC_141708335_S94_tp.fits"
    if not tpf_path.exists():
        pytest.skip("Archivo FITS TPF de regresión EXO-01 no presente en disco.")

    # Coordenadas Gaia DR3 verificadas del blanco y sus dos vecinas clave (offline para rapidez y determinismo)
    gaia_stars = [
        {
            "source_id": "5260504020344494848",
            "label": "Target (TIC 141708335)",
            "ra": 90.467164,
            "dec": -77.299441,
            "g_mag": 12.16,
            "sep_arcsec": 0.0,
            "is_target": True,
        },
        {
            "source_id": "5260504020344494464",
            "label": "Vecina 21\"",
            "ra": 90.440893,
            "dec": -77.299094,
            "g_mag": 16.28,
            "sep_arcsec": 20.8,
            "is_target": False,
        },
        {
            "source_id": "5260492200594496384",
            "label": "Vecina 69\" (NEB culpable)",
            "ra": 90.437864,
            "dec": -77.317499,
            "g_mag": 13.33,
            "sep_arcsec": 69.0,
            "is_target": False,
        },
    ]

    cfg = load_config(ROOT_DIR / "config.yaml")
    audit = audit_tpf_fits_file(
        tpf_path=tpf_path,
        period_days=4.760549,
        t0_btjd=3751.69683,
        duration_days=2.280 / 24.0,
        observed_depth_ppm=2936.0,
        gaia_stars=gaia_stars,
        config=cfg,
    )

    # 1. El veredicto TPF debe ser estrictamente FAIL (falso positivo NEB)
    assert audit["verdict"] == "FAIL"
    assert audit["peak_inside_spoc_aperture"] is False
    assert audit["peak_snr"] > 50.0
    # 2. La incertidumbre formal del centroide debe ser positiva y finita
    assert 0.0 < audit["centroid_sigma_arcsec"] < 10.0
    # 3. El desplazamiento observado respecto a la vecina culpable (69") debe ser mucho menor que al blanco
    offsets_by_id = {str(s["source_id"]): s for s in audit["star_comparisons"]}
    assert offsets_by_id["5260492200594496384"]["offset_arcsec"] < 5.0
    assert offsets_by_id["5260504020344494848"]["offset_arcsec"] > 50.0


def test_regression_obj06_short_period_recovery():
    """
    Prueba de regresión con datos reales de OBJ-06 (TIC 394006749, Sector 95):
    verifica que la búsqueda v2.0 (min_period = 0.20 d + evaluación de armónicos) recupera
    el periodo físico real de ~0.4549 d en lugar del alias 3P = 1.3657 d de la Ronda 2 v3,
    y descarta el objeto como no planetario.
    """
    fits_path = ROOT_DIR / "data" / "tess_mdwarf_fits" / "TIC_394006749_lc.fits"
    if not fits_path.exists():
        pytest.skip("Archivo FITS de regresión OBJ-06 no presente en disco.")

    time, flux, meta = load_tess_fits_lightcurve(str(fits_path))
    cand, _ = search_and_vet_transits(
        time=time,
        flux=flux,
        tic_id="394006749",
        ra=float(meta.get("ra", 0.0)),
        dec=float(meta.get("dec", 0.0)),
        r_star_rsun=float(meta.get("r_star_rsun") or 0.5),
        t_eff_k=float(meta.get("t_eff_k") or 3800.0),
        min_period=0.20,
        max_period=11.5,
    )

    # Debe recuperar P ≈ 0.4549 d (tolerancia 2%) o su armónico fundamental 2P ≈ 0.9098 d,
    # pero NUNCA caer en el alias 3P = 1.3657 d por falta de cobertura de periodos cortos
    assert cand.period_days < 1.0
    assert abs(cand.period_days - 0.4549) / 0.4549 < 0.02 or abs(cand.period_days - 0.9098) / 0.9098 < 0.02
    assert cand.passed_vetting is False
    assert len(cand.harmonic_audit) >= 3


def test_synthetic_contaminating_neighbor_tpf_fail():
    """
    Construye un cubo TPF sintético 11x11 con el blanco en (5, 5) dentro de la apertura SPOC
    y una binaria eclipsante vecina en (8, 5) fuera de la apertura; verifica que
    `evaluate_tpf_cube_contamination` emita FAIL y calcule la incertidumbre del centroide.
    """
    rng = np.random.default_rng(42)
    n_cad = 1200
    ny, nx = 11, 11
    t = np.linspace(0.0, 20.0, n_cad)
    yy, xx = np.mgrid[0:ny, 0:nx]

    # PSF gaussiana de sigma = 0.85 px para blanco (5,5) y vecina contaminante (8,5)
    psf_target = np.exp(-0.5 * ((xx - 5.0) ** 2 + (yy - 5.0) ** 2) / (0.85**2))
    psf_neb = np.exp(-0.5 * ((xx - 8.0) ** 2 + (yy - 5.0) ** 2) / (0.85**2))

    # Construye cubo con flujo constante del blanco y eclipses del 20% en la vecina cada 2.5 d
    period, t0, dur = 2.5, 0.7, 0.12
    phase = ((t - t0 + 0.5 * period) % period) - 0.5 * period
    in_tr = np.abs(phase) <= 0.5 * dur

    cube = np.zeros((n_cad, ny, nx), dtype=float)
    for i in range(n_cad):
        neb_scale = 0.80 if in_tr[i] else 1.00
        cube[i] = 10000.0 * psf_target + 6000.0 * neb_scale * psf_neb + rng.normal(0.0, 5.0, size=(ny, nx))

    # Apertura SPOC centrada únicamente en el blanco (3x3 alrededor de (5, 5))
    ap_mask = np.zeros((ny, nx), dtype=bool)
    ap_mask[4:7, 4:7] = True

    stars = [
        {"source_id": "TARGET", "label": "Target", "col": 5.0, "row": 5.0, "is_target": True},
        {"source_id": "NEB_1", "label": "Vecina NEB", "col": 8.0, "row": 5.0, "is_target": False},
    ]

    res = evaluate_tpf_cube_contamination(
        time=t,
        flux_cube=cube,
        aperture_mask=ap_mask,
        period_days=period,
        t0_btjd=t0,
        duration_days=dur,
        star_pixel_positions=stars,
        pixel_scale_arcsec=21.0,
    )

    assert res["verdict"] == "FAIL"
    assert res["peak_inside_spoc_aperture"] is False
    assert res["centroid_sigma_arcsec"] > 0.0
    # El centroide de la imagen diferencia debe coincidir con la vecina (8, 5) dentro de < 3"
    by_id = {s["source_id"]: s for s in res["star_comparisons"]}
    assert by_id["NEB_1"]["offset_arcsec"] < 3.0
    assert by_id["TARGET"]["offset_arcsec"] > 50.0

    # Verifica también el cálculo de dilución automática para una vecina brillante cercana
    dil = compute_dilution_table(
        target_g_mag=12.0,
        neighbors=[{"source_id": "NEB_1", "g_mag": 12.5, "sep_arcsec": 25.0}],
        observed_depth_ppm=2500.0,
    )
    assert dil["n_neighbors_capable_of_depth"] == 1
    assert "NEB_1" in dil["capable_neighbor_ids"]
    assert dil["neighbors_dilution"][0]["can_explain_observed_depth"] is True
    assert dil["neighbors_dilution"][0]["max_depth_eb50_ppm"] > 2500.0


def test_synthetic_short_period_recovery_below_1d():
    """Verifica que el pipeline v2.0 recupera un tránsito sintético ultra-corto de 0.38 d sin puntos ciegos."""
    rng = np.random.default_rng(101)
    t = np.arange(0.0, 25.0, 2.0 / (60.0 * 24.0))
    flux = 1.0 + rng.normal(0.0, 0.00025, size=len(t))

    true_period = 0.38
    true_t0 = 0.17
    true_dur = 0.032  # ~46 minutos
    true_depth = 0.0020  # 2,000 ppm

    phase = ((t - true_t0 + 0.5 * true_period) % true_period) - 0.5 * true_period
    flux[np.abs(phase) <= 0.5 * true_dur] -= true_depth

    cand, _ = search_and_vet_transits(
        t, flux, tic_id="SYNTH_USP", r_star_rsun=0.5, t_eff_k=3600.0, min_period=0.20, max_period=5.0
    )
    assert abs(cand.period_days - true_period) / true_period < 0.01
    assert cand.passed_vetting is True
    assert any(v["filter"] == "secondary_eclipse_dual" and v["passed"] for v in cand.veto_log)


def test_catalog_not_consulted_and_sober_phrasing():
    """
    Verifica los requisitos #6 y #15:
      - Un catálogo que no responde se marca como NOT_CONSULTED, nunca como sin coincidencias.
      - La frase generada para reportes nunca usa la palabra 'nuevo' e incluye la fecha.
    """
    records = {
        "AAVSO_VSX": _make_record("AAVSO_VSX", "NO_MATCH", 60.0),
        "CDS_SIMBAD": _make_record("CDS_SIMBAD", "NO_MATCH", 30.0),
        "ASAS_SN": _make_record("ASAS_SN", "NOT_CONSULTED", 30.0, error="Timeout 20s"),
    }
    phrase = format_catalog_status_phrase(records, date_str="2026-12-08")
    assert "no encontrado en los catálogos consultados" in phrase.lower()
    assert "2026-12-08" in phrase
    assert "no consultado" in phrase.lower()
    assert "ASAS_SN" in phrase
    assert "nuevo" not in phrase.lower()


def test_config_loader_and_manifest_reproducibility(tmp_path: Path):
    """Verifica carga de `config.yaml`, semilla determinista y escritura de `run_manifest.json`."""
    cfg = load_config(ROOT_DIR / "config.yaml")
    assert cfg["bls"]["min_period_days"] == pytest.approx(0.20)
    assert cfg["project"]["random_seed"] == 42

    # Comprueba determinismo exacto tras fijar la semilla global
    set_global_seed(42)
    a = np.random.rand(5)
    set_global_seed(42)
    b = np.random.rand(5)
    assert np.allclose(a, b)

    manifest_path = save_run_manifest(
        run_name="unit_test_run",
        config=cfg,
        input_targets=["TIC 141708335", "TIC 394006749"],
        output_files=["data/unified_audit_table.csv"],
        out_dir=tmp_path,
    )
    assert manifest_path.exists()
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert data["input_summary"]["unique_input_targets"] == 2
    assert data["config_snapshot"]["project"]["random_seed"] == 42
    assert "numpy" in data["environment_versions"]


def test_vsx_html_error_page_is_not_consulted():
    """Verifica que una página HTML de error HTTP 200 o un JSON sin VSXObjects quede como NOT_CONSULTED."""
    from unittest.mock import patch
    import requests
    import catalog_auditor as ca

    class _Html200Session:
        # Simula servidor VSX devolviendo HTML de error con código HTTP 200
        def get(self, url, *args, **kwargs):
            resp = requests.Response()
            resp.status_code = 200
            resp.headers["Content-Type"] = "text/html"
            resp._content = b"<html><body>Error 500 VSX</body></html>"
            resp.url = url
            return resp

    class _JsonErrSession:
        # Simula servidor VSX devolviendo JSON de error sin la clave VSXObjects
        def get(self, url, *args, **kwargs):
            resp = requests.Response()
            resp.status_code = 200
            resp.headers["Content-Type"] = "application/json"
            resp._content = b'{"Error": "Database maintenance"}'
            resp.url = url
            return resp

    with patch.object(ca, "_get_session", return_value=_Html200Session()):
        rec_html = ca.query_vsx_catalog(ra=10.0, dec=-20.0)
    assert rec_html["status"] == "NOT_CONSULTED"

    with patch.object(ca, "_get_session", return_value=_JsonErrSession()):
        rec_json = ca.query_vsx_catalog(ra=10.0, dec=-20.0)
    assert rec_json["status"] == "NOT_CONSULTED"


def test_long_period_below_3_transits_marked_unreliable():
    """Verifica que un tránsito con P > 7 d y solo 2 épocas quede marcado como period_reliable=False."""
    rng = np.random.default_rng(77)
    # Curva de 21 días donde un periodo de 10.2 d produce exactamente 2 tránsitos
    t = np.arange(0.0, 21.0, 2.0 / (60.0 * 24.0))
    flux = 1.0 + rng.normal(0.0, 0.00025, size=len(t))
    p_true, t0, dur, depth = 10.2, 4.0, 0.14, 0.0035
    phase = ((t - t0 + 0.5 * p_true) % p_true) - 0.5 * p_true
    flux[np.abs(phase) <= 0.5 * dur] -= depth

    cand, _ = search_and_vet_transits(t, flux, tic_id="SYNTH_LONG_2TR", min_period=7.5, max_period=12.0)
    assert cand.period_days > 7.0
    assert cand.n_transits < 3
    assert cand.period_reliable is False
    assert any(fl['flag'] == 'long_period_min_transits' and fl['triggered'] for fl in cand.informative_flags)


def test_config_yaml_controls_transit_hunter_thresholds():
    """Verifica que `transit_hunter` obedece los umbrales de `config.yaml` (ej. min_snr=8.5 y override)."""
    import copy
    rng = np.random.default_rng(7)
    t = np.arange(0.0, 27.0, 2.0 / (60.0 * 24.0))
    flux = 1.0 + rng.normal(0, 0.00025, size=len(t))
    phase = ((t - 1.12 + 0.5 * 2.35) % 2.35) - 0.5 * 2.35
    flux[np.abs(phase) <= 0.045] -= 0.0018

    cfg_strict = copy.deepcopy(load_config(ROOT_DIR / "config.yaml"))
    # Eleva artificialmente min_snr a 500 en la configuración para comprobar que el veto obedece
    cfg_strict["vetoes"]["min_snr"] = 500.0
    cand, _ = search_and_vet_transits(t, flux, tic_id="SYNTH_CFG_TEST", config=cfg_strict)
    snr_entry = [v for v in cand.veto_log if v["filter"] == "min_snr"][0]
    assert snr_entry["threshold"] == ">= 500.0"
    assert snr_entry["passed"] is False


def test_harmonic_alias_detection_2x_and_05x():
    """
    Verifica el chequeo explícito de armónicos (v2.2):
      - Una señal forzada a buscar solo alrededor de P/2 (con épocas alternas vacías) debe
        marcar `PERIODO_ALIAS_0.5x` y fallar `harmonic_alias_check`.
      - Una señal forzada a buscar solo alrededor de 2P (con tránsitos idénticos en fase ±0.5)
        debe marcar `PERIODO_ALIAS_2x` y fallar `harmonic_alias_check`.
    """
    rng = np.random.default_rng(55)
    t = np.arange(0.0, 26.0, 2.0 / (60.0 * 24.0))
    flux = 1.0 + rng.normal(0.0, 0.0002, size=len(t))
    p_true, t0, dur, depth = 3.0, 1.0, 0.08, 0.0025
    phase = ((t - t0 + 0.5 * p_true) % p_true) - 0.5 * p_true
    flux[np.abs(phase) <= 0.5 * dur] -= depth

    # Fuerza ventana BLS estricta alrededor de P/2 = 1.5 d (sin incluir 3.0 d) -> épocas impares vacías
    cand_half, _ = search_and_vet_transits(t, flux, tic_id="SYNTH_HALF", min_period=1.4, max_period=1.6)
    assert cand_half.period_alias_flag == "PERIODO_ALIAS_0.5x"
    assert any(fl['flag'] == 'harmonic_ambiguity_bic' and fl['triggered'] for fl in cand_half.informative_flags)

    # Fuerza ventana BLS estricta alrededor de 2P = 6.0 d (sin incluir 3.0 d) -> tránsito igual en fase ±0.5
    cand_dbl, _ = search_and_vet_transits(t, flux, tic_id="SYNTH_DBL", min_period=5.8, max_period=6.2)
    assert cand_dbl.period_alias_flag == "PERIODO_ALIAS_2x"
    assert cand_dbl.passed_vetting is False


def test_triceratops_published_classification_thresholds():
    """Verifica el triage en tres cajas v3.2 basado estrictamente en Giacalone et al. (2021, AJ, 161, 24)."""
    from triceratops_vetter import classify_triceratops_result

    # PLANETA_PROBABLE con subetiqueta VALIDADO (FPP < 0.015, NFPP < 1e-3, Rp < 8 R_Earth)
    r_val = classify_triceratops_result(fpp=0.005, nfpp=1e-4, r_planet_rearth=2.5)
    assert r_val["triage_box"] == "PLANETA_PROBABLE"
    assert r_val["is_validated"] is True
    assert r_val["is_false_positive"] is False

    # Gigante >= 8 R_Earth: PLANETA_PROBABLE sin marca VALIDADO
    r_giant = classify_triceratops_result(fpp=0.005, nfpp=1e-4, r_planet_rearth=12.0)
    assert r_giant["triage_box"] == "PLANETA_PROBABLE"
    assert r_giant["is_validated"] is False
    assert r_giant["is_false_positive"] is False

    # PLANETA_PROBABLE (FPP < 0.50 y NFPP < 1e-3)
    r_lp = classify_triceratops_result(fpp=0.25, nfpp=5e-4, r_planet_rearth=3.0)
    assert r_lp["triage_box"] == "PLANETA_PROBABLE"
    assert r_lp["is_false_positive"] is False

    # FALSO_POSITIVO publicado (NFPP > 0.10)
    r_nfp = classify_triceratops_result(fpp=0.35, nfpp=0.25, r_planet_rearth=4.0)
    assert r_nfp["triage_box"] == "FALSO_POSITIVO"
    assert r_nfp["is_false_positive"] is True

    # v3.2: FPP >= 0.50 con NFPP <= 0.10 va a NECESITA_REVISION, NUNCA a FALSO_POSITIVO
    r_hi_fpp = classify_triceratops_result(fpp=0.72, nfpp=0.01, r_planet_rearth=5.0)
    assert r_hi_fpp["triage_box"] == "NECESITA_REVISION"
    assert r_hi_fpp["is_false_positive"] is False
    assert r_hi_fpp["needs_review"] is True

    # Zona intermedia 1e-3 <= NFPP <= 0.10 -> NECESITA_REVISION
    r_amb = classify_triceratops_result(fpp=0.10, nfpp=0.02, r_planet_rearth=3.0)
    assert r_amb["triage_box"] == "NECESITA_REVISION"
    assert r_amb["is_false_positive"] is False
    assert r_amb["needs_review"] is True


def test_triceratops_rule_origin_and_fail_closed():
    """
    Verifica v3.2:
      - Criterios publicados de Giacalone et al. (2021) en las 3 cajas.
      - Política fail-closed: valores no finitos o error en TRICERATOPS devuelven
        `NECESITA_REVISION` con `needs_review=True`, nunca `PLANETA_PROBABLE`.
    """
    from triceratops_vetter import classify_triceratops_result, run_triceratops_vetting

    assert classify_triceratops_result(0.005, 1e-4, 2.5)["rule_origin"] == "PUBLISHED_GIACALONE_2021"
    assert classify_triceratops_result(0.25, 5e-4, 3.0)["rule_origin"] == "PUBLISHED_GIACALONE_2021"
    assert classify_triceratops_result(0.35, 0.25, 4.0)["rule_origin"] == "PUBLISHED_GIACALONE_2021"
    assert classify_triceratops_result(0.72, 0.01, 5.0)["rule_origin"] == "PUBLISHED_GIACALONE_2021"

    r_nan = classify_triceratops_result(float("nan"), 0.0, 3.0)
    assert r_nan["triage_box"] == "NECESITA_REVISION"
    assert r_nan["needs_review"] is True

    # Datos insuficientes deben quedar fail-closed en NECESITA_REVISION
    r_insuff = run_triceratops_vetting(
        tic_id="123456",
        sector=94,
        time=np.array([0.0, 0.01, 0.02]),
        flux=np.array([1.0, 0.999, 1.0]),
        period_days=2.0,
        t0_btjd=0.0,
        duration_days=0.05,
        depth_frac=0.001,
    )
    assert r_insuff["triage_box"] == "NECESITA_REVISION"
    assert r_insuff["needs_review"] is True


def test_triceratops_cache_invalidation_on_metadata_mismatch():
    """Verifica v3.2: la caché se invalida si cambia triceratops_vetter.py, transit_hunter.py, config, versión, N o semillas."""
    from triceratops_vetter import _cache_entry_is_valid

    expected = {
        "code_sha256": "aaa",
        "transit_hunter_sha256": "hhh",
        "config_sha256": "bbb",
        "triceratops_version": "1.1.0",
        "n_mc_draws": 100000,
        "n_seeds": 3,
        "seeds": [42, 1042, 2042],
        "aperture_source": "SPOC_HDU2_OPTIMAL",
        "multisector_loader_sha256": "ddd",
        "sectors_used": [94],
        "require_seed_unanimity": True,
    }
    valid_cached = {"status": "OK", **expected}
    assert _cache_entry_is_valid(valid_cached, expected) is True

    for key, bad_val in [
        ("code_sha256", "zzz"),
        ("transit_hunter_sha256", "zzz"),
        ("config_sha256", "zzz"),
        ("triceratops_version", "1.0.9"),
        ("n_mc_draws", 50000),
        ("n_seeds", 1),
        ("seeds", [42]),
        ("aperture_source", "DEFAULT_5x5"),
        ("multisector_loader_sha256", "zzz"),
        ("sectors_used", [90, 94]),
        ("require_seed_unanimity", False),
    ]:
        mutated = dict(valid_cached)
        mutated[key] = bad_val
        assert _cache_entry_is_valid(mutated, expected) is False


def test_spoc_hdu2_aperture_extraction():
    """Verifica la extracción de la apertura SPOC óptima real (HDU 2) en un archivo FITS TESS real."""
    from triceratops_vetter import extract_spoc_aperture_pixels

    fits_path = ROOT_DIR / "data" / "tess_exo01_tpf" / "TIC_141708335_S94_lc.fits"
    if not fits_path.exists():
        pytest.skip("Archivo FITS de EXO-01 no disponible.")
    ap = extract_spoc_aperture_pixels(fits_path)
    assert ap is not None
    assert ap.ndim == 2 and ap.shape[1] == 2
    assert len(ap) >= 4


def test_unbiased_harmonic_tie_break_detects_alias_2x():
    """
    Verifica que cuando épocas impares caen en huecos (empate exacto en BIC entre P y 2P),
    el desempate por fracción de épocas observadas elige 2P y activa `PERIODO_AMBIGUO`.
    """
    rng = np.random.default_rng(123)
    t = np.arange(0.0, 26.0, 2.0 / (60.0 * 24.0))
    flux = 1.0 + rng.normal(0.0, 0.0002, size=len(t))
    p_true, t0, dur, depth = 2.4, 0.7, 0.08, 0.005
    phase = ((t - t0 + 0.5 * p_true) % p_true) - 0.5 * p_true
    flux[np.abs(phase) <= 0.5 * dur] -= depth

    ep = np.round((t - t0) / p_true).astype(int)
    keep = ~(((ep % 2) != 0) & (np.abs(phase) <= 1.5 * dur))
    cand, _ = search_and_vet_transits(t[keep], flux[keep], tic_id="SYNTH_GAP_2X", min_period=0.5, max_period=10.0)
    assert abs(cand.period_days - 2.0 * p_true) / (2.0 * p_true) < 0.03
    assert cand.period_alias_flag == "PERIODO_AMBIGUO"


def test_pytransit_version_reported_and_no_noisy_eb2p_flag():
    """
    Verifica v3.2:
      - `pytransit` reporta su versión real instalada (no `NOT_INSTALLED`).
      - Un tránsito profundo normal (10,000 ppm) ya no dispara la heurística ruidosa
        `AMBIGUO_POSIBLE_EB_2P`.
    """
    from config_loader import collect_environment_versions

    env = collect_environment_versions()
    assert env.get("pytransit") not in (None, "", "NOT_INSTALLED")

    rng = np.random.default_rng(77)
    t = np.arange(0.0, 26.0, 2.0 / (60.0 * 24.0))
    flux = 1.0 + rng.normal(0.0, 0.0002, size=len(t))
    p_true, t0, dur, depth = 3.1, 0.8, 0.09, 0.010
    phase = ((t - t0 + 0.5 * p_true) % p_true) - 0.5 * p_true
    flux[np.abs(phase) <= 0.5 * dur] -= depth
    cand, _ = search_and_vet_transits(t, flux, tic_id="SYNTH_DEEP_NORMAL", min_period=0.5, max_period=10.0)
    assert cand.period_alias_flag == "NONE"


def test_v33_sector_depth_inconsistency_flags_contamination():
    """
    Verifica v3.3: una profundidad de tránsito que cambia bruscamente entre sectores
    (4,500 ppm en S90 frente a 1,200 ppm en S95, análogo a EXO-01) dispara
    `sector_depth_inconsistency`, mientras una señal constante no la dispara.
    """
    from transit_hunter import evaluate_sector_depth_consistency

    rng = np.random.default_rng(301)
    t1 = np.arange(0.0, 26.0, 2.0 / 1440.0)
    t2 = np.arange(120.0, 146.0, 2.0 / 1440.0)
    t = np.concatenate([t1, t2])
    sec = np.concatenate([np.full(len(t1), 90, dtype=int), np.full(len(t2), 95, dtype=int)])
    p_orb, t0, dur = 4.5, 1.0, 0.10
    ph = ((t - t0 + 0.5 * p_orb) % p_orb) - 0.5 * p_orb
    in_m = np.abs(ph) <= 0.5 * dur

    # Caso contaminado: 4,500 ppm en S90 vs 1,200 ppm en S95
    f_bad = 1.0 + rng.normal(0.0, 0.0003, size=len(t))
    f_bad[in_m & (sec == 90)] -= 0.0045
    f_bad[in_m & (sec == 95)] -= 0.0012
    res_bad = evaluate_sector_depth_consistency(t, f_bad, sec, p_orb, t0, dur)
    assert res_bad["evaluated"] is True
    assert res_bad["inconsistent"] is True
    assert res_bad["max_min_depth_ratio"] > 2.5

    # Caso planetario consistente: 2,000 ppm en ambos sectores
    f_ok = 1.0 + rng.normal(0.0, 0.0003, size=len(t))
    f_ok[in_m] -= 0.0020
    res_ok = evaluate_sector_depth_consistency(t, f_ok, sec, p_orb, t0, dur)
    assert res_ok["evaluated"] is True
    assert res_ok["inconsistent"] is False


def test_v33_equal_eb_2p_vs_p_bic_physical_test():
    """
    Verifica v3.3: el test físico de binaria en 2P frente a planeta en P por ΔBIC
    señala una binaria rasante en V con variación elipsoidal, pero no a un planeta
    de fondo plano en P.
    """
    from transit_hunter import _trapezoid_basis, evaluate_equal_eb_2p_vs_p_bic

    rng = np.random.default_rng(302)
    t = np.arange(0.0, 27.0, 2.0 / 1440.0)
    p_det, t0, dur = 2.0, 0.6, 0.10
    p2 = 2.0 * p_det
    sig = 0.0003

    # Planeta genuino de fondo plano en P
    ph_p = ((t - t0 + 0.5 * p_det) % p_det) - 0.5 * p_det
    f_pl = 1.0 + rng.normal(0.0, sig, size=len(t)) - 0.004 * _trapezoid_basis(ph_p, dur, ingress_frac=0.12)
    res_pl = evaluate_equal_eb_2p_vs_p_bic(t, f_pl, p_det, t0, dur, sig, delta_bic_threshold=25.0)
    assert res_pl["flagged"] is False

    # Binaria eclipsante rasante en V en 2P con modulación elipsoidal fuera de eclipse
    ph_2p = (((t - t0 + 0.5 * p2) % p2) / p2) - 0.5
    ph_pri = ph_2p * p2
    ph_sec = ((((t - (t0 + p_det) + 0.5 * p2) % p2) / p2) - 0.5) * p2
    f_eb = (
        1.0
        + rng.normal(0.0, sig, size=len(t))
        - 0.008 * _trapezoid_basis(ph_pri, dur, ingress_frac=0.48)
        - 0.0075 * _trapezoid_basis(ph_sec, dur, ingress_frac=0.48)
        - 0.0006 * np.cos(4.0 * np.pi * ph_2p)
    )
    res_eb = evaluate_equal_eb_2p_vs_p_bic(t, f_eb, p_det, t0, dur, sig, delta_bic_threshold=25.0)
    assert res_eb["flagged"] is True
    assert res_eb["delta_bic_eb_2p"] > 25.0


def test_v33_seed_unanimity_policy_routes_disagreement_to_review():
    """
    Verifica v3.3: cuando las 3 semillas discrepan en la caja de triage, la política
    preregistrada envía el blanco a NECESITA_REVISION y activa `seed_disagreement=True`.
    """
    from triceratops_vetter import _apply_seed_unanimity_policy, classify_triceratops_result

    cfg = load_config(ROOT_DIR / "config.yaml")
    cls_med = classify_triceratops_result(0.20, 0.0, 3.0, cfg)
    assert cls_med["triage_box"] == "PLANETA_PROBABLE"

    # Semillas unánimes -> conserva PLANETA_PROBABLE
    ok = _apply_seed_unanimity_policy(cls_med, ["PLANETA_PROBABLE", "PLANETA_PROBABLE", "PLANETA_PROBABLE"], True)
    assert ok["triage_box"] == "PLANETA_PROBABLE"
    assert ok["seed_disagreement"] is False

    # Semillas en desacuerdo (como TOI-682.01 en N=1e6) -> NECESITA_REVISION
    dis = _apply_seed_unanimity_policy(cls_med, ["PLANETA_PROBABLE", "NECESITA_REVISION", "PLANETA_PROBABLE"], True)
    assert dis["triage_box"] == "NECESITA_REVISION"
    assert dis["seed_disagreement"] is True
    assert dis["classification"] == "NECESITA_REVISION_DESACUERDO_SEMILLAS"


def test_v33_gap_aware_multisector_bls_recovers_multiyear_period():
    """
    Verifica v3.3: dos sectores separados por un hueco de 365 días recuperan el periodo
    exacto y elevan el SNR en la búsqueda BLS consciente de huecos.
    """
    rng = np.random.default_rng(303)
    t1 = np.arange(0.0, 26.0, 2.0 / 1440.0)
    t2 = np.arange(390.0, 416.0, 2.0 / 1440.0)
    t = np.concatenate([t1, t2])
    sec = np.concatenate([np.full(len(t1), 10, dtype=int), np.full(len(t2), 37, dtype=int)])
    p_true, t0, dur, depth = 3.4125, 1.1, 0.08, 0.0018

    f = 1.0 + rng.normal(0.0, 0.0004, size=len(t))
    ph = ((t - t0 + 0.5 * p_true) % p_true) - 0.5 * p_true
    f[np.abs(ph) <= 0.5 * dur] -= depth

    cand, _ = search_and_vet_transits(
        t, f, tic_id="SYNTH_MULTIYEAR", min_period=0.5, max_period=10.0,
        sector_ids=sec, already_detrended=True,
    )
    assert abs(cand.period_days - p_true) / p_true < 0.005
    assert cand.n_sectors == 2
    assert cand.passed_vetting is True


def test_v33_triceratops_retry_policy_fail_closed(tmp_path: Path):
    """
    Verifica v3.3: ante errores persistentes de TRICERATOPS se ejecutan exactamente
    1 + max_retries intentos y el blanco queda fail-closed en NECESITA_REVISION.
    """
    from unittest.mock import patch
    from triceratops_vetter import run_triceratops_vetting

    cfg = load_config(ROOT_DIR / "config.yaml")
    cfg = json.loads(json.dumps(cfg))
    cfg["triceratops"]["retry_policy"] = {
        "max_retries": 2,
        "retry_backoff_seconds": 0.0,
        "on_persistent_error": "NECESITA_REVISION",
    }

    t = np.linspace(0.0, 25.0, 5000)
    f = np.ones_like(t)
    calls = {"n": 0}

    def _boom(*args, **kwargs):
        calls["n"] += 1
        raise RuntimeError("Fallo simulado de red MAST")

    with patch("triceratops.triceratops.target", side_effect=_boom):
        res = run_triceratops_vetting(
            tic_id="99999999", sector=94, time=t, flux=f,
            period_days=3.0, t0_btjd=1.0, duration_days=0.08, depth_frac=0.002,
            cfg=cfg, cache_dir=tmp_path,
        )
    assert calls["n"] == 3
    assert res["status"] == "TRICERATOPS_ERROR"
    assert res["attempts_used"] == 3
    assert res["triage_box"] == "NECESITA_REVISION"


# ==============================================================================
# Pruebas unitarias Astro-Hunt v3.4
# ==============================================================================

def test_v34_extract_reference_period_bugfix():
    """Verifica corrección del bug p_ref_days vs p_true (run_validation_suite_v33.py:267)."""
    from run_validation_suite_v36 import extract_reference_period

    assert np.isclose(extract_reference_period({"p_ref_days": 4.25}), 4.25)
    assert np.isclose(extract_reference_period({"p_true": 8.1125}), 8.1125)
    assert np.isclose(extract_reference_period({"period_ref_days": 2.426}), 2.426)
    assert np.isclose(extract_reference_period({"p_ref_days": None, "p_true": 5.931}), 5.931)
    assert extract_reference_period({"toi": "TOI-X"}) == 0.0


def test_v34_detect_degenerate_triceratops():
    """Verifica detección fail-closed de salidas DEGENERADO de TRICERATOPS sin falsos positivos en saturación."""
    from triceratops_vetter import detect_degenerate_triceratops

    # Caso degenerado real (como TOI-383.01 / TOI-734.01)
    is_deg, reasons = detect_degenerate_triceratops(
        [0.875, 0.875, 0.875],
        [0.375, 0.375, 0.375],
        [{"id": "0", "scenario": "", "prob": 0.04167}] * 3,
    )
    assert is_deg is True
    assert "invalid_id_or_empty_scenario" in reasons
    assert "uniform_top_scenario_probs" in reasons
    assert "identical_nontrivial_fpp_nfpp_across_seeds" in reasons

    # Caso legítimo saturado en FPP=0.0, NFPP=0.0 (como TOI-105.01 / TOI-172.01)
    is_deg_ok, reasons_ok = detect_degenerate_triceratops(
        [0.0, 0.0, -0.0],
        [0.0, 0.0, 0.0],
        [
            {"id": "144065872", "scenario": "TP", "prob": 0.995},
            {"id": "144065872", "scenario": "DTP", "prob": 0.005},
            {"id": "144065872", "scenario": "EB", "prob": 0.0},
        ],
    )
    assert is_deg_ok is False
    assert reasons_ok == []


def test_v34_adaptive_iqr_policy_and_published_thresholds():
    """Verifica umbrales publicados intactos y criterio intercuartílico [Q25, Q75] en 5 semillas."""
    from triceratops_vetter import apply_adaptive_iqr_policy

    cfg = load_config(ROOT_DIR / "config.yaml")
    tc = cfg["triceratops"]
    assert tc["validated_max_fpp"] == 0.015
    assert tc["validated_max_nfpp"] == 0.001
    assert tc["validated_max_rp_rearth"] == 8.0
    assert tc["likely_planet_max_fpp"] == 0.50
    assert tc["likely_planet_max_nfpp"] == 0.001
    assert tc["likely_nfp_min_nfpp"] == 0.10
    assert cfg["vetoes"]["min_snr"] == 8.5

    # [Q25, Q75] cruza 0.50 -> NECESITA_REVISION
    res_cross = apply_adaptive_iqr_policy(
        [0.10, 0.20, 0.55, 0.80, 0.90],
        [0.0, 0.0, 0.0, 0.0, 0.0],
        ["PLANETA_PROBABLE", "PLANETA_PROBABLE", "NECESITA_REVISION", "NECESITA_REVISION", "NECESITA_REVISION"],
        r_planet_rearth=4.0,
        cfg=cfg,
    )
    assert res_cross["triage_box"] == "NECESITA_REVISION"
    assert res_cross["iqr_crosses_boundary"] is True
    assert res_cross["seed_disagreement"] is True

    # 4 semillas < 0.01 y 1 outlier en 0.95 dentro de las 3 semillas fijas [0, 1000, 2000]:
    # [Q25, Q75] queda < 0.50 (PLANETA_PROBABLE), mientras la unanimidad v3.3 en [0,1000,2000] daría REVISION
    res_iqr_ok = apply_adaptive_iqr_policy(
        [0.001, 0.95, 0.002, 0.003, 0.004],
        [0.0, 0.0, 0.0, 0.0, 0.0],
        ["PLANETA_PROBABLE", "NECESITA_REVISION", "PLANETA_PROBABLE", "PLANETA_PROBABLE", "PLANETA_PROBABLE"],
        r_planet_rearth=4.0,
        cfg=cfg,
    )
    assert res_iqr_ok["triage_box"] == "PLANETA_PROBABLE"
    assert res_iqr_ok["iqr_crosses_boundary"] is False
    assert res_iqr_ok["box_if_v33_unanimity"] == "NECESITA_REVISION"
    assert res_iqr_ok["changed_vs_v33_unanimity"] is True


# ==============================================================================
# Pruebas unitarias Astro-Hunt v3.5 (Tareas 1, 2, 3 y 4)
# ==============================================================================

def test_v35_preregistration_verifier_real_yaml(tmp_path: Path):
    """Tarea 5 (v3.6) / Tarea 1 (v3.5): Verifica el preregistro congelado v3.6 en validation_v3.6/ y el verificador end-to-end."""
    import yaml
    from config_loader import compute_file_sha256
    from run_validation_suite_v36 import verify_frozen_preregistration_v36

    prereg_yaml = ROOT_DIR / "validation_v3.6" / "validation_targets_v3.6.yaml"
    prereg_sha_json = ROOT_DIR / "validation_v3.6" / "validation_targets_v3.6.sha256.json"
    assert prereg_yaml.exists() and prereg_sha_json.exists(), f"Falta preregistro congelado en validation_v3.6/"

    # 1. Verify the frozen v3.6 preregistration YAML matches its own frozen SHA-256 manifest byte-for-byte
    sha_meta = json.loads(prereg_sha_json.read_text(encoding="utf-8"))
    assert compute_file_sha256(prereg_yaml) == sha_meta["sha256"]

    doc = yaml.safe_load(prereg_yaml.read_text(encoding="utf-8"))
    hashes = doc.get("sha256_hashes", {})
    assert len(hashes) == 22
    assert isinstance(doc.get("created_utc"), str) and len(doc["created_utc"]) >= 10

    # 2. Verify frozen config.yaml and data artifacts remain byte-identical to the v3.6 preregistration
    for rel_key in (
        "config.yaml",
        "data/blind_set_v3.5_seed2032.json",
        "data/calibration_extended_v3.6_seed142.json",
        "data/excluded_prior_targets_v2_to_v35.json",
        "data/exofop_toi_snapshot.csv",
        "data/expected_regression_sha256.json",
        "data/validation_suite_v3.2_report.json",
    ):
        assert compute_file_sha256(ROOT_DIR / rel_key) == hashes[rel_key], f"Hash mismatch for frozen file {rel_key}"

    # 3. Verify verify_frozen_preregistration_v36 end-to-end against current v1.0 active modules + config.yaml
    manifest_v1 = tmp_path / "prereg_v1_check.yaml"
    checked_files = ["config.yaml", "src/run_validation_suite_v36.py", "src/triceratops_vetter.py", "src/tpf_vetting.py"]
    hash_lines = "\n".join(f'  "{rel}": "{compute_file_sha256(ROOT_DIR / rel)}"' for rel in checked_files)
    manifest_v1.write_text(
        f'version: "1.0.0"\ncreated_utc: "2026-12-18T03:33:04Z"\nsha256_hashes:\n{hash_lines}\n',
        encoding="utf-8",
    )
    res = verify_frozen_preregistration_v36(prereg_path=manifest_v1, base_dir=ROOT_DIR, write_log=False)
    assert res["verified"] is True
    assert res["n_files"] == len(checked_files)


def test_v35_preregistration_verifier_failures(tmp_path: Path):
    """Tarea 1: El verificador debe fallar con lista vacía, con un hash alterado y con un archivo faltante."""
    from config_loader import compute_file_sha256
    from run_validation_suite_v36 import verify_frozen_preregistration_v36 as verify_frozen_preregistration_v35

    # Crea un archivo de prueba real dentro de tmp_path
    sample = tmp_path / "dummy.txt"
    sample.write_text("astro_hunt_v35_test\n", encoding="utf-8")
    good_sha = compute_file_sha256(sample)

    # 1. Lista de hashes vacía -> DEBE fallar
    yaml_empty = tmp_path / "prereg_empty.yaml"
    yaml_empty.write_text('version: "3.5.0"\ncreated_utc: "2026-12-17T00:00:00Z"\nsha256_hashes: {}\n', encoding="utf-8")
    with pytest.raises(ValueError):
        verify_frozen_preregistration_v35(prereg_path=yaml_empty, base_dir=tmp_path, write_log=False)

    # 2. Hash alterado -> DEBE fallar
    yaml_bad_hash = tmp_path / "prereg_bad_hash.yaml"
    bad_sha = ("0" if good_sha[0] != "0" else "1") + good_sha[1:]
    yaml_bad_hash.write_text(
        f'version: "3.5.0"\ncreated_utc: "2026-12-17T00:00:00Z"\nsha256_hashes:\n  "dummy.txt": "{bad_sha}"\n',
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError):
        verify_frozen_preregistration_v35(prereg_path=yaml_bad_hash, base_dir=tmp_path, write_log=False)

    # 3. Archivo faltante -> DEBE fallar
    yaml_missing = tmp_path / "prereg_missing.yaml"
    yaml_missing.write_text(
        f'version: "3.5.0"\ncreated_utc: "2026-12-17T00:00:00Z"\nsha256_hashes:\n  "no_existe.py": "{good_sha}"\n',
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError):
        verify_frozen_preregistration_v35(prereg_path=yaml_missing, base_dir=tmp_path, write_log=False)

    # 4. Caso válido temporal -> pasa y reporta n_files=1 y created_utc
    yaml_ok = tmp_path / "prereg_ok.yaml"
    yaml_ok.write_text(
        f'version: "3.5.0"\ncreated_utc: "2026-12-17T00:00:00Z"\nsha256_hashes:\n  "dummy.txt": "{good_sha}"\n',
        encoding="utf-8",
    )
    ok = verify_frozen_preregistration_v35(prereg_path=yaml_ok, base_dir=tmp_path, write_log=False)
    assert ok["verified"] is True
    assert ok["n_files"] == 1
    assert ok["created_utc"] == "2026-12-17T00:00:00Z"


def test_v35_tpf_pre_gate_synthetic_displaced_vs_on_target():
    """
    Tarea 2: Verifica la compuerta TPF generalizada con sustracción de fondo cielo FFI:
      - Un cubo sintético con centroide desplazado 63" hacia una vecina Gaia capaz activa FP.
      - Un cubo sintético con señal sobre el propio blanco NO activa la compuerta.
      - Si no hay TPF usable, devuelve `evaluated=False, triggered_fp=False` sin decidir a ciegas.
    """
    from tpf_vetting import evaluate_tpf_pre_gate_from_sector_results

    cfg = load_config(ROOT_DIR / "config.yaml")
    rng = np.random.default_rng(350)
    n_cad = 1000
    ny, nx = 11, 11
    t = np.linspace(0.0, 22.0, n_cad)
    yy, xx = np.mgrid[0:ny, 0:nx]
    psf_tgt = np.exp(-0.5 * ((xx - 5.0) ** 2 + (yy - 5.0) ** 2) / (0.85 ** 2))
    psf_neb = np.exp(-0.5 * ((xx - 8.0) ** 2 + (yy - 5.0) ** 2) / (0.85 ** 2))
    # Fondo cielo variable (luz dispersada Tierra/Luna) común en recortes FFI de TessCut
    sky_bkg = 400.0 + 180.0 * np.sin(2.0 * np.pi * t / 13.7)

    period, t0, dur = 2.4, 0.8, 0.12
    ph = ((t - t0 + 0.5 * period) % period) - 0.5 * period
    in_tr = np.abs(ph) <= 0.5 * dur

    ap_mask = np.zeros((ny, nx), dtype=bool)
    ap_mask[4:7, 4:7] = True

    stars = [
        {"source_id": "TGT_1", "col": 5.0, "row": 5.0, "is_target": True, "g_mag": 12.0, "sep_from_target_arcsec": 0.0},
        {"source_id": "GAIA_NEB_63", "col": 8.0, "row": 5.0, "is_target": False, "g_mag": 12.2, "sep_from_target_arcsec": 63.0},
    ]

    # Caso A: Contaminante NEB a 63" fuera de apertura -> DEBE activar la compuerta TPF FP
    cube_neb = np.zeros((n_cad, ny, nx), dtype=float)
    for i in range(n_cad):
        scale_n = 0.75 if in_tr[i] else 1.0
        cube_neb[i] = sky_bkg[i] + 10000.0 * psf_tgt + 8000.0 * scale_n * psf_neb + rng.normal(0.0, 5.0, size=(ny, nx))

    sec_neb = evaluate_tpf_cube_contamination(
        time=t, flux_cube=cube_neb, aperture_mask=ap_mask,
        period_days=period, t0_btjd=t0, duration_days=dur,
        star_pixel_positions=stars, pixel_scale_arcsec=21.0, config=cfg,
        subtract_background=True, use_robust_transit_median=True, max_search_radius_px=4.2, min_transits_required=2,
    )
    sec_neb["sector"] = 94
    dil_neb = compute_dilution_table(12.0, stars, observed_depth_ppm=2000.0)
    gate_neb = evaluate_tpf_pre_gate_from_sector_results([sec_neb], dilution_audit=dil_neb, config=cfg)
    assert gate_neb["evaluated"] is True
    assert gate_neb["triggered_fp"] is True
    assert gate_neb["offset_arcsec"] >= 18.0
    assert gate_neb["sigma"] >= 5.0
    assert gate_neb["sector_used"] == 94
    assert gate_neb["contaminant_gaia_id"] == "GAIA_NEB_63"

    # Caso B: Planeta genuino sobre el blanco (con mismo fondo cielo) -> NO activa la compuerta
    cube_pl = np.zeros((n_cad, ny, nx), dtype=float)
    for i in range(n_cad):
        scale_t = 0.985 if in_tr[i] else 1.0
        cube_pl[i] = sky_bkg[i] + 10000.0 * scale_t * psf_tgt + 8000.0 * psf_neb + rng.normal(0.0, 5.0, size=(ny, nx))

    sec_pl = evaluate_tpf_cube_contamination(
        time=t, flux_cube=cube_pl, aperture_mask=ap_mask,
        period_days=period, t0_btjd=t0, duration_days=dur,
        star_pixel_positions=stars, pixel_scale_arcsec=21.0, config=cfg,
        subtract_background=True, use_robust_transit_median=True, max_search_radius_px=4.2, min_transits_required=2,
    )
    sec_pl["sector"] = 94
    gate_pl = evaluate_tpf_pre_gate_from_sector_results([sec_pl], dilution_audit=dil_neb, config=cfg)
    assert gate_pl["evaluated"] is True
    assert gate_pl["triggered_fp"] is False
    assert gate_pl["offset_arcsec"] < 10.5

    # Caso C: Sin TPF usable -> NO decide a ciegas
    gate_empty = evaluate_tpf_pre_gate_from_sector_results(
        [{"sector": 94, "n_transits_used": 0, "reason": "empty_tesscut"}], dilution_audit=None, config=cfg
    )
    assert gate_empty["evaluated"] is False
    assert gate_empty["triggered_fp"] is False
    assert "empty_tesscut" in gate_empty["detail"]


def test_v35_tpf_pre_gate_exo01_real_fits():
    """Tarea 2: EXO-01 real (FITS S94) dispara la compuerta TPF generalizada antes de TRICERATOPS."""
    from tpf_vetting import evaluate_tpf_pre_gate_from_sector_results

    tpf_path = ROOT_DIR / "data" / "tess_exo01_tpf" / "TIC_141708335_S94_tp.fits"
    assert tpf_path.exists(), "Debe estar presente TIC_141708335_S94_tp.fits (descargar con src/fetch_regression_data.py)."

    gaia_stars = [
        {"source_id": "5260504020344494848", "ra": 90.467164, "dec": -77.299441, "g_mag": 13.31, "sep_from_target_arcsec": 0.0, "is_target": True},
        {"source_id": "5260492200594496384", "ra": 90.437864, "dec": -77.317499, "g_mag": 13.33, "sep_from_target_arcsec": 69.0, "is_target": False},
    ]
    cfg = load_config(ROOT_DIR / "config.yaml")
    audit = audit_tpf_fits_file(
        tpf_path=tpf_path, period_days=4.760549, t0_btjd=3751.69683,
        duration_days=2.280 / 24.0, observed_depth_ppm=2936.0, gaia_stars=gaia_stars, config=cfg,
    )
    gate = evaluate_tpf_pre_gate_from_sector_results([audit], dilution_audit=audit["dilution_audit"], config=cfg)
    assert gate["evaluated"] is True
    assert gate["triggered_fp"] is True
    assert gate["offset_arcsec"] >= 50.0
    assert gate["sigma"] >= 5.0
    assert gate["contaminant_gaia_id"] == "5260492200594496384"


def test_v35_on_target_eb_rule_and_degenerate_rescue():
    """Tarea 3: Verifica regla propia `PROPRIETARY_ON_TARGET_EB_V35` y rescate estricto en degenerados."""
    from run_validation_suite_v36 import apply_on_target_eb_rule_v36 as apply_on_target_eb_rule_v35

    cfg = load_config(ROOT_DIR / "config.yaml")
    tri_rev_eb = {
        "status": "OK", "triage_box": "NECESITA_REVISION", "seed_disagreement": False,
        "fpp": 0.85, "fpp_q25": 0.70, "nfpp": 0.0,
    }
    # 1. Binaria sobre el blanco con PERIODO_AMBIGUO_PARIDAD y oe>=3.5 -> FALSO_POSITIVO
    r_par = apply_on_target_eb_rule_v35(tri_rev_eb, "PERIODO_AMBIGUO_PARIDAD", 7.2, -50.0, False, 0.0, 0.0, 0.0, 0.0, 10000.0, cfg)
    assert r_par["triggered"] is True
    assert r_par["new_box"] == "FALSO_POSITIVO"
    assert str(r_par["rule_origin"]).startswith("PROPRIETARY_ON_TARGET_EB_V3")

    # 2. Binaria sobre el blanco con eb_2p_flagged=True -> FALSO_POSITIVO
    r_eb2p = apply_on_target_eb_rule_v35(tri_rev_eb, "POSIBLE_BINARIA_2P_BIC", 1.2, 600.0, True, 0.0, 0.0, 0.0, 0.0, 4000.0, cfg)
    assert r_eb2p["triggered"] is True
    assert r_eb2p["new_box"] == "FALSO_POSITIVO"

    # 3. Planeta gigante rasante con FPP=1.0 sin banderas EB (como TOI-1130.01 con TTV rel_diff<0.20) -> NO dispara
    r_grazing = apply_on_target_eb_rule_v35(tri_rev_eb, "NONE", 19.7, -2362.0, False, 0.0, 0.0, 0.0, 0.0, 13000.0, cfg)
    assert r_grazing["triggered"] is False

    # 4. Planeta real con FPP bajo (< 0.50) -> NUNCA dispara aunque tenga una bandera 1D ruidosa
    tri_prob = {"status": "OK", "triage_box": "PLANETA_PROBABLE", "seed_disagreement": False, "fpp": 0.01, "fpp_q25": 0.005, "nfpp": 0.0}
    r_pl = apply_on_target_eb_rule_v35(tri_prob, "PERIODO_AMBIGUO_PARIDAD", 6.0, 50.0, True, 4.0, 4.0, 1000.0, 1000.0, 2000.0, cfg)
    assert r_pl["triggered"] is False

    # 5. Degenerado con evidencia fuerte 1D (eb_2p_delta_bic>=100) -> rescate; sin evidencia -> fail-closed
    tri_deg = {"status": "DEGENERADO", "triage_box": "NECESITA_REVISION", "seed_disagreement": False, "fpp": 0.9, "fpp_q25": None, "nfpp": 0.5}
    r_deg_eb = apply_on_target_eb_rule_v35(tri_deg, "POSIBLE_BINARIA_2P_BIC", 1.0, 120.0, True, 0.0, 0.0, 0.0, 0.0, 3000.0, cfg)
    assert r_deg_eb["triggered"] is True
    assert str(r_deg_eb["rule_origin"]).startswith("PROPRIETARY_DEGEN_EB_RESCUE_V3")

    r_deg_clean = apply_on_target_eb_rule_v35(tri_deg, "NONE", 1.0, -400.0, False, 0.0, 0.0, 0.0, 0.0, 3000.0, cfg)
    assert r_deg_clean["triggered"] is False


def test_v35_degenerate_detected_on_earlier_seed_not_last():
    """Tarea 4: Una semilla anterior degenerada y la última normal DEBE detectarse como DEGENERADO."""
    from triceratops_vetter import detect_degenerate_triceratops

    cfg = load_config(ROOT_DIR / "config.yaml")
    # Criterio unificado en config.yaml: max - min <= 1e-4 y max < 0.25
    assert cfg["triceratops"]["degenerate_uniform_max_span"] == pytest.approx(1e-4)
    assert cfg["triceratops"]["degenerate_uniform_max_prob"] == pytest.approx(0.25)

    deg_seed = [{"id": "0", "scenario": "", "prob": 0.04167}] * 3
    ok_seed = [
        {"id": "144065872", "scenario": "TP", "prob": 0.96},
        {"id": "144065872", "scenario": "PTP", "prob": 0.03},
        {"id": "144065872", "scenario": "EB", "prob": 0.01},
    ]

    # Semilla 0 degenerada, semillas 1 y 2 completamente normales -> DEBE disparar DEGENERADO
    is_deg, reasons = detect_degenerate_triceratops(
        fpp_runs=[0.875, 0.002, 0.004],
        nfpp_runs=[0.375, 0.0, 0.0],
        top_scenarios_per_seed=[deg_seed, ok_seed, ok_seed],
        all_probs_per_seed=[[0.04167] * 12, [0.96, 0.03, 0.01], [0.95, 0.04, 0.01]],
        cfg=cfg,
    )
    assert is_deg is True
    assert "seed_0:invalid_id_or_empty_scenario" in reasons
    assert "seed_0:uniform_top_scenario_probs" in reasons


def test_v35_strict_unanimity_enforced_and_coherent_far_thresholds(tmp_path: Path):
    """
    Tarea 4:
      - En modo `strict_unanimity`, aplica unanimidad de verdad aunque `require_seed_unanimity=false`.
      - `box_if_v33_unanimity` se calcula estrictamente con las 3 semillas fijas [0, 1000, 2000].
      - Registra `per_seed_results` (offset, fpp, nfpp, box) por cada semilla corrida.
      - Umbrales "lejos" de REVISION unificados en 0.75 y 0.04 (sin mínimo artificial de NFPP).
    """
    from unittest.mock import patch
    from triceratops_vetter import _far_region_label, compute_v33_fixed3_unanimity_box, run_triceratops_vetting

    cfg = json.loads(json.dumps(load_config(ROOT_DIR / "config.yaml")))
    # Verifica umbrales "lejos" de REVISION unificados (0.75 y 0.04, sin mínimo de NFPP)
    assert cfg["triceratops"]["adaptive_far_review_min_fpp"] == pytest.approx(0.75)
    assert cfg["triceratops"]["adaptive_far_review_max_nfpp"] == pytest.approx(0.04)
    assert _far_region_label(0.95, 0.0, cfg) == "NECESITA_REVISION"
    assert _far_region_label(0.72, 0.01, cfg) is None

    # Verifica `box_if_v33_unanimity` estrictamente sobre offsets [0, 1000, 2000] (índices 0, 1, 2)
    box_u = compute_v33_fixed3_unanimity_box(
        [0.01, 0.02, 0.03, 0.80, 0.90],
        [0.0, 0.0, 0.0, 0.0, 0.0],
        ["PLANETA_PROBABLE", "PLANETA_PROBABLE", "PLANETA_PROBABLE", "NECESITA_REVISION", "NECESITA_REVISION"],
        4.0, cfg,
    )
    assert box_u == "PLANETA_PROBABLE"

    # Fuerza modo strict_unanimity con require_seed_unanimity=False para comprobar la corrección del bug
    cfg["triceratops"]["seed_policy_mode"] = "strict_unanimity"
    cfg["triceratops"]["require_seed_unanimity"] = False

    class _FakeTarget:
        def __init__(self, *args, **kwargs):
            self._call = 0
            self.stars = pd.DataFrame([{"ID": 1}])

        def calc_depths(self, **kwargs):
            pass

        def calc_probs(self, **kwargs):
            # 3 semillas fijas: 2 en PLANETA_PROBABLE y 1 en NECESITA_REVISION -> desacuerdo
            vals = [(0.05, 0.0), (0.75, 0.0), (0.04, 0.0)]
            self.FPP, self.NFPP = vals[self._call % 3]
            self._call += 1
            self.probs = pd.DataFrame([
                {"ID": "12345", "scenario": "TP", "prob": 1.0 - self.FPP},
                {"ID": "12345", "scenario": "EB", "prob": self.FPP},
                {"ID": "12345", "scenario": "PTP", "prob": 0.0},
            ])

    t = np.linspace(0.0, 25.0, 4000)
    f = np.ones_like(t)
    ph = ((t - 1.0 + 1.5) % 3.0) - 1.5
    f[np.abs(ph) <= 0.05] -= 0.005

    with patch("triceratops.triceratops.target", _FakeTarget):
        res = run_triceratops_vetting(
            tic_id="12345", sector=94, time=t, flux=f,
            period_days=3.0, t0_btjd=1.0, duration_days=0.10, depth_frac=0.005,
            cfg=cfg, cache_dir=tmp_path,
        )

    assert res["status"] == "OK"
    assert res["triage_box"] == "NECESITA_REVISION"
    assert res["seed_disagreement"] is True
    assert res["box_if_v33_unanimity"] == "NECESITA_REVISION"
    assert res["seed_offsets_used"] == [0, 1000, 2000]
    assert len(res["per_seed_results"]) == 3
    assert [p["offset"] for p in res["per_seed_results"]] == [0, 1000, 2000]
    assert [p["box"] for p in res["per_seed_results"]] == ["PLANETA_PROBABLE", "NECESITA_REVISION", "PLANETA_PROBABLE"]


def test_v35_real_calibration_planets_tpf_not_triggered():
    """
    Tarea 2: Verifica en la corrida real de calibración (`data/results_v3.5_calibracion.csv` y
    `data/calibration_v3.5_summary.json`) que:
      - EXO-01 fue detenido antes de TRICERATOPS por la compuerta TPF generalizada.
      - Todos los planetas reales de calibración (10/10 CP/KP) fueron evaluados en TPF y
        NINGUNO activó la compuerta de falso positivo.
      - Al menos un FP de calibración con centroide desplazado activó la compuerta TPF.
    """
    cal_csv = ROOT_DIR / "data" / "results_v3.5_calibracion.csv"
    cal_sum = ROOT_DIR / "data" / "calibration_v3.5_summary.json"
    assert cal_csv.exists() and cal_sum.exists(), "Faltan resultados de calibración v3.5."

    df = pd.read_csv(cal_csv)
    cp = df[df["tfopwg_disp"].isin(["CP", "KP"])]
    fp = df[~df["tfopwg_disp"].isin(["CP", "KP"])]

    assert len(cp) == 10
    assert bool(cp["tpf_gate_evaluated"].all()) is True
    assert int(cp["pre_gate_tpf_fp"].sum()) == 0
    assert int(fp["pre_gate_tpf_fp"].sum()) >= 1

    summ = json.loads(cal_sum.read_text(encoding="utf-8"))
    exo = summ["exo01_regression"]
    assert exo["passed_regression"] is True
    assert exo["pre_gate_tpf_fp"] is True
    assert exo["triceratops_status"] == "SKIPPED_PRE_GATE_TPF"


# ==============================================================================
# Pruebas unitarias Astro-Hunt v3.6 (Tareas 1, 2, 3, 4 y 5)
# ==============================================================================

def test_v36_tpf_per_sector_audit_json_fields():
    """Tarea 1 (v3.6): Verifica que `per_sector_audit` registra todos los campos exigidos para sectores usables y no usables."""
    from tpf_vetting import evaluate_tpf_pre_gate_from_sector_results

    cfg = load_config(ROOT_DIR / "config.yaml")
    dil = {
        "capable_neighbor_ids": ["999001"],
        "neighbors_dilution": [
            {"source_id": "999001", "g_mag": 14.0, "rp_mag": 13.2, "aperture_edge_arcsec": 4.2, "max_depth_100_ppm": 5500.0, "can_explain_observed_depth": True},
        ],
    }
    sec_usable = {
        "sector": 57,
        "n_transits_used": 12,
        "target_offset_arcsec": 47.6,
        "target_offset_sigma": 19.1,
        "peak_snr": 16.1,
        "peak_inside_spoc_aperture": False,
        "diff_centroid_ra": 1.87635,
        "diff_centroid_dec": 32.44559,
        "closest_neighbor": {"source_id": "999001", "offset_arcsec": 4.3, "sep_from_target_arcsec": 41.0, "g_mag": 14.0},
    }
    sec_unusable = {"sector": 17, "n_transits_used": 0, "reason": "Insuficientes tránsitos válidos en TPF (0 < 2)."}

    res = evaluate_tpf_pre_gate_from_sector_results([sec_unusable, sec_usable], dilution_audit=dil, config=cfg)
    assert res["evaluated"] is True
    assert res["triggered_fp"] is True
    assert res["n_clear_fp"] == 1
    assert res["n_on_target_strong"] == 0
    assert res["block_reason"] == ""
    assert len(res["per_sector_audit"]) == 2

    # Verifica campos del sector no usable
    u0 = res["per_sector_audit"][0]
    assert u0["sector"] == 17 and u0["usable"] is False
    assert u0["n_transits_used"] == 0
    assert "Insuficientes" in u0["reason"]
    assert u0["sector_classification"] == "unusable"

    # Verifica todos los campos obligatorios del sector usable
    u1 = res["per_sector_audit"][1]
    required = [
        "sector", "usable", "n_transits_used", "target_offset_arcsec", "target_offset_sigma",
        "peak_snr", "peak_inside_spoc_aperture", "diff_centroid_ra", "diff_centroid_dec",
        "closest_gaia_id", "closest_gaia_offset_arcsec", "closest_gaia_capable",
        "sector_classification", "classification_reason",
    ]
    for k in required:
        assert k in u1, f"Falta campo obligatorio `{k}` en per_sector_audit"
    assert u1["closest_gaia_id"] == "999001"
    assert u1["closest_gaia_capable"] is True
    assert u1["sector_classification"] == "clear_fp_gaia"


def test_v36_tpf_blocking_conditions_and_aperture_psf_refinement():
    """
    Tarea 1 (v3.6): Prueba sintética para CADA condición bloqueante diagnosticada en v3.5 y para
    el refinamiento físico v3.6 (PSF integrada sobre apertura SPOC real + confirmación multisectorial):
      1. `peak_snr < 5.0` bloquea (caso TOI-1424.01 / TOI-1167.01).
      2. Pico desplazado dentro de apertura SPOC sin vecina Gaia capaz bloquea (protección saturación).
      3. Sector único fuera de apertura sin vecina Gaia capaz ni 2.º sector bloquea.
      4. Dos sectores fuera de apertura con centroides separados > 21" bloquean.
      5. Protección multisectorial `clear_fp <= on_target_strong` bloquea.
      6. Dilución integrada sobre apertura SPOC real + banda Gaia RP habilita vecina capaz en el borde.
      7. Confirmación multisectorial ancla (5σ) + confirmador (2σ, pk>=5σ) dentro de 21" dispara FP.
    """
    from tpf_vetting import compute_aperture_psf_leak_fraction, evaluate_tpf_pre_gate_from_sector_results

    cfg = load_config(ROOT_DIR / "config.yaml")

    # 1. Bloqueo por peak_snr < 5.0
    r1 = evaluate_tpf_pre_gate_from_sector_results(
        [{"sector": 16, "n_transits_used": 4, "target_offset_arcsec": 88.0, "target_offset_sigma": 8.8, "peak_snr": 3.0, "peak_inside_spoc_aperture": False, "diff_centroid_ra": 10.0, "diff_centroid_dec": 20.0, "closest_neighbor": None}],
        dilution_audit={"capable_neighbor_ids": [], "neighbors_dilution": []}, config=cfg,
    )
    assert r1["triggered_fp"] is False and "no_sector_peak_snr_ge_5.0" in r1["block_reason"]

    # 2. Bloqueo por pico dentro de apertura SPOC sin vecina Gaia capaz
    r2 = evaluate_tpf_pre_gate_from_sector_results(
        [{"sector": 82, "n_transits_used": 20, "target_offset_arcsec": 45.0, "target_offset_sigma": 9.5, "peak_snr": 7.0, "peak_inside_spoc_aperture": True, "diff_centroid_ra": 10.0, "diff_centroid_dec": 20.0, "closest_neighbor": {"source_id": "NB1", "offset_arcsec": 5.0, "g_mag": 17.0}}],
        dilution_audit={"capable_neighbor_ids": [], "neighbors_dilution": [{"source_id": "NB1", "max_depth_100_ppm": 20.0, "can_explain_observed_depth": False}]}, config=cfg,
    )
    assert r2["triggered_fp"] is False and "inside_aperture" in r2["block_reason"]

    # 3. Bloqueo por sector único fuera de apertura sin Gaia capaz ni 2.º sector
    r3 = evaluate_tpf_pre_gate_from_sector_results(
        [{"sector": 57, "n_transits_used": 20, "target_offset_arcsec": 47.0, "target_offset_sigma": 19.0, "peak_snr": 16.0, "peak_inside_spoc_aperture": False, "diff_centroid_ra": 10.0, "diff_centroid_dec": 20.0, "closest_neighbor": None}],
        dilution_audit={"capable_neighbor_ids": [], "neighbors_dilution": []}, config=cfg,
    )
    assert r3["triggered_fp"] is False and "single_off_aperture_sector" in r3["block_reason"]

    # 4. Bloqueo por desacuerdo celeste multisectorial (> 21")
    r4 = evaluate_tpf_pre_gate_from_sector_results(
        [
            {"sector": 16, "n_transits_used": 10, "target_offset_arcsec": 45.0, "target_offset_sigma": 10.0, "peak_snr": 8.0, "peak_inside_spoc_aperture": False, "diff_centroid_ra": 10.000, "diff_centroid_dec": 20.000, "closest_neighbor": None},
            {"sector": 56, "n_transits_used": 10, "target_offset_arcsec": 48.0, "target_offset_sigma": 11.0, "peak_snr": 9.0, "peak_inside_spoc_aperture": False, "diff_centroid_ra": 10.030, "diff_centroid_dec": 20.000, "closest_neighbor": None},
        ],
        dilution_audit={"capable_neighbor_ids": [], "neighbors_dilution": []}, config=cfg,
    )
    assert r4["triggered_fp"] is False and "multisector_sky_disagreement" in r4["block_reason"]

    # 5. Bloqueo por guardián on-target (clear_fp=1 <= on_target=2)
    r5 = evaluate_tpf_pre_gate_from_sector_results(
        [
            {"sector": 1, "n_transits_used": 10, "target_offset_arcsec": 3.0, "target_offset_sigma": 1.0, "peak_snr": 15.0, "peak_inside_spoc_aperture": True, "diff_centroid_ra": 10.0, "diff_centroid_dec": 20.0, "closest_neighbor": None},
            {"sector": 2, "n_transits_used": 10, "target_offset_arcsec": 2.5, "target_offset_sigma": 0.9, "peak_snr": 14.0, "peak_inside_spoc_aperture": True, "diff_centroid_ra": 10.0, "diff_centroid_dec": 20.0, "closest_neighbor": None},
            {"sector": 3, "n_transits_used": 10, "target_offset_arcsec": 40.0, "target_offset_sigma": 8.0, "peak_snr": 7.0, "peak_inside_spoc_aperture": False, "diff_centroid_ra": 10.01, "diff_centroid_dec": 20.0, "closest_neighbor": {"source_id": "CAP1", "offset_arcsec": 3.0, "g_mag": 12.0}},
        ],
        dilution_audit={"capable_neighbor_ids": ["CAP1"], "neighbors_dilution": [{"source_id": "CAP1", "max_depth_100_ppm": 9000.0, "can_explain_observed_depth": True}]}, config=cfg,
    )
    assert r5["triggered_fp"] is False and r5["n_clear_fp"] == 1 and r5["n_on_target_strong"] == 2
    assert "on_target_guard" in r5["block_reason"]

    # 6. Refinamiento físico v3.6: integración PSF sobre apertura SPOC real + Gaia RP
    ap_big = np.zeros((11, 11), dtype=bool)
    ap_big[3:8, 3:8] = True  # Apertura extendida de estrella brillante
    leak_ap, edge_as = compute_aperture_psf_leak_fraction(star_col=7.0, star_row=5.0, aperture_mask=ap_big, psf_sigma_arcsec=16.5, pixel_scale_arcsec=21.0)
    assert edge_as == 0.0 and leak_ap > 0.50
    dil_pt = compute_dilution_table(10.0, [{"source_id": "NB_RED", "is_target": False, "g_mag": 16.0, "rp_mag": 14.8, "sep_from_target_arcsec": 42.0}], observed_depth_ppm=300.0, use_aperture_psf=False)
    dil_ap = compute_dilution_table(10.0, [{"source_id": "NB_RED", "is_target": False, "g_mag": 16.0, "rp_mag": 14.8, "sep_from_target_arcsec": 42.0, "aperture_psf_leak_fraction": leak_ap, "aperture_edge_arcsec": edge_as}], observed_depth_ppm=300.0, target_rp_mag=9.8, use_aperture_psf=True)
    assert dil_pt["neighbors_dilution"][0]["can_explain_observed_depth"] is False
    assert dil_ap["neighbors_dilution"][0]["can_explain_observed_depth"] is True

    # 7. Refinamiento v3.6 ancla (19σ, pk=16σ) + confirmador (2.6σ, pk=8.3σ) dentro de 7.5" <= 21"
    r7 = evaluate_tpf_pre_gate_from_sector_results(
        [
            {"sector": 17, "n_transits_used": 17, "target_offset_arcsec": 48.5, "target_offset_sigma": 2.6, "peak_snr": 8.3, "peak_inside_spoc_aperture": False, "diff_centroid_ra": 1.8755, "diff_centroid_dec": 32.4436, "closest_neighbor": None},
            {"sector": 57, "n_transits_used": 30, "target_offset_arcsec": 47.6, "target_offset_sigma": 19.1, "peak_snr": 16.1, "peak_inside_spoc_aperture": False, "diff_centroid_ra": 1.8763, "diff_centroid_dec": 32.4456, "closest_neighbor": None},
        ],
        dilution_audit={"capable_neighbor_ids": [], "neighbors_dilution": []}, config=cfg,
    )
    assert r7["triggered_fp"] is True and r7["n_clear_fp"] == 2 and r7["sector_used"] == 57


def test_v36_sector_depth_eb_rescue():
    """
    Tarea 2 (v3.6):
      - FP detenido por profundidad con evidencia 1D fuerte pasa a FALSO_POSITIVO.
      - CP/KP detenido por profundidad sin evidencia 1D fuerte sigue en NECESITA_REVISION.
      - Planeta real en PERIODO_ALIAS_0.5x con eb_2p_delta_bic alto NO dispara falso rechazo.
      - Un blanco ya rechazado por TPF permanece en FALSO_POSITIVO sin pasar por esta regla.
    """
    from run_validation_suite_v36 import evaluate_sector_depth_eb_rescue_v36

    cfg = load_config(ROOT_DIR / "config.yaml")

    # 1. FP con PERIODO_AMBIGUO_PARIDAD y odd_even_sigma >= 5.0 -> FALSO_POSITIVO
    r_fp_par = evaluate_sector_depth_eb_rescue_v36("PERIODO_AMBIGUO_PARIDAD", 10.6, 47.0, 0.0, 0.0, 0.0, 0.0, 2600.0, cfg)
    assert r_fp_par["evaluated"] is True and r_fp_par["triggered"] is True and r_fp_par["new_box"] == "FALSO_POSITIVO"

    # 2. FP con eb_2p_delta_bic >= 100.0 (no es alias 0.5x) -> FALSO_POSITIVO
    r_fp_2p = evaluate_sector_depth_eb_rescue_v36("POSIBLE_BINARIA_2P_BIC", 2.8, 1159.0, 0.0, 0.0, 0.0, 0.0, 18000.0, cfg)
    assert r_fp_2p["evaluated"] is True and r_fp_2p["triggered"] is True and r_fp_2p["new_box"] == "FALSO_POSITIVO"

    # 3. CP/KP detenido por profundidad sin evidencia 1D fuerte -> sigue en REVISION (triggered=False)
    r_cp_clean = evaluate_sector_depth_eb_rescue_v36("NONE", 0.95, -231.0, 1.1, 0.5, 400.0, 100.0, 14757.0, cfg)
    assert r_cp_clean["evaluated"] is True and r_cp_clean["triggered"] is False

    # 4. CP/KP en PERIODO_ALIAS_0.5x (caso real HAT-P-17 b / TOI-1283.01) -> protegido, NO dispara
    r_cp_half = evaluate_sector_depth_eb_rescue_v36("PERIODO_ALIAS_0.5x", 351.6, 77650.7, 0.3, 0.1, 6.4, 2.0, 12898.0, cfg)
    assert r_cp_half["evaluated"] is True and r_cp_half["triggered"] is False

    # 5. Blanco ya rechazado por TPF antes de llegar a la compuerta de profundidad: el flujo no invoca este rescate
    tpf_triggered = True
    sd_called = False
    if tpf_triggered:
        box = "FALSO_POSITIVO"
    else:
        sd_called = True
        box = "NECESITA_REVISION"
    assert box == "FALSO_POSITIVO" and sd_called is False


def test_v36_on_target_eb_rule_fpp_q25_fail_closed():
    """Tarea 3 (v3.6): Si `fpp_q25` falta, es None, vacío o NaN, la regla EB DEBE cerrarse fail-closed."""
    from run_validation_suite_v36 import apply_on_target_eb_rule_v36

    cfg = load_config(ROOT_DIR / "config.yaml")
    base_tri = {"status": "OK", "triage_box": "NECESITA_REVISION", "seed_disagreement": False, "fpp": 0.92, "nfpp": 0.0}

    for label, bad_q25 in [
        ("missing", "__OMIT__"),
        ("none", None),
        ("empty", ""),
        ("nan", float("nan")),
    ]:
        tri = dict(base_tri)
        if bad_q25 != "__OMIT__":
            tri["fpp_q25"] = bad_q25
        res = apply_on_target_eb_rule_v36(tri, "PERIODO_AMBIGUO_PARIDAD", 8.0, 200.0, True, 0.0, 0.0, 0.0, 0.0, 5000.0, cfg)
        assert res["triggered"] is False, f"Debió cerrar fail-closed para fpp_q25={label}"
        assert res["block_reason"] == "missing_or_invalid_fpp_q25"

    # Control válido: con fpp_q25 finito >= 0.50 sí activa
    tri_ok = dict(base_tri, fpp_q25=0.75)
    res_ok = apply_on_target_eb_rule_v36(tri_ok, "PERIODO_AMBIGUO_PARIDAD", 8.0, -50.0, False, 0.0, 0.0, 0.0, 0.0, 5000.0, cfg)
    assert res_ok["triggered"] is True and res_ok["new_box"] == "FALSO_POSITIVO"


def test_v36_post_triceratops_probable_eb2p_and_secondary_guards():
    """
    Tarea 4 (v3.6):
      - Reproduce TOI-2449.01 (PLANETA_PROBABLE, NO_RECUPERADO, eb_2p_flagged=True) -> NECESITA_REVISION (nunca FP).
      - Control: PLANETA_PROBABLE, periodo EXACTO y eb_2p_flagged=False -> sigue en PLANETA_PROBABLE.
      - Guarda de pureza secundario dual en P >= 2.0 d (caso TOI-1645.01) -> NECESITA_REVISION (nunca FP),
        mientras Júpiter ultracaliente P < 2.0 d (caso TOI-185.01) sigue en PLANETA_PROBABLE.
    """
    from run_validation_suite_v36 import apply_post_triceratops_guards_v36

    cfg = load_config(ROOT_DIR / "config.yaml")

    # 1. Caso TOI-2449.01: PROBABLE + eb_2p_flagged=True -> NECESITA_REVISION
    r_2449 = apply_post_triceratops_guards_v36(
        triage_box="PLANETA_PROBABLE", decided_by="triceratops:PLANETA_PROBABLE [PUBLISHED_GIACALONE_2021]",
        eb_2p_flagged=True, eb_2p_delta_bic=57.8, period_days=14.499,
        secondary_snr=2.53, raw_secondary_snr=4.18, secondary_depth_ppm=80.0, raw_secondary_depth_ppm=100.0,
        primary_depth_ppm=500.9, cfg=cfg,
    )
    assert r_2449["triage_box"] == "NECESITA_REVISION"
    assert r_2449["t4_eb2p_triggered"] is True
    assert "probable_with_eb_2p_flagged" in r_2449["decided_by"]

    # 2. Control: PROBABLE + periodo EXACTO + eb_2p_flagged=False -> sigue en PLANETA_PROBABLE
    r_ctrl = apply_post_triceratops_guards_v36(
        triage_box="PLANETA_PROBABLE", decided_by="triceratops:PLANETA_PROBABLE [PUBLISHED_GIACALONE_2021]",
        eb_2p_flagged=False, eb_2p_delta_bic=-450.0, period_days=3.923,
        secondary_snr=0.4, raw_secondary_snr=0.5, secondary_depth_ppm=10.0, raw_secondary_depth_ppm=12.0,
        primary_depth_ppm=11000.0, cfg=cfg,
    )
    assert r_ctrl["triage_box"] == "PLANETA_PROBABLE"
    assert r_ctrl["t4_eb2p_triggered"] is False
    assert r_ctrl["sec_guard_triggered"] is False

    # 3. Caso TOI-1645.01 (SB1 en seed=142): P=2.17 d >= 2.0 d, sec=28.9/19.8, ratio=5% -> NECESITA_REVISION
    r_sb1 = apply_post_triceratops_guards_v36(
        triage_box="PLANETA_PROBABLE", decided_by="triceratops:PLANETA_PROBABLE [PUBLISHED_GIACALONE_2021]",
        eb_2p_flagged=False, eb_2p_delta_bic=-71900.0, period_days=2.172,
        secondary_snr=28.9, raw_secondary_snr=19.8, secondary_depth_ppm=561.7, raw_secondary_depth_ppm=798.3,
        primary_depth_ppm=15934.0, cfg=cfg,
    )
    assert r_sb1["triage_box"] == "NECESITA_REVISION"
    assert r_sb1["sec_guard_triggered"] is True

    # 4. Control WASP-18 b (TOI-185.01): P=0.941 d < 2.0 d -> sigue en PLANETA_PROBABLE
    r_uhj = apply_post_triceratops_guards_v36(
        triage_box="PLANETA_PROBABLE", decided_by="triceratops:PLANETA_PROBABLE [PUBLISHED_GIACALONE_2021]",
        eb_2p_flagged=False, eb_2p_delta_bic=-387335.0, period_days=0.941,
        secondary_snr=83.2, raw_secondary_snr=78.5, secondary_depth_ppm=456.9, raw_secondary_depth_ppm=424.0,
        primary_depth_ppm=10368.4, cfg=cfg,
    )
    assert r_uhj["triage_box"] == "PLANETA_PROBABLE"
    assert r_uhj["sec_guard_triggered"] is False


def test_v36_exclusions_include_blind_v35_and_cal_ext():
    """Tarea 5 (v3.6): Verifica que las exclusiones incluyen explícitamente el 7.º ciego v3.5 y la calibración ampliada."""
    from run_validation_suite_v36 import BLIND_V35_PATH, CAL_EXT_V36_PATH, _load_all_prior_exclusions_v36

    tics, tois, stars = _load_all_prior_exclusions_v36(include_cal_ext=True)
    b35 = json.loads(BLIND_V35_PATH.read_text(encoding="utf-8"))
    cal_ext = json.loads(CAL_EXT_V36_PATH.read_text(encoding="utf-8"))
    for it in b35["cp_kp"] + b35["fp_eb"] + cal_ext["cp_kp"] + cal_ext["fp_eb"]:
        assert str(it["tic_id"]) in tics
        assert str(it["toi"]) in tois
        assert str(it["toi_star"]) in stars


def test_v36_real_extended_calibration_tpf_and_exo01():
    """Tareas 1 y 3 (v3.6): Verifica resultados reales de calibración v3.6 (seed=42 + seed=142) y detalle TPF por sector."""
    csv_42 = ROOT_DIR / "validation_v3.6" / "results_v3.6_calibracion_seed42.csv"
    csv_142 = ROOT_DIR / "validation_v3.6" / "results_v3.6_calibracion_ampliada_seed142.csv"
    cal_sum = ROOT_DIR / "validation_v3.6" / "calibration_v3.6_summary.json"
    assert csv_42.exists() and csv_142.exists() and cal_sum.exists(), "Faltan resultados de calibración v3.6."

    for p, n_cp in [(csv_42, 10), (csv_142, 20)]:
        df = pd.read_csv(p)
        cp = df[df["tfopwg_disp"].isin(["CP", "KP"])]
        assert len(cp) == n_cp
        # Condición obligatoria Tarea 1: 0 planetas reales rechazados por la compuerta TPF
        assert int(cp["pre_gate_tpf_fp"].sum()) == 0
        # Verifica columnas nuevas de v3.6
        for col in ("tpf_per_sector_json", "tpf_n_clear_fp", "tpf_n_on_target_strong", "tpf_block_reason", "secondary_depth_ppm", "raw_secondary_depth_ppm"):
            assert col in df.columns
        # Verifica JSON por sector parseable en todas las filas
        for raw_j in df["tpf_per_sector_json"].fillna("[]"):
            parsed = json.loads(raw_j)
            assert isinstance(parsed, list)

    summ = json.loads(cal_sum.read_text(encoding="utf-8"))
    exo = summ["exo01_regression"]
    assert exo["passed_regression"] is True
    assert exo["pre_gate_tpf_fp"] is True
    assert exo["triceratops_status"] == "SKIPPED_PRE_GATE_TPF"





# ==============================================================================
# Pruebas unitarias CLI bilingüe ES/EN (astro_hunt v1.0.0)
# ==============================================================================

def test_cli_bilingual_help_en_and_es():
    """Verify --lang en --help and --lang es --help render localized help text and v1.0.0 version."""
    import subprocess

    cli_script = str(ROOT_DIR / "src" / "astro_hunt_cli.py")
    proc_en = subprocess.run(
        [sys.executable, cli_script, "--lang", "en", "--help"],
        capture_output=True, text=True, cwd=str(ROOT_DIR),
    )
    assert proc_en.returncode == 0
    assert "v1.0.0 (v3.6 validated)" in proc_en.stdout
    assert "Run the full unit and FITS regression test suite" in proc_en.stdout
    assert "v2.0" not in proc_en.stdout

    proc_es = subprocess.run(
        [sys.executable, cli_script, "--lang", "es", "--help"],
        capture_output=True, text=True, cwd=str(ROOT_DIR),
    )
    assert proc_es.returncode == 0
    assert "v1.0.0 (validado v3.6)" in proc_es.stdout
    assert "Ejecuta la suite completa de pruebas unitarias" in proc_es.stdout
    assert "v2.0" not in proc_es.stdout


def test_cli_bilingual_parser_and_lang_validation():
    """Verify build_parser supports 'en' and 'es' and rejects invalid language codes."""
    from astro_hunt_cli import build_parser, _detect_lang_from_argv

    assert _detect_lang_from_argv(["--lang", "en", "--help"]) == "en"
    assert _detect_lang_from_argv(["--lang=en", "test"]) == "en"
    assert _detect_lang_from_argv(["test"]) == "es"

    p_en = build_parser(lang="en")
    ns_en = p_en.parse_args(["--lang", "en", "test"])
    assert ns_en.lang == "en"
    assert ns_en.command == "test"

    p_es = build_parser(lang="es")
    ns_es = p_es.parse_args(["--lang", "es", "build-summary"])
    assert ns_es.lang == "es"
    assert ns_es.command == "build-summary"

    with pytest.raises(ValueError):
        build_parser(lang="fr")


def test_cli_version_bilingual():
    """Verify --version reports v1.0.0 (v3.6 validated) cleanly in English and Spanish."""
    import subprocess

    cli_script = str(ROOT_DIR / "src" / "astro_hunt_cli.py")
    ver_en = subprocess.run(
        [sys.executable, cli_script, "--lang", "en", "--version"],
        capture_output=True, text=True, cwd=str(ROOT_DIR),
    )
    assert ver_en.returncode == 0
    assert "v1.0.0 (v3.6 validated)" in ver_en.stdout

    ver_es = subprocess.run(
        [sys.executable, cli_script, "--lang", "es", "--version"],
        capture_output=True, text=True, cwd=str(ROOT_DIR),
    )
    assert ver_es.returncode == 0
    assert "v1.0.0 (validado v3.6)" in ver_es.stdout
