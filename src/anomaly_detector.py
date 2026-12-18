"""
Motor de detección de anomalías estelares para catálogos multifrecuencia
ESA Gaia DR3 + NASA AllWISE.

Calcula invariantes astrofísicos (distancia, magnitud absoluta M_G, velocidad
tangencial, dispersión fotométrica y colores infrarrojos) y clasifica estrellas
aberrantes no catalogadas combinando Isolation Forest y puntuaciones Z robustas (MAD).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import RobustScaler

# Factor de conversión estándar: 1 UA/año ≈ 4.74047 km/s (para v_tan = 4.74047 * pm / plx)
KMS_PER_MASYR_PC = 4.74047


def compute_astrophysical_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Deriva magnitudes físicas a partir de columnas de Gaia DR3 (+ AllWISE opcional):
      - distance_pc, distance_ly, distance_err_pc: distancia por paralaje trigonométrica.
      - abs_mag_g (M_G): magnitud absoluta en banda G de Gaia.
      - v_tan_kms: velocidad tangencial en el plano del cielo (km/s).
      - sigma_g_mag: proxy de variabilidad fotométrica a partir de SNR de flujo G y N_obs.
      - w1_minus_w2, g_minus_w1: índices de color infrarrojo (si existen datos AllWISE).
    """
    out = df.copy()
    # Conversión segura a tipo numérico para evitar errores con cadenas vacías o NaNs
    plx = pd.to_numeric(out["parallax"], errors="coerce")
    plx_err = pd.to_numeric(out["parallax_error"], errors="coerce")
    g_mag = pd.to_numeric(out["phot_g_mean_mag"], errors="coerce")
    pm = pd.to_numeric(out["pm"], errors="coerce")
    g_snr = pd.to_numeric(out["phot_g_mean_flux_over_error"], errors="coerce")
    g_nobs = pd.to_numeric(out["phot_g_n_obs"], errors="coerce")

    # Solo invertimos paralajes estrictamente positivas (varpi > 0 en milisegundos de arco)
    valid_plx = plx > 0
    # Distancia en pársecs: d [pc] = 1000 / varpi [mas]
    out["distance_pc"] = np.where(valid_plx, 1000.0 / plx, np.nan)
    # Conversión a años luz: 1 pc ≈ 3.26156 al
    out["distance_ly"] = out["distance_pc"] * 3.26156
    # Propagación lineal de incertidumbre de distancia: sigma_d = d * (sigma_varpi / varpi)
    out["distance_err_pc"] = np.where(valid_plx, out["distance_pc"] * (plx_err / plx), np.nan)
    # Módulo de distancia: M_G = G + 5 * log10(varpi / 100) (sin corrección de extinción)
    out["abs_mag_g"] = np.where(valid_plx, g_mag + 5.0 * np.log10(plx / 100.0), np.nan)
    # Velocidad tangencial: v_tan [km/s] = 4.74047 * mu [mas/yr] / varpi [mas]
    out["v_tan_kms"] = np.where(valid_plx, KMS_PER_MASYR_PC * pm / plx, np.nan)

    # Proxy de amplitud fotométrica (Belokurov et al. / métrica de variabilidad Gaia):
    # convierte el error relativo del flujo medio y N_obs en dispersión por época en mag
    out["sigma_g_mag"] = np.where(
        (g_snr > 0) & (g_nobs > 0),
        1.085736 * np.sqrt(g_nobs) / g_snr,
        np.nan,
    )

    # Índices óptico-infrarrojo e infrarrojo medio para detectar excesos térmicos/polvo
    if "w1mpro" in out.columns:
        w1 = pd.to_numeric(out["w1mpro"], errors="coerce")
        out["g_minus_w1"] = g_mag - w1
    if "w1mpro" in out.columns and "w2mpro" in out.columns:
        w1 = pd.to_numeric(out["w1mpro"], errors="coerce")
        w2 = pd.to_numeric(out["w2mpro"], errors="coerce")
        out["w1_minus_w2"] = w1 - w2

    return out


def score_stellar_anomalies(
    df: pd.DataFrame,
    feature_cols: Optional[List[str]] = None,
    contamination: float = 0.05,
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Ordena estrellas según su grado de aberración física multidimensional combinando:
      1. Puntaje de anomalía no supervisado mediante Isolation Forest (55% de peso).
      2. Norma RMS de puntajes Z robustos basados en MAD por característica (45% de peso).

    Devuelve un DataFrame ordenado de mayor a menor `anomaly_score`.
    """
    # Conjunto base de invariantes físicos (diagrama HR, astrometría, fotometría y cinemática)
    if feature_cols is None:
        feature_cols = [
            "bp_rp",
            "abs_mag_g",
            "ruwe",
            "astrometric_excess_noise_sig",
            "sigma_g_mag",
            "v_tan_kms",
        ]
        # Incorpora color infrarrojo W1-W2 si hay suficiente cobertura AllWISE en la muestra
        if "w1_minus_w2" in df.columns and df["w1_minus_w2"].notna().sum() > 10:
            feature_cols.append("w1_minus_w2")

    # Descarta filas con valores faltantes en el espacio de características
    work = df.dropna(subset=feature_cols).copy()
    if len(work) < 10:
        # Muestra demasiado pequeña para entrenar un bosque de aislamiento estable
        work["iforest_score"] = 0.0
        work["mad_z_norm"] = 0.0
        work["anomaly_score"] = 0.0
        return work

    # Escalamiento robusto (mediana y rango intercuartílico) resistente a valores extremos
    X = work[feature_cols].astype(float).values
    scaler = RobustScaler()
    X_scaled = scaler.fit_transform(X)

    # Entrenamiento de Isolation Forest (200 árboles) con contaminación acotada a [1%, 20%]
    clf = IsolationForest(
        n_estimators=200,
        contamination=min(max(contamination, 0.01), 0.2),
        random_state=random_state,
    )
    clf.fit(X_scaled)
    # Invertimos el signo de decision_function para que valores mayores indiquen mayor anomalía
    iforest_raw = -clf.decision_function(X_scaled)
    iforest_norm = (iforest_raw - np.median(iforest_raw)) / (np.std(iforest_raw) + 1e-9)

    # Puntaje Z robusto por característica usando desviación absoluta mediana (1.4826 * MAD ≈ sigma)
    med = np.median(X, axis=0)
    mad = np.median(np.abs(X - med), axis=0) * 1.4826 + 1e-6
    z_matrix = np.abs((X - med) / mad)
    # Tope superior de Z=25 para evitar que un artefacto numérico aislado domine el puntaje global
    z_capped = np.clip(z_matrix, 0.0, 25.0)
    mad_z_norm = np.sqrt(np.mean(z_capped ** 2, axis=1))

    # Combinación lineal ponderada (55% aislamiento topológico + 45% distancia robusta en sigma)
    work["iforest_score"] = iforest_norm
    work["mad_z_norm"] = mad_z_norm
    work["anomaly_score"] = 0.55 * iforest_norm + 0.45 * (mad_z_norm / (np.median(mad_z_norm) + 1e-6))
    return work.sort_values("anomaly_score", ascending=False).reset_index(drop=True)


def diagnose_anomaly_mechanism(row: pd.Series) -> str:
    """
    Genera una hipótesis física preliminar explicando por qué una estrella resulta aberrante
    según umbrales astrométricos, fotométricos, cinemáticos y de exceso infrarrojo.
    """
    reasons = []
    ruwe = float(row.get("ruwe", 1.0))
    sigma_g = float(row.get("sigma_g_mag", 0.0))
    v_tan = float(row.get("v_tan_kms", 0.0))
    bp_rp = float(row.get("bp_rp", 1.0))
    mg = float(row.get("abs_mag_g", 5.0))
    w1_w2 = row.get("w1_minus_w2", np.nan)

    # 1. Perturbación astrométrica: RUWE > 2.5 excede ampliamente el límite estándar de estrella simple (1.4)
    if ruwe > 2.5:
        reasons.append(
            f"Perturbación astrométrica extrema (RUWE={ruwe:.2f}), compatible con un sistema binario no resuelto o compañero compacto oscuro (enana blanca, estrella de neutrones o agujero negro estelar)"
        )
    # 2. Dispersión fotométrica elevada sin etiqueta de variabilidad previa en Gaia DR3
    if sigma_g > 0.15:
        reasons.append(
            f"Variabilidad fotométrica anómala elevada (σ_G≈{sigma_g:.3f} mag) sin clasificación previa en catálogos de variables, sugestiva de eclipses profundos, acreción irregular o ocultaciones por polvo circunestelar (dipper)"
        )
    # 3. Velocidad tangencial extrema compatible con población de halo o estrella fugitiva
    if v_tan > 180.0:
        reasons.append(
            f"Cinemática extrema (v_tan={v_tan:.1f} km/s), típica de estrella del halo galáctico antiguo, fugitiva eyectada por supernova o interacción dinámica en cúmulo"
        )
    # 4. Regiones atípicas en el diagrama Color-Magnitud (HR)
    if bp_rp < 0.7 and mg > 6.5:
        reasons.append(
            f"Posición subluminosa azul en el diagrama HR (BP-RP={bp_rp:.2f}, M_G={mg:.2f}), región poblada por subenanas calientes (sdB/sdO), enanas blancas peculiares o variables cataclísmicas"
        )
    elif bp_rp > 2.2 and mg < 5.5:
        reasons.append(
            f"Posición supraluminosa muy roja (BP-RP={bp_rp:.2f}, M_G={mg:.2f}), compatible con estrella pre-secuencia principal con disco, gigante con pérdida de masa extrema o binaria simbiótica"
        )
    # 5. Exceso infrarrojo medio en WISE (W1-W2 > 0.4 mag sugiere emisión térmica de polvo caliente)
    if pd.notna(w1_w2) and float(w1_w2) > 0.4:
        reasons.append(
            f"Exceso infrarrojo medio significativo (W1-W2={float(w1_w2):.2f} mag), indicador de polvo circunestelar caliente, disco de escombros o envoltura de acreción"
        )

    # Diagnóstico de respaldo si ninguna regla individual dispara pero la combinación multidimensional sí
    if not reasons:
        reasons.append("Desviación multidimensional combinada en color-magnitud, astrometría y fotometría respecto a la secuencia principal estándar")
    return "; ".join(reasons) + "."
