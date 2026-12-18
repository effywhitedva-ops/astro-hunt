"""
Cargador de configuración centralizada (`config.yaml`) y registrador de manifiestos
de ejecución (`run_manifest.json`) con huellas criptográficas SHA-256 para Astro-Hunt v3.2.

Responsabilidades:
  1. Leer y validar `config.yaml` desde la raíz del proyecto como única fuente de verdad.
  2. Aplicar la semilla aleatoria fija globalmente para reproducibilidad estricta.
  3. Capturar versiones exactas en tiempo de ejecución de Python y de todas las librerías
     científicas activas, incluyendo `triceratops`, `numpy`, `setuptools` y `pytransit`
     (usando respaldo por `importlib.metadata` incluso si un submódulo opcional falla al
     importar, corrigiendo el falso `NOT_INSTALLED` de `pytransit` observado en v3.1).
  4. Calcular hashes SHA-256 de todos los archivos de entrada y guardarlos en el manifiesto
     de cada corrida junto con conteos deduplicados y snapshot de parámetros.
"""
from __future__ import annotations

import hashlib
import importlib
import importlib.metadata
import json
import random
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import yaml

# Ruta raíz del repositorio `astro_hunt/` y ubicación por defecto de `config.yaml`
BASE_DIR = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = BASE_DIR / "config.yaml"

# Lista de librerías científicas y de infraestructura cuyas versiones reales se registran
# en cada manifiesto de ejecución y caché TRICERATOPS
TRACKED_PACKAGES = [
    "triceratops",
    "numpy",
    "scipy",
    "setuptools",
    "pandas",
    "astropy",
    "lightkurve",
    "pytransit",
    "numba",
    "emcee",
    "sklearn",
    "matplotlib",
    "PIL",
    "requests",
    "pytest",
    "yaml",
]


# Step: Stream a file in 64 KB chunks to compute its deterministic SHA-256 hex digest.
# Why: Streaming avoids loading large FITS or CSV files into RAM while providing
# cryptographic verification for preregistration manifests and audit checksums.
def compute_file_sha256(file_path: str | Path) -> str:
    """
    Calcula el hash SHA-256 en lectura por bloques de 64 KB para un archivo en disco.
    Por qué: garantiza trazabilidad exacta de los archivos de entrada (FITS, CSV, YAML,
    código fuente) y permite invalidar cachés ante cualquier cambio silencioso.
    """
    p = Path(file_path)
    # Resuelve rutas relativas respecto a la raíz del proyecto para consistencia
    if not p.is_absolute():
        p = BASE_DIR / p
    if not p.exists() or not p.is_file():
        return "FILE_NOT_FOUND"
    h = hashlib.sha256()
    # Lectura incremental para no saturar RAM con cubos FITS de decenas de megabytes
    with p.open("rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def load_config(config_path: Optional[str | Path] = None) -> Dict[str, Any]:
    """
    Carga el archivo YAML de configuración del proyecto.
    Si no se especifica ruta, usa `astro_hunt/config.yaml`.
    """
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    if not path.exists():
        raise FileNotFoundError(f"No se encontró el archivo de configuración: {path}")
    # Se usa safe_load para evitar la ejecución arbitraria de objetos YAML
    with path.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    return cfg


def set_global_seed(seed: int) -> None:
    """
    Fija la semilla determinista en `random` y `numpy.random` para asegurar que
    muestreos, inyecciones y estimadores estocásticos sean reproducibles bit a bit.
    """
    random.seed(seed)
    np.random.seed(seed)


# Step: Query installed scientific package versions via importlib.metadata with fallback.
# Why: Recording exact versions of numpy, astropy, lightkurve, and triceratops in every
# run manifest guarantees downstream reproducibility across Python environments.
def _get_package_version(pkg: str) -> str:
    """
    Obtiene la versión real instalada de un paquete combinando `importlib` y
    `importlib.metadata`.

    Corrección v3.2:
      En v3.1, si `importlib.import_module(pkg)` lanzaba `ImportError` (por ejemplo,
      cuando `pytransit` importa una dependencia opcional ausente en el subárbol de
      módulos aunque el paquete `pytransit==2.2.0` sí está instalado), la función
      devolvía inmediatamente `"NOT_INSTALLED"`. Ahora consulta `importlib.metadata`
      como respaldo antes de concluir que el paquete no está instalado.
    """
    dist_aliases = {
        "PIL": "Pillow",
        "sklearn": "scikit-learn",
        "yaml": "PyYAML",
    }
    dist_name = dist_aliases.get(pkg, pkg)

    try:
        mod = importlib.import_module(pkg)
        ver = getattr(mod, "__version__", None)
        if ver:
            return str(ver)
    except Exception:
        # Si falla la importación (p. ej. subdependencia opcional), recurre a metadatos
        pass

    try:
        return str(importlib.metadata.version(dist_name))
    except importlib.metadata.PackageNotFoundError:
        return "NOT_INSTALLED"


def collect_environment_versions() -> Dict[str, str]:
    """
    Inspecciona en tiempo de ejecución la versión de Python y de cada dependencia
    científica relevante (incluyendo `triceratops`, `numpy`, `setuptools` y `pytransit`)
    para incrustarla en el manifiesto de corrida y en la caché de TRICERATOPS.
    """
    versions: Dict[str, str] = {"python": sys.version.split()[0]}
    for pkg in TRACKED_PACKAGES:
        versions[pkg] = _get_package_version(pkg)
    return versions


# Step: Write a timestamped JSON provenance manifest capturing config hash, seed, and outputs.
# Why: Every CLI audit or summary run leaves an immutable record of exact inputs and versions.
def save_run_manifest(
    run_name: str,
    config: Dict[str, Any],
    input_targets: List[str],
    output_files: List[str],
    extra_metrics: Optional[Dict[str, Any]] = None,
    out_dir: Optional[str | Path] = None,
    input_files: Optional[List[str]] = None,
) -> Path:
    """
    Guarda `manifest_<run_name>.json` con marca de tiempo UTC, snapshot completo de
    `config.yaml`, versiones reales de librerías, lista deduplicada de entradas y huellas
    SHA-256 de todos los archivos de entrada disponibles en disco.
    """
    target_dir = Path(out_dir) if out_dir else (BASE_DIR / "data" / "manifests")
    target_dir.mkdir(parents=True, exist_ok=True)

    # Deduplica entradas manteniendo orden determinista para que los conteos cuadren solos
    unique_targets = sorted(set(str(t) for t in input_targets))

    # Calcula huellas SHA-256 para archivos explícitos en input_files o rutas detectadas en input_targets
    candidate_files = list(input_files) if input_files is not None else [
        t for t in unique_targets if ("/" in t or t.endswith((".yaml", ".csv", ".json", ".fits", ".npz", ".py")))
    ]
    input_file_hashes: Dict[str, str] = {}
    for f_rel in sorted(set(candidate_files)):
        sha = compute_file_sha256(f_rel)
        if sha != "FILE_NOT_FOUND":
            input_file_hashes[f_rel] = sha

    manifest = {
        "run_name": run_name,
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "environment_versions": collect_environment_versions(),
        "config_snapshot": config,
        "input_summary": {
            "total_input_entries": len(input_targets),
            "unique_input_targets": len(unique_targets),
            "duplicate_entries_removed": len(input_targets) - len(unique_targets),
            "hashed_input_files_count": len(input_file_hashes),
        },
        # Lista completa de IDs/archivos que entraron a la corrida y sus huellas SHA-256
        "input_targets": unique_targets,
        "input_file_sha256": input_file_hashes,
        "output_files": [str(p) for p in output_files],
        "extra_metrics": extra_metrics or {},
    }

    out_path = target_dir / f"manifest_{run_name}.json"
    out_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return out_path
