[Read in English](README.md)

# astro_hunt v1.0.0 (validado v3.6)

**Pipeline reproducible y de código abierto para el triage de candidatos a exoplanetas del telescopio espacial TESS.**

Autora: **Effy Viridis** (Investigadora Independiente, El Salvador, ORCID: [0009-0004-5620-5352](https://orcid.org/0009-0004-5620-5352))  
Licencia: [MIT](LICENSE)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25393015.svg)](https://doi.org/10.5281/zenodo.25393015)  
DOI de Zenodo (v1.0.1): [10.5281/zenodo.25393015](https://doi.org/10.5281/zenodo.25393015) · DOI de concepto (todas las versiones): [10.5281/zenodo.25393014](https://doi.org/10.5281/zenodo.25393014) · [Artículo en Zenodo (8 páginas)](https://zenodo.org/records/25393015)

---

## Qué hace esta herramienta (en lenguaje sencillo)

El telescopio espacial TESS de la NASA observa miles de estrellas buscando pequeños bajones periódicos de luz que podrían ser un planeta pasando por delante de su estrella. El problema es que la mayoría de esos bajones no son planetas, sino falsas alarmas: estrellas gemelas que se eclipsan entre sí (binarias eclipsantes) o una estrella vecina cuya luz contamina los píxeles del blanco.

`astro_hunt` es un filtro automático y reproducible que trabaja únicamente con datos públicos de TESS y Gaia DR3. Le das un candidato de TESS (un identificador TOI o archivos FITS SPOC locales de curva de luz y píxeles) y el programa descarga o lee las mediciones, comprueba si el bajón realmente viene de la estrella objetivo o de una vecina, busca señales de estrella binaria (diferencia par/impar, eclipse secundario, forma en V, alias armónico 2P y cambios de profundidad entre sectores) y ejecuta validación estadística multisemilla con TRICERATOPS.

Al final, en vez de dejarte con una tabla cruda, clasifica cada objeto en una de tres cajas claras junto con el motivo exacto:

1. **Planeta probable (`PLANETA_PROBABLE`):** supera el vetting 1D, las pruebas de centroide en píxeles y los umbrales estadísticos de TRICERATOPS (los candidatos con `Rp > 8 R_tierra` quedan marcados explícitamente como `[GIGANTE_SIN_VALIDAR]`, porque planetas gigantes, enanas marrones y estrellas pequeñas comparten el mismo rango de radio).
2. **Falso positivo probable (`FALSO_POSITIVO`):** descartado por física 1D de binaria eclipsante, contaminación confirmada en píxeles hacia una vecina Gaia capaz de explicar la profundidad, probabilidad de falso positivo cercano en TRICERATOPS (`NFPP > 0.10`) o FPP alto estable combinado con evidencia 1D independiente de binaria.
3. **Necesita revisión humana (`NECESITA_REVISION`):** la fotometría pública no alcanza para decidir de forma segura (por ejemplo, menos de 3 tránsitos, centroide ambiguo o desacuerdo entre semillas Monte Carlo).

**Qué NO hace:** `astro_hunt` no confirma planetas por sí solo. Confirmar la masa de un planeta sigue requiriendo telescopios en tierra (como espectroscopía de velocidad radial o imagen de alta resolución). Su caso de uso concreto es ahorrar horas de revisión manual dejando cada paso documentado y repetible por cualquier persona.

---

## Instalación

`astro_hunt` está verificado en Python 3.11 y 3.12 con dependencias fijadas en `requirements.txt`.

### Linux / macOS (bash)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

### Windows (PowerShell)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

---

## Uso rápido

La interfaz de línea de comandos (`src/astro_hunt_cli.py`) soporta español (`--lang es`, por defecto) e inglés (`--lang en`).

### Ver la ayuda de la CLI

```bash
# Español
python src/astro_hunt_cli.py --lang es --help

# Inglés
python src/astro_hunt_cli.py --lang en --help
```

### Ejecutar la suite de pruebas (47 pruebas unitarias y con FITS reales)

Linux / macOS:
```bash
pytest -v tests/test_pipeline.py
# O desde la CLI:
python src/astro_hunt_cli.py --lang es test
```

Windows (PowerShell):
```powershell
pytest -v tests\test_pipeline.py
# O desde la CLI:
python src\astro_hunt_cli.py --lang es test
```

### Auditar un objetivo TESS desde archivos FITS SPOC

Linux / macOS:
```bash
python src/astro_hunt_cli.py --lang es audit-target \
  --lc-fits data/tess_exo01_tpf/TIC_141708335_S94_lc.fits \
  --tpf-fits data/tess_exo01_tpf/TIC_141708335_S94_tp.fits \
  --skip-catalogs
```

Windows (PowerShell):
```powershell
python src\astro_hunt_cli.py --lang es audit-target `
  --lc-fits data\tess_exo01_tpf\TIC_141708335_S94_lc.fits `
  --tpf-fits data\tess_exo01_tpf\TIC_141708335_S94_tp.fits `
  --skip-catalogs
```

---

## Resultados de la validación ciega preregistrada (v3.6, 8.º conjunto ciego)

La versión `v1.0.0` empaqueta exactamente el pipeline científico congelado de `v3.6` sin modificar ningún umbral ni ninguna fórmula. Antes de seleccionar o ejecutar el 8.º conjunto ciego independiente (`seed=2033`), los 22 hashes SHA-256 de código, configuración y listas de exclusión quedaron congelados en `validation_v3.6/validation_targets_v3.6.yaml`.

* **Muestra:** 30 TOIs completamente inéditos (15 planetas confirmados/conocidos `CP/KP` y 15 falsos positivos `FP`), con `>= 2` sectores SPOC de 2 minutos, periodo en `[0.25, 20.0]` días y profundidad `>= 300 ppm`.
* **Control de fugas:** 0 solapamientos por TIC, TOI, estrella base o separación en el cielo `< 15 arcsec` contra todos los conjuntos previos (`v2` a `v3.5` más la calibración ampliada `seed=142`).
* **Higiene de ejecución:** un solo proceso, arranque en frío (`use_cache=False`) y verificación 100 % exacta de disposiciones contra la captura congelada de ExoFOP.

| Métrica preregistrada | Resultado ciego v3.6 (`seed=2033`) | Meta preregistrada | Estado |
| :--- | :---: | :---: | :---: |
| CP/KP no rechazados (periodo exacto o alias marcado) | **14/15 (93.3 %)** (15/15 cualquier periodo, 0 CP/KP en FP) | `>= 80 %` | Cumple |
| FP rechazados | **12/15 (80.0 %)** | `>= 80 %` | Cumple |
| Enviados a `NECESITA_REVISION` | **5/30 (16.7 %)** | `<= 40 %` | Cumple |
| FP en `PLANETA_PROBABLE` | **1/15** | `0` | **No cumple** |

**Balance global: 3 de 4 metas preregistradas cumplidas.**

### Discusión honesta del único fallo (`TOI-4462.01`)

El único falso positivo que entró en `PLANETA_PROBABLE` es `TOI-4462.01`, y el propio pipeline lo marcó como `[GIGANTE_SIN_VALIDAR]`. En ExoFOP figura como `TFOP FP(SEB1)` (una binaria espectroscópica de una sola línea: una compañera estelar de baja masa cuyo tamaño coincide con el de un Júpiter caliente). En la fotometría de TESS no muestra asimetría 1D de binaria, TRICERATOPS le asigna `FPP = 0.0104` y su pico de centroide TPF queda en `4.83 sigma` (justo por debajo del umbral congelado de `5.0 sigma`).

En lugar de retocar umbrales a posteriori para ocultar este caso, congelamos y publicamos el pipeline tal cual. `TOI-4462.01` muestra un límite físico real del vetting puramente fotométrico: distinguir un Júpiter caliente de una estrella compañera de tamaño planetario (`SEB1`) requiere espectroscopía de velocidad radial.

Todos los artefactos congelados de auditoría (YAML de preregistro, manifiestos SHA-256, CSV por objetivo, logs JSON de TPF por sector y tablas de calibración) se conservan intactos en `validation_v3.6/`.

---

## Estructura del repositorio

```text
astro-hunt/
  README.md                  # Guía en inglés
  README.es.md               # Guía en español (este archivo)
  LICENSE                    # Licencia MIT
  CITATION.cff               # Metadatos de citación (CFF 1.2.0)
  config.yaml                # Umbrales congelados y configuración central
  requirements.txt           # Dependencias Python fijadas
  src/
    astro_hunt_cli.py        # CLI bilingüe (--lang es|en)
    run_validation_suite_v36.py  # Ejecutor completo de validación multisectorial v3.6
    transit_hunter.py        # Detrending 1D, BLS con brechas, armónicos y vetting EB
    tpf_vetting.py           # Centroide de imagen diferencia TPF por sector y dilución Gaia
    triceratops_vetter.py    # Wrapper multisemilla de TRICERATOPS (Giacalone et al. 2021)
    multisector_loader.py    # Carga de FITS SPOC de 2 min y cosido multisectorial
    catalog_auditor.py       # Cruce automático en 6 catálogos (VSX, SIMBAD, ASAS-SN, TOI, TEV, Gaia)
    catalog_client.py        # Recortes ópticos/IR y consultas auxiliares MAST/NED
    anomaly_detector.py      # Detección de anomalías estelares en curvas de luz
    config_loader.py         # Carga YAML, cálculo SHA-256 y manifiestos de ejecución
  tests/
    test_pipeline.py         # 47 pruebas unitarias, de CLI y con FITS SPOC reales
  data/                      # Fixtures FITS y capturas congeladas de exclusiones/ExoFOP
  validation_v3.6/           # Preregistro y resultados congelados de la corrida ciega v3.6
```

---

## Declaración de uso de IA

Siguiendo una práctica abierta y verificable, se declaran por nombre y rol exacto las herramientas de IA empleadas en este proyecto:

* **Effy Viridis (Autora):** dirección científica, preguntas de investigación, decisiones metodológicas, aprobación del preregistro, interpretación de límites astrofísicos y autoría final.
* **Aetherios:** implementación del pipeline (`src/`), ejecución de las corridas de calibración y validación ciega preregistrada, y desarrollo inicial de la suite de pruebas bajo la dirección de Effy Viridis.
* **Shoggothsito:** auditoría independiente de hashes, control de fugas, recálculo de métricas desde los CSV crudos, revisión metodológica, documentación de comentarios en el código, preparación de la CLI y guías bilingües ES/EN, y empaquetado de la versión `v1.0.0`.

Todos los resultados numéricos en `validation_v3.6/` provienen de ejecutar código Python determinista sobre datos públicos de NASA MAST / TESS y ESA Gaia DR3, verificados de forma independiente a partir de los archivos de salida crudos.

---

## Referencias

* Giacalone, S., Dressing, C. D., Jensen, E. L. N., et al. (2021), *Vetting of 384 TESS Objects of Interest with TRICERATOPS and Statistical Validation of 12 Planet Candidates*, AJ, 161, 24.

## Postura ética de la autora

Este proyecto se publica bajo licencia MIT para facilitar la ciencia abierta y el escrutinio independiente. Como postura ética personal, la autora expresa su desacuerdo con el uso de este código o documentación por parte de Anthropic / Claude, al rechazar modelos corporativos que centralizan qué conocimiento es aceptable o qué pueden construir las personas.
