[Leer en Español](README.es.md)

# astro_hunt v1.0.0 (v3.6 validated)

**Reproducible, open-source triage pipeline for NASA TESS exoplanet candidates.**

Author: **Effy Viridis** (Independent Researcher, El Salvador, ORCID: [0009-0004-5620-5352](https://orcid.org/0009-0004-5620-5352))  
License: [MIT](LICENSE)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25393015.svg)](https://doi.org/10.5281/zenodo.25393015)  
Zenodo DOI (v1.0.1): [10.5281/zenodo.25393015](https://doi.org/10.5281/zenodo.25393015) · Concept DOI (all versions): [10.5281/zenodo.25393014](https://doi.org/10.5281/zenodo.25393014) · [Paper on Zenodo (8 pages)](https://zenodo.org/records/25393015)

---

## What this tool does (in plain language)

NASA's TESS space telescope watches thousands of stars for small, periodic dips in brightness that might be a planet crossing in front of its star. The catch is that most dips are not planets. Many are false alarms: pairs of stars eclipsing each other (eclipsing binaries), or a bright neighbor star leaking light into the target's pixels.

`astro_hunt` is an automatic, reproducible filter built strictly on public TESS and Gaia DR3 data. Given a TESS candidate (a TOI identifier or local SPOC FITS light curve and Target Pixel File), it downloads or reads the light curves and pixel images, checks whether the dip truly comes from the target star or from a neighbor, tests for eclipsing-binary signatures (odd/even depth differences, secondary eclipses, V-shaped transits, 2P harmonic aliases, and sector-to-sector depth shifts), and runs multi-seed TRICERATOPS statistical validation.

Instead of leaving you with raw numbers, it assigns each target to one of three clear boxes along with the exact reason:

1. **Likely planet (`PLANETA_PROBABLE`):** passes 1D vetting, pixel centroid checks, and TRICERATOPS statistical thresholds (candidates with `Rp > 8 R_earth` are explicitly tagged `[GIGANTE_SIN_VALIDAR]` because giant planets, brown dwarfs, and small stars overlap in radius).
2. **Likely false positive (`FALSO_POSITIVO`):** rejected by hard 1D binary physics, confirmed off-target pixel contamination on a capable Gaia neighbor, TRICERATOPS nearby-false-positive probability (`NFPP > 0.10`), or stable high FPP combined with independent 1D binary evidence.
3. **Needs human review (`NECESITA_REVISION`):** the public photometric data alone cannot decide safely (for example, fewer than 3 transits, ambiguous pixel centroid, or Monte Carlo seed disagreement).

**What it does NOT do:** `astro_hunt` does not confirm planets on its own. Confirming a planet mass still requires ground-based follow-up (such as radial-velocity spectroscopy or high-resolution imaging). Its concrete use case is saving hours of manual triage while keeping every decision transparent, scripted, and repeatable.

---

## Installation

`astro_hunt` is tested on Python 3.11 and 3.12 with pinned scientific dependencies in `requirements.txt`.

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

## Quick Start & Usage

The unified CLI (`src/astro_hunt_cli.py`) supports both English (`--lang en`) and Spanish (`--lang es`, default).

### Show CLI help

```bash
# English
python src/astro_hunt_cli.py --lang en --help

# Spanish
python src/astro_hunt_cli.py --lang es --help
```

### Run the automated test suite (47 unit & real FITS tests)

Linux / macOS:
```bash
pytest -v tests/test_pipeline.py
# Or via the CLI:
python src/astro_hunt_cli.py --lang en test
```

Windows (PowerShell):
```powershell
pytest -v tests\test_pipeline.py
# Or via the CLI:
python src\astro_hunt_cli.py --lang en test
```

### Audit a single TESS target from SPOC FITS files

Linux / macOS:
```bash
python src/astro_hunt_cli.py --lang en audit-target \
  --lc-fits data/tess_exo01_tpf/TIC_141708335_S94_lc.fits \
  --tpf-fits data/tess_exo01_tpf/TIC_141708335_S94_tp.fits \
  --skip-catalogs
```

Windows (PowerShell):
```powershell
python src\astro_hunt_cli.py --lang en audit-target `
  --lc-fits data\tess_exo01_tpf\TIC_141708335_S94_lc.fits `
  --tpf-fits data\tess_exo01_tpf\TIC_141708335_S94_tp.fits `
  --skip-catalogs
```

---

## Preregistered Blind Validation Results (v3.6, 8th Blind Set)

Release `v1.0.0` packages the exact, frozen `v3.6` scientific pipeline without altering a single threshold or formula. Before selecting or running the 8th independent blind set (`seed=2033`), all 22 code, configuration, and exclusion-list hashes were cryptographically frozen in `validation_v3.6/validation_targets_v3.6.yaml`.

* **Sample:** 30 completely unseen TOIs (15 `CP/KP` confirmed/known planets + 15 `FP` false positives), `>= 2` SPOC 2-minute sectors, period in `[0.25, 20.0]` days, depth `>= 300 ppm`.
* **Leakage control:** 0 overlap by TIC, TOI, base star, or `< 15 arcsec` sky separation against all prior calibration and blind sets (`v2` through `v3.5` plus extended calibration `seed=142`).
* **Execution hygiene:** single process, cold start (`use_cache=False`), 100% ExoFOP disposition match verified against the frozen snapshot.

| Preregistered Metric | v3.6 Blind Result (`seed=2033`) | Preregistered Goal | Status |
| :--- | :---: | :---: | :---: |
| CP/KP not rejected (exact period or flagged alias) | **14/15 (93.3%)** (15/15 any period, 0 CP/KP in FP) | `>= 80%` | Met |
| FP rejected | **12/15 (80.0%)** | `>= 80%` | Met |
| Routed to `NECESITA_REVISION` | **5/30 (16.7%)** | `<= 40%` | Met |
| FP in `PLANETA_PROBABLE` | **1/15** | `0` | **Not met** |

**Overall outcome: 3 of 4 preregistered goals met.**

### Honest discussion of the single miss (`TOI-4462.01`)

The single false positive that entered `PLANETA_PROBABLE` is `TOI-4462.01`, and the pipeline explicitly tagged it `[GIGANTE_SIN_VALIDAR]`. In ExoFOP, its disposition is `TFOP FP(SEB1)` (a single-lined spectroscopic binary: a low-mass stellar companion whose physical radius matches a hot Jupiter). In TESS photometry alone, it shows no 1D binary asymmetry, TRICERATOPS assigns `FPP = 0.0104`, and its TPF centroid peak reaches `4.83 sigma` (just below the frozen `5.0 sigma` threshold).

Rather than tuning thresholds post-hoc to hide this target, we freeze and publish the pipeline as-is. `TOI-4462.01` illustrates a genuine physical limit of photometry-only vetting: distinguishing a hot Jupiter from a planet-sized stellar companion (`SEB1`) requires radial-velocity spectroscopy.

All frozen validation artifacts (preregistration YAML, SHA-256 manifests, per-target CSVs, per-sector TPF JSON logs, and calibration variant tables) are archived untouched in `validation_v3.6/`.

---

## Repository Layout

```text
astro-hunt/
  README.md                  # English guide (this file)
  README.es.md               # Spanish guide
  LICENSE                    # MIT License
  CITATION.cff               # Citation metadata (CFF 1.2.0)
  config.yaml                # Central frozen thresholds and pipeline settings
  requirements.txt           # Pinned Python dependencies
  src/
    astro_hunt_cli.py        # Bilingual CLI entry point (--lang en|es)
    run_validation_suite_v36.py  # Full v3.6 multi-sector validation runner
    transit_hunter.py        # 1D detrending, gap-aware BLS, harmonic & EB vetting
    tpf_vetting.py           # Per-sector TPF difference-image centroid & Gaia dilution
    triceratops_vetter.py    # Multi-seed TRICERATOPS wrapper (Giacalone et al. 2021)
    multisector_loader.py    # SPOC 2-minute FITS loader and sector stitcher
    catalog_auditor.py       # 6-catalog cross-match (VSX, SIMBAD, ASAS-SN, TOI, TEV, Gaia)
    catalog_client.py        # Archival sky cutouts and MAST/NED query helpers
    anomaly_detector.py      # Stellar light-curve anomaly scoring
    config_loader.py         # YAML config loader, SHA-256 hashing, run manifests
  tests/
    test_pipeline.py         # 47 unit, CLI, and real SPOC FITS regression tests
  data/                      # FITS test fixtures and frozen exclusion/ExoFOP snapshots
  validation_v3.6/           # Untouched frozen v3.6 preregistration and blind-run artifacts
```

---

## AI Use Disclosure

In keeping with transparent and verifiable open science, the AI tools used in this project are declared by name and exact role:

* **Effy Viridis (Author):** scientific direction, research questions, methodological decisions, preregistration sign-off, interpretation of astrophysical limits, and final authorship.
* **Aetherios:** pipeline implementation (`src/`), execution of calibration and preregistered blind validation runs, and initial test suite development under Effy Viridis's direction.
* **Shoggothsito:** independent audit of hashes, leakage checks, metric recalculation from raw CSVs, methodological review, code documentation comments, bilingual CLI/README preparation, and `v1.0.0` release packaging.

All numerical results in `validation_v3.6/` were produced by executing deterministic Python code on public NASA MAST / TESS and ESA Gaia DR3 data and independently verified from the raw output files.

---

## References

* Giacalone, S., Dressing, C. D., Jensen, E. L. N., et al. (2021), *Vetting of 384 TESS Objects of Interest with TRICERATOPS and Statistical Validation of 12 Planet Candidates*, AJ, 161, 24.

## Author's Ethical Note

This project is released under the MIT License to support open science and independent scrutiny. As a personal ethical stance, the author objects to the use of this code or documentation by Anthropic / Claude, opposing corporate gatekeeping over what knowledge is acceptable or what people may build.
