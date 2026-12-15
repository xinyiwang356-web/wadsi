# Wisconsin Autism Data Science Initiative

This repository contains code and public-facing materials from the Wisconsin
Autism Data Science Initiative (WADSI) at the University of Wisconsin–Madison.
The project develops and applies data-science methods to better understand
autism and the factors that shape autistic people's lives.

## Study 1

The `study_1/` directory contains the developing analysis workflow for the
first study. The workflow uses Bayesian additive regression trees (BART) to
estimate individual- and population-level measures of association and
attributable fractions. It also contains sensitivity analyses examining BART
implementation, MCMC configuration, predictive performance, and unmeasured
confounding.

The current primary report is [`study_1/study_1.html`](study_1/study_1.html),
rendered from [`study_1/study_1.qmd`](study_1/study_1.qmd). It uses a
SEED-like **synthetic** dataset, not observed participant-level SEED data.
Its estimates are a software-workflow demonstration, not clinical or
scientific findings about autism. Website copies may lag behind this local
report.

### A3 primary synthetic run

The primary inputs used for A3 are:

| Input | Repository path | Version identifier |
| --- | --- | --- |
| Primary YAML | `study_1/config_1.yaml` | A3 primary; SHA-256 below |
| Synthetic data | `data/synthetic_seed_asd_data.csv` | A2/A3 primary; SHA-256 below |

No separate semantic version tag is embedded in these files; the SHA-256
digests identify the exact inputs:

| Input | SHA-256 |
| --- | --- |
| `study_1/config_1.yaml` | `6acc4d4ad608edc9fba5c340b511ffd8be5ef960c8403fcfb5bdbb1840ac4c62` |
| `data/synthetic_seed_asd_data.csv` | `2e1bfe35d660c134eab429c7ebb6ad38c35df787706f0ed4e4ce056cd512631d` |

The YAML's `data_file` is `../data/synthetic_seed_asd_data.csv`, resolved
relative to the `study_1/` working directory. Verify the input digests before
running:

```powershell
Get-FileHash .\study_1\config_1.yaml -Algorithm SHA256
Get-FileHash .\data\synthetic_seed_asd_data.csv -Algorithm SHA256
```

### Recorded software environment

The A3 render completed with:

| Component | Version |
| --- | --- |
| R | 4.6.1 |
| Quarto | 1.11.9 |
| `dbarts` | 0.9.34 |

The recorded R package versions for the analysis environment are:

| R package | Version | R package | Version |
| --- | --- | --- | --- |
| `tidyverse` | 2.0.0 | `bartCause` | 1.0.10 |
| `BART` | 2.9.10 | `dbarts` | 0.9.34 |
| `flexBART` | 2.0.3 | `posterior` | 1.7.0 |
| `yaml` | 2.3.12 | `mice` | 3.19.0 |
| `knitr` | 1.52 | `officer` | 0.7.6 |
| `flextable` | 0.10.1 | `kableExtra` | 1.4.1 |
| `patchwork` | 1.3.2 | `cowplot` | 1.2.0 |
| `iml` | 0.11.4 | `ggbeeswarm` | 0.7.3 |

Check the installed command-line versions with:

```powershell
Rscript --version
quarto --version
```

`study_1/R/imports.R` currently installs any missing packages from CRAN
(`INSTALL_MISSING <- TRUE`) but does not pin package versions. For an exact
environment reproduction, install the versions listed above before rendering.
There is no package lockfile in this repository, so a fresh install may resolve
newer package versions.

### Clean, isolated primary run

`study_1.qmd` writes to working-directory-relative, hard-coded paths, including
`outputs/models/reference_outcome_bart.rds`,
`outputs/diagnostics/reference/`, and `outputs/*.png`. The QMD reads an
existing model RDS when that path exists. Therefore, Quarto's `--output-dir`
alone does **not** isolate execution or prevent a stale fit from being reused.

Start from a parent directory in Windows PowerShell. The first two commands
clone the `jan-1-milestone-a2-a7` branch and change to its repository root;
the remaining commands create a unique temporary run tree. They copy only the
QMD inputs and R sources, not any prior `outputs/` directory or model RDS.

```powershell
git clone --branch jan-1-milestone-a2-a7 https://github.com/xinyiwang356-web/wadsi.git
Set-Location .\wadsi

$ErrorActionPreference = 'Stop'
$repo = (Get-Location).Path
$runRoot = Join-Path $env:TEMP ("wadsi-a3-primary-" + [guid]::NewGuid().ToString('N'))
$runStudy = Join-Path $runRoot 'study_1'
$runData = Join-Path $runRoot 'data'
New-Item -ItemType Directory -Path $runRoot | Out-Null
New-Item -ItemType Directory -Path $runStudy, $runData | Out-Null

$studyFiles = @(
  (Join-Path $repo 'study_1\study_1.qmd'),
  (Join-Path $repo 'study_1\config_1.yaml'),
  (Join-Path $repo 'study_1\style.css'),
  (Join-Path $repo 'study_1\graphs.png')
)
Copy-Item -LiteralPath $studyFiles -Destination $runStudy
Copy-Item -LiteralPath (Join-Path $repo 'study_1\R') -Destination $runStudy -Recurse
Copy-Item -LiteralPath (Join-Path $repo 'data\synthetic_seed_asd_data.csv') -Destination $runData

$configHash = (Get-FileHash (Join-Path $runStudy 'config_1.yaml') -Algorithm SHA256).Hash.ToLowerInvariant()
$dataHash = (Get-FileHash (Join-Path $runData 'synthetic_seed_asd_data.csv') -Algorithm SHA256).Hash.ToLowerInvariant()
if ($configHash -ne '6acc4d4ad608edc9fba5c340b511ffd8be5ef960c8403fcfb5bdbb1840ac4c62') { throw 'Primary YAML hash mismatch.' }
if ($dataHash -ne '2e1bfe35d660c134eab429c7ebb6ad38c35df787706f0ed4e4ce056cd512631d') { throw 'Primary data hash mismatch.' }

$model = Join-Path $runStudy 'outputs\models\reference_outcome_bart.rds'
if (Test-Path $model) { throw 'Run directory is not clean: model RDS already exists.' }

Push-Location $runStudy
try {
  quarto render .\study_1.qmd --to html --no-cache
  if ($LASTEXITCODE -ne 0) { throw 'Quarto render failed.' }
} finally {
  Pop-Location
}

if (!(Test-Path $model)) { throw 'Expected fresh model RDS was not created.' }
Get-Item $model | Select-Object FullName, Length, LastWriteTime
Get-FileHash $model -Algorithm SHA256
Get-FileHash (Join-Path $runStudy 'study_1.html') -Algorithm SHA256
```

Always use a new run directory for a fresh fit. If you rerender in a directory
that already contains `outputs/models/reference_outcome_bart.rds`, the model
will be loaded rather than refit. Keep each primary and secondary run in its
own isolated directory. Do not use `--output-dir` as a substitute for this
directory isolation.

### A3 outputs and interpretation

The A3 fit used eight chains, 30,000 burn-in iterations, and 1,000 retained
draws per chain. The fresh model SHA-256 was
`3d8b1f3ce2fc23618821dfc389e69a23ceef8920107928202aaa5ff8ca7fcb09`.
Convergence evidence included 5,210 observation-level R-hats with 100% below
1.05 (maximum 1.007785), global mean-fitted-probability R-hat 1.000277, bulk
ESS 8,454, and tail ESS 8,033. Calibration is explicitly **in-sample**; it is
not independent predictive validation.

Shapley calculations use PSOCK workers. Before worker serialization,
`compute_shapley_af()` calls `bart_fit$fit$storeState()` so workers receive the
fitted sampler state. The corrected report has nonzero Shapley contributions;
the result remains a Monte Carlo estimate using 200 sampled profiles, 50
predictor permutations per profile, 50 donor profiles, and six workers. The
refreshed Quarto render completed 57 chunks; it emitted 13 warnings whose
individual messages were not captured.

### Secondary synthetic workflow (A5) - pending

A5 is not complete in this checkout. No finalized secondary-model YAML,
secondary synthetic dataset, or corresponding SHA-256 digests are present, so
this README does not claim that the secondary workflow is currently
reproducible:

| Input | Repository path / version | SHA-256 |
| --- | --- | --- |
| Secondary YAML | Pending A5 | Pending A5 |
| Secondary synthetic data | Pending A5 | Pending A5 |

The old copied config at
`study_1/outputs/seed_synthetic_main_qmd/config_1.yaml` and the sensitivity
documents `study_1/study_1_proxy.qmd` and
`study_1/study_1_sensitivity.qmd` are not approved A5 secondary-model inputs.
After A5 is finalized, replace the pending entries above with the exact paths,
input/version tags, hashes, and render command. Run the secondary model in a
separate clean directory using the same isolation procedure; do not share the
primary model or output directory. A6 remains a draft until those A5 details
are recorded.

## Repository structure

- `study_1/`: analysis documents, R functions, configuration, and rendered
  output for Study 1
- `docs/`: source for the WADSI website and the GitHub Pages copies of the
  rendered reports
- `old/`: archived project files

Observed SEED participant data and fitted model RDS files are not included in
the repository. The synthetic CSV is included for workflow reproduction and
must not be represented as observed SEED data or as clinical evidence.

## Website

Visit the [WADSI website](https://cochran4.github.io/wadsi/) for project news
and background information.

## License

Code and other repository materials are available under the terms in
[`LICENSE`](LICENSE).
