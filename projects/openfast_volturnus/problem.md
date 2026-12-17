# OpenFAST time-domain bending on VolturnUS-S

Which environmental inputs drive the largest absolute fore-aft tower-base moment on the IEA 15 MW turbine over a fixed record? This example uses [mcFAST](https://github.com/Hugo-build/mcFAST) to launch the UMaineSemi model. Start with a smoke run. The sensitivity study is a proposed experiment pending budget approval.

## What varies

For comparison with the [RAFT case](../raft_volturnus/problem.md), assume the same independent uniform inputs. These ranges describe an exploratory design. They can include unrealistic combinations of wave height and period. Check site conditions and model applicability before using the design for engineering decisions.

| Input | Assumed range | OpenFAST setting |
|---|---|---|
| U | 4–25 m/s | TurbSim URef at 150 m |
| Hs | 4–10 m | SeaState WaveHs |
| Tp | 7–16 s | SeaState WaveTp |

## Wind and wave assumptions

The adapter uses [mcFAST’s TurbSim generator](https://github.com/Hugo-build/mcFAST/blob/093e0bf875be994f0a1e3c91c679927ba7bb39e2/scripts/generate_turbsim_inputs.py) with IEC Kaimal normal turbulence (NTM, category B), a 0.12 power-law shear exponent and a 0.05 s time step. It restores the full sampled URef after mcFAST rounds the speed. TurbSim generates a fresh binary field for each sample. InflowWind reads it via WindType 3 and FileName_BTS. The finite-record hub mean can differ from URef.

The adapter resets SCMod1–3, InCDec1–3 and CohExp to the [TurbSim IEC Kaimal defaults](https://www.nlr.gov/docs/libraries/wind-docs/turbsim_v2-00-pdf.pdf#page=36). The u component uses IEC spatial coherence. The v and w components retain turbulence with identity spatial coherence. Verify these choices in wind.sum. The original ETM template's custom GENERAL parameters caused a Cholesky failure at the lowest frequency in the lateral component during the long sweep.

The study grid has 49 lateral by 49 vertical points over 320 m by 296 m, centered at 150 m. The lateral span of ±160 m leaves room beyond the nominal rotor. The vertical span of 2–298 m includes the lowest tower node at 15 m and stays above water. This expands the supplied 252 m square template. Numeric UsableTime requests the simulation duration with TurbSim’s additional advection allowance. Check grid coverage for platform excursions at extreme conditions and test spatial resolution before interpreting loads.

SeaState uses JONSWAP (WaveMod 2) with an assumed fixed peak enhancement factor of 3.3 (WavePkShp). Wind (101, RANLUX) and wave (-561580799, RANLUX) seeds stay fixed across samples. Sensitivities are conditional on these seeds. Repeat with independent seed pairs to assess realization effects.

The proposed study simulates through 800 s and saves 200–800 s. Check the assumed startup exclusion against longer histories before interpreting peaks. Take the maximum absolute sampled ElastoDyn TwrBsMyt over that window and convert kN·m to N·m. RAFT estimates a statistical mean ± 3σ envelope. Its ranking can motivate comparisons, but its loads cannot validate this finite-record maximum.

## Install for CLI use

From the autoGSA root, use a sibling checkout or set MCFAST_ROOT to an existing configured checkout. For a fresh checkout with uv and Conda available, follow the [mcFAST installation guide](https://github.com/Hugo-build/mcFAST/blob/093e0bf875be994f0a1e3c91c679927ba7bb39e2/README.md). The CLI needs no web build or server.

```bash
uv sync --locked
git clone https://github.com/Hugo-build/mcFAST.git ../mcFAST
(
  cd ../mcFAST
  git checkout 093e0bf875be994f0a1e3c91c679927ba7bb39e2
  uv sync --locked
  conda create --yes --prefix .openfast/conda-4.2.1 --channel conda-forge --override-channels openfast=4.2.1
  conda install --yes --no-deps --prefix .openfast/conda-4.2.1 --channel conda-forge --override-channels rosco=2.10.1
  conda install --yes --prefix .openfast/conda-4.2.1 --channel conda-forge --override-channels zeromq=4.3.5
  cp scripts/openfast .venv/bin/openfast
  chmod +x .venv/bin/openfast
  uv run python scripts/fetch_iea15mw.py
)
```

The OpenFAST Conda package also provides bin/turbsim. The fetcher prepares the v1.1.17 deck for OpenFAST 4.2 and points ServoDyn to ROSCO. Keep this checkout separate from autoGSA. The adapter runs mcfast-run in mcFAST's uv environment on a temporary deck copy per sample.

## Check the setup

```bash
uv run python projects/openfast_volturnus/model.py
uv run python projects/openfast_volturnus/model.py --smoke --sample 10 6 12
```

The first command stages the study inputs and checks CLI paths without running either solver. The second runs TurbSim and OpenFAST over 0–10 s including startup. It uses a coarser 17 × 17 grid on the same footprint for speed. Never train on smoke peaks.

Each simulation prints a unique runs/openfast_samples directory. Inspect wind.in, wind.sum, wind.log and the staged SeaState and InflowWind files alongside console.log, the mcFAST manifest and binary load output. The temporary .bts field is discarded after the run. Successful extraction writes results.json with the peak and wind statistics after checking the time grid, units, moment history and finite, varying Wind1VelX at hub height.

Inspect console.log even after normal termination. The turbulent smoke run showed AeroDyn limiting the dynamic inflow time constant at high induction. MoorDyn rejected FX, FY and FZ output labels without object IDs. Check whether induction limiting persists beyond startup and resolve the mooring output requests before relying on those channels.

## Study after approval

Budget for full-resolution TurbSim generation per sample in addition to OpenFAST. Allow for 26 training simulations including the initial 12, plus 20 separate holdouts, each running through 800 s. Confirm this cost and the assumed input laws first. Use a log-space Gaussian process and emphasize high amplitudes during acquisition. No independent Sobol reference is configured.

```bash
skill=.claude/skills/surrogate-gsa
uv run python "$skill/scripts/run_gsa.py" --project projects/openfast_volturnus
```

Review solver logs, held-out accuracy, checkpoint stability and estimator agreement. Fill notes.json from the template for the exact run ID using only that run's results.json. Render with `uv run python "$skill/scripts/render_report.py" --run runs/openfast_volturnus/<run-id> --tests` after substituting the run ID. Bootstrap intervals cover only Monte Carlo error on the surrogate. They omit surrogate error and variation across wind and wave seeds.

## Long-record active Kriging study

For the full-duration three-input sensitivity campaign with the corrected sweep settings, use the [AK-GSA project](ak_gsa/problem.md). The short study above uses a different grid and analysis window.

## Parallel wind-speed sweep

This separate experiment varies URef from 6 to 24 m/s in steps of 2 m/s. Hs stays at 6 m, Tp at 12 s and JONSWAP γ at 3.3. The seeds, grid and turbulence model stay fixed across wind speeds. This screening sweep uses 25 × 25 points over the same 320 m by 296 m domain with a 0.05 s TurbSim interval. OpenFAST still integrates at 0.025 s. The coarser field resolves less spatial detail. Check load sensitivity to grid and time resolution before using the peaks for design. Avoid pooling these cases with the 49 × 49 study. The wind statistics still depend on URef. Each simulation runs from the initial conditions in the deck through 4,000 s. The recorded window is 200–4,000 s. WaveTMax is extended to 4,000 s for every case, which changes the frequency spacing compared with the short example. Use this sweep for response comparisons only. It cannot estimate multivariate Sobol indices.

From the repository root, check all inputs with `uv run python projects/openfast_volturnus/wind_sweep.py --dry-run`. To start a **new** sweep after confirming resources, omit the dry-run flag. The default requests one single-threaded worker per speed. Use --workers to reduce concurrency on smaller machines. The worker count is bounded by 85% of the available logical CPUs rounded down, with a minimum of one. Check RAM before increasing concurrency. Full-resolution fields are memory intensive. The working directories use disk space under runs/openfast_wind_sweep.

Each run has settings.json and one directory per started speed. Check wind.log during TurbSim and openfast/console.log during time integration. The runner keeps wind.bts for reuse and writes validated peaks to each openfast/results.json. The final results.json at the sweep root collects the case statuses and peaks. Inspect any error logs and compare the completed count with the requested speeds before interpreting the sweep.

For the background Linux user service, use `systemctl --user status autogsa-wind-4000-grid25-iec` for live status and `journalctl --user -u autogsa-wind-4000-grid25-iec` for the log. The service is transient. Rebooting or terminating the user session can interrupt the run.
