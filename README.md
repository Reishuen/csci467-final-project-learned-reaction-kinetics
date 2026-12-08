# Learning Solid-State Reaction Kinetics from In-Situ XRD

Code and data for my CSCI 467 (USC, Fall 2026) final project. A kinetic Monte Carlo "physics twin" of the
reaction BaCO3 + TiO2 -> BaTiO3 learns its reaction barriers from in-situ XRD scans by Bayesian updating. A GP fitted
to its residuals forms a hybrid. Both are compared with ReactCA (Gallant et al., 2025), a black-box GP and GP-based
Bayesian optimization. The report is in [`paper/`](paper/).

## Layout

```
paper/                  report source (main.tex, main.bib) and figures; figures.py and fig1.py rebuild Figures 1-3
reaction/
  rxca2.c, rxca3.c      C kinetic Monte Carlo cores (rxca3.c: composition-conserving version used by the twin)
  compare_reactca*.py   phase data, thermodynamics and the ReactCA comparison the twin builds on
  compare_reactca2.json digitized ReactCA prediction and experiment for Recipe I (from Gallant et al., 2025, Fig. 4)
  phases.json           MLIP (MACE-MP-0) energies and volumes of the six phases
  mlip_phases.py, neb_vba5.py   MLIP phase energies and the NEB Ba-vacancy barrier used as the prior (need MACE)
  twin/
    recipeI_xrd.csv     the dataset: 16 digitized in-situ XRD scans, mole fractions of six phases
    forward.py          forward model: run the kMC for a parameter set and temperature programme
    twin.py             prior, likelihood, population Monte Carlo helpers
    realdata.py         black-box GP baseline and scoring
    campaign.py         closed-loop campaign machinery (Thompson sampling, GP Bayesian optimization, grid sweep)
    forward2.py, model2.py   refined physics (phase-specific interface energies, XRD-invisible Ba reservoir)
    final_replay.py     rolling-origin replay of the 16 scans for any twin variant
    hybrid.py           twin + GP-on-residuals hybrid, scored against twin, GP and prior
    reactca_baseline.py ReactCA baseline scored on the same scans
    fresh_labs.py       closed-loop campaigns on 24 fresh simulated labs
    summarize.py        builds out/summary.json (Table 2 of the report)
    fig_phantom.py      Figure 4
    out/                all results used in the report (JSON)
src/nucleation_no/      small plotting helper imported by compare_reactca2.py
```

## Setup

```bash
pip install -r requirements.txt      # numpy, scipy, scikit-learn, matplotlib, scikit-image
```
A C compiler (`cc`) is needed; the kMC libraries are compiled automatically on first import.

## Reproducing the results

All commands run from `reaction/twin/`. Saved outputs are already in `out/`, so steps can be skipped.

```bash
# 1. Twin replays on the real XRD (one to three minutes each)
python3 final_replay.py v1 2048 0                       # twin
ROUNDS=8 python3 final_replay.py gamma 2048 0           # twin + phase-specific interface energies
ROUNDS=8 python3 final_replay.py hidden 2048 0          # twin + XRD-invisible Ba reservoir
ROUNDS=8 python3 final_replay.py v2 2048 0              # both (poorly sampled; not reported)
HIDE_B2T=1 python3 final_replay.py v1 2048 0            # twin with Ba2TiO4 treated as XRD-invisible (Discussion)

# 2. Hybrid, GP and prior, scored on unseen scans
for t in v1_2048_0 gamma_2048_0_r8 hidden_2048_0_r8 v2_2048_0_r8; do python3 hybrid.py out/replay_$t; done

# 3. ReactCA baseline
python3 reactca_baseline.py

# 4. Tables and figures
python3 summarize.py                                    # Table 2 -> out/summary.json
python3 fig_phantom.py                                  # Figure 4 (needs the .npz files from step 1)
cd ../../paper && python3 figures.py && python3 fig1.py # Figures 1-3

# 5. Closed-loop campaigns on fresh simulated labs (Table 3); particle predictions are computed in 16 chunks
cd ../reaction/twin
for c in 0 1 2 3 4 5 6 7; do python3 fresh_labs.py prior:$c; python3 fresh_labs.py post:$c; done
python3 fresh_labs.py run                               # -> out/fresh_labs.json
```

`step.sh` resumes a replay in slices (`BUDGET` seconds each), for machines that cap run time.

## Data

`reaction/twin/recipeI_xrd.csv` was digitized from the published in-situ XRD of BaTiO3 Recipe I
(Gallant et al., *Chem. Mater.* 2025, 37, 210; experiment from McDermott et al., *ACS Cent. Sci.* 2023, 9, 1957),
with an error of about ±0.02 in mole fraction. `digitise_xrd.py` documents how; the source figure is not included.
