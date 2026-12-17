# Results kept from the runs of the thesis

Small summaries that the simulations, the training runs and the figure scripts of the thesis wrote.
There are no weights and no simulated data here. The notebooks and `scripts/thesis_figures.py` read
these files. The scripts in `scripts/figures/` write them again when they are run: those with an option
`--to` can write elsewhere, the others overwrite what is kept here.

The date in a name is the day the file was written. Fields named `commit` are short hashes of the
author's development history and do not refer to commits of this repository. Paths that start with
`../vsgnn_data` or `../vsgnn_runs` are the data and runs folders beside the repository.

## Simulations and the data set

| File | Written by | Holds |
|---|---|---|
| `intensity_*.json` | `vsgnn intensity --out` | what each training and validation record does to each bridge at the intensity of the thesis: uplift, pounding, contact shares |
| `survey_modes_*.json`, `survey_caps_*.json`, `survey_steps_*.json` | `vsgnn survey ... --out` | many runs side by side: the nonlinearity modes, the cap on the vertical component, the time step against the duration of hard landings |
| `hardware_check_*.json` | `vsgnn hardware simulation --out` | time and size of the data generation on the machine of the thesis |
| `dataset_*.json` | `vsgnn dataset --out` | the generated data set: runs, size, contact shares, the split, contact windows, the normaliser |
| `core_*.json` | `vsgnn core --out` | the physics core against OpenSees: matrices, linear runs, stored forces fed in, the cost of a force error, the floor with design parameters |
| `oracle_*.json`, `oracle_records_*.json` | `vsgnn oracle --out` | the true bearing laws in closed loop with the core, for several ways of coupling |
| `timing_2026-12-14/` | `python experiments/run.py <config> --timing N --out FILE` (to a file outside the repository, copied here) | what a training batch and a validation cost for each model |

Where two or three files of one kind exist, the later one (a higher date, or a `b` after it) was written
after a setting changed. `dataset_2026-12-14.json` describes the data set with the normaliser that the
training runs used; the two earlier ones are read by `scripts/figures/data_set.py` and
`scripts/figures/graphs.py`.

The intensity, survey and hardware files were written with a model step of 2 ms, and the surveys with a
step rule of 10 steps per hard landing. The data set, every training run and every later file use the
settings of `baseline.yaml`: a step of 1.5 ms and a rule of at least 8 steps for 98 % of the hard
landings. Running the commands today therefore gives other numbers for these files, and for
`figures/simulations/`, which is drawn from them.

## Training runs

One folder per group of runs. For every run:

- `<run>.run.json`: what the run was (its config, its seeds, the sensors, the number of weights, what it cost);
- `<run>.results.json`: the loss and the validation rollout of every epoch, the kept epoch, and the full
  evaluation of the kept checkpoint on the validation events (Loma Prieta);
- `<run>.final.json`: the evaluation on the test record San Fernando, for the runs of packages 3 and 3b.

| Folder | Runs |
|---|---|
| `black_box_2026-12-14/` | the first short trainings of the black box, two smoke runs and a run that measured the cost of a run |
| `hybrid_2026-12-14/` | the first short trainings of the hybrid: difference or real force, with or without state noise, three weights of the force term, and a second repetition of four of them |
| `package_1_2026-12-14/` | package 1: the black box, the hybrid at three learning rates; `timings.json` and `projection.json` are the time estimates for the later packages |
| `package_2_2026-12-14/` | package 2: message passing, sensors, an unseen earthquake, an unseen bridge, stage 2, the black box at the falling learning rate; and one single run, `s12_d68_hybrid_stage2`, a short stage-2 hybrid that checks the damping update |
| `package_2b_2026-12-15/` | package 2b: the unseen-bridge test with two training bridges |
| `package_3_2026-12-15/` | package 3: the main comparison after six epochs, and the stage-2 pair |
| `package_3b_2026-12-15/` | package 3b: the main comparison after twelve epochs |

`results.csv` in the folders of packages 1, 2, 3 and 3b is the table of every run of the packages that was finished when the
folder was written, one row per run (so the table of a later package holds the earlier runs too).

The runs of `black_box_2026-12-14/` and `hybrid_2026-12-14/` and the run `s12_d68_hybrid_stage2` were
single runs, started with `python experiments/run.py <config> --set field=value ... --run-dir ../vsgnn_runs/<run name>`
(the figure scripts look them up by that name).
The `config` in each `run.json` holds every setting. Against the experiment files they differ as follows:

| Run | Experiment file | Changed with `--set` |
|---|---|---|
| `s8_bb_stage1` | `black_box.yaml` | nothing |
| `s8_bb_auto` | `black_box.yaml` | `training.state_noise=auto` |
| `s8_cost_alone` | `black_box.yaml` | `data.subset_size=16`, `training.optimiser.epochs=2` |
| `s8_smoke_stage1`, `s8_smoke_stage2` | `smoke.yaml` | `infra.device=cpu`, `training.state_noise=0.00466`; for stage 2 `graph.parameter_source=design` |
| `s10_hyb_<force>_<noise>_wf<w>_r<k>` | `hybrid.yaml` | `model.hybrid.support_force=<force>` (`difference` or `real`); `training.state_noise=0.0` where `<noise>` is `none`; `training.loss_weights.force=<w>`; `training.repetition=<k>` |
| `s12_d68_hybrid_stage2` | `hybrid.yaml` | `graph.parameter_source=design`, `training.optimiser.schedule=exponential`, `training.optimiser.epochs=6` |

Apart from `s8_bb_stage1` and the two `s8_smoke_*` runs, each run also carries a name of its own
(`experiment.name` in its `run.json`).

The searches over training settings in `figures/first-black-box/numbers.json` were runs of the same
kind on 48 windows for 8 epochs; their names are in `scripts/figures/first_black_box_runs.json`,
with what each varied. Their records are not kept here, nor those of `s8_bb_rep1`, `s8_bb_1span` and
`s8_bb_3span`; the numbers file holds what they scored.

An evaluation gives, for the model and for a bridge that does not move (`frozen`), the RMSE in mm and the
NMSE of the displacements per group of joints (`all`, `measured`, `unmeasured`, `support`): over the whole
rollout, one step at a time, by how long the rollout has run, and during contact and elsewhere.

## The numbers behind the figures

`figures/<name>/` holds what the script of that name in `scripts/figures/` computed for its figures
(`numbers.json`, or one file per analysis); a folder has hyphens where its script has underscores. The
folders `package-2b` and `unseen-bridge` belong to `package_3.py`, which makes those two analyses as well.
