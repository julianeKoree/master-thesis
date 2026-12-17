# Physics-Guided Graph Neural Networks for Virtual Sensing in Structural Dynamics

Code of the Master's thesis of Julian Eckinger, ETH Zürich, Institute of Structural Engineering (IBK), 2026.
Supervisor: Prof. Dr. Eleni Chatzi.

The release [`thesis-submission`](https://github.com/julianeKoree/master-thesis/releases/tag/thesis-submission)
holds the code in the state on which the results of the thesis are based.

## What this is

A bridge carries a few accelerometers. The thesis estimates the displacement of every joint from their
readings and from the ground acceleration ("virtual sensing"). The structures are Warren truss bridges
with one, two and three spans, on bearings that can lift off and with stops that can close, shaken by
earthquake ground motion. All data is simulated with OpenSeesPy.

Two models are compared:

- a **black box**: a graph neural network that estimates the displacements step by step and knows the
  bridge only as a graph;
- a **hybrid**: a differentiable physics core that integrates the linear bridge, plus a graph network
  that supplies only the nonlinear part of the bearing forces.

## Contents

```
src/vsgnn/               the Python package: bridges, bearings, simulation, data generation, data set,
                         graphs, the two models, training, rollout, error measures, plots
experiments/
  configs/               one YAML file per experiment; baseline.yaml holds every default
  packages/              the lists of runs of the thesis (packages 1, 2, 2b, 3, 3b)
  run.py                 train and validate one experiment
  batch.py               run a list of experiments side by side, evaluate on the test record, write a table
scripts/
  convert_records.py     raw earthquake records -> data/seismic_records/processed
  figures/               the scripts that made the figures and numbers of the thesis, with their run lists
  thesis_figures.py      the summary figures of the results chapter, in one style
data/seismic_records/    the earthquake records, raw and processed, and where they come from
results/                 what the runs of the thesis recorded: scores per epoch, evaluations, the numbers
                         behind the figures (JSON and CSV, no weights; of a time history only
                         which event, stretch and joints it shows)
notebooks/               four guided tours through the code and the results
```

## Terms

- **Version of a bridge.** Each bridge exists as designed and in five as-built versions (seeds 0 to 4), in
  which masses, stiffnesses and bearing values are drawn around their design values.
- **Mode.** Which nonlinearity is switched on in a simulation: `vertical` (bearings can lift),
  `horizontal` (stops can close) or `both`. The thesis trains on `both`.
- **Contact.** A time step at which a bearing of the bridge is lifted or a stop is closed. A **hard
  landing** is a bearing coming down again after a lift; a **hop** is one such lift of a support.
- **Window.** A stretch of 15 s cut from a training run. The 2-span has 2,880 training windows; a run
  trains on a fixed subset of them: 96 in the first trainings, 48 in the searches over training
  settings, 288 in packages 1, 2 and 2b, 576 in packages 3 and 3b.
- **Stage 1 and stage 2.** In stage 1 (the main comparison) the models are given masses, stiffnesses and
  damping of each version as built. In stage 2 they are given the design values and estimate the damping.
- **Rollout.** A model stepped through an event from rest, fed its own previous estimates. All results
  are rollout errors over whole events, mostly as RMSE in mm on the joints without a sensor.
- **Package.** A list of training runs that were run together (packages 1, 2, 2b, 3 and 3b). "Package 4s"
  in the thesis is a set of scoring jobs on existing runs, without training.

## Install

The thesis was made with Python 3.12 on macOS (Apple silicon). `requirements.txt` pins every package;
the ones that matter most are numpy 2.5.2, scipy 1.18.1, OpenSeesPy 3.8.0.0, PyTorch 2.14.0 and
PyTorch Geometric 2.8.0.post1.

```bash
git clone https://github.com/julianeKoree/master-thesis.git
cd master-thesis
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install --no-deps -e .          # the package vsgnn and the command `vsgnn`
vsgnn config | head                 # prints the baseline configuration if everything is in place
```

Commands that load PyTorch Geometric first print a `FutureWarning` that `torch.jit.script` is
deprecated. It comes from that library and does no harm.

On Linux or Windows, `requirements.txt` does not install as it is: delete its lines `openseespymac`
and `appnope`, or skip the file and run `pip install -e ".[notebooks]"`, which takes the five core
packages at the pinned versions from `pyproject.toml` and what the notebooks need. Expect slightly
different numbers. On a Mac, PyTorch 2.14 and OpenSeesPy 3.8 are built for Apple silicon only, and
PyTorch 2.14 needs macOS 14 or later.

If `import vsgnn` stops working on macOS a while after the install, the repository probably lies in a
folder that iCloud Drive syncs (Desktop, Documents): macOS hides the file that an editable install relies
on. Move the repository elsewhere, or run with `export PYTHONPATH=$PWD/src`.

**Where generated files go.** Simulated data, weights, checkpoints and logs are never written into the
repository; the code refuses to. By default they go to two folders beside it, `../vsgnn_data` and
`../vsgnn_runs`. Set `VSGNN_DATA_DIR` and `VSGNN_RUNS_DIR` to put them elsewhere.

## Start here: the notebooks

Each notebook calls the package step by step, explains what happens, and links to the file that does the
work. Each has a switch `QUICK` in its first code cell. With `QUICK = True` it runs from top to bottom in a
few minutes on a small data set that it simulates itself in a temporary folder; the outputs kept in the
repository are from such a run. With `QUICK = False` it does the full run of the thesis; notebooks 02 to 04 then need the full data
set (notebook 01 or `vsgnn generate`). Whatever the
switch says, each notebook also draws the results of the thesis from the summaries in `results/`.

| Notebook | What it shows | Quick | Full |
|---|---|---|---|
| [`01_data_generation`](notebooks/01_data_generation.ipynb) | the bridges, the earthquake records, one simulation, how the data set is built | under 1 min | 42 min with 12 processes, 232 GB |
| [`02_black_box_model`](notebooks/02_black_box_model.ipynb) | the bridge as a graph, the inputs, the black box, one training run, its results | 1 min | 2 h 39 min |
| [`03_hybrid_model`](notebooks/03_hybrid_model.ipynb) | the physics core against OpenSees, the hybrid, one training run, its results against the black box | 2 min | 3 h 9 min |
| [`04_training_strategies`](notebooks/04_training_strategies.ipynb) | state noise, learning-rate schedule, more data and repetitions, longer training, each against the step before | 5 min | about 10 h after 02 and 03, about 15 h without |

Open them in VS Code with the interpreter of `.venv`, or install JupyterLab into the environment
(`pip install jupyterlab`, then `jupyter lab notebooks/`). To run one from the command line:

```bash
cd notebooks && jupyter execute --inplace 01_data_generation.ipynb
```

## Reproducing the thesis

Run the steps in this order.

**1. The data set** (2,430 simulations, 42 min with 12 processes, 232 GB):

```bash
vsgnn generate              # simulates every run that has no file yet; can be stopped and started again
vsgnn dataset               # summary: sizes, contact shares, the split, the normaliser
```

The generation keeps 200 GB of the disk free (`storage.min_free_gb` in `baseline.yaml`) and starts no
further run once that reserve would be touched. Have about 440 GB free, or lower the reserve with
`vsgnn generate --set storage.min_free_gb=20`.

**2. Training.** One experiment is one YAML file in `experiments/configs/`. A package is a list of
experiments that train side by side, one CPU core each:

```bash
python experiments/run.py experiments/configs/p3_hybrid.yaml               # one run, in a new folder of ../vsgnn_runs
python experiments/batch.py start experiments/packages/package_1.yaml      # a list of runs, in the background
python experiments/batch.py status experiments/packages/package_1.yaml
```

- `batch.py start` and `batch.py final` need a git clone without uncommitted or untracked files, because
  every run records the commit it was made with. Running a notebook in place or a figure script changes
  files in the repository: commit or stash first. `start --dirty` overrides this for a trial.
- `start` keeps the machine awake with `caffeinate`, which exists on macOS only. Elsewhere use
  `python experiments/batch.py run <list>`, which runs the same list in the foreground.
- A list can be started again: finished runs are left alone and interrupted ones go on. A single run goes
  on with `python experiments/run.py <config> --run-dir <its folder> --resume`.
- A run of the main comparison needs 9 to 14 GB of memory, the stage-2 hybrid and the continued hybrids
  up to 20 GB. Lower `at_once` in a package file on a machine with less than 48 GB.

The packages of the thesis: `package_1` (the learning rate of the hybrid), `package_2` (message passing,
sensors, an unseen earthquake, an unseen bridge, stage 2 for the black box, and the black box at the
falling learning rate), `package_2b` (the unseen-bridge test with two training bridges), `package_3` (the
main comparison: three repetitions per model, and both models in stage 2), `package_3b` (the main
comparison continued for six epochs; it needs the finished runs of package 3).

The first short trainings of each model and the searches over training settings were single runs,
started with `experiments/run.py`, `--set` and `--run-dir ../vsgnn_runs/<run name>` (the figure
scripts look these runs up by name). `results/README.md` lists how the first trainings differ from
their experiment files. The records of the searches, and of three further first runs
(`s8_bb_rep1`, `s8_bb_1span`, `s8_bb_3span`), are not in `results/`:
`scripts/figures/first_black_box_runs.json` names each run and what it varied, and
`results/figures/first-black-box/numbers.json` holds what it scored.

**3. The evaluation on the test record.** San Fernando is opened once per list that names it
(packages 3 and 3b), after all its runs have ended:

```bash
python experiments/batch.py final experiments/packages/package_3.yaml
```

**4. Figures and numbers.** Each script in `scripts/figures/` reads the trained runs it needs from the
runs folder, writes its figures and a JSON file with the numbers behind them to `results/figures/`, and
says in its first lines what it reads. Its run list (`*_runs.json`) says which run is drawn under which
name. Run without `--to`, or where a script has no such option, a script overwrites the numbers kept
in `results/figures/`; with `--to` it writes to another folder. The package scripts and
`first_hybrids.py` also copy the records of the runs they read (`run.json`, `results.json`,
`final.json`, `results.csv`) into that folder, over those kept in `results/<group>_<date>/`;
`first_black_box.py` always copies its records into `results/black_box_2026-12-14/`.

| Script | Figures of the thesis | Needs |
|---|---|---|
| `simulations.py` | a three-minute training run; share of contact steps per record and mode; Husid curves of the synthetic records | nothing; simulates for a few minutes |
| `data_set.py` | duration of the hard landings in the data set | the data set |
| `physics_core.py` | the physics core against OpenSees; the sensor layouts | the data set |
| `graphs.py` | the three bridges as graphs | the data set |
| `oracle.py` | the oracle: the true bearing laws in closed loop with the core | nothing; simulates for about four minutes |
| `first_black_box.py`, `first_hybrids.py` | numbers of the first short trainings (the training recipe) | those single runs (`s8_*`, `s10_*`) |
| `package_1.py` | the highest hop of the light abutment | package 1 and the first black box (`s8_bb_stage1`) |
| `package_2.py` | an earthquake never trained on | packages 1 and 2 and one single run (`s12_d68_hybrid_stage2`) |
| `package_3.py package-3` | displacement histories on San Fernando | package 3 and its evaluation |
| `package_3.py unseen-bridge`, `package_3.py package-2b` | numbers of the unseen-bridge tests | packages 1 and 2; package 2b |
| `package_3b.py package-3b` | numbers of the main comparison after twelve epochs | packages 2b, 3 and 3b, their evaluations, and the data set |
| `package_3b.py stage-2`, `package_3b.py split-oracle` | the stage-2 hybrid on a version it has not seen; numbers of a test of splitting the bridge | package 3; the data set |
| `package_4s.py <analysis>` | the test bridges; numbers for held-back versions, Hector Mine and the unseen bridges | packages 1 to 3b, depending on the analysis; simulates the test bridges |
| `away_from_contact.py <analysis>` | the network's force over one event; numbers of the error by phase | package 3b and its evaluation |
| `../thesis_figures.py` | the summary figures of the results chapter (main comparison, epochs, phases, message passing, sensors, Hector Mine, transfer, stage 2) | nothing: the numbers are typed in from `results/` |

```bash
python scripts/figures/package_3b.py package-3b
python scripts/figures/away_from_contact.py away-from-contact
python scripts/thesis_figures.py ../figures_out results/figures/package-1/numbers.json
```

### How long the full runs take

Measured on a Mac mini M4 Pro (12 cores, 48 GB). A run trains on one CPU core; a package runs up to
eight side by side.

| Step | Wall time |
|---|---|
| data set (2,430 runs, 112 h of simulated time, 12 processes) | 42 min |
| package 1: black box, hybrid at three learning rates (288 windows, 12 epochs) | 3 h 16 min |
| package 2: twelve runs | 5 h 53 min |
| package 2b: two runs on two training bridges | 2 h 36 min |
| package 3: the main comparison, three repetitions per model, and the stage-2 pair (576 windows, 6 epochs) | 6 h 34 min |
| package 3b: the six runs of the main comparison continued for 6 epochs | 3 h 42 min (3 h 54 min with a trial of the memory use before it and the second evaluation on San Fernando) |
| one black box / one hybrid of the main comparison, 6 epochs (as part of package 3) | 2 h 39 min / 3 h 9 min |
| `away_from_contact.py away-from-contact` on six trained models | 9 min |

## Results kept in the repository

Trained weights, checkpoints and the generated data set are not in the repository. `results/` holds
what the runs of the thesis recorded, so that the tables and most figures can be checked and redrawn
without training; `results/README.md` says what each file is. Figures that need a trained model to be
rolled out again require steps 1 to 3 first.

The figure scripts were run again with the trained runs of the thesis, on the released code or on an
earlier state of it that differs only in comments, messages, figure labels and key names:

- **Gave the recorded numbers again** (every number that both files hold agrees to a relative 1e-6): `physics_core.py`, `package_4s.py bridges`, `package_1.py`, `package_3b.py package-3b`, `package_3.py package-3`, `oracle.py`, `first_black_box.py`, `first_hybrids.py`, `package_2.py`, `away_from_contact.py force-of-event`, `package_3.py package-2b`, `package_3.py unseen-bridge`, `package_3b.py split-oracle`, `package_3b.py stage-2`, `package_4s.py hector-mine`, `package_4s.py boundary-zone`, `away_from_contact.py away-from-contact`, `package_4s.py symmetric-events`, `package_4s.py held-back`, `package_4s.py symmetric-haunch`, `package_4s.py symmetric-lens`. For `package_4s.py held-back`, `package_4s.py symmetric-haunch`, `package_4s.py symmetric-lens`, which first make sure the simulated data they score on exists, only the bookkeeping of that step differs (when it ran, on which commit, how long it took, how much disk was left).
- **Ran, with numbers that differ for a known reason:** `graphs.py` (the graphs are the same; the list of input features grew afterwards, and its message-passing check was made when the baseline network had 4 layers of width 128, where it now has 3 of width 48); `data_set.py` (the sensor layout changed afterwards); `simulations.py` (its three thesis figures were drawn when the step of the models was 2 ms; the release has 1.5 ms).
- **Ran and drew their figures** (they write no numbers): `away_from_contact.py away-from-contact-figures`, `thesis_figures.py`.

## Reproducibility

- **Seeds.** Every random draw comes from one registry (`src/vsgnn/seeds.py`): one master seed and a
  named stream per purpose (synthetic records, bridge versions, sensor layout, weights, order of the
  samples, state noise). A repetition of a run changes only the streams of the weights, the order and
  the noise.
- **Data generation** is deterministic: the same code on the same library versions writes the same runs.
- **Training.** The runs of the thesis used one thread (`infra.threads: 1`). With that setting a run
  gives the same numbers every time on the same machine and library versions. On other hardware, other
  operating systems or other versions of PyTorch the numbers may differ slightly from the thesis, and
  with more threads a run is not repeatable bit for bit. Differences should lie well within the scatter
  between the three repetitions of the main comparison.

## The earthquake records

Six recorded earthquakes are the source of every ground motion: Imperial Valley 1940 (El Centro), Kern
County 1952, Landers 1992 and Hector Mine 1999 for training, Loma Prieta 1989 for validation, San
Fernando 1971 as the test record. The models train on three-minute synthetic runs made from the four
training records (ten per record, with nearly the same spectrum and other phases); the records as
recorded serve for validation, for the test and for further scoring. The raw files and the arrays made
from them are in `data/seismic_records/`; `data/seismic_records/README.md` lists station, source and
format of each.

## Citing

The thesis:

> Eckinger, J. (2026). *Physics-Guided Graph Neural Networks for Virtual Sensing in Structural
> Dynamics.* Master's thesis, Institute of Structural Engineering (IBK), ETH Zürich.

This code: see `CITATION.cff`, or

> Eckinger, J. (2026). Code for the Master's thesis "Physics-Guided Graph Neural Networks for Virtual
> Sensing in Structural Dynamics". GitHub release `thesis-submission`,
> https://github.com/julianeKoree/master-thesis/releases/tag/thesis-submission

The thesis builds on PiGGO:

> Haywood-Alexander, M., Duthé, G., & Chatzi, E. (2026). *PiGGO: Physics-Guided Learnable Graph Kalman
> Filters for Virtual Sensing of Nonlinear Dynamic Structures under Uncertainty.* arXiv:2604.26593.

## Acknowledgements

- The hybrid follows the additive force split of PiGGO, and the edge-wise spring model of its physics
  core follows the PiGGO code of Marcus Haywood-Alexander: https://github.com/MarcusHA94/struct-pggnode.
  That code is not part of this repository.
- The message-passing models are structured like the GNN tutorial of Gregory Duthé
  (https://github.com/gduthe/gnn_tutorial).
- The first OpenSees model of the bridge was set up following the Warren truss example of Salar Delavar
  Ghashghaei (https://github.com/salardelavar/OPENSEES_SALAR).
- The simulations use OpenSees and OpenSeesPy (McKenna, 2011; Zhu, McKenna & Scott, 2018).

## Licence

The code is released under the MIT licence (`LICENSE`). The earthquake records in
`data/seismic_records/` belong to their providers and are not covered by it; see the README there.
