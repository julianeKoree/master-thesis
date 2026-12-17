"""What the four notebooks share: the settings of quick mode, a small data set, a training run that is
read if it is already there, and readers of the result summaries in ``results/``.

Nothing here is part of the models or of the results of the thesis; it only keeps the notebooks short.
"""

from __future__ import annotations

import json
import pathlib
import tempfile

from vsgnn import config, generate, paths, plots, train

CONFIGS = paths.REPO_ROOT / "experiments" / "configs"       # one YAML file per experiment
RESULTS = paths.REPO_ROOT / "results"                       # what the runs of the thesis recorded
RUN_LISTS = paths.REPO_ROOT / "scripts" / "figures"         # which run is drawn under which name

#: Quick mode: short runs of two versions of the 2-span (one training record and the validation
#: record as recorded, and one synthetic one-minute run); 16 training windows of 3 s; a network of two layers and width 32; three
#: epochs with batches of 64; validation rollouts over the first 4,000 steps (6 s) of an event.
#: The free-space guard of the data generation (200 GB in the baseline) is lowered to 1 GB.
SMALL = {"excitation.run_s": 60, "excitation.versions_per_record": 1, "data.window_s": 3, "data.window_stride_s": 3,
         "data.variant_seeds": [0], "data.subset_size": 16,
         "experiment.train.versions": ["design", 0], "experiment.train.records": ["hectormine"],
         "experiment.val.versions": ["design", 0], "experiment.held_back_versions": [0],
         "model.layers": 2, "model.width": 32, "training.optimiser.epochs": 3,
         "training.optimiser.batch_size": 64, "training.validation.rollout_steps": 4000,
         "storage.min_free_gb": 1}

#: The runs of the small data set: the 2-span in mode `both`, the design bridge and version 0,
#: Hector Mine and Loma Prieta as recorded and one synthetic run made from Hector Mine.
SMALL_SET = dict(geometries=["2span"], modes=["both"], variant_seeds=[0], names=["hectormine", "lomaprieta"], versions=1)


def experiment(name: str, quick: bool, **changes):
    """The experiment ``experiments/configs/<name>.yaml``, made small in quick mode. ``changes``
    are further fields to set, with ``__`` for the dot: ``training__state_noise=0.0``."""
    overrides = {**(SMALL if quick else {}), **{key.replace("__", "."): value for key, value in changes.items()}}
    return config.load(CONFIGS / f"{name}.yaml", overrides=overrides or None)


def data_set(cfg, quick: bool, processes: int = 4):
    """Where the data of a notebook is: ``(specs, folder, scratch)``. In quick mode six short runs
    are simulated into a temporary folder (``scratch``, to be cleaned up at the end). Otherwise
    the full data set is used where ``vsgnn generate`` put it, and all three are None."""
    if not quick:
        return None, None, None
    specs = generate.manifest(cfg, **SMALL_SET)
    scratch = tempfile.TemporaryDirectory()
    folder = pathlib.Path(scratch.name) / "set"
    report = generate.generate(cfg, specs, processes=processes, folder=folder)
    print(f"{report['done']} runs simulated in {report['wall_s']:.0f} s")
    return specs, folder, scratch


def runs_folder(quick: bool, scratch) -> pathlib.Path:
    """Where the notebooks keep their training runs: the temporary folder in quick mode, a folder
    ``notebooks`` in the runs directory otherwise (so that a finished run is not trained twice)."""
    return pathlib.Path(scratch.name) if quick else paths.runs_dir() / "notebooks"


def trained(cfg, run_dir: pathlib.Path, folder=None, specs=None, **more) -> dict:
    """The results of the training run of ``cfg`` in ``run_dir``: read if the run is finished,
    trained otherwise (:func:`vsgnn.train.train`). A run that was interrupted goes on from its
    last checkpoint."""
    if (run_dir / "results.json").exists():
        return read(run_dir, "results.json")
    return train.train(cfg, run_dir=run_dir, folder=folder, whole=specs, resume=(run_dir / "last.pt").exists(), **more)


def read(*parts) -> dict:
    """One JSON file, for example ``read(RESULTS, "figures", "package-3b", "numbers.json")``."""
    return json.loads(pathlib.Path(*parts).read_text())


def looks_of(asked: dict) -> dict:
    """How a run list says each model is drawn: label -> :class:`vsgnn.plots.Look`."""
    return {label: plots.Look(getattr(plots, of["colour"]), of.get("line", "-"), of.get("filled", True))
            for label, of in asked["looks"].items()}


def recorded(folder: str, run: str) -> tuple[dict, dict]:
    """What a run of the thesis left in ``results/<folder>``: its results, and its config as a dictionary."""
    results = read(RESULTS, folder, f"{run}.results.json")
    cfg = config.to_dict(config.from_record(read(RESULTS, folder, f"{run}.run.json")["config"])[0])
    return results, cfg


def rmse_mm(evaluation: dict, group: str = "unmeasured", who: str = "model") -> float:
    """The RMSE of a rollout over whole events [mm] from an evaluation, for a group of joints."""
    return evaluation["rollout"][who][group]["rmse_mm"]
