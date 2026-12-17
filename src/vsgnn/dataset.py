"""The data set layer: what a model is trained and evaluated on.

    data = dataset.DataSet(cfg)                    # the sets of the experiment of the config
    data.train, data.val, data.test                # units: windows of training runs, whole events otherwise
    for unit in data.epoch(0):                     # the units in use, contact windows repeated, shuffled
        sample = data.load(unit)                   # its histories in SI units, and its bridge
    norm = data.normaliser()                       # one scale per quantity, fitted on training units only
    z = norm.normalise("ground_acceleration", sample.histories["ground"])
    told = data.record()                           # what the experiment is: for the record of a run

The checks of a data set (no leakage between the sets, the round trip of the normaliser) and
the summary of a training set are in :mod:`vsgnn.verify`. Sensor layouts are in
:mod:`vsgnn.sensors`.

**An experiment** names what one model is trained, validated and tested on: for each set a
list of bridges, bridge versions, records and modes (``experiment.train``, ``val``, ``test``).
The split is by record: a set of training records trains, the validation records
validate, and the config refuses anything that would let one (bridge, version, mode, record) be
in two sets. With ``experiment.hold_back_variants`` the versions held back leave training and
validation and are a set of their own, ``held_back``. Nothing on the training side opens a file
of another set: the units, the order of an epoch and the normaliser are the same whatever those
files hold.

**A unit** is a stretch of one run: a window of ``data.window_s`` or a whole event. It covers
``steps`` steps, the samples ``first`` to ``first + steps`` of its run. Sample k of every history
of a sample is the same instant, ``(first + k) dt``. Of those steps the first ``data.history``
are warm-up; the loss starts after them, which is the business of the training loop.

**Oversampling.** A contact window is a unit with at least the share of the contact safeguard
(``excitation.safeguard_min_contact_share``) of its steps in contact (a bearing lifted or a stop closed). Where the units of a geometry in a mode hold less
than that share between them, its contact windows are repeated, by the smallest whole number
that lifts the share to that threshold. Every other window stays in once.

**The normaliser** holds one mean and one standard deviation per quantity of
:data:`QUANTITIES`, fitted on training units and on nothing else, shared by every bridge, and
stored with the data set. By default it is fitted once, on the training units of the whole data
set (``data.normaliser_fit``). The two parts of a vector share one scale. A property of the
bridge is always centred on its mean; a time history is divided by its standard deviation only,
so that zero stays zero and the round trip is exact (``data.centre_histories``). Node masses
and EA are fitted as the models get them (``graph.parameter_source``): as built in stage 1, as
designed in stage 2, so the two stages have normalisers of their own.
"""

from __future__ import annotations

import concurrent.futures
import functools
import hashlib
import json
import multiprocessing
import os
import pathlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import torch

from vsgnn import bearings, config, contacts, generate, geometry, graphs, paths, runfile, seeds

#: The histories a sample holds unless others are asked for.
HISTORIES = ("disp", "accel_total", "ground", "bearing/force", "bearing/difference_force", "bearing/state")

#: What a run file says about the bridge of its run.
STATIC = tuple(name for name in runfile.SCHEMA if name.split("/")[0] in ("static", "bridge", "edge", "variant"))
_STATIC_ATTRIBUTES = ("geometry", "mode", "variant_seed", "dt", "alpha", "beta", "alpha_design", "beta_design",
                      "f_ref", "d_ref")


class Unit(NamedTuple):
    """One window or one whole event of a run: what a model is trained or evaluated on."""

    run: generate.RunSpec   # the run it is a stretch of: its file, geometry, mode, bridge, record, role
    first: int              # its first sample in the run
    steps: int              # it covers the samples first .. first + steps: one sample more than it has steps
    share_contact: float    # share of its steps with a bearing lifted or a stop closed


def described(unit: Unit) -> dict:
    """What a result summary calls the run of ``unit``: its ``run`` file, its ``bridge``, the
    ``version`` of that bridge (`design`, or the seed of the variant) and its ``record``."""
    return {"run": unit.run.file, "bridge": unit.run.geometry, "version": "design" if unit.run.seed is None else unit.run.seed, "record": unit.run.record}


class Sample(NamedTuple):
    """A unit as loaded."""

    unit: Unit
    histories: dict[str, np.ndarray]    # name in the run file -> its lead + steps + 1 samples, as stored (SI units)
    static: dict                        # the bridge of the run: the data sets of STATIC, dt, alpha, beta, ...
    lead: int = 0                       # samples of the run before the unit that the histories hold as well, in
    #                                     front: for the sensor history, which may reach back before a window


# =========================================================================== #
#  The split, and the units of a run
# =========================================================================== #
#: The sets of an experiment: the three a config lists, and the versions held back.
SETS = (*config.SETS, "held_back")


def runs_of(cfg, chosen: config.ExperimentSet) -> list[generate.RunSpec]:
    """The runs of one set of an experiment, in the order of the manifest: every listed
    bridge in every listed mode, on every listed version, under every listed record, as
    recorded or in its synthetic three-minute runs as ``chosen.kinds`` says. A record that is
    still locked is refused."""
    if not chosen.bridges:
        return []
    # A test set also takes a bridge that is only tested on.
    specs = generate.manifest(cfg, [name for name in geometry.every() if name in chosen.bridges],
                              [mode for mode in bearings.NONLINEAR_MODES if mode in chosen.modes],
                              [seed for seed in cfg.data.variant_seeds if seed in chosen.versions], chosen.records)
    return [spec for spec in specs if spec.kind in chosen.kinds
            and ("design" if spec.seed is None else spec.seed) in chosen.versions]


def experiment_runs(cfg) -> dict[str, list[generate.RunSpec]]:
    """The runs of every set of the experiment of ``cfg``: ``train``, ``val``, ``test`` and
    ``held_back`` (:meth:`vsgnn.config.Experiment.selection`)."""
    return {name: runs_of(cfg, cfg.experiment.selection(name)) for name in SETS}


def normaliser_runs(cfg, whole: Sequence[generate.RunSpec] | None = None) -> list[generate.RunSpec]:
    """The runs the normaliser of the experiment of ``cfg`` is fitted on: with
    ``data.normaliser_fit: data_set`` the training runs of the whole data set
    (:func:`training_runs_of_the_data_set`), with ``training_set`` the experiment's own
    training runs. The config sees to it that none of them is a run the experiment is tested on."""
    if cfg.data.normaliser_fit == "training_set":
        return experiment_runs(cfg)["train"]
    return training_runs_of_the_data_set(cfg, whole)


def training_runs_of_the_data_set(cfg, whole: Sequence[generate.RunSpec] | None = None) -> list[generate.RunSpec]:
    """Every run of the data set that could train a model of this experiment: the runs of the
    training records, of the kinds the experiment trains on, on every bridge and in every mode,
    less the versions it holds back. ``whole`` are the runs of the data set (default: the
    manifest of the config). What the normaliser is fitted on by default."""
    experiment = cfg.experiment
    held_back = set(experiment.held_back_versions) if experiment.hold_back_variants else set()
    return [spec for spec in (generate.manifest(cfg) if whole is None else whole)
            if spec.role == "train" and spec.kind in experiment.train.kinds and spec.seed not in held_back]


def window_starts(n_samples: int, steps: int, stride: int) -> list[int]:
    """The first samples of the windows of ``steps`` steps that fit into a run of ``n_samples``
    samples, ``stride`` steps apart from sample 0. What is left at the end of the run and does
    not fill a window is not used."""
    # A window of 15 s is 10,000 steps of 1.5 ms, so 10,001 samples.
    return list(range(0, n_samples - steps, stride))


def _units_of_run(task) -> list[Unit]:
    """The windows or the events of one run, each with its share of steps in contact."""
    folder, spec, unit, steps, stride = task
    found = runfile.load(pathlib.Path(folder) / spec.file, ["bearing/state", "edge/kind", "event/first", "event/stop"])
    if len(found["bearing/state"]) != spec.n_steps:
        raise ValueError(f"{spec.file} holds {len(found['bearing/state'])} samples, its manifest row says {spec.n_steps}")
    lifted, pounding = contacts.active(found["edge/kind"], found["bearing/state"])
    in_contact = lifted | pounding
    if unit == "windows":
        stretches = [(first, steps) for first in window_starts(spec.n_steps, steps, stride)]
    else:                                                       # an event covers its own samples of the run
        stretches = [(int(first), int(stop) - int(first) - 1) for first, stop in zip(found["event/first"], found["event/stop"])]
    return [Unit(spec, first, n, float(in_contact[first:first + n].mean())) for first, n in stretches]


def _in_processes(function: Callable, tasks: Sequence, processes: int) -> list:
    """``function`` of every task, in the order of ``tasks``, in ``processes`` worker processes."""
    if processes <= 1 or len(tasks) <= 1:
        return [function(task) for task in tasks]
    with concurrent.futures.ProcessPoolExecutor(processes, mp_context=multiprocessing.get_context("spawn")) as pool:
        return list(pool.map(function, tasks, chunksize=max(1, len(tasks) // (8 * processes))))


@functools.lru_cache(maxsize=512)
def _static(path: str) -> dict:
    attributes = runfile.attributes(path)
    return {**runfile.load(path, STATIC), **{name: attributes[name] for name in _STATIC_ATTRIBUTES}}


def static_of(model, dt: float) -> dict:
    """What :func:`load` gives as the ``static`` of a run of ``model``
    (:class:`vsgnn.simulate.Model`) at the model step ``dt``, without a run and without a file:
    its bridge, its support edges and its dead-load state, name for name and in the stored types."""
    arrays = runfile.static_arrays(model)
    attributes = {**runfile.bridge_attributes(model), "dt": float(dt)}
    return {**{name: runfile.as_read(name, arrays[name]) for name in STATIC}, **{name: attributes[name] for name in _STATIC_ATTRIBUTES}}


def sensor_carriers(static: dict) -> np.ndarray:
    """The nodes of the bridge of a sample that may carry a sensor: all but its supports."""
    return np.setdiff1d(np.arange(len(static["bridge/nodes"])), static["bridge/support_node"])


# =========================================================================== #
#  Oversampling of contact windows
# =========================================================================== #
def _contact_steps(units: Sequence[Unit]) -> float:
    return sum(unit.share_contact * unit.steps for unit in units)


def repeat_factor(units: Sequence[Unit], target: float, max_repeat: int) -> int:
    """How often the contact windows of ``units`` have to be taken so that the share of steps
    with contact over all of them reaches ``target``: the smallest whole number that does it, 1
    if the share is there already or there is no contact window, and at most ``max_repeat``."""
    # A contact window has at least the target share of its steps in contact.
    heavy = [unit for unit in units if unit.share_contact >= target]
    steps, heavy_steps = sum(unit.steps for unit in units), sum(unit.steps for unit in heavy)
    in_contact, heavy_contact = _contact_steps(units), _contact_steps(heavy)
    if not heavy:
        return 1
    for factor in range(1, max_repeat):
        if in_contact + (factor - 1) * heavy_contact >= target * (steps + (factor - 1) * heavy_steps):
            return factor
    return max_repeat


def _sets(units: Sequence[Unit]) -> dict[tuple[str, str], list[Unit]]:
    """``units`` by geometry and mode, in order of first appearance."""
    found: dict[tuple[str, str], list[Unit]] = {}
    for unit in units:
        found.setdefault((unit.run.geometry, unit.run.mode), []).append(unit)
    return found


def oversampled(units: Sequence[Unit], target: float, max_repeat: int) -> list[Unit]:
    """``units`` with the contact windows of every geometry and mode repeated by its
    :func:`repeat_factor`. No unit is left out."""
    factors = {key: repeat_factor(of_set, target, max_repeat) for key, of_set in _sets(units).items()}
    return [unit for unit in units
            for _ in range(factors[unit.run.geometry, unit.run.mode] if unit.share_contact >= target else 1)]


def contact_windows(units: Sequence[Unit], target: float, max_repeat: int) -> list[dict]:
    """What oversampling does, per geometry and mode: the number of units, how many of them are
    contact windows and the share of steps with contact, before and after, with the factor."""
    rows = []
    for (geometry, mode), of_set in _sets(units).items():
        after = oversampled(of_set, target, max_repeat)

        def numbers(found: Sequence[Unit]) -> dict:
            return {"windows": len(found), "contact_windows": sum(unit.share_contact >= target for unit in found),
                    "share_contact": _contact_steps(found) / sum(unit.steps for unit in found)}

        rows.append({"geometry": geometry, "mode": mode, "factor": repeat_factor(of_set, target, max_repeat),
                     "before": numbers(of_set), "after": numbers(after),
                     "reaches_the_safeguard": numbers(after)["share_contact"] >= target})
    return rows


def most_contact(units: Sequence[Unit], file: str | None = None) -> Unit:
    """The unit with the largest share of steps in contact among ``units``, or among those of
    them that are a stretch of the run ``file``."""
    return max((unit for unit in units if file is None or unit.run.file == file), key=lambda unit: unit.share_contact)


# =========================================================================== #
#  The normaliser
# =========================================================================== #
class Quantity(NamedTuple):
    unit: str               # SI
    history: bool           # a time history, whose zero is the state at rest; or a property of the bridge
    meaning: str


#: Every quantity that reaches a model or leaves it scaled.
#: Directions, flags, one-hots and hop distances are not scaled.
QUANTITIES = {
    "displacement_increment": Quantity("m", True, "change of a node's displacement over one model step, x and y"),
    "sensor_acceleration": Quantity("m/s^2", True, "total acceleration of a node that may carry a sensor, x and y"),
    "ground_acceleration": Quantity("m/s^2", True, "ground acceleration, horizontal and vertical"),
    "bearing_force": Quantity("N", True, "force of a bearing on its support node"),
    "difference_force": Quantity("N", True, "bearing force minus the bearing's linear part"),
    "node_mass": Quantity("kg", False, "lumped mass of a node, as built or as designed (graph.parameter_source)"),
    "member_EA": Quantity("N", False, "axial stiffness of a bar, as built or as designed"),
    "member_EA_over_L": Quantity("N/m", False, "axial stiffness of a bar over its length, as built or as designed"),
    "member_length": Quantity("m", False, "length of a bar"),
    "gap": Quantity("m", False, "gap of a stop, as built"),
    "bearing_stiffness": Quantity("N/m", False, "stiffness of the linear part of a bearing, as built"),
    "bearing_force_scale": Quantity("N", False, "force scale F_ref of an elastomer or a stop, as built"),
    "substructure_stiffness": Quantity("N/m", False, "stiffness of the substructure in series with a bearing, as built"),
    "rayleigh_alpha": Quantity("1/s", False, "mass-proportional Rayleigh coefficient, as built"),
    "rayleigh_beta": Quantity("s", False, "stiffness-proportional Rayleigh coefficient, as built"),
    # --- the state a model is given of itself: all from the displacements
    "displacement": Quantity("m", True, "displacement of a node from its dead-load position, relative to the ground, x and y"),
    "bearing_closing": Quantity("m", True, "closing of a bearing beyond its closing at dead load (negative: it opens or lifts)"),
    "member_extension": Quantity("m", True, "how far the two ends of a bar have moved apart, along the bar"),
    "member_offset": Quantity("m", True, "how far the two ends of a bar have moved apart, across the bar"),
    "member_extension_rate": Quantity("m/s", True, "how fast the two ends of a bar move apart, along the bar"),
    # --- what a model gives of the damping
    "damping_log_ratio": Quantity("-", False, "logarithm of the actual Rayleigh alpha and of the actual beta over the one a model is "
                                              "given (graph.parameter_source): zero in stage 1"),
}

#: The quantities with an x and a y part, which share one scale. Their parts are reported apart.
VECTORS = ("displacement_increment", "sensor_acceleration", "ground_acceleration", "displacement")

#: Raised when :func:`quantities` changes what a quantity is or :func:`fit` how it is added
#: up, so that a stored normaliser of the old kind is not taken for a new one.
QUANTITIES_VERSION = 4


def damping_log_ratio(static: dict, parameter_source: str) -> np.ndarray:
    """What a model is asked for of the damping of the bridge ``static`` describes, (2,): the
    logarithm of its actual alpha and of its actual beta, each over the one a model is given
    (``graph.parameter_source``: in stage 1 the actual pair itself, so zero; in stage 2 the
    design pair)."""
    return np.log([static[name] / static[runfile.stored_name(name, parameter_source)] for name in ("alpha", "beta")])


def quantities(sample: Sample, parameter_source: str) -> dict[str, np.ndarray]:
    """The quantities of :data:`QUANTITIES` of one sample, in SI units: what the normaliser is
    fitted on. A history gives the values of the unit's ``steps`` steps (the increment of step k
    is ``disp[k + 1] - disp[k]``); a property of the bridge gives its values once. A bearing
    without a property (no gap, no linear part, a rigid substructure) gives none.

    ``parameter_source`` (``graph.parameter_source``) says where the node masses and the EA of
    the bars are taken from, and which Rayleigh pair a model is given, over which the damping
    estimate is taken: ``as_built``, the variant's own, or ``design``."""
    # Where each quantity is taken. Sensor acceleration at every node that may
    # carry a sensor, so that the scale does not depend on a layout; bearing values and the
    # Rayleigh coefficients as built.
    static = sample.static
    histories = {name: values[sample.lead:] for name, values in sample.histories.items()}
    # Lengths and directions are worked out here and not by `physics_core.bar_geometry`: that takes a hypot and
    # this a norm, which differ in the last bit of a few bars, and the normalisers stored with the data set
    # (and named by their hash in the result summaries) were fitted with these two lines.
    nodes, members = static["bridge/nodes"], static["bridge/members"]
    along = nodes[members[:, 1]] - nodes[members[:, 0]]
    lengths = np.linalg.norm(along, axis=1)
    mass = static[runfile.stored_name("bridge/mass", parameter_source)]
    EA = static[runfile.stored_name("bridge/EA", parameter_source)]
    # What a model is given of its own state, by the kinematics of the features
    # themselves (:mod:`vsgnn.graphs`), so that a scale is fitted on what it will scale.
    u = histories["disp"].astype(np.float64) - static["static/disp"]            # from the dead-load position
    extension, offset = graphs.member_motion(members.T, along / lengths[:, None], u[:-1])
    extension_rate = graphs.member_motion(members.T, along / lengths[:, None], np.diff(u, axis=0))[0] / static["dt"]

    def where_defined(values: np.ndarray) -> np.ndarray:
        return values[np.isfinite(values) & (values != 0)]

    return {
        "displacement_increment": np.diff(histories["disp"], axis=0),
        "sensor_acceleration": histories["accel_total"][:-1, sensor_carriers(static)],
        "ground_acceleration": histories["ground"][:-1],
        "bearing_force": histories["bearing/force"][:-1],
        "difference_force": histories["bearing/difference_force"][:-1],
        "node_mass": mass,
        "member_EA": EA,
        "member_EA_over_L": EA / lengths,
        "member_length": lengths,
        "gap": where_defined(static["edge/gap"]),
        "bearing_stiffness": where_defined(static["edge/k_lin"]),
        "bearing_force_scale": where_defined(static["edge/f_ref"]),
        "substructure_stiffness": where_defined(static["edge/k_sub"]),
        "rayleigh_alpha": np.array([static["alpha"]]),
        "rayleigh_beta": np.array([static["beta"]]),
        "displacement": u[:-1],
        "bearing_closing": graphs.closing(static["edge/direction"], static["edge/node"], u[:-1]),
        "member_extension": extension,
        "member_offset": offset,
        "member_extension_rate": extension_rate,
        "damping_log_ratio": damping_log_ratio(static, parameter_source),
    }


class Moments(NamedTuple):
    """What a mean and a standard deviation are made of, so that they can be added up unit by
    unit: the number of values, their mean and the sum of their squared distances from it.

    Two sets are joined by the update of the mean and of that sum, not through a mean of
    squares, which would lose a small spread on a large mean in rounding. Values that are all
    the same have a spread of exactly zero."""

    samples: int = 0
    mean: float = 0.0
    spread: float = 0.0             # the sum of the squared distances from the mean
    low: float | None = None
    high: float | None = None

    @classmethod
    def of(cls, values) -> Moments:
        values = np.asarray(values, dtype=np.float64).ravel()
        if not values.size:
            return cls()
        mean = float(values.mean())
        return cls(values.size, mean, float(np.square(values - mean).sum()), float(values.min()), float(values.max()))

    def plus(self, other: Moments) -> Moments:
        if not self.samples or not other.samples:
            return self if self.samples else other
        samples, apart = self.samples + other.samples, other.mean - self.mean
        return Moments(samples, self.mean + apart * other.samples / samples,
                       self.spread + other.spread + apart**2 * self.samples * other.samples / samples,
                       min(self.low, other.low), max(self.high, other.high))

    @property
    def std(self) -> float:
        if not self.samples or self.low == self.high:
            return 0.0
        return float(np.sqrt(self.spread / self.samples))


class Scale(NamedTuple):
    """The scale of one quantity."""

    mean: float
    std: float
    centred: bool           # whether normalising subtracts the mean
    unit: str
    samples: int            # the number of training values behind it
    low: float | None       # the smallest and the largest of them
    high: float | None

    @property
    def divisor(self) -> float:
        # A quantity that is constant over the training units has no spread to
        # divide by; it is divided by the size of its mean, or left as it is if that is zero.
        return self.std if self.std > 0 else (abs(self.mean) or 1.0)


def _numbers(values):
    """Arrays and plain numbers as float64, whatever comes in; a tensor as it is."""
    return values if torch.is_tensor(values) else np.asarray(values, dtype=np.float64)


@dataclass(frozen=True)
class Normaliser:
    """One scale per quantity: ``normalise`` and its inverse ``to_physical``, and
    ``scaled`` and its inverse ``unscaled`` for a difference of two values of a quantity.

    Arrays are worked on in float64, whatever comes in. A stored float32 value comes back
    from ``to_physical(normalise(x))`` bit for bit if the quantity is not centred. If it is
    centred, it does unless it is more than 2^27 times smaller than the mean: such a value
    comes back changed by less than mean x 2^-50, and a negative zero as a positive one.

    A tensor comes back as a tensor of its own type and device, and a gradient passes through:
    what a model is given and what it gives back are normalised here too."""

    scales: dict[str, Scale]

    def _scale(self, quantity: str) -> Scale:
        scale = self.scales[quantity]
        if not scale.samples:
            raise ValueError(f"the training units this normaliser was fitted on hold no value of {quantity}, so it has no "
                             "scale for it (a mode without stops has no gap, for one)")
        return scale

    def normalise(self, quantity: str, values):
        scale = self._scale(quantity)
        scaled = _numbers(values) / scale.divisor
        return scaled - scale.mean / scale.divisor if scale.centred else scaled

    def to_physical(self, quantity: str, values):
        scale = self._scale(quantity)
        values = _numbers(values)
        return (values + scale.mean / scale.divisor if scale.centred else values) * scale.divisor

    def scaled(self, quantity: str, values):
        """``values`` over the scale of ``quantity``, its mean left alone: for a difference of
        two values of the quantity, which has no mean to take off (the gap that is left before a
        stop closes, a bearing force beyond its dead load)."""
        return _numbers(values) / self._scale(quantity).divisor

    def unscaled(self, quantity: str, values):
        """The inverse of :meth:`scaled`: such a difference back in the unit of ``quantity``."""
        return _numbers(values) * self._scale(quantity).divisor

    def beyond(self, quantity: str, values):
        """How far ``values`` of ``quantity`` lie outside the range of the values its scale was
        fitted on, in units of what the normaliser divides by: nothing inside the range,
        negative below it, positive above. A model has seen nothing of what lies outside."""
        scale = self._scale(quantity)
        values = np.asarray(values, dtype=np.float64)
        return (np.minimum(values - scale.low, 0.0) + np.maximum(values - scale.high, 0.0)) / scale.divisor

    def fitted_range(self, quantity: str) -> tuple[float, float]:
        """The smallest and the largest of the values the scale of ``quantity`` was fitted on, as
        a model is given them: normalised."""
        scale = self._scale(quantity)
        return float(self.normalise(quantity, scale.low)), float(self.normalise(quantity, scale.high))

    def round_trip(self, quantity: str, stored) -> dict:
        """What ``to_physical(normalise(x))`` does to the float32 values ``stored``: how many
        come back with other bits when the arithmetic is done in float64, and by how much at
        most; and the largest difference when it is done in float32."""
        stored = np.asarray(stored, dtype=np.float32).ravel()
        if not stored.size:
            return {"values": 0, "changed": 0, "largest_change": 0.0, "largest_difference_in_float32": 0.0}
        back = self.to_physical(quantity, self.normalise(quantity, stored)).astype(np.float32)
        scale = self.scales[quantity]
        divisor = np.float32(scale.divisor)
        offset = np.float32(scale.mean / scale.divisor)
        in_float32 = (stored / divisor - offset + offset) * divisor if scale.centred else stored / divisor * divisor

        def largest(other: np.ndarray) -> float:
            return float(np.abs(other.astype(np.float64) - stored.astype(np.float64)).max(initial=0.0))

        return {"values": int(stored.size), "changed": int((back.view(np.uint32) != stored.view(np.uint32)).sum()),
                "largest_change": largest(back), "largest_difference_in_float32": largest(in_float32)}

    @property
    def hash(self) -> str:
        """Twelve hex digits that name this normaliser: they change with any of its numbers."""
        return hashlib.sha256(json.dumps(self.as_dict(), sort_keys=True).encode()).hexdigest()[:12]

    def require(self, expected: str) -> None:
        """Refuse to go on with a normaliser other than the one named ``expected`` (the hash a
        training run recorded)."""
        if self.hash != expected:
            raise ValueError(f"this is normaliser {self.hash}, not {expected}: a model is evaluated with the "
                             "normaliser it was trained with")

    def as_dict(self) -> dict:
        return {name: scale._asdict() for name, scale in self.scales.items()}

    @classmethod
    def from_dict(cls, held: dict) -> Normaliser:
        return cls({name: Scale(**scale) for name, scale in held.items()})

    def save(self, path: str | os.PathLike, **more) -> pathlib.Path:
        """Write the normaliser to ``path`` as JSON, with ``more`` beside it."""
        path = pathlib.Path(path)
        path.write_text(json.dumps({"hash": self.hash, "scales": self.as_dict(), **more}, indent=1) + "\n")
        return path

    @classmethod
    def load(cls, path: str | os.PathLike) -> Normaliser:
        return cls.from_dict(json.loads(pathlib.Path(path).read_text())["scales"])


def _moments_of_unit(task) -> dict[str, Moments]:
    """The moments of every quantity of one unit, and of the two parts of every vector."""
    folder, unit, parameter_source = task
    sample = load(folder, unit)
    values = quantities(sample, parameter_source)
    found = {name: Moments.of(values[name]) for name in QUANTITIES}
    for name in VECTORS:
        found[f"{name}/x"], found[f"{name}/y"] = Moments.of(values[name][..., 0]), Moments.of(values[name][..., 1])
    return found


class Fit(NamedTuple):
    """A fitted normaliser and what it was fitted on."""

    normaliser: Normaliser
    units: int
    by_geometry: dict[str, dict[str, Moments]]      # the moments of every quantity, and of the parts of the vectors
    parts: dict[str, Moments]                       # "<vector>/x" and "<vector>/y" over all units


def fit(folder: str | os.PathLike, units: Sequence[Unit], centre_histories: bool, parameter_source: str,
        processes: int = 1) -> Fit:
    """One mean and one standard deviation per quantity over ``units`` together: every
    value of every step of every unit counts once, and a property of the bridge once per unit.
    Node masses and EA are taken from ``parameter_source`` (:func:`quantities`). The same units
    give the same numbers bit for bit, with any number of processes."""
    if not units:
        raise ValueError("a normaliser needs at least one training unit to be fitted on")
    by_geometry: dict[str, dict[str, Moments]] = {}
    tasks = [(str(folder), unit, parameter_source) for unit in units]
    for unit, found in zip(units, _in_processes(_moments_of_unit, tasks, processes)):
        so_far = by_geometry.setdefault(unit.run.geometry, {})
        for name, moments in found.items():
            so_far[name] = so_far.get(name, Moments()).plus(moments)
    total: dict[str, Moments] = {}
    for of_geometry in by_geometry.values():
        for name, moments in of_geometry.items():
            total[name] = total.get(name, Moments()).plus(moments)
    scales = {name: Scale(total[name].mean, total[name].std, centre_histories or not quantity.history, quantity.unit,
                          total[name].samples, total[name].low, total[name].high)
              for name, quantity in QUANTITIES.items()}
    return Fit(Normaliser(scales), len(units), by_geometry, {name: total[name] for name in total if name not in QUANTITIES})


# =========================================================================== #
#  The data set of a config
# =========================================================================== #
def load(folder: str | os.PathLike, unit: Unit, names: Sequence[str] = HISTORIES, lead: int = 0) -> Sample:
    """``unit`` of the data set in ``folder``: the histories ``names`` over its samples, and
    the bridge of its run. With ``lead`` the histories also hold that many samples of the run
    before the unit, in front, or as many as the run has there (``Sample.lead`` says how many):
    the sensor history of a step may reach back before the unit."""
    if lead < 0:
        raise ValueError(f"lead = {lead}; a unit is loaded with no samples before it or with some")
    path = pathlib.Path(folder) / unit.run.file
    lead = min(lead, unit.first)
    return Sample(unit, runfile.load(path, names, unit.first - lead, unit.first + unit.steps + 1), _static(str(path)), lead)


def units_of(cfg, folder: str | os.PathLike, specs: Sequence[generate.RunSpec], unit: str, processes: int = 1) -> list[Unit]:
    """The runs ``specs`` in ``folder`` cut into ``unit``: "windows" of ``data.window_s`` every
    ``data.window_stride_s``, or whole "events"."""
    if unit not in ("windows", "events"):
        raise ValueError(f"a run is cut into windows or events, not into {unit!r}")
    dt = cfg.time.model_dt
    steps, stride = int(round(cfg.data.window_s / dt)), int(round(cfg.data.window_stride_s / dt))
    tasks = [(str(folder), spec, unit, steps, stride) for spec in specs]
    return [one for found in _in_processes(_units_of_run, tasks, processes) for one in found]


class DataSet:
    """The generated runs of one experiment, cut into units.

    The sets come from ``cfg.experiment`` (:func:`experiment_runs`); ``folder`` is where the
    runs are (default: :func:`vsgnn.generate.dataset_dir`). Every run of its sets (training,
    validation, test and held-back) has to be there. ``whole`` are the runs of the whole data set (default: the manifest of the
    config, every geometry and mode): by default the normaliser is fitted on the training runs
    among them, whatever the experiment trains on.
    """

    def __init__(self, cfg, folder: str | os.PathLike | None = None, processes: int = 1,
                 whole: Sequence[generate.RunSpec] | None = None):
        self.cfg = cfg
        self.folder = paths.outside_repo(generate.dataset_dir(cfg) if folder is None else folder, "a data set")
        self.processes = processes
        self.runs = experiment_runs(cfg)
        self.whole = training_runs_of_the_data_set(cfg, whole)
        not_there = generate.missing([spec for name in SETS for spec in self.runs[name]], self.folder)
        if not_there:
            raise FileNotFoundError(f"{len(not_there)} of the runs asked for are not in {self.folder} "
                                    f"(the first: {not_there[0].file}); `vsgnn generate` makes them")

    def units(self, specs: Sequence[generate.RunSpec], unit: str) -> list[Unit]:
        """The runs ``specs`` cut into ``unit`` (:func:`units_of`)."""
        return units_of(self.cfg, self.folder, specs, unit, self.processes)

    @functools.cached_property
    def train(self) -> list[Unit]:
        """Every training unit, in the order of the runs (``data.train_unit``)."""
        return self.units(self.runs["train"], self.cfg.data.train_unit)

    @functools.cached_property
    def val(self) -> list[Unit]:
        """Every validation unit (``data.eval_unit``)."""
        return self.units(self.runs["val"], self.cfg.data.eval_unit)

    @functools.cached_property
    def test(self) -> list[Unit]:
        """Every unit of the test set of the experiment (``data.eval_unit``)."""
        return self.units(self.runs["test"], self.cfg.data.eval_unit)

    @functools.cached_property
    def held_back(self) -> list[Unit]:
        """Every unit on the versions the experiment holds back (``data.eval_unit``)."""
        return self.units(self.runs["held_back"], self.cfg.data.eval_unit)

    @functools.cached_property
    def in_use(self) -> list[Unit]:
        """The training units a model is trained on: all of them, or with ``data.subset_size``
        that many, drawn at random from the stream ``subset``. A smaller subset is part of
        every larger one."""
        size = self.cfg.data.subset_size
        if size is None:
            return self.train
        if size > len(self.train):
            raise ValueError(f"data.subset_size asks for {size} training units, there are {len(self.train)}")
        chosen = seeds.rng("subset").permutation(len(self.train))[:size]
        return [self.train[k] for k in sorted(chosen)]

    def epoch(self, number: int) -> list[Unit]:
        """The training units of epoch ``number``, in its order: the units in use, the contact
        windows repeated where ``data.oversample_contact`` asks for it, shuffled across records,
        variants and modes from the stream ``shuffle``."""
        units = self.in_use
        if self.cfg.data.oversample_contact:
            units = oversampled(units, self.cfg.excitation.safeguard_min_contact_share, self.cfg.data.oversample_max_repeat)
        return [units[k] for k in seeds.rng("shuffle", "epoch", number).permutation(len(units))]

    def load(self, unit: Unit, names: Sequence[str] = HISTORIES, lead: int = 0) -> Sample:
        return load(self.folder, unit, names, lead)

    @functools.cached_property
    def fit_units(self) -> list[Unit]:
        """The units the normaliser is fitted on. With ``data.normaliser_fit: data_set`` every
        training unit of the whole data set, whatever this model trains on and whatever
        ``data.subset_size`` says; with ``training_set`` the units in use."""
        if self.cfg.data.normaliser_fit == "training_set":
            return self.in_use
        not_there = generate.missing(self.whole, self.folder)
        if not_there:
            raise FileNotFoundError(f"the normaliser is fitted on every training run of the data set, and {len(not_there)} of "
                                    f"them are not in {self.folder} (the first: {not_there[0].file}); `vsgnn generate` "
                                    "makes them")
        if [spec.file for spec in self.whole] == [spec.file for spec in self.runs["train"]]:
            return self.train
        return self.units(self.whole, self.cfg.data.train_unit)

    @functools.cached_property
    def fitted(self) -> Fit:
        """The normaliser fitted on :attr:`fit_units`, with what it was fitted on."""
        return fit(self.folder, self.fit_units, self.cfg.data.centre_histories, self.cfg.graph.parameter_source, self.processes)

    def normaliser(self) -> Normaliser:
        """The normaliser: fitted the first time it is asked for, stored in the folder of
        the data set next to its manifest, and read from there afterwards. The name of the
        file changes with the runs and the windows it is fitted on, with the size of a run
        file, with how a normaliser is fitted and with where masses and EA are taken from, so a stored one is never taken for another."""
        data, parameter_source = self.cfg.data, self.cfg.graph.parameter_source
        if data.normaliser_fit == "training_set":
            fitted_on, runs = [[unit.run.file, unit.first, unit.steps] for unit in self.in_use], {unit.run for unit in self.in_use}
        else:
            fitted_on, runs = [[spec.file, spec.n_steps] for spec in self.whole], set(self.whole)
        not_there = generate.missing(sorted(runs, key=lambda spec: spec.file), self.folder)
        if not_there:
            raise FileNotFoundError(f"{len(not_there)} of the runs the normaliser is fitted on are not in {self.folder} "
                                    f"(the first: {not_there[0].file}); `vsgnn generate` makes them")
        key = [data.normaliser_fit, fitted_on, sorted((self.folder / spec.file).stat().st_size for spec in runs),
               data.train_unit, data.window_s, data.window_stride_s, data.centre_histories, sorted(QUANTITIES), QUANTITIES_VERSION,
               parameter_source]
        path = self.folder / f"normaliser_{hashlib.sha256(json.dumps(key).encode()).hexdigest()[:12]}.json"
        if path.exists():
            return Normaliser.load(path)
        self.fitted.normaliser.save(path, units=self.fitted.units, fitted_on=data.normaliser_fit,
                                    centre_histories=data.centre_histories, parameter_source=parameter_source)
        return self.fitted.normaliser

    def record(self) -> dict:
        """What this experiment is, for the record of a run: its name; for every set the
        lists as they are used, its runs and the number of its units; and the normaliser the
        model works with."""
        experiment, data = self.cfg.experiment, self.cfg.data
        sets = {}
        for name in SETS:
            chosen = experiment.selection(name)
            sets[name] = {**{field: list(values) for field, values in chosen.lists.items()}, "kinds": list(chosen.kinds),
                          "unit": data.train_unit if name == "train" else data.eval_unit,
                          "runs": [spec.file for spec in self.runs[name]], "units": len(getattr(self, name))}
        return {"name": experiment.name, "hold_back_variants": experiment.hold_back_variants, "sets": sets,
                "units_in_use": len(self.in_use), "subset_size": data.subset_size,
                "normaliser": {"hash": self.normaliser().hash, "fitted_on": data.normaliser_fit,
                               "centre_histories": data.centre_histories,
                               "parameter_source": self.cfg.graph.parameter_source}}
