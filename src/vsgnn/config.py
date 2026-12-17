"""Experiment configuration: YAML -> validated, frozen, nested dataclasses.

Every switch of an experiment is a field here and a key in ``experiments/configs/baseline.yaml``.
There are no defaults in code: a key the schema does not know and a key that is missing are both
errors, so the YAML is the complete record of what a run used.

    from vsgnn import config
    cfg = config.load(config.BASELINE)
    cfg = config.load(config.BASELINE, overrides={"data.spread": 0.20})
    cfg.data.geometry, cfg.model.builder, ...
    config.to_dict(cfg)      # plain dict, for run files and run.json

Units are SI (m, s, N, kg) unless a field name says otherwise.
"""

from __future__ import annotations

import dataclasses
import os
import pathlib
import re
import types
import typing
from dataclasses import dataclass
from typing import Literal

import yaml

from vsgnn import bearings, geometry, paths

#: The config that holds every switch, with its baseline value.
BASELINE = paths.REPO_ROOT / "experiments" / "configs" / "baseline.yaml"


class ConfigError(ValueError):
    """A config file that the schema refuses. The message names the dotted field."""


def _check(holds: bool, field: str, rule: str) -> None:
    if not holds:
        raise ConfigError(f"{field}: {rule}")


# =========================================================================== #
#  Schema. One dataclass per group.
# =========================================================================== #
@dataclass(frozen=True)
class BearingSpread:
    """±2σ half-width of the factor on each bearing-level quantity."""

    elastomer: float       # vertical elastomer stiffness, per bearing
    buffer: float          # horizontal buffer stiffness, per stop
    gap: float             # gap size, per stop
    substructure: float    # pile and abutment stiffness, per support
    pier_spring: float     # the one horizontal spring

    def __post_init__(self):
        for field in dataclasses.fields(self):
            _check(0.0 <= getattr(self, field.name) <= 0.5, f"data.bearing_spread.{field.name}",
                   "is a fraction between 0 and 0.5 (0.20 means factors from 0.8 to 1.2)")


#: The test records. They stay locked until the final evaluation, so no config may give them
#: another role.
QUARANTINED_RECORDS = ("tohoku", "sanfernando")
#: Test records that no final evaluation opens. Tohoku is listed as a test record, was never used in the thesis and has
#: no files in the repository (data/seismic_records/README.md); the final evaluations of packages 3 and 3b open San
#: Fernando alone. A record named here is not loaded with the flag of the final evaluation either
#: (:func:`vsgnn.records.load`), and no final evaluation is made on it (:func:`vsgnn.train.final_config`).
STAYS_LOCKED = ("tohoku",)


@dataclass(frozen=True)
class Data:
    """What is simulated and how it is cut into samples."""

    geometry: str                               # a name defined in vsgnn.geometry.every(): the bridge a config builds
    mode: str                                   # one of vsgnn.bearings.NONLINEAR_MODES
    variant_seeds: tuple[int, ...]
    spread: float                               # ±2σ half-width of the mass and EA factors
    bearing_spread: BearingSpread
    train_records: tuple[str, ...]
    val_records: tuple[str, ...]
    test_records: tuple[str, ...]
    window_s: float
    window_stride_s: float
    history: int                                # warm-up steps H; the loss starts at step H + 1
    tail_s: float
    train_unit: Literal["windows", "events"]
    eval_unit: Literal["windows", "events"]
    subset_size: int | None                     # training windows used; None = all
    oversample_contact: bool                    # repeat contact windows where the safeguard is missed
    oversample_max_repeat: int                  # ... at most this many times
    centre_histories: bool                      # subtract the mean of a time history when normalising
    normaliser_fit: Literal["data_set", "training_set"]     # the windows the normaliser is fitted on

    def __post_init__(self):
        _check(self.geometry in geometry.every(), "data.geometry",
               f"expected one of {', '.join(geometry.every())}; got {self.geometry!r}")
        _check(self.mode in bearings.NONLINEAR_MODES, "data.mode",
               f"expected one of {', '.join(bearings.NONLINEAR_MODES)}; got {self.mode!r}")
        seeds = self.variant_seeds
        _check(len(seeds) > 0 and len(set(seeds)) == len(seeds) and min(seeds, default=0) >= 0,
               "data.variant_seeds", "is a non-empty list of distinct, non-negative seeds")
        _check(0.0 <= self.spread <= 0.5, "data.spread",
               "is a fraction between 0 and 0.5 (0.10 means factors from 0.9 to 1.1)")
        # A record has exactly one role, so nothing can leak across the split.
        train, val, test = self.train_records, self.val_records, self.test_records
        _check(len(train) > 0 and len(set(train)) == len(train), "data.train_records",
               "is a non-empty list of distinct records")
        _check(len(set(val)) == len(val) and not set(val) & set(train), "data.val_records",
               "holds distinct records, none of them a training record")
        _check(len(set(test)) == len(test) and not set(test) & (set(train) | set(val)),
               "data.test_records", "holds distinct records, none of them a training or validation record")
        # A locked test record cannot be relabelled as a training or a validation record.
        for field_name, names in (("data.train_records", train), ("data.val_records", val)):
            _check(not set(names) & set(QUARANTINED_RECORDS), field_name,
                   f"holds none of the test records ({', '.join(QUARANTINED_RECORDS)}): "
                   "they stay quarantined until the final evaluation")
        _check(self.window_s > 0, "data.window_s", "is positive")
        _check(self.window_stride_s > 0, "data.window_stride_s", "is positive")
        _check(self.history >= 0, "data.history", "is not negative")
        _check(self.tail_s >= 0, "data.tail_s", "is not negative")
        _check(self.subset_size is None or self.subset_size > 0, "data.subset_size",
               "is positive, or null for all windows")
        _check(self.oversample_max_repeat >= 1, "data.oversample_max_repeat", "is at least 1")


@dataclass(frozen=True)
class Sensors:
    """Acceleration sensors, drawn after simulation as seeded masks."""

    layout: Literal["even", "zones"]            # even: spread evenly with jitter; zones: random within a zone
    n: int | None                               # total count, or
    per_zone: int | None                        # count per zone (layout zones only); exactly one of
    #                                             the two is set
    jitter_panels: int                          # layout even: a sensor is moved by up to this many panels
    zones: Literal["span_x_chord"]              # layout zones: what a zone is
    layout_seed: int
    draw: Literal["fixed", "per_run"]           # fixed: one layout per bridge; per_run: every run has its own draw
    exclude_supports: bool                      # always true: never on support nodes

    def __post_init__(self):
        _check((self.n is None) != (self.per_zone is None), "sensors.per_zone",
               "set either sensors.n or sensors.per_zone, and leave the other null")
        _check(self.per_zone is None or self.layout == "zones", "sensors.per_zone",
               "is a count per zone, which only the layout `zones` has; the layout `even` takes sensors.n")
        _check(self.jitter_panels >= 0, "sensors.jitter_panels", "is not negative")
        _check(self.n is None or self.n > 0, "sensors.n", "is positive")
        _check(self.per_zone is None or self.per_zone > 0, "sensors.per_zone", "is positive")
        _check(self.layout_seed >= 0, "sensors.layout_seed", "is not negative")
        _check(self.exclude_supports, "sensors.exclude_supports",
               "stays true: sensors are never on support nodes")


@dataclass(frozen=True)
class Damping:
    """Rayleigh damping on the members, from the initial stiffness."""

    ratio: float
    anchor_modes: tuple[int, int]               # modes of the dead-load tangent model, 1-based
    anchor_ratio_min: float                     # below this f_b / f_a the two are too close, and
    anchor_fallback_factor: float               # the anchors become f1 and this factor times f1
    anchor_rule_decided_on: Literal["variant", "design"]   # whose mode spacing picks the rule

    def __post_init__(self):
        _check(0.0 < self.ratio < 1.0, "damping.ratio", "is a fraction of critical, between 0 and 1")
        first, second = self.anchor_modes
        _check(1 <= first < second, "damping.anchor_modes", "are two rising mode numbers, counted from 1")
        _check(self.anchor_ratio_min >= 1.0, "damping.anchor_ratio_min", "is at least 1")
        _check(self.anchor_fallback_factor > 1.0, "damping.anchor_fallback_factor", "is above 1")


@dataclass(frozen=True)
class Substructure:
    """Stiffness in series with a bearing (assumed values from a hand calculation)."""

    enabled: bool
    vertical: float                             # [N/m] pile group under every support
    abutment_horizontal: float                  # [N/m] abutment and backfill behind each stop

    def __post_init__(self):
        _check(self.vertical > 0, "bearings.substructure.vertical", "is positive [N/m]")
        _check(self.abutment_horizontal > 0, "bearings.substructure.abutment_horizontal",
               "is positive [N/m]")


@dataclass(frozen=True)
class Bearings:
    """Bearing laws and layout."""

    d_ref: float                                # [m] compression at which the law reaches F_ref
    gap: float                                  # [m] abutment gap from the dead-load position
    pier_slide_hz: float                        # [Hz] sizes the one horizontal spring
    spring_support: int                         # index, from the left, of the support carrying it
    substructure: Substructure

    def __post_init__(self):
        _check(self.d_ref > 0, "bearings.d_ref", "is positive [m]")
        _check(self.gap > 0, "bearings.gap", "is positive [m]")
        _check(self.pier_slide_hz > 0, "bearings.pier_slide_hz", "is positive [Hz]")
        _check(self.spring_support >= 0, "bearings.spring_support", "is a support index from 0")


@dataclass(frozen=True)
class Excitation:
    """Synthetic records and intensity."""

    generator: Literal["phase_random", "filtered_noise"]
    envelope: Literal["imposed", "multiplied"]  # how the parent's envelope shapes a synthetic
    versions_per_record: int
    run_s: float                                # events of one record strung to this length
    envelope_window_s: float                    # window the parent's envelope is smoothed over [s]
    taper_s: float                              # cosine taper at both ends of a synthetic event [s]
    min_gap_s: float                            # shortest rest after an event of a strung run [s]
    pga_h_levels_g: tuple[float, ...]           # horizontal peak per intensity level [g]
    pga_v_cap_g: float                          # cap on the vertical peak [g]
    safeguard_min_contact_share: float          # the safeguard: below this share of steps in contact, contact windows are repeated (data.oversample_contact)

    def __post_init__(self):
        _check(self.versions_per_record >= 1, "excitation.versions_per_record", "is at least 1")
        _check(self.run_s > 0, "excitation.run_s", "is positive [s]")
        _check(self.envelope_window_s > 0, "excitation.envelope_window_s", "is positive [s]")
        _check(self.taper_s >= 0, "excitation.taper_s", "is not negative [s]")
        _check(self.min_gap_s >= 0, "excitation.min_gap_s", "is not negative [s]")
        levels = self.pga_h_levels_g
        _check(len(levels) > 0 and min(levels, default=0.0) > 0, "excitation.pga_h_levels_g",
               "is a non-empty list of positive peaks [g]")
        _check(self.pga_v_cap_g > 0, "excitation.pga_v_cap_g", "is positive [g]")
        _check(0.0 <= self.safeguard_min_contact_share <= 1.0,
               "excitation.safeguard_min_contact_share", "is a share between 0 and 1")


@dataclass(frozen=True)
class Time:
    """Time step."""

    model_dt: float                             # [s] the step of the models and of the saved data
    sim_substeps: int                           # OpenSees steps per model step; 1 in the baseline
    min_steps_per_contact: int                  # rule: a hard landing spans at least this many steps,
    min_share_of_landings: float                # for at least this share of the hard landings of a bridge

    def __post_init__(self):
        _check(self.model_dt > 0, "time.model_dt", "is positive [s]")
        _check(self.sim_substeps >= 1, "time.sim_substeps", "is at least 1")
        _check(self.min_steps_per_contact >= 1, "time.min_steps_per_contact", "is at least 1")
        _check(0.0 < self.min_share_of_landings <= 1.0, "time.min_share_of_landings", "is a share above 0, at most 1")


@dataclass(frozen=True)
class Storage:
    """Where data and runs go. None = environment variable or default."""

    data_dir: str | None
    runs_dir: str | None
    cache: Literal["ssd", "ram"]
    min_free_gb: float                          # generation stops before less than this is free

    def __post_init__(self):
        _check(self.min_free_gb >= 0, "storage.min_free_gb", "is not negative")


@dataclass(frozen=True)
class Graph:
    """Graph features."""

    parameter_source: Literal["as_built", "design"]     # where the masses, the EA and the Rayleigh pair of the
    #                                                     models and of the physics core come from: as built is
    #                                                     stage 1, design is stage 2
    bearing_source: Literal["as_built", "design"]       # where the bearing-level values of the models and of the
    #                                                     core come from: as built, or as designed
    state_history: Literal["displacements", "increments"]   # what a joint is given of its own state: its displacements
    #                                                     after its last H steps, or the last of them
    #                                                     and its last H increments
    closing_from: Literal["contact", "unloaded", "dead_load"]   # what a support edge is given of its bearing: the signed
    #                                                     distance to contact, or its closing from the unloaded
    #                                                     position or from the dead-load state
    globals: bool                                   # ground acceleration, and α/β of the parameter source, as globals
    hop_distance: bool
    live_edge_features: bool
    live_bearing_state: bool


@dataclass(frozen=True)
class Hybrid:
    """Options of the hybrid (``model.rung: full_physics``)."""

    inner_iterations: int                       # passes of a rollout step after the look-ahead; 2 in the baseline
    support_force: Literal["difference", "real"]    # what the network's scalar per support edge is
    damping_update: Literal["every_window", "off"]  # stage 2, on an event: the pair of the core estimated again

    def __post_init__(self):
        _check(self.inner_iterations >= 0, "model.hybrid.inner_iterations", "is not negative")


@dataclass(frozen=True)
class Model:
    """Model family and size."""

    rung: Literal["black_box", "full_physics", "reduced_physics"]   # the black box | the hybrid | not implemented
    mp_variant: Literal["A", "B", "C", "S"]     # A local, B + global pool, C + support pool, S + sensor pool
    builder: Literal["mpnn_v0", "gn_block", "gin", "gcn"]
    layers: int
    width: int
    temporal_pool: Literal["off", "dense", "sparse", "multiscale"]
    correction_hook: Literal["off"]             # placeholder for a correction after each step (such as a filter); `off` is the only value
    hybrid: Hybrid

    def __post_init__(self):
        _check(self.builder != "gcn" or self.rung == "black_box", "model.builder",
               "gcn is the black box's negative control only")
        _check(self.layers >= 1, "model.layers", "is at least 1")
        _check(self.width >= 1, "model.width", "is at least 1")


@dataclass(frozen=True)
class LossWeights:
    """Weights of the loss terms beside the NMSE over all nodes."""

    support: float                              # w_s, support-region NMSE
    bearing: float                              # w_b, bearing relative displacement and acceleration
    force: float                                # w_f, the hybrid's scalar per support edge (difference or real force)
    damping: float                              # w_d, Rayleigh coefficient estimate

    def __post_init__(self):
        for field in dataclasses.fields(self):
            _check(getattr(self, field.name) >= 0, f"training.loss_weights.{field.name}",
                   "is not negative")


@dataclass(frozen=True)
class Optimiser:
    """Optimiser settings."""

    lr: float
    schedule: Literal["plateau", "exponential"]     # how the learning rate changes over a run
    lr_final: float                                 # exponential: the learning rate of the last epoch
    batch_size: int
    epochs: int
    held_epochs: int                                # exponential: more epochs after those, at the rate of the last of them
    patience: int
    grad_clip: float

    @property
    def epochs_in_all(self) -> int:
        """The epochs of a run: those of the schedule and those the rate is held for after them."""
        return self.epochs + self.held_epochs

    def __post_init__(self):
        _check(self.lr > 0, "training.optimiser.lr", "is positive")
        _check(self.lr_final > 0, "training.optimiser.lr_final", "is positive")
        _check(self.schedule != "exponential" or self.lr_final <= self.lr, "training.optimiser.lr_final",
               "is at most training.optimiser.lr: under the schedule `exponential` the learning rate falls over the epochs")
        _check(self.batch_size >= 1, "training.optimiser.batch_size", "is at least 1")
        _check(self.epochs >= 1, "training.optimiser.epochs", "is at least 1")
        _check(self.held_epochs >= 0, "training.optimiser.held_epochs", "is not negative")
        # Under `plateau` no rate is set in advance, so there is none to hold.
        _check(self.held_epochs == 0 or self.schedule == "exponential", "training.optimiser.held_epochs",
               "is 0 under the schedule `plateau`: the rate that is held is the one the schedule `exponential` ends on")
        _check(self.patience >= 0, "training.optimiser.patience", "is not negative")
        _check(self.grad_clip > 0, "training.optimiser.grad_clip", "is positive")


@dataclass(frozen=True)
class Validation:
    """The validation rollout that selects the checkpoint."""

    select_on: Literal["all", "measured", "unmeasured", "support"]
    every_epochs: int
    rollout_steps: int | None                   # None = whole events

    def __post_init__(self):
        _check(self.every_epochs >= 1, "training.validation.every_epochs", "is at least 1")
        _check(self.rollout_steps is None or self.rollout_steps >= 1,
               "training.validation.rollout_steps", "is at least 1, or null for whole events")


@dataclass(frozen=True)
class Training:
    """Training scheme."""

    state_noise: Literal["share", "auto"] | float   # share = a share of the displacement scale of the normaliser;
    #                                                 auto = the model's one-step error; else a value [m]
    state_noise_share: float                    # share: sigma is this times the scale a displacement is divided by
    state_noise_probe_epochs: int               # auto: noise-free epochs before that error is measured
    noise_source: Literal["random_walk", "recorded"]
    rollout_finetune: int                       # steps of short-rollout fine-tuning; not implemented: 0 = off is the only value
    repetition: int                             # which repetition of a run: keys its weights, its order and its noise
    continues: str | None                       # the experiment whose run of the same repetition a run goes on from
    loss_weights: LossWeights
    support_radius: int                         # hops around a support that count as its region
    optimiser: Optimiser
    validation: Validation

    def __post_init__(self):
        _check(isinstance(self.state_noise, str) or self.state_noise >= 0, "training.state_noise",
               "is share, auto or a standard deviation that is not negative [m]")
        _check(self.state_noise_share >= 0, "training.state_noise_share", "is not negative")
        _check(self.rollout_finetune >= 0, "training.rollout_finetune", "is not negative")
        _check(self.state_noise_probe_epochs >= 1, "training.state_noise_probe_epochs", "is at least 1")
        _check(self.repetition >= 0, "training.repetition", "is not negative")
        # A config that goes on from a run has epochs to add to it.
        _check(self.continues is None or self.optimiser.held_epochs >= 1, "training.continues",
               "names a run to go on from only where training.optimiser.held_epochs adds epochs to it")
        _check(self.support_radius >= 0, "training.support_radius", "is not negative")


@dataclass(frozen=True)
class Infra:
    """Machine settings."""

    device: Literal["auto", "cpu", "mps"]       # auto = startup trial
    threads: int | None                         # threads of the CPU arithmetic; None = torch's own number

    def __post_init__(self):
        _check(self.threads is None or self.threads >= 1, "infra.threads", "is at least 1, or null for torch's own number")


#: The sets of an experiment that a config lists. A fourth, "held_back", follows from them.
SETS = ("train", "val", "test")


@dataclass(frozen=True)
class ExperimentSet:
    """One set of an experiment: the runs of these bridges, in these versions,
    under these records, in these modes. Empty lists mean that the experiment has no such set."""

    bridges: tuple[str, ...]                    # names defined in vsgnn.geometry.DEFINITIONS; a test set also takes those of TEST_ONLY
    versions: tuple[int | str, ...]             # "design", or the seed of a variant
    records: tuple[str, ...]
    modes: tuple[str, ...]                      # of vsgnn.bearings.NONLINEAR_MODES
    kinds: tuple[Literal["synthetic", "recorded"], ...]     # three-minute runs, or the record as recorded

    @property
    def lists(self) -> dict[str, tuple]:
        return {"bridges": self.bridges, "versions": self.versions, "records": self.records, "modes": self.modes}

    def members(self) -> set[tuple]:
        """Every (bridge, version, mode, record) of the set: what may belong to one set only."""
        return {(bridge, version, mode, record) for bridge in self.bridges for version in self.versions
                for mode in self.modes for record in self.records}


@dataclass(frozen=True)
class Experiment:
    """What one model is trained, validated and tested on."""

    name: str                                   # a run records it with its sets
    train: ExperimentSet                        # what the model learns from
    val: ExperimentSet                          # chooses the checkpoint and is tuned on
    test: ExperimentSet                         # transfer tests, and the locked records at the very end
    hold_back_variants: bool                    # held_back_versions leave training and validation
    held_back_versions: tuple[int, ...]         # ... and are a test set of their own: the validation runs on them
    final_evaluation: bool                      # the final evaluation: the test records open

    def __post_init__(self):
        _check(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", self.name) is not None, "experiment.name",
               "is a name of letters, digits, dots, dashes and underscores (it names files)")

    def selection(self, name: str) -> ExperimentSet:
        """The set ``name`` as it is used: "train", "val" and "test" as listed, less the versions
        that are held back; "held_back" is the validation set on those versions, and empty
        unless ``hold_back_variants`` is on."""
        # The versions held back are a set of their own, the validation records on them.
        held = set(self.held_back_versions) if self.hold_back_variants else set()
        if name == "held_back":
            versions = tuple(version for version in self.val.versions if version in held)
            return dataclasses.replace(self.val, versions=versions) if versions else ExperimentSet((), (), (), (), self.val.kinds)
        chosen = getattr(self, name)
        if name in ("train", "val"):
            return dataclasses.replace(chosen, versions=tuple(version for version in chosen.versions if version not in held))
        return chosen


def _check_experiment(experiment: Experiment, data: Data) -> None:
    """The rules that tie an experiment to the data set."""
    _check(set(experiment.held_back_versions) <= set(data.variant_seeds), "experiment.held_back_versions",
           "holds only seeds that are also in data.variant_seeds")
    # The split is by record; only a test set may take any record.
    allowed = {"train": data.train_records, "val": data.val_records,
               "test": (*data.train_records, *data.val_records, *data.test_records)}
    for name in SETS:
        chosen, where = getattr(experiment, name), f"experiment.{name}"
        filled = [bool(values) for values in chosen.lists.values()]
        _check(all(filled) or (name == "test" and not any(filled)), where,
               "lists bridges, versions, records and modes" + (", or none of them" if name == "test" else ""))
        for field, values in chosen.lists.items():
            _check(len(set(values)) == len(values), f"{where}.{field}", "names nothing twice")
        # A bridge that is only tested on (geometry.TEST_ONLY) may be named in a test set and in no other.
        known = geometry.every() if name == "test" else geometry.DEFINITIONS
        _check(set(chosen.bridges) <= set(known), f"{where}.bridges", f"holds only {', '.join(known)}; got {list(chosen.bridges)}")
        _check(set(chosen.modes) <= set(bearings.NONLINEAR_MODES), f"{where}.modes",
               f"holds only {', '.join(bearings.NONLINEAR_MODES)}; got {list(chosen.modes)}")
        _check(set(chosen.versions) <= {"design", *data.variant_seeds}, f"{where}.versions",
               f"holds only design and the seeds of data.variant_seeds; got {list(chosen.versions)}")
        _check(set(chosen.records) <= set(allowed[name]), f"{where}.records",
               {"train": "holds only training records (data.train_records): the split is by record, and a validation or "
                         "a test record never trains",
                "val": "holds only validation records (data.val_records): a training record does not validate, and a "
                       "test record stays locked",
                "test": "holds only records of the data set"}[name] + f"; got {list(chosen.records)}")
        _check(len(chosen.kinds) > 0 and len(set(chosen.kinds)) == len(chosen.kinds), f"{where}.kinds",
               "is a non-empty list of synthetic and recorded, each once")
        # Only training records have synthetic runs.
        _check("synthetic" not in chosen.kinds or set(chosen.records) <= set(data.train_records), f"{where}.kinds",
               "asks for synthetic runs of training records only: no other record has any")
    _check(len(experiment.selection("train").versions) > 0, "experiment.train.versions",
           "keeps at least one version to train on when the variants of experiment.held_back_versions are held back")
    # Leakage between the sets is checked on (bridge, version, mode, record).
    # Training and validation are apart by their records already.
    members = {name: experiment.selection(name).members() for name in (*SETS, "held_back")}
    for name, other in (("test", "train"), ("test", "val"), ("test", "held_back")):
        shared = sorted(members[name] & members[other], key=str)
        _check(not shared, f"experiment.{name}",
               f"shares no bridge, version, mode and record with the {other.replace('_', '-')} set of the experiment "
               f"(no leakage between its sets); it shares {len(shared)}, the first: {shared[0] if shared else None}")
    # The normaliser never sees what an experiment is tested on. Fitted on the whole data set it
    # is fitted on every training record on every bridge. So a test on a bridge the model never
    # trains on, or on a training record, needs the normaliser of the model's own training set.
    # A bridge that is only tested on has no run in the data set, so no normaliser is fitted on it.
    of_the_data_set = [bridge for bridge in experiment.test.bridges if bridge in geometry.DEFINITIONS]
    unseen = [bridge for bridge in of_the_data_set if bridge not in experiment.train.bridges]
    trained_on = [record for record in experiment.test.records if record in data.train_records] if of_the_data_set else []
    _check(not (unseen or trained_on) or data.normaliser_fit == "training_set", "data.normaliser_fit",
           "is training_set when experiment.test names "
           + " and ".join(what for what, named in ((f"a bridge the model never trains on ({', '.join(unseen)})", unseen),
                                                    (f"a training record ({', '.join(trained_on)})", trained_on)) if named)
           + ": fitted on the whole data set, the normaliser would be fitted on runs of what the model is tested on")


@dataclass(frozen=True)
class Config:
    """One complete experiment."""

    data: Data
    experiment: Experiment
    sensors: Sensors
    damping: Damping
    bearings: Bearings
    excitation: Excitation
    time: Time
    storage: Storage
    graph: Graph
    model: Model
    training: Training
    infra: Infra

    def __post_init__(self):
        _check_experiment(self.experiment, self.data)
        # A run goes on from a run of another experiment, in a folder of its own.
        _check(self.training.continues != self.experiment.name, "training.continues",
               f"is another experiment than the config's own ({self.experiment.name}): a run does not go on from itself")


# =========================================================================== #
#  YAML dialect
# =========================================================================== #
class _Loader(yaml.SafeLoader):
    """SafeLoader with YAML 1.2 scalars: only true/false are booleans (``off`` stays a word) and
    an exponent needs no sign (``1.8e9`` is a number). A key given twice is an error."""

    def construct_mapping(self, node, deep=False):
        seen = set()
        for key_node, _ in node.value:
            key = self.construct_object(key_node, deep=deep)
            if key in seen:
                raise ConfigError(
                    f"key {key!r} is given twice (line {key_node.start_mark.line + 1})")
            seen.add(key)
        return super().construct_mapping(node, deep=deep)


_Loader.yaml_implicit_resolvers = {
    first: [(tag, pattern) for tag, pattern in resolvers
            if tag not in ("tag:yaml.org,2002:bool", "tag:yaml.org,2002:float")]
    for first, resolvers in yaml.SafeLoader.yaml_implicit_resolvers.items()
}
_Loader.add_implicit_resolver(
    "tag:yaml.org,2002:bool", re.compile(r"^(?:true|True|TRUE|false|False|FALSE)$"), list("tTfF"))
_Loader.add_implicit_resolver(
    "tag:yaml.org,2002:float",
    re.compile(r"""^(?:[-+]?[0-9][0-9_]*\.[0-9_]*(?:[eE][-+]?[0-9]+)?
                    |[-+]?[0-9][0-9_]*[eE][-+]?[0-9]+
                    |[-+]?\.[0-9_]+(?:[eE][-+]?[0-9]+)?
                    |[-+]?\.(?:inf|Inf|INF)
                    |\.(?:nan|NaN|NAN))$""", re.VERBOSE),
    list("-+0123456789."))


def parse_yaml(text: str):
    """YAML text as plain data, in the dialect described on :class:`_Loader`."""
    return yaml.load(text, Loader=_Loader)


def parse_overrides(assignments: typing.Sequence[str]) -> dict[str, object]:
    """Fields given as `field=value`, as on a command line, as :func:`load` takes them: every
    value is read as YAML, so `1`, `1e-3`, `true`, `null` and `[a, b]` are what they look like."""
    return {field: parse_yaml(value) for field, _, value in (one.partition("=") for one in assignments)}


def read_yaml(path: str | os.PathLike) -> dict:
    """A YAML file as a plain mapping, in the same dialect."""
    with open(path, encoding="utf-8") as handle:
        return parse_yaml(handle.read())


# =========================================================================== #
#  Mapping -> dataclasses
# =========================================================================== #
def _describe(annotation) -> str:
    """An annotation in words, for error messages."""
    origin = typing.get_origin(annotation)
    if dataclasses.is_dataclass(annotation):
        return "a mapping"
    if origin is Literal:
        return "one of " + ", ".join(str(choice) for choice in typing.get_args(annotation))
    if origin in (typing.Union, types.UnionType):
        return " or ".join(_describe(member) for member in typing.get_args(annotation))
    if origin is tuple:
        members = typing.get_args(annotation)
        if len(members) == 2 and members[1] is Ellipsis:
            return f"a list of {_describe(members[0])}"
        return f"a list of {len(members)} values"
    return {bool: "true or false", int: "an integer", float: "a number", str: "a string",
            type(None): "null"}[annotation]


def _refuse(where: str, annotation, value) -> ConfigError:
    return ConfigError(f"{where}: expected {_describe(annotation)}; got {value!r}")


def _convert(annotation, value, where: str):
    """``value`` as the type ``annotation`` asks for, or a ConfigError naming ``where``."""
    origin = typing.get_origin(annotation)
    if dataclasses.is_dataclass(annotation):
        return _build(annotation, value, where)
    if origin is Literal:
        for choice in typing.get_args(annotation):
            if type(value) is type(choice) and value == choice:
                return value
        raise _refuse(where, annotation, value)
    if origin in (typing.Union, types.UnionType):
        for member in typing.get_args(annotation):
            try:
                return _convert(member, value, where)
            except ConfigError:
                continue
        raise _refuse(where, annotation, value)
    if origin is tuple:
        members = typing.get_args(annotation)
        if not isinstance(value, (list, tuple)):
            raise _refuse(where, annotation, value)
        if len(members) == 2 and members[1] is Ellipsis:
            members = (members[0],) * len(value)
        elif len(members) != len(value):
            raise _refuse(where, annotation, value)
        return tuple(_convert(member, item, f"{where}[{index}]")
                     for index, (member, item) in enumerate(zip(members, value)))
    is_bool = isinstance(value, bool)
    if annotation is type(None) and value is None:
        return None
    if annotation is bool and is_bool:
        return value
    if annotation is int and isinstance(value, int) and not is_bool:
        return value
    if annotation is float and isinstance(value, (int, float)) and not is_bool:
        return float(value)
    if annotation is str and isinstance(value, str):
        return value
    raise _refuse(where, annotation, value)


def _build(cls, raw, where: str):
    """Dataclass ``cls`` from the mapping ``raw``; ``where`` is its dotted path ('' at the top)."""
    prefix = f"{where}." if where else ""
    if not isinstance(raw, dict):
        raise ConfigError(f"{where or 'config'}: expected a mapping; got {raw!r}")
    names = [field.name for field in dataclasses.fields(cls)]
    unknown = [key for key in raw if key not in names]
    if unknown:
        raise ConfigError(
            f"unknown key {', '.join(prefix + str(key) for key in unknown)}; "
            f"the schema (src/vsgnn/config.py) knows {', '.join(prefix + name for name in names)}")
    missing = [name for name in names if name not in raw]
    if missing:
        raise ConfigError(f"missing key {', '.join(prefix + name for name in missing)}")
    hints = typing.get_type_hints(cls)
    return cls(**{name: _convert(hints[name], raw[name], prefix + name) for name in names})


def from_dict(raw: dict) -> Config:
    """A validated :class:`Config` from a plain mapping."""
    return _build(Config, raw, "")


def from_record(raw: dict) -> tuple[Config, list[str]]:
    """The config a run recorded (`run.json`), read by the schema as it is now, and the dotted
    fields the schema has gained since: the record does not have them, and they take the
    baseline's value. For a finished run that is restored; a new run is read by
    :func:`from_dict`, which refuses a missing field by name. A key the schema does not know is
    refused here too."""
    # The baseline's value for what a record does not have.
    gained = []

    def completed(recorded, baseline, prefix: str):
        if not isinstance(recorded, dict) or not isinstance(baseline, dict):
            return recorded
        whole = dict(recorded)
        for name, value in baseline.items():
            if name not in recorded:
                gained.append(prefix + name)
                whole[name] = value
            else:
                whole[name] = completed(recorded[name], value, f"{prefix}{name}.")
        return whole

    return from_dict(completed(raw, to_dict(load(BASELINE)), "")), sorted(gained)


def to_dict(cfg) -> dict:
    """A config, or one group of it, as plain dicts and lists (for YAML, JSON and HDF5)."""
    if dataclasses.is_dataclass(cfg):
        return {field.name: to_dict(getattr(cfg, field.name)) for field in dataclasses.fields(cfg)}
    if isinstance(cfg, tuple):
        return [to_dict(item) for item in cfg]
    return cfg


def _overridden(raw: dict, overrides: typing.Mapping[str, object] | None) -> dict:
    """``raw`` with the dotted fields of ``overrides`` replaced, in place."""
    for dotted, value in (overrides or {}).items():
        *parents, leaf = dotted.split(".")
        group = raw
        for part in parents:
            group = group.get(part) if isinstance(group, dict) else None
        if not isinstance(group, dict) or leaf not in group:
            raise ConfigError(f"unknown key {dotted} in the overrides")
        group[leaf] = value
    return raw


def _read(path: str | os.PathLike) -> dict:
    """A config file as a plain mapping. A file that holds the two keys ``base`` (a config file
    beside it) and ``overrides`` (dotted fields) is that base with those fields changed."""
    raw = read_yaml(path)
    if isinstance(raw, dict) and "base" in raw:
        if set(raw) - {"base", "overrides"}:
            raise ConfigError(f"{path}: a config that names a `base` holds `base` and `overrides` and nothing else; "
                              f"it also holds {', '.join(sorted(set(raw) - {'base', 'overrides'}))}")
        return _overridden(_read(pathlib.Path(path).parent / raw["base"]), raw.get("overrides"))
    return raw


def load(path: str | os.PathLike, overrides: typing.Mapping[str, object] | None = None) -> Config:
    """Read and validate a config file.

    ``overrides`` maps dotted fields to new values, ``{"data.spread": 0.20}``. They replace what
    the file says before validation, and may only name fields that the file has. A file may
    itself be another config with a few fields changed (:func:`_read`).
    """
    return from_dict(_overridden(_read(path), overrides))


def with_overrides(cfg: Config, overrides: typing.Mapping[str, object]) -> Config:
    """``cfg`` with the dotted fields of ``overrides`` changed, validated again. ``cfg`` itself
    is not touched."""
    return from_dict(_overridden(to_dict(cfg), overrides))
