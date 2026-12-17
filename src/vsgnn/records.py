"""Ground-motion records: the split, the intensity rule and what a record does to a bridge.

    record = records.load("elcentro", cfg.data)            # as recorded, with its role in the split
    motion = records.ground_motion(record, cfg)            # scaled by the intensity rule, at the model step
    motion, model, run = records.shake(cfg, "elcentro")    # the same on the design bridge of the config
    rows = records.measure(cfg, geometries=["2span"])      # one run per train and validation record
    row = records.measure_one(cfg, record)                 # one run of a record in hand (a synthetic)

The records are the processed files in ``data/seismic_records/processed`` of this repository
(``vsgnn.paths.RECORDS_DIR``): acceleration [m/s^2] for the components H1, H2 and V on a common
step of 5 ms. The first horizontal component drives the model's x and the vertical its y.

The intensity rule: one factor for both components puts the horizontal peak at 0.70 g, and the
vertical keeps the record's own V/H unless that would pass the cap ``excitation.pga_v_cap_g``.
Uplift and pounding are whatever the record then produces: measured and reported, never
targeted. A synthetic version of a record (:mod:`vsgnn.excitation`) gets the vertical peak of its
parent record: its own V/H is a matter of chance, because its two components get their
new phases separately.

Test records are locked until the final evaluation: :func:`load` refuses them unless the caller
says it is the final evaluation, and then leaves a line in the log.
"""

from __future__ import annotations

import dataclasses
import json
import logging
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

from vsgnn import config, contacts, linear, paths, simulate, variants

log = logging.getLogger("vsgnn")

#: The recorded horizontal component that drives the model's x. H2 is not used.
HORIZONTAL = "H1"


class Quarantined(RuntimeError):
    """A test record was asked for outside the final evaluation."""


@dataclass(frozen=True, eq=False)
class Record:
    """One record as stored: two components on a common step, not scaled. Either a recorded
    motion or a synthetic version of one (:mod:`vsgnn.excitation`), which then carries its
    parent's name, role and earthquake."""

    name: str
    role: str                  # "train" | "val" | "test"
    dt: float                  # [s]
    horizontal: np.ndarray     # (n,) [m/s^2]
    vertical: np.ndarray       # (n,) [m/s^2]
    earthquake: str            # from the record's own metadata
    realisation: tuple[int, int] | None    # of a synthetic: (version, event within the version)
    native_dt: float           # [s] the step the motion was recorded at, before it was brought to dt
    parent: Record | None = None           # of a synthetic: the record it is a version of

    @property
    def kind(self) -> str:
        """``recorded`` or ``synthetic``."""
        return "recorded" if self.realisation is None else "synthetic"

    @property
    def components(self) -> dict[str, np.ndarray]:
        """The two series by name: ``horizontal`` and ``vertical``."""
        return {"horizontal": self.horizontal, "vertical": self.vertical}


@dataclass(frozen=True, eq=False)
class GroundMotion:
    """A record as it is applied to a bridge: scaled by the intensity rule, at the model step."""

    record: str
    dt: float                  # [s] the model step
    ground: np.ndarray         # (n_steps, 2) [m/s^2] horizontal, vertical
    scale: float               # factor on both components
    scale_v: float             # extra factor on the vertical: 1 unless the cap binds
    scale_v_parent: float      # extra factor on the vertical of a synthetic, which gives it the
                               # vertical peak of its parent; 1 for a recorded motion
    pga_h_g: float             # peaks of the applied motion [g]
    pga_v_g: float


# =========================================================================== #
#  The split and the files
# =========================================================================== #
def role_of(name: str, data_cfg) -> str:
    """``train``, ``val`` or ``test``: where the split of the config puts the record ``name``."""
    for role, names in (("train", data_cfg.train_records), ("val", data_cfg.val_records),
                        ("test", data_cfg.test_records)):
        if name in names:
            return role
    raise KeyError(f"the record {name!r} is not in the split of the config")


def load(name: str, data_cfg, final_evaluation: bool = False) -> Record:
    """The record ``name`` as stored. A test record is refused unless ``final_evaluation`` is
    set, which is for the final evaluation alone; a record that stays locked
    (:data:`vsgnn.config.STAYS_LOCKED`) is refused with it as well."""
    role = role_of(name, data_cfg)
    # Test records stay locked until the final evaluation. By role, and by
    # name as well, so that no relabelled split unlocks them.
    if role == "test" or name in config.QUARANTINED_RECORDS:
        if not final_evaluation:
            raise Quarantined(
                f"{name!r} is a test record and stays quarantined until the final evaluation")
        # A record of STAYS_LOCKED is refused in a final evaluation too: of the test records only San Fernando is opened.
        if name in config.STAYS_LOCKED:
            raise Quarantined(f"{name!r} stays locked in the final evaluation too")
        log.warning("test record %s loaded for the final evaluation", name)
    stored = np.load(paths.RECORDS_DIR / f"{name}.npz", allow_pickle=True)
    horizontal, vertical = stored[HORIZONTAL].astype(float), stored["V"].astype(float)
    n = min(len(horizontal), len(vertical))
    meta = json.loads(str(stored["meta"]))
    return Record(name=name, role=role, dt=float(stored["dt"]), horizontal=horizontal[:n],
                  vertical=vertical[:n], earthquake=str(meta.get("event", name)),
                  realisation=None, native_dt=float(meta.get("native_dt", stored["dt"])))


# =========================================================================== #
#  Intensity and the model step
# =========================================================================== #
def intensity_scales(horizontal: np.ndarray, vertical: np.ndarray, pga_h_g: float,
               pga_v_cap_g: float) -> tuple[float, float]:
    """``(scale, scale_v)`` of the intensity rule. ``scale`` acts on both components and puts the
    horizontal peak at ``pga_h_g``. ``scale_v`` acts on the vertical only and is 1, the record's
    own V/H, unless the vertical peak would pass ``pga_v_cap_g``."""
    scale = pga_h_g * linear.G / np.abs(horizontal).max()
    scale_v = min(1.0, pga_v_cap_g * linear.G / (np.abs(vertical).max() * scale))
    return float(scale), float(scale_v)


def samples_at(n_stored: int, dt_stored: float, dt: float) -> int:
    """How many samples a series of ``n_stored`` samples every ``dt_stored`` has when it is
    sampled every ``dt`` over its own duration."""
    return int(np.floor((n_stored - 1) * dt_stored / dt + 1e-9)) + 1


def _at_step(series: np.ndarray, dt_stored: float, dt: float) -> np.ndarray:
    """``series`` sampled every ``dt`` over its own duration, by linear interpolation."""
    # What an OpenSees Path series does between the samples of a record.
    n_steps = samples_at(len(series), dt_stored, dt)
    return np.interp(np.arange(n_steps) * dt, np.arange(len(series)) * dt_stored, series)


def _v_over_h(record: Record, dt: float) -> float:
    """Vertical peak over horizontal peak of ``record`` at the step ``dt``."""
    return float(np.abs(_at_step(record.vertical, record.dt, dt)).max()
                 / np.abs(_at_step(record.horizontal, record.dt, dt)).max())


def at_intensity(record: Record, cfg, dt: float | None = None, level: int = 0) -> GroundMotion:
    """``record`` brought to the step ``dt`` (default: the model step of the config) and scaled
    by the intensity rule to the horizontal peak ``excitation.pga_h_levels_g[level]``. No
    tail of rest follows it (:func:`ground_motion` adds one).

    The factors are taken on the interpolated series, so the applied horizontal peak is exactly
    that level at any step. The vertical of a synthetic is first brought to the V/H of its
    parent at that step, so its vertical peak is its parent's and the cap then
    acts on it as on the parent.
    """
    dt = cfg.time.model_dt if dt is None else dt
    horizontal = _at_step(record.horizontal, record.dt, dt)
    vertical = _at_step(record.vertical, record.dt, dt)
    scale_v_parent = 1.0 if record.parent is None else _v_over_h(record.parent, dt) / _v_over_h(record, dt)
    scale, scale_v = intensity_scales(horizontal, vertical * scale_v_parent, cfg.excitation.pga_h_levels_g[level],
                                cfg.excitation.pga_v_cap_g)
    ground = np.stack([horizontal * scale, vertical * (scale * scale_v_parent * scale_v)], axis=1)
    return GroundMotion(record=record.name, dt=float(dt), ground=ground, scale=scale, scale_v=scale_v,
                        scale_v_parent=float(scale_v_parent),
                        pga_h_g=float(np.abs(ground[:, 0]).max() / linear.G),
                        pga_v_g=float(np.abs(ground[:, 1]).max() / linear.G))


def ground_motion(record: Record, cfg, dt: float | None = None, level: int = 0) -> GroundMotion:
    """``record`` as it is applied on its own: :func:`at_intensity`, followed by ``data.tail_s``
    seconds without excitation."""
    motion = at_intensity(record, cfg, dt, level)
    tail = np.zeros((int(round(cfg.data.tail_s / motion.dt)), 2))
    return dataclasses.replace(motion, ground=np.concatenate([motion.ground, tail]))


# =========================================================================== #
#  What a record does to a bridge
# =========================================================================== #
class Shaken(NamedTuple):
    """One record on one bridge."""

    motion: GroundMotion
    model: simulate.Model
    run: simulate.Run


def shake(cfg, name: str) -> Shaken:
    """The stored record ``name`` on the design bridge of the config: ``data.geometry`` in the
    mode ``data.mode``, scaled by the intensity rule, at the model step, with
    ``time.sim_substeps`` OpenSees steps per model step. A test record is refused."""
    return shake_record(cfg, load(name, cfg.data))


def shake_record(cfg, record: Record) -> Shaken:
    """A record in hand, recorded or synthetic, on the design bridge of the config: what
    :func:`shake` does for a stored record."""
    motion = ground_motion(record, cfg)
    model = simulate.build_model(variants.design(cfg), cfg.data.mode)
    return Shaken(motion, model, simulate.run(model, motion.ground, motion.dt, substeps=cfg.time.sim_substeps))


def measure(cfg, geometries, names=None) -> list[dict]:
    """One run per geometry and record on the design bridge, in the mode ``data.mode`` of the
    config, and what its bearings did: one row of :func:`measure_one` each.

    ``names`` defaults to the train and validation records of the config; a test record is
    refused.
    """
    names = list(cfg.data.train_records) + list(cfg.data.val_records) if names is None else list(names)
    return [measure_one(_for_geometry(cfg, geometry), load(name, cfg.data))
            for geometry in geometries for name in names]


def bearing_numbers(model: simulate.Model, run: simulate.Run) -> dict:
    """What the bearings did in ``run``, as plain numbers: the contact summary of
    :func:`vsgnn.contacts.summary` (shares of steps, counts, steps per contact), the largest
    lift in all and per support from the left [mm], the duration in steps of every hard landing
    and every hard pounding (a contact with a peak above ``contacts.HARD_PEAK_SHARE`` of F_ref:
    of a vertical bearing between two uplifts, or of a stop), the largest force of a vertical
    bearing as a share of F_ref, and the solver's fallbacks and wall time."""
    edges = model.system.edges
    found = contacts.summary(list(run.contacts), [edge.kind for edge in edges], run.state)
    f_ref = model.variant.values.f_ref
    hard = contacts.HARD_PEAK_SHARE * f_ref
    vertical = [k for k, edge in enumerate(edges) if edge.axis == "vertical"]
    lift_m = found.pop("max_lift_m")
    return {
        **found,
        "max_lift_mm": 1e3 * lift_m,
        "max_lift_mm_by_support": [1e3 * max((episode.peak for episode in run.contacts
                                              if episode.kind == "uplift" and episode.edge == k), default=0.0)
                                   for k in vertical],
        "hard_landing_steps": contacts.contact_steps(run.contacts, "touchdown", min_peak=hard).tolist(),
        "hard_pounding_steps": contacts.contact_steps(run.contacts, "pounding", min_peak=hard).tolist(),
        "peak_bearing_force_f_ref": float(run.force[:, vertical].max() / f_ref),
        "fallbacks": int(run.solver["fallbacks"]), "wall_s": round(run.solver["wall_s"], 3),
    }


def measure_one(cfg, record: Record) -> dict:
    """``record`` (recorded or synthetic) on the design bridge of the config, and what its
    bearings did, as one row of plain numbers: the intensity, the numbers of
    :func:`bearing_numbers` with the hard landings as their count, their shortest and their
    median."""
    motion, model, run = shake_record(cfg, record)
    found = bearing_numbers(model, run)
    landings = found["hard_landing_steps"]
    return {
        "geometry": cfg.data.geometry, "record": record.name, "role": record.role, "kind": record.kind,
        "realisation": None if record.realisation is None else list(record.realisation), "mode": model.mode,
        "dt": motion.dt, "duration_s": round((run.n_steps - 1) * motion.dt, 6), "n_steps": run.n_steps,
        "scale": motion.scale, "scale_v": motion.scale_v, "scale_v_parent": motion.scale_v_parent,
        "pga_h_g": motion.pga_h_g, "pga_v_g": motion.pga_v_g,
        **{key: found[key] for key in ("share_uplift", "share_pounding", "share_contact", "uplift_events",
                                       "touchdown_events", "pounding_events", "min_steps_per_contact",
                                       "median_steps_per_contact", "max_lift_mm")},
        "hard_landings": len(landings),
        "min_steps_hard_landing": min(landings, default=None),
        "median_steps_hard_landing": float(np.median(landings)) if landings else None,
        **{key: found[key] for key in ("peak_bearing_force_f_ref", "fallbacks", "wall_s")},
    }


def _for_geometry(cfg, geometry: str):
    """``cfg`` with its geometry replaced."""
    return dataclasses.replace(cfg, data=dataclasses.replace(cfg.data, geometry=geometry))
