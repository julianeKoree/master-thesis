"""The run file: one HDF5 file per run, the contract between simulation and training.

    path = runfile.write(path, model, run, cfg, strung)       # strung: what excited the run
    stored = runfile.read(path)                               # stored.data["disp"], stored.attrs["config"], ...

:data:`SCHEMA` lists every data set: its type, its shape, its unit and what it is. A file holds
exactly these.

What is in a file
-----------------
- The histories as float32, compressed: the state of every node, the ground motion and
  the state of every bearing. Sample k is the state at t = k dt (:class:`vsgnn.simulate.Run`).
  Displacements are relative to the ground and measured from the unloaded position;
  ``static/disp`` is the dead-load state they start from, in float64.
- Everything that varies between variants, twice: as designed and as built (the actual value).
  The models receive the masses and EA as built in stage 1 and as designed in stage 2, and the bearing values as built; the file keeps both so that
  either can be read without the code that made it (:func:`stored_name`).
- The factors of the variant, its Rayleigh coefficients (design and actual), the events of the
  run and how each was scaled, the contact log, the config, the seeds and the solver's record.
- The joints (``bridge/nodes``) are metadata for plots and never a model input.

A file is written under a temporary name and renamed when it is complete, so a run that died
while writing cannot pass for a finished one. Nothing is written inside the repo.
"""

from __future__ import annotations

import datetime
import json
import os
import pathlib
from collections.abc import Sequence
from dataclasses import dataclass

import h5py
import numpy as np

from vsgnn import bearings, config, excitation, paths, records, seeds, simulate

SCHEMA_VERSION = 1

#: Gzip level 4 with the byte-shuffle filter, in chunks of this many steps.
#: The hardware check measures what it costs and saves (:func:`vsgnn.hardware.simulation_check`).
COMPRESSION = {"compression": "gzip", "compression_opts": 4, "shuffle": True}
CHUNK_STEPS = 2048


@dataclass(frozen=True)
class Field:
    """One data set of a run file."""

    dtype: str         # numpy dtype, or "str" for text
    shape: tuple       # sizes; a name stands for a count of the run (steps, nodes, members, ...)
    unit: str          # SI unit, "-" for a number without one, "" for text and indices
    meaning: str


def _history(shape: tuple, unit: str, meaning: str, dtype: str = "float32") -> Field:
    return Field(dtype, ("steps", *shape), unit, meaning)


#: Where a value that varies between variants can be taken from (``graph.parameter_source``).
SOURCES = ("as_built", "design")


def stored_name(name: str, source: str) -> str:
    """The name under which a run file holds ``name`` as built (``source`` "as_built") or as
    designed ("design"): ``bridge/mass`` and ``bridge/mass_design``."""
    if source not in SOURCES:
        raise ValueError(f"a value is read as_built or design, not {source!r}")
    return name if source == "as_built" else f"{name}_design"


def _twice(name: str, shape: tuple, unit: str, meaning: str) -> dict[str, Field]:
    """A quantity that varies between variants: as built, and as designed."""
    return {stored_name(name, "as_built"): Field("float64", shape, unit, f"{meaning}, as built"),
            stored_name(name, "design"): Field("float64", shape, unit, f"{meaning}, as designed")}


SCHEMA: dict[str, Field] = {
    # --- the histories
    "disp": _history(("nodes", 2), "m", "displacement relative to the ground, from the unloaded position"),
    "vel": _history(("nodes", 2), "m/s", "velocity relative to the ground"),
    "accel": _history(("nodes", 2), "m/s^2", "acceleration relative to the ground"),
    "accel_total": _history(("nodes", 2), "m/s^2", "acceleration plus ground acceleration: what a sensor measures"),
    "ground": _history((2,), "m/s^2", "ground acceleration, horizontal and vertical"),
    "bearing/closing": _history(("edges",), "m", "relative displacement of every bearing"),
    "bearing/closing_rate": _history(("edges",), "m/s", "its rate"),
    "bearing/force": _history(("edges",), "N", "force of every bearing on its support node"),
    "bearing/state": _history(("edges",), "-", "0 open, 1 closed, 2 lifted", dtype="int8"),
    "bearing/difference_force": _history(("edges",), "N", "force minus the bearing's linear part"),
    # --- the dead-load state
    "static/disp": Field("float64", ("nodes", 2), "m", "displacement at dead load, which is disp[0]"),
    "static/closing": Field("float64", ("edges",), "m", "closing of every bearing at dead load"),
    "static/force": Field("float64", ("edges",), "N", "force of every bearing at dead load"),
    # --- the bridge
    "bridge/nodes": Field("float64", ("nodes", 2), "m", "joint coordinates: for plots, never a model input"),
    "bridge/members": Field("int32", ("members", 2), "", "the two nodes of every bar"),
    "bridge/member_group": Field("str", ("members",), "", "bottom_chord, top_chord or diagonal"),
    "bridge/areas": Field("float64", ("members",), "m^2", "cross-section of every bar"),
    **_twice("bridge/mass", ("nodes",), "kg", "lumped mass of every node"),
    **_twice("bridge/EA", ("members",), "N", "axial stiffness of every bar"),
    "bridge/span": Field("int32", ("nodes",), "", "index of the span a node lies in"),
    "bridge/chord": Field("str", ("nodes",), "", "bottom or top"),
    "bridge/support_node": Field("int32", ("supports",), "", "the node of every support, from the left"),
    "bridge/support_role": Field("str", ("supports",), "", "abutment or pier"),
    # --- the support edges
    "edge/support": Field("int32", ("edges",), "", "index of the edge's support"),
    "edge/node": Field("int32", ("edges",), "", "the support node of the edge"),
    "edge/axis": Field("str", ("edges",), "", "vertical or horizontal"),
    "edge/kind": Field("str", ("edges",), "", "elastomer, linear, spring, stop or free"),
    "edge/direction": Field("float64", ("edges", 2), "-", "unit vector from the bearing node to the support node"),
    **_twice("edge/d_static", ("edges",), "m", "closing at dead load"),
    **_twice("edge/f_static", ("edges",), "N", "force at dead load"),
    **_twice("edge/k_lin", ("edges",), "N/m", "stiffness of the linear part"),
    **_twice("edge/f_ref", ("edges",), "N", "force scale of an elastomer or a stop; NaN elsewhere"),
    **_twice("edge/gap", ("edges",), "m", "gap of a stop; NaN elsewhere"),
    **_twice("edge/k_sub", ("edges",), "N/m", "substructure in series (inf = rigid); NaN where there is none"),
    # --- the variant
    "variant/factor_mass": Field("float64", ("nodes",), "-", "factor on every node mass"),
    "variant/factor_ea": Field("float64", ("members",), "-", "factor on every bar's EA"),
    "variant/factor_elastomer": Field("float64", ("supports",), "-", "factor on every vertical elastomer"),
    "variant/factor_buffer": Field("float64", ("supports",), "-", "factor on the buffer of every stop"),
    "variant/factor_gap": Field("float64", ("supports",), "-", "factor on the gap of every stop"),
    "variant/factor_substructure_vertical": Field("float64", ("supports",), "-", "factor on the piles below every bearing"),
    "variant/factor_substructure_abutment": Field("float64", ("supports",), "-", "factor on the abutment behind every stop"),
    **{f"variant/frequencies_hz{suffix}": Field("float64", ("modes",), "Hz", f"lowest modes of the dead-load tangent model, {which}")
       for suffix, which in (("", "as built"), ("_design", "as designed"))},
    # --- the excitation
    "event/first": Field("int32", ("events",), "", "first sample of every event"),
    "event/stop": Field("int32", ("events",), "", "the sample after its last"),
    "event/scale": Field("float64", ("events",), "-", "factor on both components"),
    "event/scale_v": Field("float64", ("events",), "-", "extra factor on the vertical from the cap"),
    "event/scale_v_parent": Field("float64", ("events",), "-", "extra factor on the vertical of a synthetic"),
    "event/pga_h_g": Field("float64", ("events",), "g", "horizontal peak of the event as applied"),
    "event/pga_v_g": Field("float64", ("events",), "g", "vertical peak of the event as applied"),
    # --- the contact log
    "contact/edge": Field("int32", ("contacts",), "", "the support edge of every episode"),
    "contact/kind": Field("str", ("contacts",), "", "uplift, touchdown or pounding"),
    "contact/start": Field("int32", ("contacts",), "", "its first step"),
    "contact/steps": Field("int32", ("contacts",), "", "how many steps it lasts"),
    "contact/peak": Field("float64", ("contacts",), "m or N", "largest lift [m] of an uplift, largest force [N] of a contact"),
    "contact/complete": Field("bool", ("contacts",), "", "False if the run ended before the episode did"),
}

_TEXT = h5py.string_dtype()


@dataclass(frozen=True, eq=False)
class Stored:
    """A run file read back in full."""

    attrs: dict                       # what the run was; config, seeds and solver decoded
    data: dict[str, np.ndarray]       # every data set of :data:`SCHEMA` by its name


# =========================================================================== #
#  Writing
# =========================================================================== #
def _number(value) -> float:
    """A float for a value that may be missing: None becomes NaN."""
    return np.nan if value is None else float(value)


def _edge_values(system) -> dict[str, np.ndarray]:
    edges = system.edges
    return {name: np.array([_number(getattr(edge, name)) for edge in edges])
            for name in ("d_static", "f_static", "k_lin", "f_ref", "gap", "k_sub")}


def _contact_log(log) -> dict[str, np.ndarray]:
    return {"contact/edge": np.array([episode.edge for episode in log], dtype=np.int32),
            "contact/kind": np.array([episode.kind for episode in log], dtype=object),
            "contact/start": np.array([episode.start for episode in log], dtype=np.int32),
            "contact/steps": np.array([episode.steps for episode in log], dtype=np.int32),
            "contact/peak": np.array([episode.peak for episode in log], dtype=np.float64),
            "contact/complete": np.array([episode.complete for episode in log], dtype=bool)}


def static_arrays(model: simulate.Model) -> dict[str, np.ndarray]:
    """The data sets of :data:`SCHEMA` that are the same for every run of ``model``: its
    dead-load state, its bridge, its support edges and its variant. Not yet cast to their stored
    types (:func:`as_read`)."""
    variant = model.variant
    bridge, design = variant.bridge, variant.design
    system = model.system
    # The design bridge on its own bearings, in the mode of the run: the "as designed" column.
    designed = bearings.build(design.bridge, design.values, model.mode)
    actual_edges, design_edges = _edge_values(system), _edge_values(designed)
    factors = variant.factors
    return {
        "static/disp": model.u_static.reshape(-1, 2), "static/closing": model.static_closing, "static/force": model.static_force,
        "bridge/nodes": bridge.nodes, "bridge/members": bridge.members,
        "bridge/member_group": np.array(bridge.member_groups, dtype=object), "bridge/areas": bridge.areas,
        "bridge/mass": bridge.masses, "bridge/mass_design": design.bridge.masses,
        "bridge/EA": bridge.EA, "bridge/EA_design": design.bridge.EA,
        "bridge/span": bridge.span, "bridge/chord": np.array(bridge.chord, dtype=object),
        "bridge/support_node": np.array([support.node for support in bridge.supports]),
        "bridge/support_role": np.array([support.role for support in bridge.supports], dtype=object),
        "edge/support": np.array([edge.support for edge in system.edges]),
        "edge/node": np.array([edge.node for edge in system.edges]),
        "edge/axis": np.array([edge.axis for edge in system.edges], dtype=object),
        "edge/kind": np.array([edge.kind for edge in system.edges], dtype=object),
        "edge/direction": np.array([edge.direction for edge in system.edges]),
        **{f"edge/{name}": values for name, values in actual_edges.items()},
        **{f"edge/{name}_design": values for name, values in design_edges.items()},
        "variant/factor_mass": factors.mass, "variant/factor_ea": factors.ea,
        "variant/factor_elastomer": factors.elastomer, "variant/factor_buffer": factors.buffer,
        "variant/factor_gap": factors.gap,
        "variant/factor_substructure_vertical": factors.substructure_vertical,
        "variant/factor_substructure_abutment": factors.substructure_abutment,
        "variant/frequencies_hz": variant.frequencies_hz, "variant/frequencies_hz_design": design.frequencies_hz,
    }


def as_read(name: str, values) -> np.ndarray:
    """``values`` of the data set ``name`` in the type :func:`load` returns them in from a file."""
    return np.array(values, dtype=str) if SCHEMA[name].dtype == "str" else np.asarray(values, dtype=SCHEMA[name].dtype)


def _arrays(model: simulate.Model, run: simulate.Run, events) -> dict[str, np.ndarray]:
    """Every data set of :data:`SCHEMA` for one run, not yet cast to its stored type."""
    return {
        "disp": run.disp, "vel": run.vel, "accel": run.accel, "accel_total": run.accel_total, "ground": run.ground,
        "bearing/closing": run.closing, "bearing/closing_rate": run.closing_rate, "bearing/force": run.force,
        "bearing/state": run.state, "bearing/difference_force": run.difference_force,
        **static_arrays(model),
        "event/first": np.array([event.first for event in events]),
        "event/stop": np.array([event.stop for event in events]),
        **{f"event/{name}": np.array([getattr(event.motion, name) for event in events], dtype=float)
           for name in ("scale", "scale_v", "scale_v_parent", "pga_h_g", "pga_v_g")},
        **_contact_log(run.contacts),
    }


#: HDF5 has no None. Where an attribute is a number or nothing, the file holds this for nothing
#: and :func:`read` gives None back.
_NONE = -1
_OPTIONAL_ATTRIBUTES = ("variant_seed", "version")


def bridge_attributes(model: simulate.Model) -> dict:
    """The attributes of a run file that say what bridge its run was made on, as :func:`attributes`
    returns them: the same for every run of ``model``."""
    variant = model.variant
    return {
        "geometry": variant.geometry, "mode": model.mode, "variant_seed": None if variant.seed is None else int(variant.seed),
        "f_ref": variant.values.f_ref, "d_ref": variant.values.d_ref,
        "alpha": variant.rayleigh.alpha, "beta": variant.rayleigh.beta,
        "alpha_design": variant.design.rayleigh.alpha, "beta_design": variant.design.rayleigh.beta,
        "factor_pier_spring": variant.factors.pier_spring,
    }


def _attributes(model: simulate.Model, run: simulate.Run, cfg, strung: excitation.StrungRun, numbers: dict | None) -> dict:
    of_bridge = bridge_attributes(model)
    return {
        "numbers": json.dumps(numbers or {}),         # The numbers of a run travel with its file
        "schema": SCHEMA_VERSION,
        "created": datetime.datetime.now().isoformat(timespec="seconds"),
        **{**of_bridge, "variant_seed": _NONE if of_bridge["variant_seed"] is None else of_bridge["variant_seed"]},
        "record": strung.record, "role": records.role_of(strung.record, cfg.data),
        "kind": "recorded" if strung.version is None else "synthetic",
        "version": _NONE if strung.version is None else int(strung.version),
        "dt": run.dt, "n_steps": run.n_steps, "sim_substeps": cfg.time.sim_substeps,
        "config": json.dumps(config.to_dict(cfg)), "seeds": json.dumps(seeds.manifest()),
        "solver": json.dumps(run.solver),
    }


_JSON_ATTRIBUTES = ("config", "seeds", "solver", "numbers")


def write(path: str | os.PathLike, model: simulate.Model, run: simulate.Run, cfg,
          strung: excitation.StrungRun, numbers: dict | None = None) -> pathlib.Path:
    """Write the run ``run`` of ``model`` to ``path`` and return the path.

    ``strung`` is what excited the run: its record, its version (None for the record as
    recorded) and its events from first to last (:func:`vsgnn.excitation.strung_run`,
    :func:`vsgnn.excitation.recorded_run`). ``cfg`` is the config the run was made with, stored
    whole. ``numbers`` are plain numbers about the run that are kept with it as an attribute,
    such as what its bearings did (:func:`vsgnn.records.bearing_numbers`), so that an index of a
    data set can be built without reading a history.
    """
    path = paths.outside_repo(path, "a run file")
    events = strung.events
    if len(strung.ground) != run.n_steps or not events or any(
            not 0 <= event.first < event.stop <= run.n_steps for event in events):
        raise ValueError(f"the events do not fit a run of {run.n_steps} steps: an excitation of {len(strung.ground)} "
                         f"steps with events at {[(event.first, event.stop) for event in events]}")
    arrays = _arrays(model, run, events)
    attributes = _attributes(model, run, cfg, strung, numbers)

    path.parent.mkdir(parents=True, exist_ok=True)
    unfinished = path.with_name(path.name + ".unfinished")
    try:
        with h5py.File(unfinished, "w") as file:
            for name, field in SCHEMA.items():
                values = arrays[name]
                is_history = field.shape[0] == "steps"
                options = {**COMPRESSION, "chunks": (min(CHUNK_STEPS, run.n_steps), *values.shape[1:])} if is_history else {}
                stored = file.create_dataset(name, data=values, dtype=_TEXT if field.dtype == "str" else field.dtype,
                                             **options)
                stored.attrs["unit"] = field.unit
                stored.attrs["meaning"] = field.meaning
            file.attrs.update(attributes)
        os.replace(unfinished, path)
    finally:
        unfinished.unlink(missing_ok=True)
    return path


# =========================================================================== #
#  Reading
# =========================================================================== #
def _decoded(file: h5py.File, path) -> dict:
    """The root attributes of an open run file, as plain Python values."""
    if file.attrs.get("schema") != SCHEMA_VERSION:
        raise ValueError(f"{path} has run-file schema {file.attrs.get('schema')!r}, this code reads {SCHEMA_VERSION}")
    attrs = {name: value.item() if isinstance(value, np.generic) else value for name, value in file.attrs.items()}
    for name in _JSON_ATTRIBUTES:
        attrs[name] = json.loads(attrs[name])
    for name in _OPTIONAL_ATTRIBUTES:
        attrs[name] = None if attrs[name] == _NONE else attrs[name]
    return attrs


def attributes(path: str | os.PathLike) -> dict:
    """What the run of a run file was, without reading a history: its attributes, with config,
    seeds, solver record and numbers decoded. The seed of the design bridge and the version of
    a recorded motion come back as None."""
    with h5py.File(path, "r") as file:
        return _decoded(file, path)


def _values(file: h5py.File, name: str, rows: slice | tuple = ()) -> np.ndarray:
    stored = file[name]
    return np.array(stored.asstr()[()], dtype=str) if SCHEMA[name].dtype == "str" else stored[rows]


def load(path: str | os.PathLike, names: Sequence[str], first: int = 0, stop: int | None = None) -> dict[str, np.ndarray]:
    """The data sets ``names`` of a run file. Of a history the samples ``first`` up to, not
    including, ``stop`` (default: to its end); every other data set whole."""
    with h5py.File(path, "r") as file:
        return {name: _values(file, name, slice(first, stop) if SCHEMA[name].shape[0] == "steps" else ())
                for name in names}


def read(path: str | os.PathLike) -> Stored:
    """A run file in full: every data set of :data:`SCHEMA` and :func:`attributes`."""
    with h5py.File(path, "r") as file:
        attrs = _decoded(file, path)
        data = {name: _values(file, name) for name in SCHEMA}
    return Stored(attrs=attrs, data=data)

