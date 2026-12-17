"""Measures that hold the pipeline against independent references.

Each function returns one number or a few, to be held against a limit or drawn by a figure script
(``scripts/figures/``). The pipeline itself uses nothing from here.

The references:

- the numpy model (:mod:`vsgnn.linear`, :mod:`vsgnn.bearings`, :mod:`vsgnn.variants`), which
  shares no code with OpenSees: frequencies on pinned supports, the matrices, the gravity state,
  a linear run, and the linear model driven by the difference forces a nonlinear run recorded;
- energy: every law in the model is elastic, so the work done on a bridge has to be found again
  as kinetic energy, strain energy, energy stored in the bearings and damped energy.

For the synthetic records the reference is the parent record: its Fourier amplitudes, its
response spectrum and its Husid curve.

For the data set layer (the last section) the references are the file system and the bits of
the stored values: a copy of a data set with garbage in the place of every run that does not
feed training, which has to train the same, and the round trip of the normaliser on stored
values.
"""

from __future__ import annotations

import concurrent.futures
import multiprocessing
import os
import pathlib
from collections.abc import Sequence
from typing import NamedTuple

import numpy as np
import openseespy.opensees as ops
import torch
from torch import Tensor

from vsgnn import (bearings, config, contacts, dataset, excitation, generate, graphs, linear, metrics, paths, records, rollout,
                   seeds, sensors, simulate, survey, variants)
from vsgnn.models import hybrid, message_passing, physics_core


def _relative(found: np.ndarray, expected: np.ndarray) -> float:
    """Largest difference as a share of the largest expected entry."""
    return float(np.abs(found - expected).max() / np.abs(expected).max())


def _l2(found: np.ndarray, expected: np.ndarray) -> float:
    return float(np.linalg.norm(found - expected) / np.linalg.norm(expected))


def _flat(history: np.ndarray) -> np.ndarray:
    """(n_steps, n_nodes, 2) -> (n_steps, 2 n_nodes), the DOF order of :mod:`vsgnn.linear`."""
    return history.reshape(len(history), -1)


# =========================================================================== #
#  At rest
# =========================================================================== #
def pinned_frequencies(bridge, n_modes: int) -> np.ndarray:
    """Lowest natural frequencies [Hz] of the numpy truss with both translations of every
    support held (the pinned reference)."""
    pinned = [linear.dof(support.node, direction) for support in bridge.supports
              for direction in (linear.X, linear.Y)]
    omega, _ = linear.eigen(linear.stiffness(bridge.nodes, bridge.members, bridge.EA),
                            linear.lumped_mass(bridge.masses), fixed=pinned, n_modes=n_modes)
    return omega / (2.0 * np.pi)


def pinned_frequencies_opensees(bridge, n_modes: int) -> np.ndarray:
    """What :func:`pinned_frequencies` gives, from the OpenSees truss of :func:`vsgnn.simulate.build_truss`."""
    simulate.build_truss(bridge)
    for support in bridge.supports:
        ops.fix(support.node + 1, 1, 1)
    return simulate.frequencies(n_modes)


def matrix_differences(variant) -> dict[str, float]:
    """Largest relative difference between M, C and K read out of OpenSees and the numpy
    dead-load tangent model of ``variant``, in the `linear` mode (for checks only), where every bearing is
    its linear part. The fourth entry is what C would differ by if the bearings carried
    beta K as well: it has to be large (beta K is on the members only)."""
    m, K_members, K_bearings = variants.tangent_matrices(variant.bridge, variant.values)
    damping = variant.rayleigh.alpha * np.diag(m) + variant.rayleigh.beta * K_members
    M, C, K = simulate.read_matrices(simulate.build_model(variant, mode="linear"))
    return {"M": _relative(M, np.diag(m)), "C": _relative(C, damping), "K": _relative(K, K_members + K_bearings),
            "C with beta on the bearings": _relative(C, damping + variant.rayleigh.beta * K_bearings)}


def gravity_differences(variant, mode: str) -> dict[str, float]:
    """The gravity step of OpenSees against the dead-load state of :mod:`vsgnn.bearings`:
    the displacements as a share of the largest one, the forces of the support edges as a share
    of the bridge's weight, and the sum of the vertical bearing forces against the weight."""
    model = simulate.build_model(variant, mode)
    system = bearings.build(variant.bridge, variant.values, mode)
    weight = variant.bridge.masses.sum() * linear.G
    vertical = sum(force for force, edge in zip(model.static_force, system.edges) if edge.axis == "vertical")
    return {"displacement": _relative(model.u_static, system.u_static),
            "force": float(np.abs(model.static_force - [edge.f_static for edge in system.edges]).max() / weight),
            "weight": float(abs(vertical / weight - 1.0))}


# =========================================================================== #
#  In motion
# =========================================================================== #
#: A burst for checks in motion (:func:`burst`): 4 s at a step of 2 ms, peaks of 0.7 g
#: horizontally and 0.9 g vertically. Strong enough to lift the 2-span off and to close its stops.
CHECK_BURST = {"seconds": 4.0, "peak_h": 0.7 * linear.G, "peak_v": 0.9 * linear.G, "dt": 0.002}


def burst(seconds: float, peak_h: float, peak_v: float, dt: float) -> np.ndarray:
    """A made-up ground acceleration (n_steps, 2) [m/s^2] for checks: two sines per component
    under a smooth envelope that starts and ends at zero. The horizontal ones sit near the
    2-span's first and sliding modes (1.4 and 2.5 Hz), the vertical ones near its third mode and
    above (3.4 and 6.0 Hz). Records come from :mod:`vsgnn.records`."""
    t = np.arange(int(round(seconds / dt)) + 1) * dt
    envelope = np.sin(np.pi * t / t[-1]) ** 2
    horizontal = 0.6 * np.sin(2 * np.pi * 1.4 * t) + 0.4 * np.sin(2 * np.pi * 2.5 * t + 0.5)
    vertical = 0.5 * np.sin(2 * np.pi * 3.4 * t) + 0.5 * np.sin(2 * np.pi * 6.0 * t + 1.0)
    return np.stack([peak_h * envelope * horizontal, peak_v * envelope * vertical], axis=1)


def _ground_load(m: np.ndarray, ground: np.ndarray) -> np.ndarray:
    """Effective load (n_steps, 2 n_nodes) of a uniform ground acceleration: minus mass times it."""
    load = np.zeros((len(ground), len(m)))
    load[:, linear.X::2] = -m[linear.X::2] * ground[:, [linear.X]]
    load[:, linear.Y::2] = -m[linear.Y::2] * ground[:, [linear.Y]]
    return load


def numpy_run(variant, ground: np.ndarray, dt: float, edges=(), edge_forces=None) -> linear.Response:
    """The linear dead-load tangent model of ``variant`` under ``ground``, by the numpy Newmark:
    the motion about the dead-load state, started from rest with zero acceleration, as OpenSees
    starts.

    ``edge_forces`` (n_steps, n_edges) are extra forces on the support nodes along the direction
    of each of ``edges``. Given the difference forces a nonlinear run recorded, the linear model
    has to follow that run: that is what the hybrid's physics core does.
    """
    m, K_members, K_bearings = variants.tangent_matrices(variant.bridge, variant.values)
    C = variant.rayleigh.alpha * np.diag(m) + variant.rayleigh.beta * K_members
    load = _ground_load(m, ground)
    for k, edge in enumerate(edges):
        load[:, linear.dof(edge.node, linear.X)] += edge_forces[:, k] * edge.direction[0]
        load[:, linear.dof(edge.node, linear.Y)] += edge_forces[:, k] * edge.direction[1]
    return linear.newmark(m, C, K_members + K_bearings, load, dt, a0=np.zeros(len(m)))


def run_differences(model: simulate.Model, run: simulate.Run, substeps: int = 1,
                    with_difference_forces: bool = False) -> dict[str, float]:
    """Relative L2 difference in displacement (about the dead-load state), velocity and
    acceleration between a run and :func:`numpy_run` under the same excitation.

    For a run in the `linear` mode this compares two integrators of one linear system. With
    ``with_difference_forces`` the numpy model also gets the difference forces the run recorded,
    and then it has to follow a nonlinear run. ``substeps`` is what the run was made with: the
    reference then steps as finely, on the ground motion interpolated linearly.
    """
    ground, dt = run.ground, run.dt
    if substeps > 1:
        fine = np.arange(substeps * (run.n_steps - 1) + 1) * dt / substeps
        ground = np.stack([np.interp(fine, run.time, run.ground[:, k]) for k in (0, 1)], axis=1)
        dt = dt / substeps
    edges, forces = (model.system.edges, run.difference_force) if with_difference_forces else ((), None)
    reference = numpy_run(model.variant, ground, dt, edges, forces)
    return {"disp": _l2(_flat(run.disp) - model.u_static, reference.u[::substeps]),
            "vel": _l2(_flat(run.vel), reference.v[::substeps]),
            "accel": _l2(_flat(run.accel), reference.a[::substeps]),
            "largest_motion_m": float(np.abs(reference.u).max())}


# =========================================================================== #
#  The physics core
# =========================================================================== #
def matrix_distance(found: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """How far every entry of ``found`` is from ``reference``, as a share of the largest entry
    of ``reference``."""
    return np.abs(found - reference) / np.abs(reference).max()


def core_matrices(variant) -> dict[str, dict[str, np.ndarray]]:
    """M, C and K of ``variant`` from three sides, each (2 n_nodes, 2 n_nodes): the physics
    ``core`` given the variant's as-built parameters, ``opensees`` in the `linear` mode (for checks only),
    where every bearing is its linear part, and the ``numpy`` dead-load tangent model."""
    edges = bearings.build(variant.bridge, variant.values, mode="both").edges
    # The step and the meaning of the scalar play no part in M, C and K.
    core = physics_core.PhysicsCore(physics_core.Structure.of_variant(variant, edges, "as_built"), dt=1.0, forces="difference")
    m, K_members, K_bearings = variants.tangent_matrices(variant.bridge, variant.values)
    damping = variant.rayleigh.alpha * np.diag(m) + variant.rayleigh.beta * K_members
    return {"core": {"M": core.M[0].numpy(), "C": core.C[0].numpy(), "K": core.K[0].numpy()},
            "opensees": dict(zip("MCK", simulate.read_matrices(simulate.build_model(variant, mode="linear")))),
            "numpy": {"M": np.diag(m), "C": damping, "K": K_members + K_bearings}}


def core_matrix_differences(variant) -> dict[str, float]:
    """Largest difference between the core's M, C and K and each reference of
    :func:`core_matrices`, as a share of the reference's largest entry."""
    matrices = core_matrices(variant)
    return {f"{which} against {reference}": float(matrix_distance(matrices["core"][which], matrices[reference][which]).max())
            for which in "MCK" for reference in ("opensees", "numpy")}


def _as_state(core: physics_core.PhysicsCore, start) -> physics_core.State:
    """``start`` as the core's state: ``(u, v, a)`` about the dead-load state, or rest for None."""
    if start is None:
        return core.at_rest()
    return physics_core.State(*(torch.as_tensor(np.array(part), dtype=core.structure.mass.dtype) for part in start))


def _stepwise(core: physics_core.PhysicsCore, start, ground: np.ndarray, scalar_of) -> physics_core.State:
    """The core of one bridge stepped under ``ground`` (n_steps + 1, 2) with a scalar per support
    edge that depends on where the core is: ``scalar_of(k, state)`` gives the scalars of step k
    from the state of step k - 1."""
    dtype = core.structure.mass.dtype
    ground = torch.as_tensor(np.array(ground), dtype=dtype)[:, None, :]
    states = [_as_state(core, start)]
    with torch.no_grad():
        for k in range(1, len(ground)):
            states.append(core.step(states[-1], ground[k], torch.as_tensor(scalar_of(k, states[-1]), dtype=dtype)))
    return physics_core.State(*(torch.stack(history).double().numpy() for history in zip(*states)))


def core_response(structure: physics_core.Structure, dt: float, ground: np.ndarray, edge_force: np.ndarray | None = None,
                  forces: str = "difference", start=None) -> physics_core.State:
    """The physics core of one bridge under ``ground`` (n_steps + 1, 2), as numpy histories
    (n_steps + 1, n_nodes, 2) in float64, whatever precision the core worked in. ``edge_force``
    (n_steps + 1, n_edges) is the scalar of every support edge and ``forces`` what it means
    (:data:`vsgnn.models.physics_core.FORCES`); without ``edge_force`` it is the linear core
    alone. ``start`` is the state of row 0 as ``(u, v, a)`` about the dead-load state; without
    it the bridge starts at rest."""
    dtype = structure.mass.dtype
    core = physics_core.PhysicsCore(structure, dt, forces)
    with torch.no_grad():
        history = core.rollout(_as_state(core, start), torch.as_tensor(np.array(ground), dtype=dtype)[:, None, :],
                               None if edge_force is None else torch.as_tensor(np.array(edge_force), dtype=dtype))
    return physics_core.State(*(part.double().numpy() for part in history))


def _against(found: physics_core.State, disp: np.ndarray, vel: np.ndarray, accel: np.ndarray) -> dict[str, float]:
    """Relative L2 difference of a core response to true histories about the dead-load state."""
    return {"disp": _l2(found.u, disp), "vel": _l2(found.v, vel), "accel": _l2(found.a, accel),
            "largest_motion_m": float(np.abs(disp).max())}


def distance_mm(found: np.ndarray, truth: np.ndarray, joints: Sequence[int]) -> np.ndarray:
    """How far ``found`` is from ``truth`` at every step [mm], (n_steps + 1,): the largest
    difference at any of ``joints``, in x or y. Both are displacements (n_steps + 1, n_nodes, 2) [m]."""
    return 1e3 * np.abs(found - truth)[:, list(joints), :].max(axis=(1, 2))


def core_run_differences(model: simulate.Model, run: simulate.Run, forces: str | None = None,
                         dtype: torch.dtype = torch.float64, steps: int | None = None) -> dict[str, float]:
    """Relative L2 difference in displacement (about the dead-load state), velocity and
    acceleration between a run and the physics core given the variant's as-built parameters,
    under the same excitation, all in memory.

    ``forces`` None: the core alone, which a run in the `linear` mode has to match. ``difference`` or ``real``: the core also gets the difference forces or the real
    bearing forces of the run, as OpenSees computed them, in float64; then it has to
    follow a nonlinear run. ``dtype`` is the precision the core works in. ``steps`` compares the
    first so many steps only (default: the whole run).
    """
    rows = slice(None if steps is None else steps + 1)
    structure = physics_core.Structure.of_variant(model.variant, model.system.edges, "as_built", dtype)
    fed = {None: None, "difference": run.difference_force, "real": run.force}[forces]
    found = core_response(structure, run.dt, run.ground[rows], None if fed is None else fed[rows], forces or "difference")
    return _against(found, (run.disp - run.u_static)[rows], run.vel[rows], run.accel[rows])


# --------------------------------------------------------------------------- what an imperfect force costs
#: Errors put on the forces a run recorded, to see what each costs the core (:func:`force_error_cost`).
# The two made-up errors are 100 N and 0.1 %.
FORCE_ERRORS = ("none", "stored as float32", "100 N too much on one bearing", "0.1 % too large")


def force_error_cost(model: simulate.Model, run: simulate.Run, early_steps: int) -> dict[str, dict[str, dict[str, float]]]:
    """What a small error in the forces of the support edges costs the core, for both meanings
    of its scalar (:data:`vsgnn.models.physics_core.FORCES`): ``{forces: {error: numbers}}``.

    The core replays ``run`` with the forces OpenSees computed, changed by each of
    :data:`FORCE_ERRORS`: not at all; rounded to float32, as a run file stores them; 100 N added
    to the first vertical bearing at every step; all of them 0.1 % too large. The numbers are
    the relative L2 difference of the displacements over the whole run (``disp``) and the
    largest error of any joint [mm], over the first ``early_steps`` steps (``worst_early_mm``)
    and over the whole run (``worst_mm``).

    With the difference force the bearing springs of the core answer an error. With the real
    force the core has taken its own spring off, so nothing answers it and it adds up.
    """
    structure = physics_core.Structure.of_variant(model.variant, model.system.edges, "as_built")
    truth = run.disp - run.u_static
    one_bearing = np.zeros(run.force.shape[1])
    one_bearing[next(k for k, edge in enumerate(model.system.edges) if edge.axis == "vertical")] = 100.0
    changed = {"none": lambda force: force, "stored as float32": lambda force: force.astype(np.float32),
               "100 N too much on one bearing": lambda force: force + one_bearing, "0.1 % too large": lambda force: 1.001 * force}
    cost = {}
    for forces, exact in (("difference", run.difference_force), ("real", run.force)):
        cost[forces] = {}
        for error in FORCE_ERRORS:
            found = core_response(structure, run.dt, run.ground, changed[error](exact), forces).u
            cost[forces][error] = {"disp": _l2(found, truth), "worst_early_mm": float(1e3 * np.abs(found - truth)[:early_steps + 1].max()),
                                   "worst_mm": float(1e3 * np.abs(found - truth).max())}
    return cost


# --------------------------------------------------------------------------- the core over a stored run
#: The histories of a run file that the checks of the core read.
CORE_HISTORIES = ("disp", "vel", "accel", "ground", "bearing/force", "bearing/difference_force", "bearing/state")

#: What the core can be fed from a stored run, and how (:func:`core_stored_response`).
CORE_FEEDS = ("none", "difference", "real", "difference, one step late", "real, one step late",
              "real, closing of the step before")


def _one_step_late(history: np.ndarray) -> np.ndarray:
    """Row k of the result is row k - 1 of ``history``: every value arrives one step late."""
    return np.concatenate([history[:1], history[:-1]])


def core_stored_response(sample: dataset.Sample, feed: str, dtype: torch.dtype = torch.float64) -> physics_core.State:
    """The physics core over a stored unit, given the as-built parameters of its bridge and fed
    from the histories of its run file (``sample`` loaded with :data:`CORE_HISTORIES`). It
    starts from the stored state of the unit's first sample, and from rest if that is sample 0
    of the run.

    ``feed``:

    - ``none``: no force on any support edge, the linear core alone;
    - ``difference``: the stored difference force of every support edge;
    - ``real``: its stored real force, the core taking its own linear part off;
    - ``difference, one step late`` and ``real, one step late``: the same forces, each arriving
      one step after its instant;
    - ``real, closing of the step before``: the real force of the right instant, with the linear
      part taken off at the closing of the step before instead of the step being solved, by a
      core that keeps its bearing springs.

    The last three are not how the core is meant to be fed. They measure what a delay costs.
    """
    if feed not in CORE_FEEDS:
        raise ValueError(f"feed = {feed!r}; expected one of: {'; '.join(CORE_FEEDS)}")
    static, stored = sample.static, sample.histories
    structure = physics_core.Structure.from_run_file(static, "as_built", dtype)
    # The files hold the displacement from the unloaded position, and the dead-load state.
    start = None if sample.unit.first == 0 else (stored["disp"][0] - static["static/disp"], stored["vel"][0], stored["accel"][0])
    ground, real, difference = stored["ground"], stored["bearing/force"], stored["bearing/difference_force"]
    if feed == "real, closing of the step before":
        core = physics_core.PhysicsCore(structure, static["dt"], forces="difference")
        f_static, k_lin = structure.f_static.numpy(), structure.k_lin.numpy()
        return _stepwise(core, start, ground, lambda k, state: real[k] - f_static - k_lin * core.closing(state.u).numpy())
    force, forces = {"none": (None, "difference"), "difference": (difference, "difference"), "real": (real, "real"),
                     "difference, one step late": (_one_step_late(difference), "difference"),
                     "real, one step late": (_one_step_late(real), "real")}[feed]
    return core_response(structure, static["dt"], ground, force, forces, start)


def core_stored_differences(sample: dataset.Sample, feed: str, dtype: torch.dtype = torch.float64) -> dict[str, float]:
    """Relative L2 difference in displacement (about the dead-load state), velocity and
    acceleration between a stored unit and :func:`core_stored_response` under ``feed``."""
    static, stored = sample.static, sample.histories
    found = core_stored_response(sample, feed, dtype)
    return _against(found, stored["disp"] - static["static/disp"], stored["vel"].astype(float), stored["accel"].astype(float))


# --------------------------------------------------------------------------- the design-parameter floor
def frequency_shift_estimate(frequency_shift: float, damping_ratio: float) -> float:
    """A hand estimate of the NMSE between two lightly damped oscillators under the same
    broadband excitation whose frequencies differ by the fraction ``frequency_shift``:
    ``2 d^2 / (4 + d^2)`` with ``d = frequency_shift / damping_ratio``. One mode only."""
    d = frequency_shift / damping_ratio
    return float(2.0 * d * d / (4.0 + d * d))


def design_parameter_shifts(variant, n_modes: int = variants.N_MODES) -> np.ndarray:
    """The lowest ``n_modes`` natural frequencies of the core given design parameters, against
    those of ``variant`` as built, as fractions (+0.01: the core's mode is 1 % too high). The
    core's model has the masses and the bars of the design bridge and the variant's own
    bearings (:meth:`vsgnn.models.physics_core.Structure.of_variant`)."""
    _, _, K_bearings = variants.tangent_matrices(variant.bridge, variant.values)
    design = variant.design.bridge
    of_core, _ = linear.eigen(linear.stiffness(design.nodes, design.members, design.EA) + K_bearings,
                              linear.lumped_mass(design.masses), n_modes=n_modes)
    return of_core / (2.0 * np.pi) / variant.frequencies_hz[:n_modes] - 1.0


def design_parameter_floor(variant, ground: np.ndarray, dt: float, groups: dict[str, np.ndarray]) -> dict:
    """What design parameters cost the core on ``variant`` under ``ground``, with nonlinearity
    off: the core given the design masses, bar stiffnesses and Rayleigh pair, against the
    variant's own run in OpenSees in the `linear` mode, both from rest.

    ``groups`` are masks over the joints (:func:`vsgnn.metrics.node_groups`). Per group: the
    NMSE of the displacements about the dead-load state (:func:`vsgnn.metrics.nmse`), the RMSE
    in mm, and the RMS of the true motion in mm.
    """
    # The floor is read on whole events from rest, as a validation rollout is.
    model = simulate.build_model(variant, mode="linear")
    run = simulate.run(model, ground, dt, substeps=1)
    truth = run.disp - run.u_static
    found = core_response(physics_core.Structure.of_variant(variant, model.system.edges, "design"), dt, ground).u

    def rms_mm(values: np.ndarray) -> float:
        return float(1e3 * np.sqrt(np.mean(values**2)))

    return {"nmse": {name: metrics.nmse(found[:, mask], truth[:, mask]) for name, mask in groups.items()},
            "rmse_mm": {name: rms_mm(found[:, mask] - truth[:, mask]) for name, mask in groups.items()},
            "rms_motion_mm": {name: rms_mm(truth[:, mask]) for name, mask in groups.items()},
            "largest_motion_mm": float(1e3 * np.abs(truth).max())}


# --------------------------------------------------------------------------- the checks of the core, for a result summary
#: The limits of the checks of the core: the matrices against OpenSees, the linear run in
#: float64, and a nonlinear run with its forces fed in: its stored difference forces, and its
#: real forces as OpenSees computed them.
CORE_LIMITS = {"matrices": 1e-9, "linear": 1e-6, "fed": 1e-4}


def _one_step_per_model_step(cfg) -> None:
    """The core takes one step per model step; it has no sub-steps."""
    if cfg.time.sim_substeps != 1:
        raise NotImplementedError(f"time.sim_substeps = {cfg.time.sim_substeps}: the physics core takes no sub-steps"
                                  ", so it cannot be held against such a run")


def _what(case: survey.Case) -> dict:
    return {"geometry": case.cfg.data.geometry, "mode": case.cfg.data.mode, "seed": case.seed, "record": case.record,
            "version": case.version}


def core_linear_check(case: survey.Case) -> dict:
    """The core against OpenSees with nonlinearity off, over the whole run of ``case`` in the
    `linear` mode, which is for checks only (whatever mode its config names). In float64, which is the number
    held to a limit (:data:`CORE_LIMITS`), and in float32, over the whole run and over its first
    training window."""
    _one_step_per_model_step(case.cfg)
    model, run, _ = survey.shake(case, mode="linear")
    window = int(round(case.cfg.data.window_s / run.dt))
    return {**_what(case), "mode": "linear", "steps": run.n_steps - 1,
            "float64": core_run_differences(model, run), "float32": core_run_differences(model, run, dtype=torch.float32),
            "window_steps": window, "float32_first_window": core_run_differences(model, run, dtype=torch.float32, steps=window)}


def stored_run(case: survey.Case, folder: str | os.PathLike | None = None) -> dataset.Sample:
    """The whole training run ``case`` of the data set as read from its run file, with the
    histories the checks of the core need. ``folder`` defaults to the data set of the config. A
    run that was not generated raises FileNotFoundError."""
    cfg = case.cfg
    folder = pathlib.Path(generate.dataset_dir(cfg) if folder is None else folder)
    spec = next(spec for spec in generate.manifest(cfg, [cfg.data.geometry], [cfg.data.mode],
                                                   [] if case.seed is None else [case.seed], [case.record], case.version + 1)
                if spec.seed == case.seed and spec.version == case.version)
    if not (folder / spec.file).exists():
        raise FileNotFoundError(f"{spec.file} is not in {folder}; `vsgnn generate` makes it")
    return dataset.load(folder, dataset.Unit(spec, 0, spec.n_steps - 1, 0.0), CORE_HISTORIES)


def core_stored_check(case: survey.Case, folder: str | os.PathLike | None = None, feeds: Sequence[str] = CORE_FEEDS) -> dict:
    """The core over the stored run ``case`` of the data set (:func:`stored_run`), fed from its
    file in each way of ``feeds`` (:func:`core_stored_response`)."""
    _one_step_per_model_step(case.cfg)
    sample = stored_run(case, folder)
    lifted, closed = contacts.active(sample.static["edge/kind"], sample.histories["bearing/state"])
    return {**_what(case), "file": sample.unit.run.file, "steps": sample.unit.steps,
            "share_contact": float((lifted | closed).mean()),
            "feeds": {feed: core_stored_differences(sample, feed) for feed in feeds}}


def core_force_check(case: survey.Case) -> dict:
    """What the meaning of the scalar the core is fed costs, on the run ``case`` made here in
    memory: the core given the exact forces of the run, in both meanings, and what small errors
    in them cost (:func:`force_error_cost`), early (after one training window) and over the run."""
    _one_step_per_model_step(case.cfg)
    model, run, _ = survey.shake(case)
    window = int(round(case.cfg.data.window_s / run.dt))
    return {**_what(case), "steps": run.n_steps - 1, "window_steps": window,
            "largest_motion_mm": float(1e3 * np.abs(run.disp - run.u_static).max()),
            "exact": {forces: core_run_differences(model, run, forces) for forces in physics_core.FORCES},
            "force_errors": force_error_cost(model, run, window)}


def core_floor(cfg, seeds: Sequence[int] | None = None, names: Sequence[str] | None = None) -> list[dict]:
    """The design-parameter floor on ``cfg.data.geometry`` (:func:`design_parameter_floor`): one
    row per variant of ``seeds`` (default: ``data.variant_seeds``) and record of ``names`` as
    recorded (default: the train and validation records), from rest, the whole event. The node
    groups are those of the config: its sensor layout and ``training.support_radius``. With
    every row the frequencies the core is off by (:func:`design_parameter_shifts`) and the hand
    estimate for each of them (:func:`frequency_shift_estimate`, at ``damping.ratio``)."""
    _one_step_per_model_step(cfg)
    nominal = variants.design(cfg)
    groups = metrics.node_groups(nominal.bridge, sensors.sensor_nodes(nominal.bridge, cfg.sensors), cfg.training.support_radius)
    names = [*cfg.data.train_records, *cfg.data.val_records] if names is None else list(names)
    rows = []
    for seed in cfg.data.variant_seeds if seeds is None else seeds:
        variant = variants.make(cfg, seed, nominal)
        shifts = design_parameter_shifts(variant)
        for name in names:
            ground = excitation.recorded_run(records.load(name, cfg.data), cfg).ground
            rows.append({"geometry": cfg.data.geometry, "seed": seed, "record": name, "steps": len(ground) - 1,
                         **design_parameter_floor(variant, ground, cfg.time.model_dt, groups),
                         "frequency_shifts": shifts.tolist(),
                         "estimates": [frequency_shift_estimate(shift, cfg.damping.ratio) for shift in shifts]})
    return rows


def floor_summary(rows: Sequence[dict], group: str, records_of_interest: Sequence[str]) -> dict[str, dict]:
    """The rows of :func:`core_floor` in a few numbers per bridge, for the node group ``group``:
    the lowest, the median and the highest NMSE over its variants under the records
    ``records_of_interest`` (the validation records) and under all records, the same of the hand
    estimate from the first frequency, and per variant the shift of that frequency in percent
    with the RMSE and the RMS of the true motion under the records of interest [mm]."""
    def spread(values: Sequence[float]) -> dict[str, float]:
        return {"lowest": float(min(values)), "median": float(np.median(values)), "highest": float(max(values))}

    found = {}
    for name in dict.fromkeys(row["geometry"] for row in rows):
        of_bridge = [row for row in rows if row["geometry"] == name]
        of_interest = [row for row in of_bridge if row["record"] in records_of_interest]
        per_variant = {row["seed"]: row for row in of_bridge}            # the shifts and estimates are the variant's
        found[name] = {
            "of_interest": spread([row["nmse"][group] for row in of_interest]),
            "all_records": spread([row["nmse"][group] for row in of_bridge]),
            "estimate": spread([row["estimates"][0] for row in per_variant.values()]),
            "first_frequency_shift_percent": {str(seed): 100.0 * row["frequency_shifts"][0] for seed, row in per_variant.items()},
            "rmse_mm": {f"{row['seed']}, {row['record']}": row["rmse_mm"][group] for row in of_interest},
            "rms_motion_mm": {f"{row['seed']}, {row['record']}": row["rms_motion_mm"][group] for row in of_interest}}
    return found


# --------------------------------------------------------------------------- one run, for a figure
def largest_lift(truth: np.ndarray, node: int, dt: float) -> tuple[float, float]:
    """The largest upward displacement of the joint ``node`` [mm] in ``truth`` (n_steps + 1,
    n_nodes, 2) [m], displacements about the dead-load state, and the time at which it is reached [s]."""
    at = int(np.argmax(truth[:, node, 1]))
    return float(1e3 * truth[at, node, 1]), at * dt


def core_run_views(case: survey.Case, folder: str | os.PathLike | None = None) -> dict:
    """The run ``case`` twice, with the core beside OpenSees, as displacements about the
    dead-load state (n_steps + 1, n_nodes, 2) [m]: ``linear``, simulated here in the `linear`
    mode, with the ``truth`` of OpenSees and the core alone in ``float64`` and in ``float32``;
    and ``stored``, read from the data set (:func:`stored_run`), with its ``truth`` and the core
    fed ``none``, ``difference`` and ``real`` (:func:`core_stored_response`)."""
    _one_step_per_model_step(case.cfg)
    model, run, _ = survey.shake(case, mode="linear")

    def alone(dtype: torch.dtype) -> np.ndarray:
        return core_response(physics_core.Structure.of_variant(model.variant, model.system.edges, "as_built", dtype), run.dt, run.ground).u

    sample = stored_run(case, folder)
    return {"dt": run.dt, "file": sample.unit.run.file,
            "linear": {"truth": run.disp - run.u_static, "float64": alone(torch.float64), "float32": alone(torch.float32)},
            "stored": {"truth": sample.histories["disp"] - sample.static["static/disp"],
                       **{feed: core_stored_response(sample, feed).u for feed in ("none", "difference", "real")}}}


# =========================================================================== #
#  The hybrid's coupling against an oracle
# =========================================================================== #
#: A loop is stopped where a joint is this far from the dead-load state [m]: the limit of a rollout.
RAN_AWAY_M = rollout.RAN_AWAY_M


class Laws:
    """The true laws of the support edges of a batch of bridges as tensors: the oracle that
    takes the place of the hybrid's network. :meth:`force` is the force of every bearing
    on its support node at a closing from the unloaded position, as
    :meth:`vsgnn.bearings.Backbone.force` gives it edge by edge. ``d_static``, ``f_static`` and
    ``k_lin`` are the dead-load closing, the dead-load force and the linear stiffness of every
    edge, and ``vertical`` says which edges are vertical bearings."""

    def __init__(self, edges: Sequence[bearings.SupportEdge], dtype: torch.dtype = torch.float64):
        points = max(len(edge.backbone.d) for edge in edges)
        d, force = np.zeros((len(edges), points)), np.zeros((len(edges), points))
        for row, edge in enumerate(edges):
            law = edge.backbone
            # A law with fewer points goes on along its last segment, as a backbone does beyond its last point.
            slope = (law.force_points[-1] - law.force_points[-2]) / (law.d[-1] - law.d[-2])
            further = 1.0 + np.arange(points - len(law.d))
            d[row] = np.concatenate([law.d, law.d[-1] + further])
            force[row] = np.concatenate([law.force_points, law.force_points[-1] + slope * further])

        def tensor(values) -> Tensor:
            return torch.as_tensor(np.asarray(values, dtype=float), dtype=dtype)

        self._d, self._force = tensor(d), tensor(force)
        self._slope = tensor(np.diff(force, axis=1) / np.diff(d, axis=1))          # worked out in float64, whatever the laws work in
        self.d_static, self.f_static, self.k_lin = (tensor([getattr(edge, name) for edge in edges]) for name in ("d_static", "f_static", "k_lin"))
        self.vertical = torch.as_tensor([edge.axis == "vertical" for edge in edges])

    def scalar(self, forces: str, beyond: Tensor) -> Tensor:
        """The scalar a network is asked for on every edge [N], at the closings ``beyond`` (n_edges,)
        [m] beyond the closing at dead load: the real force of the bearing, or with ``forces``
        `difference` that force less the linear part of the bearing there."""
        real = self.force(self.d_static + beyond)
        return real if forces == "real" else real - (self.f_static + self.k_lin * beyond)

    def force(self, closing: Tensor) -> Tensor:
        """The force of every bearing [N] at the closings ``closing`` (n_edges,) [m] from the unloaded position."""
        closing = closing[:, None].contiguous()
        segment = (torch.searchsorted(self._d, closing, right=True) - 1).clamp(0, self._d.shape[1] - 2)
        return (self._force.gather(1, segment) + self._slope.gather(1, segment) * (closing - self._d.gather(1, segment)))[:, 0]


class Coupling(NamedTuple):
    """How the scalar of a support edge is brought to the step it acts in."""

    look_ahead: bool    # the law is taken at the closing of the step before, carried one step on along a straight line
    #                     through the last two closings; without it, at the closing of the step before itself
    iterations: int     # inner iterations: the law is taken again at the closing the step arrived at, and the step is made again


#: The couplings the oracle is run with: the explicit one-step lag, a one-step
#: extrapolation of the closing, and inner iterations.
# An iteration starts from the lag; the look-ahead is a straight line through the last two closings.
COUPLINGS = {"lag": Coupling(False, 0), "extrapolated": Coupling(True, 0), "iterated once": Coupling(False, 1),
             "iterated twice": Coupling(False, 2)}

#: The name of the loop that is not closed (:func:`open_loop`), beside the couplings.
OPEN_LOOP = "open loop"

#: Errors put on the scalar of the oracle, to see what each costs (:func:`with_force_error`).
# The three errors of :data:`FORCE_ERRORS` (100 N on one bearing, 0.1 % on all, the rounding of float32, called "stored as float32" there and "rounded to float32" here), and the oracle's own:
# larger shares, and a scalar that is too small. A network is not right to a thousandth, and the sign of its error matters.
ORACLE_ERRORS = ("none", "rounded to float32", "100 N too much on one bearing", "0.1 % too large", "1 % too large", "10 % too large",
                 "1 % too small", "10 % too small")
_SCALED = {"0.1 % too large": 1.001, "1 % too large": 1.01, "10 % too large": 1.1, "1 % too small": 0.99, "10 % too small": 0.9}


def with_force_error(force: Tensor, error: str, marked: Tensor) -> Tensor:
    """The scalars ``force`` [N] with the error ``error`` of :data:`ORACLE_ERRORS` on them.
    ``marked`` says which of them the error on one bearing is put on."""
    if error == "none":
        return force
    if error == "rounded to float32":
        return force.float().to(force.dtype)
    if error == "100 N too much on one bearing":
        return force + 100.0 * marked.to(force.dtype)
    if error in _SCALED:
        return _SCALED[error] * force
    raise ValueError(f"error = {error!r}; expected one of: {'; '.join(ORACLE_ERRORS)}")


class OracleRun(NamedTuple):
    """What a loop gave over a batch of bridges, in float64 whatever it worked in."""

    u: np.ndarray               # (n_steps + 1, n_nodes, 2) [m] displacement about the dead-load state
    a: np.ndarray               # (n_steps + 1, n_nodes, 2) [m/s^2] acceleration relative to the ground
    ran_away_at: np.ndarray     # (n_graphs,) the step at which a joint of the graph was RAN_AWAY_M away; -1 if none was


def _errors_of(structure: physics_core.Structure, laws: Laws, errors: Sequence[str] | None):
    """The errors ``errors``, one of :data:`ORACLE_ERRORS` per graph (None: none anywhere), as a
    function of the scalars of all support edges. The error on one bearing is put on the first
    vertical edge of its graph."""
    errors = ["none"] * structure.n_graphs if errors is None else list(errors)
    if len(errors) != structure.n_graphs:
        raise ValueError(f"one error per graph: {structure.n_graphs} graphs, {len(errors)} errors")
    edge_graph = structure.batch[structure.support_node]
    marked = torch.zeros(len(edge_graph), dtype=torch.bool)
    for graph in range(structure.n_graphs):
        marked[int(torch.nonzero(laws.vertical & (edge_graph == graph))[0])] = True
    wrong = [(name, torch.as_tensor([errors[int(graph)] == name for graph in edge_graph])) for name in dict.fromkeys(errors) if name != "none"]

    def with_errors(scalar: Tensor) -> Tensor:
        for name, of_these in wrong:
            scalar = torch.where(of_these, with_force_error(scalar, name, marked), scalar)
        return scalar

    return with_errors


def _stepped(core: physics_core.PhysicsCore, n_steps: int, advance) -> OracleRun:
    """``core`` stepped from rest over ``n_steps`` steps: ``advance(k, state)`` makes step k
    from the state of step k - 1. A graph of which a joint is :data:`RAN_AWAY_M` from the
    dead-load state is stopped there: the step is kept in ``ran_away_at``, and from the next
    step on the graph is held at rest, so that it cannot overflow beside the others."""
    structure = core.structure
    state = core.at_rest()
    alive, ran_away_at = torch.ones(structure.n_graphs, dtype=torch.bool), np.full(structure.n_graphs, -1)
    moved, accelerated = [state.u], [state.a]
    with torch.no_grad():
        for k in range(1, n_steps + 1):
            new = advance(k, state)
            moved.append(new.u)
            accelerated.append(new.a)
            furthest = torch.zeros(structure.n_graphs, dtype=new.u.dtype).scatter_reduce(0, structure.batch, new.u.abs().amax(dim=1), "amax")
            gone = alive & ~(furthest < RAN_AWAY_M)
            if bool(gone.any()):
                ran_away_at[gone.numpy()] = k
                alive = alive & ~gone
            if not bool(alive.all()):
                still = alive[structure.batch][:, None]
                new = physics_core.State(*(torch.where(still, part, torch.zeros_like(part)) for part in new))
            state = new
    return OracleRun(torch.stack(moved).double().numpy(), torch.stack(accelerated).double().numpy(), ran_away_at)


def _grounds(structure: physics_core.Structure, ground) -> Tensor:
    ground = torch.as_tensor(np.asarray(ground), dtype=structure.mass.dtype)
    if ground.ndim != 3 or ground.shape[1:] != (structure.n_graphs, 2):
        raise ValueError(f"ground has to be (n_steps + 1, n_graphs, 2) with {structure.n_graphs} graphs; got {tuple(ground.shape)}")
    return ground


def oracle_rollout(structure: physics_core.Structure, laws: Laws, ground, dt: float, forces: str, coupling: Coupling,
                   errors: Sequence[str] | None = None) -> OracleRun:
    """The physics core of a batch of bridges stepped from rest under ``ground`` (n_steps + 1,
    n_graphs, 2), in closed loop with the true laws ``laws`` of its support edges in the place
    of the hybrid's network: at every step the scalar of every support edge is what its law
    gives at a closing the loop has when it starts the step (``coupling``), in the meaning
    ``forces`` of the scalar (:data:`vsgnn.models.physics_core.FORCES`).

    ``errors`` names one error of :data:`ORACLE_ERRORS` per graph (default: none anywhere). A
    graph that runs away is stopped (:data:`RAN_AWAY_M`). The loop works in the precision of
    ``structure``; ``laws`` have to be in the same."""
    core = physics_core.PhysicsCore(structure, dt, forces)
    ground, with_errors = _grounds(structure, ground), _errors_of(structure, laws, errors)
    before = [torch.zeros(len(structure.support_node), dtype=structure.mass.dtype)]        # the closing of the step before the last

    def scalar_at(beyond: Tensor) -> Tensor:
        """The scalar of every edge at the closing ``beyond`` beyond its closing at dead load, with the error on it."""
        return with_errors(laws.scalar(forces, beyond))

    def advance(k: int, state: physics_core.State) -> physics_core.State:
        beyond = core.closing(state.u)
        at, before[0] = (2.0 * beyond - before[0] if coupling.look_ahead else beyond), beyond
        new = core.step(state, ground[k], scalar_at(at))
        for _ in range(coupling.iterations):
            new = core.step(state, ground[k], scalar_at(core.closing(new.u)))
        return new

    return _stepped(core, len(ground) - 1, advance)


def fed_rollout(structure: physics_core.Structure, laws: Laws, ground, dt: float, forces: str, fed,
                errors: Sequence[str] | None = None) -> OracleRun:
    """The batch of :func:`oracle_rollout` with the loop not closed: the scalar of step k is ``fed[k]``
    (n_steps + 1, n_support_edges) [N] with the error of its graph on it, whatever the core
    does. ``laws`` only say which edge of a graph the error on one bearing is put on."""
    core = physics_core.PhysicsCore(structure, dt, forces)
    ground, with_errors = _grounds(structure, ground), _errors_of(structure, laws, errors)
    fed = torch.as_tensor(np.asarray(fed), dtype=structure.mass.dtype)
    return _stepped(core, len(ground) - 1, lambda k, state: core.step(state, ground[k], with_errors(fed[k])))


class Loop(NamedTuple):
    """Loops over several bridges of one geometry, with several errors each."""

    u: np.ndarray               # (n_errors, n_bridges, n_steps + 1, n_nodes, 2) [m] displacement about the dead-load state
    a: np.ndarray               # the same of the acceleration relative to the ground [m/s^2]
    ran_away_at: np.ndarray     # (n_errors, n_bridges) the step at which the loop was stopped; -1 if it was not


def _loops(models: Sequence[simulate.Model], runs: Sequence[simulate.Run], forces: str, errors: Sequence[str], dtype: torch.dtype,
           steps: int | None, rolled) -> Loop:
    """Every error of ``errors`` on every bridge of ``models`` as one batch: ``rolled(structure,
    laws, ground, dt, of_graph, rows)`` runs it, with ``of_graph`` the error of every graph and
    ``rows`` the samples of the runs it covers."""
    rows = slice(None if steps is None else steps + 1)
    lengths, sizes, dts = ({len(run.ground[rows]) for run in runs}, {model.n_nodes for model in models}, {run.dt for run in runs})
    if len(models) != len(runs) or len(lengths) != 1 or len(sizes) != 1 or len(dts) != 1:
        raise ValueError("a batch of loops takes one run per model, all of one length and step, on bridges of one size")
    errors = list(errors)
    structure = physics_core.join([physics_core.Structure.of_variant(model.variant, model.system.edges, "as_built", dtype)
                                   for _ in errors for model in models])
    laws = Laws([edge for _ in errors for model in models for edge in model.system.edges], dtype)
    ground = np.stack([run.ground[rows] for _ in errors for run in runs], axis=1)
    found = rolled(structure, laws, ground, dts.pop(), [error for error in errors for _ in models], rows)

    def apart(history: np.ndarray) -> np.ndarray:
        """(n_steps + 1, n_errors x n_bridges x n_nodes, 2) -> (n_errors, n_bridges, n_steps + 1, n_nodes, 2)."""
        return history.reshape(len(history), len(errors), len(models), -1, 2).transpose(1, 2, 0, 3, 4)

    return Loop(apart(found.u), apart(found.a), found.ran_away_at.reshape(len(errors), len(models)))


def closed_loop(models: Sequence[simulate.Model], runs: Sequence[simulate.Run], forces: str, coupling: Coupling,
                errors: Sequence[str] = ("none",), dtype: torch.dtype = torch.float64, steps: int | None = None) -> Loop:
    """The physics core of every bridge of ``models`` in closed loop with the true laws of its
    bearings, under the excitation of its run in ``runs`` (made in memory: :func:`vsgnn.survey.shake`),
    from rest, over the first ``steps`` steps (default: the whole run). One loop per error of
    ``errors`` (:data:`ORACLE_ERRORS`) and bridge. The core is given the variant's as-built
    parameters (stage 1) and works in ``dtype``, the laws with it.

    This is what a network that knew every law exactly would make of the run when it is
    applied as the hybrid applies its network: it separates what the coupling costs from what
    a network gets wrong."""
    return _loops(models, runs, forces, errors, dtype, steps,
                  lambda structure, laws, ground, dt, of_graph, rows: oracle_rollout(structure, laws, ground, dt, forces, coupling, of_graph))


def open_loop(models: Sequence[simulate.Model], runs: Sequence[simulate.Run], forces: str, errors: Sequence[str] = ("none",)) -> Loop:
    """:func:`closed_loop` with the loop not closed: at every step the core is given the force the run
    itself had there (its difference force, or its real force), with the error on it, whatever
    the core does. That is a network that takes its force from what was measured and not from
    its own state; :func:`force_error_cost` measures the same on a single run."""
    def rolled(structure, laws, ground, dt, of_graph, rows):
        of_runs = np.concatenate([(run.force if forces == "real" else run.difference_force)[rows] for _ in errors for run in runs], axis=1)
        return fed_rollout(structure, laws, ground, dt, forces, of_runs, of_graph)

    return _loops(models, runs, forces, errors, torch.float64, None, rolled)


def stretches(steps: int, dt: float, bin_s: float) -> np.ndarray:
    """The steps at which the stretches of about ``bin_s`` seconds begin that a history of
    ``steps`` steps is cut into for its error over time: a stretch is a whole number of steps."""
    return np.arange(0, steps + 1, max(1, int(round(bin_s / dt))))


def loop_score(found: np.ndarray, truth: np.ndarray, groups: dict[str, np.ndarray], dt: float, ran_away_at: int = -1,
               bin_s: float = 0.5, accelerations: tuple[np.ndarray, np.ndarray] | None = None,
               sensors: Sequence[int] | None = None) -> dict:
    """How far the displacements ``found`` of a loop are from ``truth``, each (n_steps + 1,
    n_joints, 2) [m] about the dead-load state:

    - ``disp``: the relative L2 distance, the measure of the checks of the core;
    - ``rmse_mm`` per group of joints of ``groups``, as a model is scored
      (:func:`vsgnn.metrics.scores`);
    - ``worst_mm``: the largest error of any joint, in x or y;
    - ``over_time_mm``: the root mean square, over all joints and the steps of a stretch of
      about ``bin_s`` seconds (:func:`stretches`), of the distance between where a joint is put
      and where it is [mm];
    - ``ran_away_at_s``: when the loop was stopped (``ran_away_at`` is the step; -1: it was
      not). A loop that was stopped is scored up to that step;
    - with ``accelerations``, the loop's and the true one, each (n_steps + 1, n_joints, 2)
      [m/s^2], and the joints ``sensors`` that carry a sensor:
      ``sensor_acceleration_rms_error``, the root mean square of what the loop's acceleration
      is off by at those joints. That is what the sensor history could show a model of the
      loop's error.
    """
    upto = len(truth) - 1 if ran_away_at < 0 else int(ran_away_at)
    found, truth = np.asarray(found, dtype=float)[:upto + 1], np.asarray(truth, dtype=float)[:upto + 1]
    squared_distance = 1e6 * np.sum((found - truth) ** 2, axis=-1)                  # (steps + 1, n_joints) [mm^2]
    per_stretch = max(1, int(round(bin_s / dt)))
    score = {"disp": _l2(found, truth), "worst_mm": float(1e3 * np.abs(found - truth).max()),
             "ran_away_at_s": None if ran_away_at < 0 else float(ran_away_at * dt),
             "rmse_mm": {name: one.rmse_mm for name, one in metrics.scores(1e3 * found, 1e3 * truth, groups).items()},
             "over_time_mm": [float(np.sqrt(squared_distance[first:first + per_stretch].mean())) for first in stretches(upto, dt, bin_s)]}
    if accelerations is not None:
        of_loop, true = accelerations
        score["sensor_acceleration_rms_error"] = float(np.sqrt(np.mean((of_loop - true)[:upto + 1, list(sensors)] ** 2)))
    return score


def _row(forces: str, coupling: str, precision: str, error: str, scores: Sequence[dict]) -> dict:
    """One row of a check: what a loop is, and its scores on every version of the bridge
    (:func:`loop_score`), each number as a list over the versions."""
    row = {"forces": forces, "coupling": coupling, "precision": precision, "error": error,
           **{name: [score[name] for score in scores] for name in ("disp", "worst_mm", "ran_away_at_s")},
           "rmse_mm": {group: [score["rmse_mm"][group] for score in scores] for group in scores[0]["rmse_mm"]}}
    if "sensor_acceleration_rms_error" in scores[0]:
        row["sensor_acceleration_rms_error"] = [score["sensor_acceleration_rms_error"] for score in scores]
    return row


def _rows(forces: str, coupling: str, precision: str, errors: Sequence[str], loop: Loop, runs: Sequence[simulate.Run],
          truths: Sequence[np.ndarray], groups: dict, layout: Sequence[int], bin_s: float | None) -> list[dict]:
    """The rows of :func:`oracle_check` for the loops ``loop``: one per error, with the scores of every version as lists."""
    dt, steps = runs[0].dt, runs[0].n_steps - 1
    rows = []
    for at, error in enumerate(errors):
        scores = [loop_score(loop.u[at, which], truth, groups, dt, int(loop.ran_away_at[at, which]), bin_s or steps * dt,
                             (loop.a[at, which], run.accel), layout) for which, (run, truth) in enumerate(zip(runs, truths))]
        row = _row(forces, coupling, precision, error, scores)
        if bin_s is not None and error == "none":
            row["over_time_mm"] = [score["over_time_mm"] for score in scores]
        rows.append(row)
    return rows


def oracle_check(cfg, record: str, seeds: Sequence[int | None] | None = None, couplings: Sequence[str] | None = None,
                 errors: Sequence[str] = ORACLE_ERRORS, bin_s: float | None = None) -> dict:
    """The hybrid's coupling against the oracle on ``cfg.data.geometry`` in the mode of the
    config, under ``record`` as recorded, a whole event from rest, on the bridge versions
    ``seeds`` (None is the design bridge; default: it and every variant of ``data.variant_seeds``).

    One row per loop under ``loops``: for both meanings of the scalar, every coupling of
    ``couplings`` (default: all of :data:`COUPLINGS`) in float64 with every error of
    ``errors`` and in float32 without an error, and the loop that is not closed
    (:data:`OPEN_LOOP`) in float64 with every error. A row holds, each as a list over the
    versions: ``disp``, ``worst_mm``, ``ran_away_at_s`` and ``sensor_acceleration_rms_error``
    of :func:`loop_score`, and ``rmse_mm`` per group of joints of the config. With ``bin_s``
    the rows without an error also hold the error over time of every version
    (``over_time_mm``; the stretches begin at ``over_time_s``), and the check holds how far
    the joints of every version are from the dead-load state over the same stretches
    (``motion_over_time_mm``).

    Beside the rows, per version: ``motion_rms_mm``, what a bridge that does not move scores
    in every group, so that the NMSE of a loop that was not stopped is its RMSE over that,
    squared; and ``sensor_acceleration_rms``, the root mean square of what the sensors
    measure."""
    _one_step_per_model_step(cfg)
    seeds = [None, *cfg.data.variant_seeds] if seeds is None else list(seeds)
    couplings = list(COUPLINGS) if couplings is None else list(couplings)
    shaken = [survey.shake(survey.Case(cfg, seed, record, None)) for seed in seeds]
    models, runs = [model for model, _, _ in shaken], [run for _, run, _ in shaken]
    nominal = variants.design(cfg)
    layout = sensors.sensor_nodes(nominal.bridge, cfg.sensors)
    groups = metrics.node_groups(nominal.bridge, layout, cfg.training.support_radius)
    truths = [run.disp - run.u_static for run in runs]
    dt, steps = runs[0].dt, runs[0].n_steps - 1
    at_rest = [loop_score(np.zeros_like(truth), truth, groups, dt, bin_s=bin_s or steps * dt) for truth in truths]

    def rows(forces: str, coupling: str, precision: str, with_errors: Sequence[str], loop: Loop) -> list[dict]:
        return _rows(forces, coupling, precision, with_errors, loop, runs, truths, groups, layout, bin_s)

    loops = []
    for forces in physics_core.FORCES:
        for name in couplings:
            loops += rows(forces, name, "float64", errors, closed_loop(models, runs, forces, COUPLINGS[name], errors))
            loops += rows(forces, name, "float32", ("none",), closed_loop(models, runs, forces, COUPLINGS[name], ("none",), torch.float32))
        loops += rows(forces, OPEN_LOOP, "float64", errors, open_loop(models, runs, forces, errors))
    in_contact = [np.logical_or(*contacts.active([edge.kind for edge in model.system.edges], run.state)) for model, run in zip(models, runs)]
    told = {"geometry": cfg.data.geometry, "mode": cfg.data.mode, "record": record,
            "versions": ["design" if seed is None else seed for seed in seeds], "steps": steps, "dt": dt,
            "largest_motion_mm": [float(1e3 * np.abs(truth).max()) for truth in truths],
            "share_contact": [float(flags.mean()) for flags in in_contact],
            "joints": {name: int(mask.sum()) for name, mask in groups.items()}, "sensors": [int(node) for node in layout],
            "motion_rms_mm": {name: [still["rmse_mm"][name] for still in at_rest] for name in groups},
            "sensor_acceleration_rms": [float(np.sqrt(np.mean(run.accel_total[:, layout] ** 2))) for run in runs]}
    if bin_s is not None:
        told["over_time_s"] = (dt * stretches(steps, dt, bin_s)).tolist()
        told["motion_over_time_mm"] = [still["over_time_mm"] for still in at_rest]
    return {**told, "loops": loops}


def _oracle_task(task) -> dict:
    """One check of the oracle, for a process of its own."""
    cfg, record, asked = task
    return _on_the_threads_of(cfg, lambda: oracle_check(cfg, record, **asked))


def _on_the_threads_of(cfg, work):
    """``work()`` with torch on the threads of the config (``infra.threads``)."""
    before = torch.get_num_threads()
    if cfg.infra.threads is not None:
        torch.set_num_threads(cfg.infra.threads)
    try:
        return work()
    finally:
        torch.set_num_threads(before)


def oracle_checks(cfg, geometries: Sequence[str], of_records: Sequence[str], processes: int = 1, **asked):
    """:func:`oracle_check` of every bridge of ``geometries`` under every record of
    ``of_records``, with ``asked`` as its other arguments, in the order they are named and each
    when it is done. With more than one process the checks run side by side in freshly started
    Python processes. Every check runs on the threads of the config."""
    tasks = [(config.with_overrides(cfg, {"data.geometry": name}), record, asked) for name in geometries for record in of_records]
    if processes <= 1 or len(tasks) <= 1:
        for task in tasks:
            yield _oracle_task(task)
        return
    with concurrent.futures.ProcessPoolExecutor(min(processes, len(tasks)), mp_context=multiprocessing.get_context("spawn")) as pool:
        yield from pool.map(_oracle_task, tasks)


def oracle_summary(found: dict) -> list[dict]:
    """One check of the oracle (:func:`oracle_check`) in a few numbers per loop:
    over the versions of the bridge on which the loop was not stopped, the median and the
    largest of ``disp``, of the RMSE of every group [mm], of the NMSE of every group (the RMSE
    over what a bridge that does not move scores, squared) and of what the loop's acceleration
    at the sensors is off by, as a share of what they measure; and on how many versions the
    loop was stopped (``stopped``). Where it was stopped on all of them the numbers are None,
    and so is the share of the acceleration for a row that holds displacements alone (the rows
    of :func:`model_path_check`).
    Where it was stopped on none there is also ``rmse_pooled_mm``, the RMSE of every group over
    all versions together, which is how a training run scores its validation events
    (:func:`vsgnn.metrics.scores` over all of them at once): the versions of a bridge have the
    same steps and joints, so it is the root of the mean of their squares."""
    def spread(values: Sequence[float]) -> dict[str, float]:
        return {"median": float(np.median(values)), "worst": float(max(values))}

    rows = []
    for loop in found["loops"]:
        kept = [at for at, when in enumerate(loop["ran_away_at_s"]) if when is None]
        row = {name: loop[name] for name in ("forces", "coupling", "precision", "error")}
        row.update(versions=len(loop["disp"]), stopped=len(loop["disp"]) - len(kept), disp=None, rmse_mm=None, rmse_pooled_mm=None, nmse=None,
                   sensor_acceleration_error_share=None)
        if len(kept) == len(loop["disp"]):
            row["rmse_pooled_mm"] = {group: float(np.sqrt(np.mean(np.square(values)))) for group, values in loop["rmse_mm"].items()}
        if kept:
            row["disp"] = spread([loop["disp"][at] for at in kept])
            row["rmse_mm"] = {group: spread([values[at] for at in kept]) for group, values in loop["rmse_mm"].items()}
            row["nmse"] = {group: spread([(values[at] / found["motion_rms_mm"][group][at]) ** 2 for at in kept])
                           for group, values in loop["rmse_mm"].items()}
            if "sensor_acceleration_rms_error" in loop:                                 # a row of displacements alone has none
                row["sensor_acceleration_error_share"] = spread([loop["sensor_acceleration_rms_error"][at] / found["sensor_acceleration_rms"][at]
                                                                 for at in kept])
        rows.append(row)
    return rows


def highest_lift(truth: np.ndarray, nodes: Sequence[int], dt: float) -> tuple[int, float, float]:
    """Of the joints ``nodes``, the one that rises furthest above its dead-load position in
    ``truth`` (n_steps + 1, n_nodes, 2) [m]: the joint, how far [mm] and when [s]
    (:func:`largest_lift`)."""
    node = max(nodes, key=lambda one: largest_lift(truth, one, dt)[0])
    return (int(node), *largest_lift(truth, node, dt))


def hop(model: simulate.Model, run: simulate.Run, couplings: Sequence[str]) -> dict:
    """One support node through its highest lift, for a figure: of the supports of the bridge
    the one that rises furthest in ``run`` (``joint``, ``lift_mm``, ``at_s``); its vertical
    displacement in mm as the run has it (``truth_mm``) and as the closed loop gives it for
    every meaning of the scalar and every coupling of ``couplings`` (``loops_mm``: scalar ->
    coupling -> history); and how high each loop lifts it at most (``largest_lift_mm``)."""
    truth = run.disp - run.u_static
    joint, lift_mm, at_s = highest_lift(truth, [support.node for support in model.variant.bridge.supports], run.dt)
    loops = {forces: {name: 1e3 * closed_loop([model], [run], forces, COUPLINGS[name]).u[0, 0, :, joint, 1] for name in couplings}
             for forces in physics_core.FORCES}
    return {"joint": joint, "lift_mm": lift_mm, "at_s": at_s, "time_s": run.time, "truth_mm": 1e3 * truth[:, joint, 1], "loops_mm": loops,
            "largest_lift_mm": {forces: {name: float(history.max()) for name, history in of.items()} for forces, of in loops.items()}}


def iterations_needed(model: simulate.Model, run: simulate.Run, groups: dict[str, np.ndarray], group: str, most: int = 4,
                      look_ahead: bool = False) -> dict[str, list[float]]:
    """What inner iterations buy on one run: for every meaning of the scalar the RMSE of the
    joints of ``group`` [mm] of the closed loop with 0, 1, ... ``most`` inner iterations. The
    first of them is the lag, or with ``look_ahead`` the loop that takes the law at the
    closing carried one step on."""
    truth = run.disp - run.u_static
    return {forces: [loop_score(closed_loop([model], [run], forces, Coupling(look_ahead, n)).u[0, 0], truth, groups, run.dt)["rmse_mm"][group]
                     for n in range(most + 1)] for forces in physics_core.FORCES}


# =========================================================================== #
#  The true laws through the model path
# =========================================================================== #
class LawsAsNetwork(torch.nn.Module):
    """The true laws of the support edges of a batch in the place of the hybrid's network: of what a network is given it reads one thing, the closing of every support edge,
    and gives the scalar of the law at that closing, normalised as a network gives it, and a
    damping estimate of zero. ``graph`` is the batch it is called on, ``laws`` the laws of its
    support edges in the same order, ``forces`` the meaning of the scalar
    (``model.hybrid.support_force``). With ``damping`` (n_graphs, 2), normalised, that is its
    damping estimate of every graph: in stage 2 the core of a hybrid takes its Rayleigh pair
    from it."""

    def __init__(self, features: graphs.Features, graph: graphs.Graph, laws: Laws, forces: str, damping: Tensor | None = None):
        super().__init__()
        self.features, self.graph, self.laws, self.forces, self.damping = features, graph, laws, forces, damping

    def forward(self, inputs: graphs.Inputs) -> message_passing.Outputs:
        # The law is taken at the closing the support edge is given, and at nothing else.
        beyond = self.features.closing_given(self.graph, inputs).to(self.laws.d_static.dtype)
        scalar = self.laws.scalar(self.forces, beyond)
        damping = torch.zeros(inputs.globals.shape[0], 2, dtype=scalar.dtype) if self.damping is None else self.damping.to(scalar.dtype)
        return message_passing.Outputs(increment=None, support_force=self.features.norm.normalise(hybrid.QUANTITY[self.forces], scalar), damping=damping)


#: The Rayleigh pair the core of a stage-2 hybrid has when the true laws stand in for its network (:func:`laws_as_a_model`).
PAIRS = ("given", "actual")


def laws_as_a_model(cfg, held: rollout.Histories, models: Sequence[simulate.Model], pair: str | None = None) -> hybrid.Hybrid:
    """The hybrid of ``cfg`` for the units of ``held`` with the true bearing laws in the place of
    its network (:class:`LawsAsNetwork`); ``models`` are the bridges of the units, in their
    order. It is rolled out over all the units of ``held`` at once, and over nothing else.
    ``pair`` says what it gives of the damping, which in stage 2 is the Rayleigh pair of its
    core: `given`, the pair the model is given of every bridge (in stage 2 the
    design pair); `actual`, the pair of every bridge as built; None, an estimate of zero in
    normalised units, as :func:`model_path_check` has it in stage 1, where nothing reads it."""
    if pair is not None and pair not in PAIRS:
        raise ValueError(f"pair is one of {', '.join(PAIRS)}, or None; got {pair!r}")
    features = held.features
    model = hybrid.Hybrid(cfg, features)
    graph = held.stack.take(held.version)
    laws = Laws([edge for one in models for edge in one.system.edges], dtype=graph.core.mass.dtype)
    damping = None
    if pair == "given":
        damping = features.norm.normalise("damping_log_ratio", torch.zeros(len(held.units), 2, dtype=graph.core.mass.dtype))
    elif pair == "actual":
        damping = held.damping[held.version]
    model.network = LawsAsNetwork(features, graph, laws, model.forces, damping)
    return model


def laws_through_the_model_path(cfg, held: rollout.Histories, models: Sequence[simulate.Model]) -> tuple[np.ndarray, np.ndarray]:
    """The hybrid of ``cfg`` rolled out over the units of ``held`` with the true bearing laws in
    the place of its network (:class:`LawsAsNetwork`), as the model path (the code a
    trained hybrid is rolled out through, :func:`vsgnn.rollout.rollout`) rolls a trained model
    out: the look-ahead and the inner iterations of the coupling of the hybrid, the core started
    from the true motion at the end of the warm-up. ``models`` are the bridges of the units, in
    their order. Returns the displacement of every joint about the dead-load state [m],
    (n_units, steps + 1, n_joints, 2), and the step at which every unit was stopped (-1: it was
    not)."""
    rolled = rollout.rollout(laws_as_a_model(cfg, held, models), held)
    return 1e-3 * rollout.displacements_mm(rolled.increments, held.state[:, 0], held.features.norm), rolled.ran_away_at.cpu().numpy()


#: The loops :func:`model_path_check` sets side by side, per meaning of the scalar: the oracle's "iterated twice";
#: the oracle with the coupling of the hybrid, which is the look-ahead and then the inner iterations of the
#: config; and the true laws through the hybrid's model path.
MODEL_PATH_LOOPS = ("iterated twice", "the coupling of the hybrid", "model path")


def model_path_check(cfg, folder=None, whole=None) -> dict:
    """The check of the model path on the validation events of the experiment of ``cfg``: given
    the true laws in the place of the network, does the model path reach the oracle's numbers
    for "iterated twice"? The events have to run on one bridge in one mode under one record;
    ``folder`` and ``whole`` say where the data set is, as for :class:`vsgnn.dataset.DataSet`.

    Laid out like a check of the oracle (:func:`oracle_check`): a row per meaning of the scalar
    and loop of :data:`MODEL_PATH_LOOPS`, with ``disp``, ``worst_mm``, ``ran_away_at_s`` and
    ``rmse_mm`` per group of joints as lists over the versions of the bridge. The two loops of
    the oracle are made on the runs simulated again in memory; the model path is rolled out
    over the stored events, in float64, and every loop is scored against the runs in memory."""
    _one_step_per_model_step(cfg)
    cfg = config.with_overrides(cfg, {"model.rung": "full_physics"})
    data = dataset.DataSet(cfg, folder, whole=whole)
    places = {(unit.run.geometry, unit.run.mode, unit.run.record) for unit in data.val}
    if len(places) != 1:
        raise ValueError(f"the validation events of this check run on one bridge in one mode under one record; these are on {sorted(places)}")
    (name, mode, record), = places
    of_bridge = config.with_overrides(cfg, {"data.geometry": name, "data.mode": mode})
    nominal = variants.design(of_bridge)
    layout = sensors.sensor_nodes(nominal.bridge, cfg.sensors)
    features = graphs.Features(of_bridge, data.normaliser(), dtype=torch.float64)
    samples = [data.load(unit, rollout.needed(features), lead=features.lags[-1]) for unit in data.val]
    (held,) = rollout.histories(samples, features, {name: layout}, cfg.training.support_radius, dtype=torch.float64)
    shaken = [survey.shake(survey.Case(of_bridge, unit.run.seed, record, None)) for unit in held.units]
    models, runs = [model for model, _, _ in shaken], [run for _, run, _ in shaken]
    truths = [run.disp - run.u_static for run in runs]
    dt, steps = runs[0].dt, runs[0].n_steps - 1

    def row(forces: str, coupling: str, displacements, stopped) -> dict:
        return _row(forces, coupling, "float64", "none", [loop_score(found, truth, held.groups, dt, int(at), bin_s=steps * dt)
                                                         for found, truth, at in zip(displacements, truths, stopped)])

    loops = []
    for forces in physics_core.FORCES:
        of_scalar = config.with_overrides(of_bridge, {"model.hybrid.support_force": forces})
        for coupling, how in zip(MODEL_PATH_LOOPS, (COUPLINGS["iterated twice"], Coupling(True, cfg.model.hybrid.inner_iterations))):
            loop = closed_loop(models, runs, forces, how)
            loops.append(row(forces, coupling, loop.u[0], loop.ran_away_at[0]))
        loops.append(row(forces, MODEL_PATH_LOOPS[2], *laws_through_the_model_path(of_scalar, held, models)))
    at_rest = [loop_score(np.zeros_like(truth), truth, held.groups, dt, bin_s=steps * dt) for truth in truths]
    return {"geometry": name, "mode": mode, "record": record, "versions": ["design" if unit.run.seed is None else unit.run.seed for unit in held.units],
            "steps": steps, "dt": dt, "joints": {group: int(mask.sum()) for group, mask in held.groups.items()}, "sensors": [int(node) for node in layout],
            "motion_rms_mm": {group: [still["rmse_mm"][group] for still in at_rest] for group in held.groups}, "loops": loops}


# =========================================================================== #
#  What a model is given of a bearing
# =========================================================================== #
def contact_distance(sample: dataset.Sample, features: graphs.Features) -> dict:
    """The distance-to-contact input of every support edge over the stored unit ``sample``, as a model of ``features`` is given it, beside what the run file recorded of the
    bearings. For every step of the unit that can be estimated, ``step``:

    - ``distance`` (n_steps, n_support_edges) [m]: the input of that step, back in metres. For
      the black box it is made from the state of the step before; for the hybrid it is of the
      step itself;
    - ``in_contact`` (the same shape, bool): whether the run file has the bearing in contact (touching) at
      the step the input is of: an elastomer that has not lifted off, a stop that has closed. A
      spring is always in contact and a free direction never.

    ``kinds`` names the bearing of every support edge."""
    if features.closing_from != "contact":
        raise ValueError(f"graph.closing_from is {features.closing_from!r}: a support edge is given the distance to contact of its "
                         "bearing only under `contact`")
    graph = features.graph(sample.static, [])
    steps = np.arange(features.history + 1, sample.unit.steps + 1)
    distance = np.empty((len(steps), graph.n_bearing_nodes))
    for row, step in enumerate(steps):
        inputs = features.assemble(graph, features.live(sample, int(step)))
        distance[row] = features.column(inputs, "support", features.closing_column).double().numpy()
    state = sample.histories["bearing/state"][sample.lead + steps - (0 if features.closing_of_the_step else 1)]
    return {"step": steps, "distance": features.norm.unscaled("bearing_closing", distance), "in_contact": state == bearings.CLOSED,
            "kinds": np.asarray(sample.static["edge/kind"])}


# =========================================================================== #
#  Message passing
# =========================================================================== #
def relabelled(inputs: graphs.Inputs, draw: int = 0) -> tuple[graphs.Inputs, dict[str, torch.Tensor]]:
    """The graphs of ``inputs`` under other numbers: the joints, the bearing nodes and the member
    edges each in a new order, and every edge pointed at the new numbers of its nodes. A bearing
    node keeps its support edge, and a joint its sensor. The orders are draw number ``draw`` of the seed stream
    `checks`. Returns the inputs and the orders: under ``joint``, ``bearing`` and ``member``,
    entry k is the old number of what is now number k."""
    rng = seeds.rng("checks", "relabelling", draw)
    order = {kind: torch.from_numpy(rng.permutation(size)).to(inputs.joint.device)
             for kind, size in (("joint", len(inputs.joint)), ("bearing", len(inputs.bearing)), ("member", inputs.member.shape[0]))}
    new_number = torch.empty_like(order["joint"])
    new_number[order["joint"]] = torch.arange(len(order["joint"]), device=inputs.joint.device)
    return graphs.Inputs(
        joint=inputs.joint[order["joint"]], bearing=inputs.bearing[order["bearing"]], member=inputs.member[order["member"]],
        support=inputs.support[order["bearing"]], globals=inputs.globals,
        member_index=new_number[inputs.member_index[:, order["member"]]], support_node=new_number[inputs.support_node[order["bearing"]]],
        joint_graph=inputs.joint_graph[order["joint"]], bearing_graph=inputs.bearing_graph[order["bearing"]],
        sensor=inputs.sensor[order["joint"]]), order


def relabelling_difference(net, inputs: graphs.Inputs, draw: int = 0) -> float:
    """How far what ``net`` gives for ``inputs`` is from what it gives for the same graphs
    relabelled (:func:`relabelled`), once the outputs are put back in the old order: the largest
    difference of any output. A network that works on the graph alone gives rounding; one that
    leans on the numbering does not."""
    moved, order = relabelled(inputs, draw)
    with torch.no_grad():
        before, after = net(inputs), net(moved)
    apart = [after.damping - before.damping]
    if before.increment is not None:
        apart.append(after.increment - before.increment[order["joint"]])
    if before.support_force is not None:
        apart.append(after.support_force - before.support_force[order["bearing"]])
    return max(float(difference.abs().max()) for difference in apart)


def made_up_live(graph: graphs.Graph, features: graphs.Features, draw: int = 0) -> graphs.Live:
    """A state of ``graph`` that no simulation made, of the size of what the normaliser of
    ``features`` was fitted on: displacements, increments and accelerations, the ground
    acceleration where the model is given globals (zero otherwise) and, for the hybrid, bearing
    forces and the closings of the step being solved, all standard normal once normalised. Draw number ``draw`` of the seed stream `checks`. For checks of shapes and
    symmetries."""
    rng, norm = seeds.rng("checks", "state", draw), features.norm

    def drawn(quantity: str, *shape: int) -> torch.Tensor:
        return torch.from_numpy(norm.to_physical(quantity, rng.standard_normal(shape)))

    # The displacement of the step before, and before it one increment per step of history.
    back = torch.cumsum(torch.cat([torch.zeros(graph.n_joints, 1, 2, dtype=torch.float64),
                                   drawn("displacement_increment", graph.n_joints, features.history, 2)], dim=1), dim=1)
    return graphs.Live(state=drawn("displacement", graph.n_joints, 1, 2) - back,
                       acceleration=drawn("sensor_acceleration", graph.n_joints, len(features.lags), 2),
                       ground=drawn("ground_acceleration", graph.n_graphs, 2) if features.with_globals else torch.zeros(graph.n_graphs, 2, dtype=torch.float64),
                       bearing_force=drawn("bearing_force", graph.n_bearing_nodes) if features.with_force else None,
                       closing=drawn("bearing_closing", graph.n_bearing_nodes) if features.closing_of_the_step else None)


#: The limit of the two checks of the message passing that give a number: the outputs of a bridge
#: by itself against the same bridge in a batch, and before against after a relabelling.
# Outputs count as unchanged if they agree within 1e-9, in float64, on outputs of order one.
RELABELLING_LIMIT = 1e-9


def message_passing_check(cfg, norm, statics: dict[str, dict], sensor_nodes: dict[str, Sequence[int]], draw: int = 0) -> list[dict]:
    """The checks of the message passing on the bridges ``statics`` (name -> what a run file says
    of the bridge), for both models, every builder and every variant: one row each, to be held
    against :data:`RELABELLING_LIMIT`.

    A network with the layers and the width of ``cfg`` is built from the columns of the features
    alone, in float64, with its weights drawn as a training run draws them (the seed stream
    `torch_init`; torch's own generator is left where it was). It is run on a made-up state
    (:func:`made_up_live`, from draw ``draw`` on) of every bridge by itself and of all of them
    as one batch. A row holds the number of ``weights``; the ``shapes`` of the outputs per
    bridge; the largest difference between a bridge by itself and as a part of the batch
    (``batch_difference``); and :func:`relabelling_difference` on the batch."""
    rows = []
    for rung in message_passing.RUNGS:
        for builder in message_passing.builders_of(rung):
            for variant in message_passing.VARIANTS:
                of_model = config.with_overrides(cfg, {"model.rung": rung, "model.builder": builder, "model.mp_variant": variant})
                features = graphs.Features(of_model, norm, dtype=torch.float64)
                alone = {name: features.graph(static, sensor_nodes[name]) for name, static in statics.items()}
                lives = [made_up_live(graph, features, draw + number) for number, graph in enumerate(alone.values())]
                together = graphs.Live(*(None if parts[0] is None else torch.cat(parts) for parts in zip(*lives)))
                with torch.random.fork_rng(devices=[]):
                    seeds.seed_torch()
                    net = message_passing.build(of_model, features.columns).double()
                with torch.no_grad():
                    batch = features.assemble(graphs.join(list(alone.values())), together)
                    of_batch = net(batch)
                    by_itself = [net(features.assemble(graph, live)) for graph, live in zip(alone.values(), lives)]
                apart = [float((torch.cat([getattr(found, part) for found in by_itself]) - getattr(of_batch, part)).abs().max())
                         for part in of_batch._fields if getattr(of_batch, part) is not None]
                rows.append({"rung": rung, "builder": builder, "variant": variant,
                             "weights": sum(weights.numel() for weights in net.parameters()),
                             "shapes": {name: {part: None if getattr(found, part) is None else list(getattr(found, part).shape)
                                               for part in found._fields} for name, found in zip(alone, by_itself)},
                             "batch_difference": max(apart), "relabelling_difference": relabelling_difference(net, batch, draw)})
    return rows


# =========================================================================== #
#  Synthetic records against their parent
# =========================================================================== #
#: Damping ratio of the response spectra that are compared: the usual 5 %.
SPECTRUM_DAMPING = 0.05

#: The periods [s] between which a horizontal motion drives pounding. The spectrum ratio of the
#: synthetic records is averaged over this band (:func:`band_average`).
POUNDING_BAND_S = (0.4, 1.5)


def amplitude_difference(series: np.ndarray, parent: np.ndarray) -> float:
    """Largest difference between the Fourier amplitudes of ``series`` and of ``parent``, as a
    share of the parent's largest amplitude. Phase randomisation has to leave it at rounding."""
    amplitude = np.abs(np.fft.rfft(parent))
    return float(np.abs(np.abs(np.fft.rfft(series)) - amplitude).max() / amplitude.max())


def husid(series: np.ndarray) -> np.ndarray:
    """Normalised Husid curve: the share of the energy of ``series`` (the sum of its squares)
    that has arrived by each sample."""
    arrived = np.cumsum(np.square(series, dtype=float))
    return arrived / arrived[-1]


def response_spectrum(series: np.ndarray, dt: float, periods: np.ndarray, damping: float) -> np.ndarray:
    """Pseudo-spectral acceleration [unit of ``series``] at ``periods`` [s] for the damping ratio
    ``damping``: the largest relative displacement of a one-mass oscillator under the ground
    acceleration ``series``, times its circular frequency squared.

    The recursion that is exact for an excitation that runs linearly between its samples (Nigam
    and Jennings), for all periods at once.
    """
    w = 2.0 * np.pi / np.asarray(periods, dtype=float)
    xi = damping
    wd = w * np.sqrt(1.0 - xi**2)
    e = np.exp(-xi * w * dt)
    s, c = np.sin(wd * dt), np.cos(wd * dt)
    # state transition of (u, v) over one step under the load -a, linear between p0 and p1
    a11 = e * (xi * w / wd * s + c)
    a12 = e * s / wd
    a21 = -w / np.sqrt(1 - xi**2) * e * s
    a22 = e * (c - xi * w / wd * s)
    t1 = (2 * xi**2 - 1) / (w**2 * dt)
    t2 = 2 * xi / (w**3 * dt)
    b11 = e * ((t1 + xi / w) * s / wd + (t2 + 1 / w**2) * c) - t2
    b12 = -e * (t1 * s / wd + t2 * c) - 1 / w**2 + t2
    b21 = e * ((t1 + xi / w) * (c - xi * w / wd * s) - (t2 + 1 / w**2) * (wd * s + xi * w * c)) + 1 / (w**2 * dt)
    b22 = -e * (t1 * (c - xi * w / wd * s) - t2 * (wd * s + xi * w * c)) - 1 / (w**2 * dt)
    u = np.zeros_like(w)
    v = np.zeros_like(w)
    largest = np.zeros_like(w)
    for p0, p1 in zip(series[:-1], series[1:]):
        u, v = (a11 * u + a12 * v + b11 * p0 + b12 * p1,
                a21 * u + a22 * v + b21 * p0 + b22 * p1)
        np.maximum(largest, np.abs(u), out=largest)
    return largest * w**2


def band_average(ratio: np.ndarray, periods: np.ndarray, band: tuple[float, float]) -> float:
    """Mean of ``ratio`` over the ``periods`` [s] that lie in ``band``, ends included."""
    low, high = band
    periods = np.asarray(periods)
    return float(np.asarray(ratio)[(periods >= low) & (periods <= high)].mean())


def synthetic_match(record, settings, n_versions: int, periods) -> dict[str, dict[str, np.ndarray]]:
    """What the first ``n_versions`` synthetic versions of a training record keep of it, per
    component (``"horizontal"``, ``"vertical"``), at the record's own step:

    - ``spectrum_ratio`` (n_periods,): the response spectrum of a synthetic over the parent's at
      ``periods`` [s], at :data:`SPECTRUM_DAMPING`, averaged over the versions;
    - ``husid_difference`` (n_versions,): per version, the largest distance between its
      normalised Husid curve and the parent's;
    - ``peak_ratio`` (n_versions,): per version, its peak over the parent's, at equal energy.

    ``settings`` is the ``excitation`` group of a config. The versions are event 0 of version
    0, 1, 2, ...
    """
    versions = [excitation.synthetic(record, settings, version, event=0) for version in range(n_versions)]
    found = {}
    for component, parent in record.components.items():
        made = [version.components[component] for version in versions]
        spectrum = response_spectrum(parent, record.dt, periods, SPECTRUM_DAMPING)
        found[component] = {
            "spectrum_ratio": np.mean([response_spectrum(series, record.dt, periods, SPECTRUM_DAMPING) / spectrum
                                       for series in made], axis=0),
            "husid_difference": np.array([np.abs(husid(series) - husid(parent)).max() for series in made]),
            "peak_ratio": np.array([np.abs(series).max() / np.abs(parent).max() for series in made]),
        }
    return found


def energy_gap(model: simulate.Model, run: simulate.Run) -> tuple[float, float]:
    """``(gap, damped)`` of a run, both as a share of the largest work done on the bridge.

    At any time the work done on the bridge by the ground motion and by gravity equals its
    kinetic energy, the strain energy of its bars, the energy stored in its bearings and what
    the Rayleigh damping has taken out so far. ``gap`` is the largest difference between the two
    sides over the run; ``damped`` is what damping took out by the end.
    """
    variant = model.variant
    m, K_members, _ = variants.tangent_matrices(variant.bridge, variant.values)
    C = variant.rayleigh.alpha * np.diag(m) + variant.rayleigh.beta * K_members
    u, v = _flat(run.disp), _flat(run.vel)

    def cumulative(power):                       # trapezoidal rule from t = 0
        return np.concatenate([[0.0], np.cumsum(0.5 * (power[:-1] + power[1:]) * run.dt)])

    work_in = (cumulative(np.einsum("ti,ti->t", _ground_load(m, run.ground), v))
               + (u - u[0]) @ linear.gravity_load(variant.bridge.masses))
    kinetic = 0.5 * (v**2 * m).sum(axis=1)
    strain = 0.5 * np.einsum("ti,ij,tj->t", u, K_members, u)
    stored = sum(edge.backbone.energy(run.closing[:, k]) for k, edge in enumerate(model.system.edges))
    damped = cumulative(np.einsum("ti,ij,tj->t", v, C, v))
    energy = kinetic + (strain - strain[0]) + (stored - stored[0]) + damped
    scale = np.abs(work_in).max()
    return float(np.abs(work_in - energy).max() / scale), float(damped[-1] / scale)


# =========================================================================== #
#  The data set layer: leakage, the round trip, and the description of a training set
# =========================================================================== #
def _training_side(data: dataset.DataSet) -> dict:
    """The runs a model of ``data`` may read while it trains, by file: its own training runs and
    the runs its normaliser is fitted on. None of them may belong to another set of the
    experiment: that would be the leak this section looks for, so it is refused here."""
    side = {spec.file: spec for spec in [*data.runs["train"], *dataset.normaliser_runs(data.cfg, data.whole)]}
    elsewhere = sorted(spec.file for name in dataset.SETS if name != "train" for spec in data.runs[name] if spec.file in side)
    if elsewhere:
        raise ValueError(f"{len(elsewhere)} runs that train the model or fit its normaliser are also in its validation, "
                         f"test or held-back set (the first: {elsewhere[0]})")
    return side


def spoiled_copy(data: dataset.DataSet, folder: str | os.PathLike) -> dataset.DataSet:
    """``data`` again in ``folder``, with garbage in the place of every run that does not feed
    training (for the check that nothing leaks across the split). The training files of the copy
    are the same files (hard links), so nothing is copied and ``folder`` has to be on the disk
    of the data set."""
    folder = paths.outside_repo(folder, "the spoiled copy of a data set")
    specs = [spec for runs in data.runs.values() for spec in runs]
    training_side = _training_side(data)
    for spec in [*training_side.values(), *(spec for spec in specs if spec.file not in training_side)]:
        (folder / spec.file).parent.mkdir(parents=True, exist_ok=True)
        if spec.file in training_side:
            os.link(data.folder / spec.file, folder / spec.file)
        else:
            (folder / spec.file).write_bytes(b"garbage, not a run file " * 64)
    return dataset.DataSet(data.cfg, folder, data.processes, whole=data.whole)


def leakage_check(data: dataset.DataSet, folder: str | os.PathLike, epochs: Sequence[int] = (0, 1), samples: int = 16) -> dict:
    """The check that nothing leaks across the split, on ``data``: against its
    :func:`spoiled_copy` in ``folder``, are the training units, the normaliser, the order of the
    epochs ``epochs`` and the first ``samples`` loaded units of the first of them the same?
    ``same`` says whether all of them are."""
    spoiled = spoiled_copy(data, folder)
    orders = [(data.epoch(number), spoiled.epoch(number)) for number in epochs]
    first = orders[0][0][:samples]
    found = {
        "training_runs": len(data.runs["train"]),
        "spoiled_runs": len({spec.file for runs in data.runs.values() for spec in runs} - set(_training_side(data))),
        "units_identical": spoiled.train == data.train and spoiled.in_use == data.in_use,
        "normaliser": [data.fitted.normaliser.hash, spoiled.fitted.normaliser.hash],
        "normaliser_identical": spoiled.fitted.normaliser == data.fitted.normaliser,
        "epochs_compared": list(epochs), "epochs_identical": all(ours == theirs for ours, theirs in orders),
        "samples_compared": len(first),
        "samples_identical": all(data.load(unit).histories[name].tobytes() == spoiled.load(unit).histories[name].tobytes()
                                 for unit in first for name in dataset.HISTORIES),
    }
    return {**found, "same": all(found[key] for key in ("units_identical", "normaliser_identical", "epochs_identical",
                                                         "samples_identical"))}


def round_trip(data: dataset.DataSet, units: int = 32) -> dict:
    """The round trip of the normaliser on the stored values of ``units`` training units in use,
    drawn from the stream ``subset``: per quantity :meth:`vsgnn.dataset.Normaliser.round_trip`,
    added up, once with every quantity centred on its mean ("centred", the z-score) and once
    with the time histories scaled only ("scaled", as ``data.centre_histories: false`` of the baseline config has it)."""
    scales = data.fitted.normaliser.scales
    kinds = {"centred": dataset.Normaliser({name: scale._replace(centred=True) for name, scale in scales.items()}),
             "scaled": dataset.Normaliser({name: scale._replace(centred=not dataset.QUANTITIES[name].history)
                                           for name, scale in scales.items()})}
    chosen = sorted(seeds.rng("subset", "round_trip").permutation(len(data.in_use))[:units])
    found = {kind: {name: {"values": 0, "changed": 0, "largest_change": 0.0, "largest_difference_in_float32": 0.0}
                    for name in dataset.QUANTITIES} for kind in kinds}
    for k in chosen:
        for name, values in dataset.quantities(data.load(data.in_use[k]), data.cfg.graph.parameter_source).items():
            for kind, norm in kinds.items():
                so_far, one = found[kind][name], norm.round_trip(name, values)
                found[kind][name] = {"values": so_far["values"] + one["values"], "changed": so_far["changed"] + one["changed"],
                                     **{key: max(so_far[key], one[key]) for key in ("largest_change", "largest_difference_in_float32")}}
    return {"units": len(chosen), **found}


def training_set(data: dataset.DataSet) -> dict:
    """What a model of the experiment of ``data`` is trained, validated and tested on: the
    experiment (its sets as lists, with the number of their runs and units), which runs feed
    what, the contact windows before and after oversampling, the normaliser with the statistics
    of each geometry beside the shared scale, and its round trip on stored values."""
    cfg, found = data.cfg, data.fitted
    scales = found.normaliser.scales

    def feeding(role: str, units: Sequence[dataset.Unit] | None) -> list[dict]:
        rows: dict[tuple, dict] = {}
        for spec in data.runs[role]:
            row = rows.setdefault((spec.record, spec.kind, spec.seed), {
                "role": role, "record": spec.record, "kind": spec.kind, "seed": spec.seed, "runs": 0, "units": 0})
            row["runs"] += 1
        for unit in units or ():
            rows[unit.run.record, unit.run.kind, unit.run.seed]["units"] += 1
        return list(rows.values())

    def beside(moments: dataset.Moments, scale: dataset.Scale) -> dict:
        return {"samples": moments.samples, "mean": moments.mean, "std": moments.std,
                "normalised_mean": (moments.mean - (scale.mean if scale.centred else 0.0)) / scale.divisor,
                "normalised_std": moments.std / scale.divisor}

    told = data.record()
    return {
        "window_s": cfg.data.window_s, "window_stride_s": cfg.data.window_stride_s, "history": cfg.data.history,
        "train_unit": cfg.data.train_unit, "eval_unit": cfg.data.eval_unit, "subset_size": cfg.data.subset_size,
        "experiment": {"name": told["name"], "hold_back_variants": told["hold_back_variants"],
                       "sets": {name: {**of_set, "runs": len(of_set["runs"])} for name, of_set in told["sets"].items()}},
        "units": {"train": len(data.train), "in_use": len(data.in_use), "val": len(data.val),
                  "train_steps": sum(unit.steps for unit in data.train)},
        "feeding": [row for name in dataset.SETS for row in feeding(name, getattr(data, name))],
        "oversample_contact": cfg.data.oversample_contact, "oversample_max_repeat": cfg.data.oversample_max_repeat,
        "safeguard": cfg.excitation.safeguard_min_contact_share,
        "contact_windows": dataset.contact_windows(data.in_use, cfg.excitation.safeguard_min_contact_share,
                                                   cfg.data.oversample_max_repeat),
        "normaliser": {
            "hash": found.normaliser.hash, "units": found.units, "fitted_on": cfg.data.normaliser_fit,
            "centre_histories": cfg.data.centre_histories, "parameter_source": cfg.graph.parameter_source,
            "scales": found.normaliser.as_dict(),
            "quantities": {name: {"history": quantity.history, "meaning": quantity.meaning}
                           for name, quantity in dataset.QUANTITIES.items()},
            "parts": {name: beside(moments, scales[name.split("/")[0]]) for name, moments in found.parts.items()},
            "by_geometry": {geometry: {name: beside(of_geometry[name], scales[name]) for name in dataset.QUANTITIES}
                            for geometry, of_geometry in found.by_geometry.items()},
        },
        "round_trip": round_trip(data),
    }
