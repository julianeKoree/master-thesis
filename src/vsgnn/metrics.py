"""Metrics: how far a prediction is from the truth, per group of joints.

    groups = metrics.node_groups(bridge, sensor_nodes, cfg.training.support_radius)
    found = metrics.scores(predicted_mm, true_mm, groups)        # per group: a Score
    found["unmeasured"].rmse_mm, found["unmeasured"].nmse
    metrics.scores(metrics.frozen(true_mm), true_mm, groups)     # the bar for a rollout
    metrics.by_horizon(predicted_mm, true_mm, edges)             # the error over the steps since the start
    metrics.by_contact(predicted_mm, true_mm, in_contact)        # during contact steps, and elsewhere

Everything here takes displacements about the dead-load state in **mm**, (steps + 1, joints, 2),
as :func:`vsgnn.rollout.displacements_mm` gives them for a model and for the truth alike.

A :class:`Score` is three sums, and the scores of several units add up to the score of all of
them: a validation set is scored by adding the scores of its events.

- **RMSE** [mm]: the root of the mean, over the joints and the steps, of the squared distance
  between where a joint is predicted and where it is. A prediction that is 1 mm off at every
  joint and step scores 1 mm, whatever the direction.
- **NMSE**: the squared error over the squared true displacement, both summed over the joints,
  the steps and the two directions. 0 is exact; a bridge that stays in the dead-load state
  scores exactly 1.

The two predictions that need no model: :func:`frozen`, a bridge that does not move (it stays in
the state a rollout starts from; the result files call it `frozen`), and :func:`persistence`, which gives every step the true state of the step
before and is the bar for one step with the true history given.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple

import numpy as np

from vsgnn import graphs

#: The groups of joints every metric is reported for.
GROUPS = ("all", "measured", "unmeasured", "support")


def nmse(found: np.ndarray, expected: np.ndarray) -> float:
    """Normalised mean squared error: the squared error summed over everything, over the squared
    ``expected`` summed the same way. 0 is exact; 1 is what predicting no motion at all scores,
    when the values are displacements from the state a rollout starts in."""
    found, expected = np.asarray(found, dtype=float), np.asarray(expected, dtype=float)
    if found.shape != expected.shape:
        raise ValueError(f"found {found.shape} and expected {expected.shape} have to have the same shape")
    return float(np.sum((found - expected) ** 2) / np.sum(expected**2))


def node_groups(bridge, sensor_nodes: Sequence[int], support_radius: int) -> dict[str, np.ndarray]:
    """The groups of :data:`GROUPS` as masks over the joints of ``bridge``, each (n_nodes,) of
    bool. ``measured`` are the joints with a sensor and ``unmeasured`` all others, supports
    included. ``support`` is the support region: every joint within ``support_radius`` bars of
    a support node (``training.support_radius``)."""
    measured = np.zeros(bridge.n_nodes, dtype=bool)
    measured[np.asarray(sensor_nodes, dtype=int)] = True
    hops = graphs.hop_distance(bridge.n_nodes, bridge.members, [support.node for support in bridge.supports])
    return {"all": np.ones(bridge.n_nodes, dtype=bool), "measured": measured, "unmeasured": ~measured,
            "support": (hops >= 0) & (hops <= support_radius)}


# =========================================================================== #
#  Scores in mm
# =========================================================================== #
class Score(NamedTuple):
    """How far a prediction is from the truth over some joints and steps, as the three sums
    everything else follows from. Scores add up."""

    squared_error: float    # [mm^2] over every joint, step and direction
    squared_truth: float    # [mm^2] of the true displacement about the dead-load state, over the same
    values: int             # how many values that is: joints x steps x 2

    @property
    def rmse_mm(self) -> float:
        """The root of the mean squared distance between prediction and truth, over the joints and the steps."""
        return float(np.sqrt(2.0 * self.squared_error / self.values)) if self.values else float("nan")

    @property
    def per_direction_mm(self) -> float:
        """The root of the mean squared error of a single direction: :attr:`rmse_mm` over the root of 2."""
        return float(np.sqrt(self.squared_error / self.values)) if self.values else float("nan")

    @property
    def nmse(self) -> float:
        return self.squared_error / self.squared_truth if self.squared_truth > 0 else float("nan")

    def __add__(self, other: Score) -> Score:
        return Score(self.squared_error + other.squared_error, self.squared_truth + other.squared_truth, self.values + other.values)


#: The score of nothing at all, which a sum of scores starts from.
NOTHING = Score(0.0, 0.0, 0)


def score(found: np.ndarray, expected: np.ndarray, joints: np.ndarray | None = None, steps: np.ndarray | None = None) -> Score:
    """The score of the displacements ``found`` against ``expected``, each (n_steps + 1,
    n_joints, 2) [mm] about the dead-load state: over the joints of the mask ``joints`` (default:
    all) and the steps of the mask ``steps`` (default: all)."""
    found, expected = np.asarray(found, dtype=float), np.asarray(expected, dtype=float)
    if found.shape != expected.shape:
        raise ValueError(f"found {found.shape} and expected {expected.shape} have to have the same shape")
    if steps is not None:
        found, expected = found[np.asarray(steps, dtype=bool)], expected[np.asarray(steps, dtype=bool)]
    if joints is not None:
        found, expected = found[:, np.asarray(joints, dtype=bool)], expected[:, np.asarray(joints, dtype=bool)]
    return Score(float(np.sum((found - expected) ** 2)), float(np.sum(expected**2)), int(expected.size))


def scores(found: np.ndarray, expected: np.ndarray, groups: dict[str, np.ndarray], steps: np.ndarray | None = None) -> dict[str, Score]:
    """:func:`score` for every group of joints of ``groups`` (:func:`node_groups`)."""
    return {name: score(found, expected, joints, steps) for name, joints in groups.items()}


def frozen(expected: np.ndarray) -> np.ndarray:
    """The prediction of a bridge that stays in the state the rollout starts from."""
    return np.broadcast_to(expected[0], expected.shape)


def persistence(expected: np.ndarray) -> np.ndarray:
    """The prediction that gives every step the true state of the step before: one step ahead
    with the true history given, and nothing learned."""
    return np.concatenate([expected[:1], expected[:-1]])


def by_horizon(found: np.ndarray, expected: np.ndarray, edges: Sequence[int], joints: np.ndarray | None = None) -> list[Score]:
    """The score over each stretch of steps since the start of a rollout: stretch k holds the
    steps from ``edges[k]`` up to and not including ``edges[k + 1]``. Steps beyond the end of
    the unit are left out."""
    edges = [int(edge) for edge in edges]
    if any(later <= earlier for earlier, later in zip(edges[:-1], edges[1:])):
        raise ValueError(f"the edges of the stretches have to be rising; got {edges}")
    step = np.arange(len(expected))
    return [score(found, expected, joints, (step >= first) & (step < stop)) for first, stop in zip(edges[:-1], edges[1:])]


def by_contact(found: np.ndarray, expected: np.ndarray, in_contact: np.ndarray, joints: np.ndarray | None = None) -> tuple[Score, Score]:
    """The score over the steps at which the bridge is in contact, and over all other steps.
    ``in_contact`` (n_steps + 1,) is true where a bearing is lifted or a stop is closed."""
    in_contact = np.asarray(in_contact, dtype=bool)
    if in_contact.shape != (len(expected),):
        raise ValueError(f"in_contact holds one flag per step, {len(expected)} of them; got {in_contact.shape}")
    return score(found, expected, joints, in_contact), score(found, expected, joints, ~in_contact)


#: The phases of an event by its contacts: before the first step at which a bearing is lifted or a stop is closed,
#: during such steps, and at the steps without contact after the first one.
PHASES = ("before", "during", "after")


def steps_by_phase(in_contact: np.ndarray) -> dict[str, np.ndarray]:
    """Which steps of an event lie in each phase of :data:`PHASES`, from its flags ``in_contact``
    (n_steps + 1,), true where a bearing is lifted or a stop is closed: `before` up to the step
    before the first one in contact (the warm-up of a rollout among them), `during` the steps
    in contact, `after` every step without contact from the first contact on. Every step is in
    exactly one; an event without contact is `before` throughout."""
    in_contact = np.asarray(in_contact, dtype=bool)
    had_contact = np.logical_or.accumulate(in_contact)
    return {"before": ~had_contact, "during": in_contact, "after": had_contact & ~in_contact}


def by_phase(found: np.ndarray, expected: np.ndarray, in_contact: np.ndarray, joints: np.ndarray | None = None) -> dict[str, Score]:
    """The score over each phase of an event (:data:`PHASES`). ``in_contact`` (n_steps + 1,) as
    in :func:`by_contact`: `during` is its first score, and `before` and `after` add up to its
    second. An event without contact is `before` throughout."""
    in_contact = np.asarray(in_contact, dtype=bool)
    if in_contact.shape != (len(expected),):
        raise ValueError(f"in_contact holds one flag per step, {len(expected)} of them; got {in_contact.shape}")
    steps = steps_by_phase(in_contact)
    return {phase: score(found, expected, joints, steps[phase]) for phase in PHASES}


def first_beyond(found: np.ndarray, expected: np.ndarray, limit_mm: float) -> tuple[int, int, float] | None:
    """Where a rollout leaves the truth: the first step at which a joint of ``found`` is
    further than ``limit_mm`` from where ``expected`` has it, each (n_steps + 1, n_joints, 2)
    [mm]; the joint that is furthest off at that step; and how far it is [mm]. None where no
    joint ever is."""
    # How far a joint is off is the length of its error vector, over x and y.
    distance = np.linalg.norm(np.asarray(found, dtype=float) - np.asarray(expected, dtype=float), axis=-1)
    steps = np.nonzero((distance > limit_mm).any(axis=1))[0]
    if not len(steps):
        return None
    step = int(steps[0])
    joint = int(distance[step].argmax())
    return step, joint, float(distance[step, joint])


def as_numbers(found):
    """A score, or scores by name or in a list, as plain numbers for a result file: the RMSE in
    mm, the NMSE and the number of values, with None where there is nothing to score."""
    if isinstance(found, Score):
        def plain(value: float) -> float | None:
            return None if np.isnan(value) else float(value)
        return {"rmse_mm": plain(found.rmse_mm), "nmse": plain(found.nmse), "values": found.values}
    if isinstance(found, dict):
        return {name: as_numbers(one) for name, one in found.items()}
    return [as_numbers(one) for one in found]

