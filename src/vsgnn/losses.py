"""The loss and its terms.

    found = losses.terms(increment, damping, increment_target, damping_target, support_region, support_node, direction)
    found = losses.terms(..., force=scalar, force_target=stored_scalar)       # the hybrid: with its force term
    loss = losses.total(found, cfg.training.loss_weights)
    losses.as_numbers(found)            # every term, for the log, whatever its weight

The loss is NMSE (all nodes) + w_s·NMSE (support region) + w_b·bearing error + w_d·damping error,
and for the hybrid + w_f·force error, with the weights of ``training.loss_weights``. Every term
is logged, also at weight 0.

Every term is a mean squared error of normalised values: what the network gave against
what it was asked for, both on the scale of their quantity. That is the squared error over the
variance of the quantity on the training windows, an NMSE whose denominator the normaliser
fixes; it does not change when the data is written in other units and the normaliser fitted
again.

- ``all``: the displacement increment of every joint, x and y.
- ``support``: the same over the joints of the support region (``training.support_radius``).
- ``bearing``: the closing of every bearing over the step, which is its relative displacement:
  the increment of its support node along the support edge. In one-step training the error of
  the relative acceleration is the same error over the squared step, so there is one term.
- ``damping``: the damping estimate.
- ``force``, the hybrid's alone (w_f): the scalar its network gives per support edge against the
  stored one, the difference force or, with ``model.hybrid.support_force: real``, the real
  force (the term follows the output). The black box has no such term.
"""

from __future__ import annotations

from typing import NamedTuple

from torch import Tensor


class Terms(NamedTuple):
    """The terms of the loss, each a scalar."""

    all: Tensor
    support: Tensor
    bearing: Tensor
    damping: Tensor
    force: Tensor | None = None     # the hybrid's; the black box has none


def terms(increment: Tensor, damping: Tensor, increment_target: Tensor, damping_target: Tensor, support_region: Tensor,
          support_node: Tensor, direction: Tensor, force: Tensor | None = None, force_target: Tensor | None = None) -> Terms:
    """The terms for a batch of bridges, all in normalised units: ``increment`` and its target
    (n_joints, 2), ``damping`` and its target (n_graphs, 2). ``support_region`` (n_joints,) says
    which joints belong to the support region; ``support_node`` (n_support_edges,) and
    ``direction`` (n_support_edges, 2) are the support edges of the batch. For the hybrid,
    ``force`` and ``force_target`` (n_support_edges,): the scalar its network gave and the
    stored one."""
    if not bool(support_region.any()):
        raise ValueError("no joint of the batch is in the support region: a batch holds whole bridges")
    if (force is None) != (force_target is None):
        raise ValueError("the force term compares the scalar a network gave with the stored one: give both, or neither")
    error = increment - increment_target
    closing = -(direction.to(error.dtype) * error[support_node]).sum(-1)
    return Terms(all=error.pow(2).mean(), support=error[support_region].pow(2).mean(), bearing=closing.pow(2).mean(),
                 damping=(damping - damping_target).pow(2).mean(), force=None if force is None else (force - force_target).pow(2).mean())


def total(found: Terms, weights) -> Tensor:
    """The loss: the term over all nodes, and the others with the weights of the config
    (``training.loss_weights``)."""
    loss = found.all + weights.support * found.support + weights.bearing * found.bearing + weights.damping * found.damping
    return loss if found.force is None else loss + weights.force * found.force


def as_numbers(found: Terms) -> dict[str, float]:
    """Every term that the model has as a plain number, for the log."""
    return {name: float(term.detach()) for name, term in found._asdict().items() if term is not None}
