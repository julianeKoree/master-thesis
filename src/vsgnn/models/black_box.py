"""The black box: a network that gives the displacement increment of every joint and an estimate
of the damping.

    model = black_box.BlackBox(cfg, features)
    made = model.step(graph, live)          # one step of a rollout, or of a batch of training steps
    made.displacement                       # (n_joints, 2) [m] at the step that was estimated
    made.increment, made.damping            # what the network gave, normalised

The network is the message passing for the black box (``model.rung: black_box``)
(:func:`vsgnn.models.message_passing.build`). What it is given is made by
:meth:`vsgnn.graphs.Features.assemble`, from the model's own state and the measurements; what it
gives is normalised: the increment of every joint on the scale of a displacement
increment, and per bridge the damping estimate (:func:`vsgnn.models.message_passing.rayleigh`).
"""

from __future__ import annotations

from typing import NamedTuple

from torch import Tensor, nn

from vsgnn import graphs
from vsgnn.models import message_passing


class Step(NamedTuple):
    """What a model makes of one step."""

    displacement: Tensor    # (n_joints, 2) [m] of every joint at the step that was estimated, from the dead-load position
    increment: Tensor       # (n_joints, 2) the same as an increment over the step, normalised
    damping: Tensor         # (n_graphs, 2) the damping estimate, normalised (see `message_passing.rayleigh`)


class BlackBox(nn.Module):
    """The black box of the config ``cfg`` for the inputs of ``features``."""

    def __init__(self, cfg, features: graphs.Features):
        super().__init__()
        if cfg.model.rung != "black_box":
            raise ValueError(f"model.rung is {cfg.model.rung!r}: this is the black box")
        self.features = features
        self.network = message_passing.build(cfg, features.columns)

    def forward(self, inputs: graphs.Inputs) -> message_passing.Outputs:
        return self.network(inputs)

    def step(self, graph: graphs.Graph, live: graphs.Live) -> Step:
        """The step that ``live`` holds the state and the measurements of, on the bridges of
        ``graph``: a batch of training steps, or one step of a rollout."""
        made = self.network(self.features.assemble(graph, live))
        moved = self.features.norm.to_physical("displacement_increment", made.increment)
        return Step(displacement=live.state[:, 0] + moved, increment=made.increment, damping=made.damping)
