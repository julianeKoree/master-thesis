"""The message-passing library: encode, process, decode.

    net = message_passing.build(cfg, features.columns)   # the network of the rung, builder and variant of the config
    out = net(inputs)                                    # graphs.Inputs -> Outputs
    out.increment        # black box: (n_joints, 2), the displacement increment of every joint
    out.support_force    # hybrid: (n_bearing_nodes,), one scalar per support edge
    out.damping          # both: (n_graphs, 2), the estimate of the actual alpha and beta

Everything a network takes and gives is in normalised units. It knows no bridge: its weights
depend on the widths of the inputs only, so the same weights run on the 1-, the 2- and the
3-span and on any batch of them.

The structure is that of the GNN tutorial of Gregory Duthé
(https://github.com/gduthe/gnn_tutorial): encoders, then ``model.layers`` blocks, then decoders,
and in every block a named ``edge_model`` and ``node_model`` (None where a builder has none).
The block of ``gn_block`` has a ``global_model`` beside them; the other builders have a
``pool_model`` under variants B, C and S. Every MLP has a LeakyReLU of slope 0.01 between its
layers.

Encode
------
The two graphs become one (:class:`Topology`): the joints and, after them, the bearing nodes;
the member edges and, after them, the support edges, each from its bearing node to its support
node. Joints and bearing nodes have encoders of their own, and so have member edges and support
edges, because they carry different inputs; all write into one latent space of width
``model.width``, so the blocks need not tell them apart.

Process: the four builders
--------------------------
- ``mpnn_v0``: a message from (receiver, sender, edge), summed at the receiver; an update from
  (node, sum), with a residual and a LayerNorm.
- ``gn_block``: the full block of Battaglia et al. and of the tutorial. The edges are updated
  from (sender, receiver, edge, global), the nodes from (node, sum of the edges that arrive,
  global), and under variants B, C and S the global from (global, mean of the nodes in the pool).
- ``gin``: PyG's ``GINEConv``, the sum of ReLU(sender + edge) through an MLP.
- ``gcn``: PyG's ``GCNConv``. It normalises by degree and takes no edge feature. It is the
  negative control of the black box, and refused on the hybrid.

Every aggregation over neighbours is a sum but ``gcn``'s (forces at a joint add up). ``gn_block`` is
the only builder with a global pathway; the others are given the globals on every node before
encoding.

The four variants
-----------------
- **A**: local only. The global of ``gn_block`` stays what the encoder made of its inputs.
- **B**: A, and after every block the mean over all nodes of a graph, its joints and its
  bearing nodes, reaches every node.
- **C**: A, and after every block the mean over the support graph (its bearing nodes and their
  support nodes) reaches every node.
- **S**: A, and after every block the mean over the joints that carry a sensor reaches every
  node, the way C gives its pool. A graph without a sensor is refused.

``gn_block`` carries that mean in its global, which its next block reads: a pool reaches the
nodes one block later there. The other builders add it to every node in the same block
(:class:`PoolModel`). :data:`BUILDERS` says what tells
the four apart.

Decode
------
The increment of a joint from its latent; the scalar of a support edge from its bearing node,
its support node and the edge itself; the damping estimate of a graph from the mean of its
joints. The two numbers of the damping estimate are the logarithms of the actual alpha and beta
over the pair a model is given, on the scale of the normaliser; the loss holds them to that.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch_geometric.nn import GCNConv, GINEConv

from vsgnn import graphs

VARIANTS = ("A", "B", "C", "S")
RUNGS = ("black_box", "full_physics")

#: The slope of the LeakyReLU of every MLP for negative values.
NEGATIVE_SLOPE = 0.01


class Outputs(NamedTuple):
    """What a network gives for one step, in normalised units."""

    increment: Tensor | None        # (n_joints, 2) displacement increment of every joint; the black box
    support_force: Tensor | None    # (n_bearing_nodes,) one scalar per support edge; the hybrid
    damping: Tensor                 # (n_graphs, 2) estimate of the actual alpha and beta


def rayleigh(damping: Tensor, alpha: Tensor, beta: Tensor, norm) -> tuple[Tensor, Tensor]:
    """The Rayleigh pair a model estimates, in SI units, one per bridge: from the two numbers
    ``damping`` (n_graphs, 2) it gives (:attr:`Outputs.damping`) and the pair ``alpha``,
    ``beta`` (n_graphs,) it is given."""
    # The two numbers are the logarithms of the actual alpha and beta over the pair the model is given, in
    # normalised units. So an estimate is never negative.
    ratio = torch.exp(norm.to_physical("damping_log_ratio", damping))
    return alpha * ratio[:, 0], beta * ratio[:, 1]


class Topology(NamedTuple):
    """The two graphs as one: joints first, then bearing nodes; member edges, then support edges."""

    edge_index: Tensor      # (2, n_edges) the node an edge comes from and the node it goes to
    node_graph: Tensor      # (n_nodes,) the graph of every node
    pool: Tensor | None     # (n_nodes,) bool: the nodes the mean of variant B, C or S runs over; None under A
    n_graphs: int


def mlp(sizes: Sequence[int], out_norm: bool = True) -> nn.Sequential:
    """Linear layers of the widths ``sizes`` with a LeakyReLU between them and, with
    ``out_norm``, a LayerNorm at the end."""
    layers: list[nn.Module] = []
    for at in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[at], sizes[at + 1]))
        if at < len(sizes) - 2:
            layers.append(nn.LeakyReLU(NEGATIVE_SLOPE))
    if out_norm:
        layers.append(nn.LayerNorm(sizes[-1]))
    return nn.Sequential(*layers)


def summed(values: Tensor, index: Tensor, size: int) -> Tensor:
    """The rows of ``values`` added up where ``index`` sends them: (size, width)."""
    return torch.zeros(size, values.shape[1], dtype=values.dtype, device=values.device).index_add(0, index, values)


def mean_of(values: Tensor, index: Tensor, size: int) -> Tensor:
    """The mean of the rows of ``values`` that ``index`` sends to each of ``size`` places:
    (size, width), and zero where none arrives."""
    arrived = torch.zeros(size, dtype=values.dtype, device=values.device).index_add(
        0, index, torch.ones(len(index), dtype=values.dtype, device=values.device))
    return summed(values, index, size) / arrived.clamp(min=1.0)[:, None]


def pool_mean(h: Tensor, topology: Topology) -> Tensor:
    """The mean of the node latents ``h`` over the pool of every graph: (n_graphs, width)."""
    return mean_of(h[topology.pool], topology.node_graph[topology.pool], topology.n_graphs)


def pool_of(variant: str, inputs: graphs.Inputs) -> Tensor | None:
    """The nodes the mean of ``variant`` runs over, (n_joints + n_bearing_nodes,) of bool with
    the joints first: under B all of them; under C the support graph, that is the bearing nodes
    and their support nodes; under S the joints that carry a sensor, of which every graph has
    to have one; under A none at all (None)."""
    if variant == "A":
        return None
    n_joints, n_bearings, device = len(inputs.joint), len(inputs.bearing), inputs.joint.device
    if variant == "B":
        return torch.ones(n_joints + n_bearings, dtype=torch.bool, device=device)
    if variant == "S":
        # The joints with a sensor and no bearing node; a graph without one is refused.
        carried = torch.zeros(inputs.globals.shape[0], dtype=torch.long, device=device).index_add(0, inputs.joint_graph, inputs.sensor.long())
        if bool((carried == 0).any()):
            raise ValueError(f"variant S pools over the joints that carry a sensor, and {int((carried == 0).sum())} of the "
                             f"{len(carried)} graphs have none")
        return torch.cat([inputs.sensor, torch.zeros(n_bearings, dtype=torch.bool, device=device)])
    on_supports = torch.zeros(n_joints, dtype=torch.bool, device=device).index_fill(0, inputs.support_node, True)
    return torch.cat([on_supports, torch.ones(n_bearings, dtype=torch.bool, device=device)])


# =========================================================================== #
#  gn_block: the block of Battaglia et al. and of Duthé's tutorial
# =========================================================================== #
class EdgeModel(nn.Module):
    """An edge from its two nodes, itself and the global of its graph, with a residual."""

    def __init__(self, width: int, with_global: bool):
        super().__init__()
        self.mlp = mlp([(4 if with_global else 3) * width, width, width])

    def forward(self, sender: Tensor, receiver: Tensor, e: Tensor, g: Tensor | None) -> Tensor:
        return e + self.mlp(torch.cat([sender, receiver, e, *([] if g is None else [g])], dim=-1))


class NodeModel(nn.Module):
    """A node from itself, the sum of the edges that arrive and the global of its graph, with a residual."""

    def __init__(self, width: int, with_global: bool):
        super().__init__()
        self.mlp = mlp([(3 if with_global else 2) * width, width, width])

    def forward(self, h: Tensor, arrived: Tensor, g: Tensor | None) -> Tensor:
        return h + self.mlp(torch.cat([h, arrived, *([] if g is None else [g])], dim=-1))


class GlobalModel(nn.Module):
    """The global of a graph from itself and the mean of its pool, with a residual."""

    def __init__(self, width: int):
        super().__init__()
        self.mlp = mlp([2 * width, width, width])

    def forward(self, g: Tensor, mean: Tensor) -> Tensor:
        return g + self.mlp(torch.cat([g, mean], dim=-1))


class GNBlock(nn.Module):
    """Edges, then nodes, then the global. The three updates are models of their own, the
    global is optional, and it is updated from the pool of the variant, or not at all under
    variant A."""

    def __init__(self, width: int, with_global: bool, with_pool: bool):
        super().__init__()
        if with_pool and not with_global:
            raise ValueError("a global that is updated from a pool has to exist")
        self.edge_model = EdgeModel(width, with_global)
        self.node_model = NodeModel(width, with_global)
        # Under variant A the global is a static input and is not updated.
        self.global_model = GlobalModel(width) if with_pool else None

    def forward(self, h: Tensor, e: Tensor, g: Tensor | None, topology: Topology):
        sender, receiver = topology.edge_index
        e = self.edge_model(h[sender], h[receiver], e, None if g is None else g[topology.node_graph[sender]])
        h = self.node_model(h, summed(e, receiver, len(h)), None if g is None else g[topology.node_graph])
        if self.global_model is not None:
            g = self.global_model(g, pool_mean(h, topology))
        return h, e, g


# =========================================================================== #
#  The builders without a global pathway
# =========================================================================== #
class PoolModel(nn.Module):
    """Variants B, C and S for a builder without a global: every node from itself and the mean
    of the pool of its graph, with a residual."""

    def __init__(self, width: int):
        super().__init__()
        self.mlp = mlp([2 * width, width, width])

    def forward(self, h: Tensor, mean_of_graph: Tensor) -> Tensor:
        return h + self.mlp(torch.cat([h, mean_of_graph], dim=-1))


class MessageModel(nn.Module):
    """The message of ``mpnn_v0``: from the receiver, the sender and the edge between them."""

    def __init__(self, width: int):
        super().__init__()
        self.mlp = mlp([3 * width, width, width], out_norm=False)

    def forward(self, receiver: Tensor, sender: Tensor, e: Tensor) -> Tensor:
        return self.mlp(torch.cat([receiver, sender, e], dim=-1))


class UpdateModel(nn.Module):
    """The update of ``mpnn_v0``: from a node and the sum of the messages that reach it."""

    def __init__(self, width: int):
        super().__init__()
        self.mlp = mlp([2 * width, width, width], out_norm=False)

    def forward(self, h: Tensor, arrived: Tensor) -> Tensor:
        return self.mlp(torch.cat([h, arrived], dim=-1))


class _Local(nn.Module):
    """What the three builders without a global share: after their own step, the pool of the variant."""

    def __init__(self, width: int, with_pool: bool):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.pool_model = PoolModel(width) if with_pool else None

    def _pooled(self, h: Tensor, topology: Topology) -> Tensor:
        return h if self.pool_model is None else self.pool_model(h, pool_mean(h, topology)[topology.node_graph])


class MPNNBlock(_Local):
    """``mpnn_v0``, with its message and its update as models of their own. The edges are read
    and not updated."""

    def __init__(self, width: int, with_pool: bool):
        super().__init__(width, with_pool)
        self.edge_model = MessageModel(width)
        self.node_model = UpdateModel(width)

    def forward(self, h: Tensor, e: Tensor, g: Tensor | None, topology: Topology):
        sender, receiver = topology.edge_index
        arrived = summed(self.edge_model(h[receiver], h[sender], e), receiver, len(h))
        h = self.norm(h + self.node_model(h, arrived))
        return self._pooled(h, topology), e, g


class GINBlock(_Local):
    """``gin``: PyG's ``GINEConv`` (the sum of ReLU(sender + edge), then an MLP), with a residual
    and a LayerNorm. The edges are read and not updated."""

    def __init__(self, width: int, with_pool: bool):
        super().__init__(width, with_pool)
        self.edge_model = None
        self.node_model = GINEConv(nn=mlp([width, width, width]), edge_dim=width, train_eps=True)

    def forward(self, h: Tensor, e: Tensor, g: Tensor | None, topology: Topology):
        h = self.norm(h + self.node_model(h, topology.edge_index, e))
        return self._pooled(h, topology), e, g


class GCNBlock(_Local):
    """``gcn``: PyG's ``GCNConv``, with a residual and a LayerNorm. It normalises by degree and
    takes no edge feature: the negative control."""

    def __init__(self, width: int, with_pool: bool):
        super().__init__(width, with_pool)
        self.edge_model = None
        self.node_model = GCNConv(width, width)

    def forward(self, h: Tensor, e: Tensor | None, g: Tensor | None, topology: Topology):
        h = self.norm(h + self.node_model(h, topology.edge_index))
        return self._pooled(h, topology), e, g


class Builder(NamedTuple):
    """What tells the builders apart."""

    block: type[nn.Module]      # one block of it
    global_pathway: bool        # its blocks read and write a global; without one the globals are put onto every node
    reads_edges: bool           # it takes an edge feature. `gcn` does not, so it cannot give a scalar per support edge


#: The four builders, by the name the config gives them.
BUILDERS = {"mpnn_v0": Builder(MPNNBlock, global_pathway=False, reads_edges=True),
            "gn_block": Builder(GNBlock, global_pathway=True, reads_edges=True),
            "gin": Builder(GINBlock, global_pathway=False, reads_edges=True),
            "gcn": Builder(GCNBlock, global_pathway=False, reads_edges=False)}


def builders_of(rung: str) -> tuple[str, ...]:
    """The builders a rung may use: the hybrid's network gives a scalar per support
    edge, so it needs a builder that reads the edges; the black box may use every one."""
    return tuple(name for name, traits in BUILDERS.items() if traits.reads_edges or rung == "black_box")


# =========================================================================== #
#  Encode, process, decode
# =========================================================================== #
class EncodeProcessDecode(nn.Module):
    """A network for the inputs of the widths ``widths`` (per part of
    :attr:`vsgnn.graphs.Features.columns`): the black box (``rung`` "black_box") or the network
    of the hybrid ("full_physics"), with ``layers`` blocks of the ``builder`` in latent width
    ``width``, and the pool of ``variant``."""

    def __init__(self, widths: Mapping[str, int], rung: str, builder: str, variant: str, layers: int, width: int):
        super().__init__()
        if rung == "reduced_physics":
            raise NotImplementedError("the reduced-physics rung is not implemented: it has no network")
        for name, value, known in (("rung", rung, RUNGS), ("builder", builder, BUILDERS), ("variant", variant, VARIANTS)):
            if value not in known:
                raise ValueError(f"{name} = {value!r}; expected one of {', '.join(known)}")
        if builder not in builders_of(rung):
            raise ValueError(f"{builder} is the negative control of the black box only: the hybrid's network gives "
                             f"a scalar per support edge, and {builder} neither reads nor writes an edge")
        self.rung, self.builder, self.variant = rung, builder, variant
        traits, with_pool, n_globals = BUILDERS[builder], variant != "A", widths["globals"]
        # The builders without a global pathway are given the globals on every node
        # before encoding; an encoder per kind of node and edge, into one latent space.
        self._on_nodes = 0 if traits.global_pathway else n_globals
        self._with_global = traits.global_pathway and (n_globals > 0 or with_pool)
        self.joint_encoder = mlp([widths["joint"] + self._on_nodes, width, width])
        self.bearing_encoder = mlp([widths["bearing"] + self._on_nodes, width, width])
        self.member_encoder = mlp([widths["member"], width, width]) if traits.reads_edges else None
        self.support_encoder = mlp([widths["support"], width, width]) if traits.reads_edges else None
        self.global_encoder = mlp([n_globals, width, width]) if traits.global_pathway and n_globals > 0 else None
        self.blocks = nn.ModuleList([traits.block(width, self._with_global, with_pool) if traits.global_pathway
                                     else traits.block(width, with_pool) for _ in range(layers)])
        # The decoders of the outputs (see the module docstring).
        self.increment_decoder = mlp([width, width, 2], out_norm=False) if rung == "black_box" else None
        self.support_decoder = mlp([3 * width, width, 1], out_norm=False) if rung == "full_physics" else None
        self.damping_decoder = mlp([width, width, 2], out_norm=False)

    def forward(self, inputs: graphs.Inputs) -> Outputs:
        n_joints, n_bearings, n_graphs = len(inputs.joint), len(inputs.bearing), inputs.globals.shape[0]
        bearing_node = n_joints + torch.arange(n_bearings, device=inputs.joint.device)
        topology = Topology(edge_index=torch.cat([inputs.member_index, torch.stack([bearing_node, inputs.support_node])], dim=1),
                            node_graph=torch.cat([inputs.joint_graph, inputs.bearing_graph]), pool=pool_of(self.variant, inputs),
                            n_graphs=n_graphs)

        # --- encode
        joint, bearing = inputs.joint, inputs.bearing
        if self._on_nodes:
            joint = torch.cat([joint, inputs.globals[inputs.joint_graph]], dim=1)
            bearing = torch.cat([bearing, inputs.globals[inputs.bearing_graph]], dim=1)
        h = torch.cat([self.joint_encoder(joint), self.bearing_encoder(bearing)])
        e = None if self.member_encoder is None else torch.cat([self.member_encoder(inputs.member), self.support_encoder(inputs.support)])
        g = None
        if self.global_encoder is not None:
            g = self.global_encoder(inputs.globals)
        elif self._with_global:                                 # no global input, but a global that the pools fill
            g = torch.zeros(n_graphs, h.shape[1], dtype=h.dtype, device=h.device)

        # --- process
        for block in self.blocks:
            h, e, g = block(h, e, g, topology)

        # --- decode
        of_joints = h[:n_joints]
        damping = self.damping_decoder(mean_of(of_joints, inputs.joint_graph, n_graphs))
        increment = None if self.increment_decoder is None else self.increment_decoder(of_joints)
        support_force = None
        if self.support_decoder is not None:
            n_member_edges = inputs.member_index.shape[1]
            support_force = self.support_decoder(torch.cat([h[n_joints:], of_joints[inputs.support_node], e[n_member_edges:]], dim=1))[:, 0]
        return Outputs(increment=increment, support_force=support_force, damping=damping)


def build(cfg, columns: Mapping[str, Sequence[str]]) -> EncodeProcessDecode:
    """The network of the config ``cfg`` (``model.rung``, ``builder``, ``mp_variant``, ``layers``
    and ``width``) for inputs with the columns ``columns`` (:attr:`vsgnn.graphs.Features.columns`)."""
    model = cfg.model
    return EncodeProcessDecode({kind: len(names) for kind, names in columns.items()}, rung=model.rung, builder=model.builder,
                               variant=model.mp_variant, layers=model.layers, width=model.width)
