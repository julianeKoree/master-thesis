"""Sensor layouts: which nodes of a bridge carry an accelerometer.

    nodes = sensors.sensor_nodes(bridge, cfg.sensors)       # sorted node indices
    nodes = sensors.sensor_nodes(bridge, cfg.sensors, run)  # of one run of the data set, where every run has its own
    gaps = sensors.stretches(bridge, nodes)                 # [m] the stretches without a sensor
    limit = sensors.max_gap(bridge, cfg.sensors.n)          # [m] what none of them may exceed

A layout is a mask over stored data: nothing is simulated again when it changes. It is drawn
from the stream ``sensor_layout`` under the bridge's name and ``sensors.layout_seed``, and never
puts a sensor on a support node. With ``sensors.draw: fixed``, the baseline, it is the same
for every variant, mode and run of a geometry. With ``per_run`` it is drawn anew for every run
of the data set, under the name of the run's file as well: the windows of a run share it.

**even** (the baseline). Every span gets sensors in proportion to its length. In a span
with k sensors they sit at the centres of k equal parts, on the nearest joints, alternating
between the bottom and the top chord along the bridge. Each is then moved by up to
``sensors.jitter_panels`` panels at random, and a draw is kept only if no stretch of the bridge
without a sensor is longer than :func:`max_gap`. No rule puts a sensor beside a bearing.

**zones**. A zone is one chord of one span; sensors are dealt out over the zones in
turn and sit at random nodes of their zone.
"""

from __future__ import annotations

import logging

import numpy as np

from vsgnn import seeds

_LOG = logging.getLogger(__name__)

#: How many draws of the jitter are tried before the even layout is returned as it is.
MAX_DRAWS = 2000

#: The values of `sensors.draw`: one layout per bridge, or one per run of the data set. They are also the two
#: sensor sets on which the runs that compare sensor layouts are scored (package 2).
DRAWS = ("fixed", "per_run")


# =========================================================================== #
#  What a layout is measured by
# =========================================================================== #
def _spans(bridge) -> list[tuple[float, float]]:
    """Every span of ``bridge`` as the positions of its two supports [m], from the left."""
    at = sorted(float(bridge.nodes[support.node, 0]) for support in bridge.supports)
    return list(zip(at, at[1:]))


def _panel(bridge) -> float:
    """The panel length of ``bridge`` [m]: the smallest distance between two joints of a chord."""
    return float(np.diff(np.unique(np.round(bridge.nodes[:, 0], 9))).min())


def _per_span(bridge, n: int) -> list[int]:
    """How many of ``n`` sensors each span gets: by its length, the leftover ones to the largest
    remainders (the longer span first, then the left one), and no span without a sensor."""
    lengths = np.array([last - first for first, last in _spans(bridge)])
    if n < len(lengths):
        raise ValueError(f"{bridge.name} has {len(lengths)} spans and needs at least {len(lengths)} sensors, one per span; "
                         f"{n} were asked for")
    shares = n * lengths / lengths.sum()
    counts = np.floor(shares + 1e-9).astype(int)
    by_remainder = sorted(range(len(lengths)), key=lambda span: (-round(shares[span] - counts[span], 9), -lengths[span], span))
    for span in by_remainder[: n - int(counts.sum())]:
        counts[span] += 1
    while (counts == 0).any():
        counts[int(np.argmax(counts))] -= 1
        counts[int(np.argmin(counts))] += 1
    return counts.tolist()


def stretches(bridge, nodes) -> list[float]:
    """Every stretch of ``bridge`` without a sensor [m], from the left: from its left end to the
    first of the sensors ``nodes``, between neighbours, and from the last to its right end."""
    spans = _spans(bridge)
    at = sorted({round(float(bridge.nodes[node, 0]), 9) for node in nodes})
    return np.diff([spans[0][0], *at, spans[-1][1]]).tolist()


def max_gap(bridge, n: int) -> float:
    """The longest stretch without a sensor that the layout `even` allows for ``n`` sensors on
    ``bridge`` [m]: the largest even spacing of a span plus one panel."""
    # The limit scales with the number of sensors. A fixed length would not do: a quarter of the longest
    # span (13.1 m) cannot be kept on the 3-span with 8 sensors, which are 14.4 m apart on average.
    return max((last - first) / count for (first, last), count in zip(_spans(bridge), _per_span(bridge, n))) + _panel(bridge)


# =========================================================================== #
#  The layouts
# =========================================================================== #
def _joints(bridge) -> dict[str, dict[int, int]]:
    """Per chord, the node at every joint that may carry a sensor: panels from the left end -> node."""
    supports = {support.node for support in bridge.supports}
    panel, left = _panel(bridge), _spans(bridge)[0][0]
    found: dict[str, dict[int, int]] = {"bottom": {}, "top": {}}
    for node in range(bridge.n_nodes):
        if node not in supports:
            found[str(bridge.chord[node])][int(round((float(bridge.nodes[node, 0]) - left) / panel))] = node
    return found


def _of_run(run: str | None) -> tuple:
    """What a run adds to the key of the stream its layout is drawn from: nothing where no run is named."""
    return () if run is None else ("run", run)


def _even(bridge, n: int, jitter: int, layout_seed: int, run: str | None = None) -> np.ndarray:
    panel, left = _panel(bridge), _spans(bridge)[0][0]
    joints = _joints(bridge)
    free = sum(len(of_chord) for of_chord in joints.values())
    if n > free:
        raise ValueError(f"{n} sensors asked for on {bridge.name}, which has {free} nodes that may carry one")
    rng = seeds.rng("sensor_layout", bridge.name, layout_seed, "even", *_of_run(run))
    chords = ("bottom", "top") if rng.integers(2) == 0 else ("top", "bottom")
    # Where the sensors of every span would sit, and the middle of that span, in panels from the left end.
    centres = [((first - left + (k + 0.5) * (last - first) / count) / panel, (first + last - 2 * left) / (2 * panel))
               for (first, last), count in zip(_spans(bridge), _per_span(bridge, n)) for k in range(count)]

    def nearest(chord: str, place: float, middle: float, taken: set[int]) -> int:
        """The free joint of ``chord`` nearest to ``place``; of two alike, the one nearer to the
        middle of the span, so that a symmetric bridge gets a symmetric layout."""
        return min((joint for joint in joints[chord] if joints[chord][joint] not in taken),
                   key=lambda joint: (round(abs(joint - place), 6), round(abs(joint - middle), 6), joint))

    even_places, taken = [], set()
    for k, (centre, middle) in enumerate(centres):
        # The chords take turns. With nearly as many sensors as joints one chord fills up first:
        # the sensor then goes to the other one.
        chord = next(chord for chord in (chords[k % 2], chords[(k + 1) % 2]) if set(joints[chord].values()) - taken)
        joint = nearest(chord, centre, middle, taken)
        even_places.append((chord, joint))
        taken.add(joints[chord][joint])
    limit = max_gap(bridge, n) + 1e-9

    def nodes_of(moves) -> list[int] | None:
        nodes = [joints[chord].get(joint + int(move)) for (chord, joint), move in zip(even_places, moves)]
        if None in nodes or len(set(nodes)) < len(nodes) or max(stretches(bridge, nodes)) > limit:
            return None
        return nodes

    for _ in range(MAX_DRAWS if jitter else 0):
        nodes = nodes_of(rng.integers(-jitter, jitter + 1, size=n))
        if nodes is not None:
            return np.array(sorted(nodes), dtype=int)
    # If no draw keeps the limit, the layout stays as evenly spread as it is, and says so.
    nodes = nodes_of(np.zeros(n, dtype=int))
    if nodes is None:
        raise ValueError(f"{n} sensors cannot be spread evenly on {bridge.name} without a stretch longer than "
                         f"{limit:.1f} m or two on one node")
    if jitter:
        _LOG.warning("%s, %d sensors, layout seed %d: none of %d draws of the jitter kept every stretch within %.2f m; "
                     "the layout is left without jitter", bridge.name, n, layout_seed, MAX_DRAWS, limit)
    return np.array(sorted(nodes), dtype=int)


def zones(bridge) -> dict[tuple[int, str], list[int]]:
    """The zones of ``bridge``: one chord of one span each, with its nodes that may
    carry a sensor. A support node is in no zone."""
    supports = {support.node for support in bridge.supports}
    found: dict[tuple[int, str], list[int]] = {}
    for node in range(bridge.n_nodes):
        if node not in supports:
            found.setdefault((int(bridge.span[node]), str(bridge.chord[node])), []).append(node)
    return dict(sorted(found.items()))


def _by_zone(bridge, sensors_cfg, run: str | None = None) -> np.ndarray:
    # The layout `zones`: sensors sit at random within their zone; the order of the zones decides
    # which zones get the extra ones.
    rng = seeds.rng("sensor_layout", bridge.name, sensors_cfg.layout_seed, *_of_run(run))
    free = {zone: [int(node) for node in rng.permutation(nodes)] for zone, nodes in zones(bridge).items()}
    order = [list(free)[k] for k in rng.permutation(len(free))]
    if sensors_cfg.n is None:
        smallest = min(len(nodes) for nodes in free.values())
        if sensors_cfg.per_zone > smallest:
            raise ValueError(f"{sensors_cfg.per_zone} sensors per zone asked for on {bridge.name}, whose smallest zone "
                             f"has {smallest} nodes that may carry one")
        return np.array(sorted(node for nodes in free.values() for node in nodes[-sensors_cfg.per_zone:]), dtype=int)
    if sensors_cfg.n > sum(len(nodes) for nodes in free.values()):
        raise ValueError(f"{sensors_cfg.n} sensors asked for on {bridge.name}, which has "
                         f"{sum(len(nodes) for nodes in free.values())} nodes that may carry one")
    chosen: list[int] = []
    for _ in range(sensors_cfg.n):                  # a turn round the zones places at least one: enough turns
        for zone in order:
            if free[zone] and len(chosen) < sensors_cfg.n:
                chosen.append(free[zone].pop())
    return np.array(sorted(chosen), dtype=int)


def sensor_nodes(bridge, sensors_cfg, run: str | None = None) -> np.ndarray:
    """The nodes of ``bridge`` that carry a sensor, sorted, by the
    layout ``sensors.layout``. A support node never carries one. ``run`` names a run of the
    data set by its file: with ``sensors.draw: per_run`` the layout is the draw of that run.
    With `fixed`, or where no run is named, it is the one layout of the bridge."""
    # The draw of a run is keyed by the file of the run, beside the bridge and the layout seed.
    run = run if sensors_cfg.draw == "per_run" else None
    if sensors_cfg.layout == "even":
        return _even(bridge, sensors_cfg.n, sensors_cfg.jitter_panels, sensors_cfg.layout_seed, run)
    return _by_zone(bridge, sensors_cfg, run)
