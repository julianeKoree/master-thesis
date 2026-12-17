"""Central registry for every source of randomness.

One master seed; named, independent sub-streams derived from it with
``numpy.random.SeedSequence.spawn``. Nothing anywhere should call ``np.random.seed`` or
``torch.manual_seed`` with an ad-hoc number, and no call site should invent its own seed: ask
for a named stream here instead.

Why this exists: with one shared integer for the sensor layout, the weight initialisation and
the shuffling, an independent *repetition* would also move the *sensor layout*. Separate streams
let a repetition change the weights, the order and the noise and leave the sensor layout where it is.

A stream can be subdivided by a key, ``rng("variants", "2span", 3, "mass")``. Each key names its
own independent sub-stream, so drawing more of one quantity, or changing its range, never moves
the draws of another.

Usage::

    from vsgnn import seeds
    rng = seeds.rng("sensor_layout")                  # numpy Generator
    rng = seeds.rng("variants", "2span", 3, "mass")   # keyed sub-stream
    seeds.seed_torch()                                # torch, from "torch_init"
    seeds.torch_generator("state_noise", "epoch", 3)  # a generator of torch's own, keyed
    meta["seeds"] = seeds.manifest()                  # record it in the run file / run.json
"""

from __future__ import annotations

import hashlib
import json

import numpy as np

# --------------------------------------------------------------------------- #
MASTER_SEED = 42
# --------------------------------------------------------------------------- #

#: Every named stream. Order matters: ``SeedSequence.spawn`` is positional, so APPEND new names at
#: the end, never insert or reorder, or previously generated streams change meaning.
STREAMS = (
    "sensor_layout",     # which nodes carry sensors
    "state_noise",       # noise on the fed-back displacement estimates
    "sensor_noise",      # noise on the measured accelerations (reserved: nothing draws from it)
    "torch_init",        # weight initialisation
    "shuffle",           # shuffling of windows and batches
    "record_synthesis",  # synthetic ground-motion generation
    "variants",          # mass, EA, bearing and substructure factors per variant
    "subset",            # which training windows a subset of a given size holds
    "checks",            # made-up states and renumberings of the checks in vsgnn.verify: never part of a result
)

_ROOT = np.random.SeedSequence(MASTER_SEED)
_CHILDREN = dict(zip(STREAMS, _ROOT.spawn(len(STREAMS))))


def _key_words(key: tuple) -> tuple[int, ...]:
    """A key of integers and strings as four 32-bit words of its SHA-256.

    The key is hashed through its JSON form, which keeps types apart (``1`` and ``"1"`` differ)
    and does not depend on Python's per-process string hashing.
    """
    items = []
    for item in key:
        if isinstance(item, (bool, float)) or not isinstance(item, (int, np.integer, str)):
            raise TypeError(
                f"a seed key is made of integers and strings, got {item!r} ({type(item).__name__})")
        items.append(item if isinstance(item, str) else int(item))
    digest = hashlib.sha256(json.dumps(items, separators=(",", ":")).encode()).digest()
    return tuple(int.from_bytes(digest[i:i + 4], "little") for i in range(0, 16, 4))


def seed_sequence(name: str, *key: int | str) -> np.random.SeedSequence:
    """The :class:`SeedSequence` for one named stream, or for the sub-stream ``key`` of it."""
    try:
        stream = _CHILDREN[name]
    except KeyError:
        raise KeyError(
            f"unknown seed stream {name!r}; known streams: {', '.join(STREAMS)}. "
            "Add it to seeds.STREAMS (at the END of the tuple)."
        ) from None
    if not key:
        return stream
    return np.random.SeedSequence(MASTER_SEED, spawn_key=stream.spawn_key + _key_words(key))


def rng(name: str, *key: int | str) -> np.random.Generator:
    """A fresh ``numpy`` Generator for one named stream, or for the sub-stream ``key`` of it.

    Deterministic: calling this twice with the same arguments gives two generators that produce
    the *same* sequence. Draw everything a consumer needs from one generator rather than
    re-creating it mid-stream.
    """
    return np.random.default_rng(seed_sequence(name, *key))


def entropy(name: str, *key: int | str) -> int:
    """A single reproducible integer for libraries that want a plain seed: of one named stream,
    or of the sub-stream ``key`` of it."""
    return int(seed_sequence(name, *key).generate_state(1, dtype=np.uint32)[0])


def seed_torch(name: str = "torch_init", *key: int | str) -> int:
    """Seed torch from a named stream, or from the sub-stream ``key`` of it. Returns the value used.

    Imported lazily so the data-generation side never needs torch loaded.
    """
    import torch

    value = entropy(name, *key)
    torch.manual_seed(value)
    return value


def torch_generator(name: str, *key: int | str):
    """A generator of torch's own (on the CPU) for one named stream, or for the sub-stream
    ``key`` of it. Torch's global generator is left alone. The same arguments give generators
    that produce the same sequence."""
    import torch

    return torch.Generator().manual_seed(int(seed_sequence(name, *key).generate_state(1, dtype=np.uint64)[0] >> 1))


def manifest() -> dict:
    """What to write into a run file or ``run.json`` so a result is traceable."""
    return {
        "master_seed": MASTER_SEED,
        "streams": {name: entropy(name) for name in STREAMS},
    }
