"""The contact log of a run: when each bearing lifts off, lands again and pounds.

Read off the state history of the support edges (:data:`vsgnn.bearings.OPEN`, ``CLOSED``,
``LIFTED``). Three kinds of episode:

- ``uplift``: a vertical elastomer bearing is lifted off. Its peak is the largest lift [m].
- ``touchdown``: the contact of an elastomer between two uplifts, a landing that bounced. Its
  peak is the largest force [N]. Resting on the bearing before the first uplift and after the
  last one is not a contact with a duration, so it is not logged.
- ``pounding``: an abutment stop is closed. Its peak is the largest force [N].

The step rule (enough model steps per hard landing, ``time.min_steps_per_contact``) is
checked on complete episodes: :func:`summary` reports the steps of the complete ``touchdown`` and
``pounding`` episodes, and :func:`contact_steps` gives those of the hard ones.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from vsgnn.bearings import CLOSED, LIFTED

#: A contact counts as hard if its peak force is above this share of F_ref. Grazing contacts of
#: a few steps and almost no force fall below it, and so does a bearing that just rests between
#: two uplifts. The step rule is checked on the hard landings (:mod:`vsgnn.survey`).
HARD_PEAK_SHARE = 0.5


@dataclass(frozen=True)
class Episode:
    """One uplift, touchdown or pounding of one support edge."""

    edge: int          # index of the support edge
    kind: str          # "uplift" | "touchdown" | "pounding"
    start: int         # first step of the episode
    steps: int         # number of steps it lasts
    peak: float        # largest lift [m] of an uplift, largest force [N] of a contact
    complete: bool     # False if the run ended before the episode did: its duration is unknown


def stretches(mask: np.ndarray) -> list[tuple[int, int]]:
    """``(start, length)`` of every unbroken stretch of True in a boolean history."""
    padded = np.concatenate([[False], mask, [False]]).astype(np.int8)
    change = np.diff(padded)
    starts, ends = np.flatnonzero(change == 1), np.flatnonzero(change == -1)
    return [(int(start), int(end - start)) for start, end in zip(starts, ends)]


def episodes(kinds, state: np.ndarray, closing: np.ndarray, force: np.ndarray) -> list[Episode]:
    """The episodes of a run, edge by edge and in time order within an edge.

    ``kinds`` is the kind of every support edge ("elastomer", "stop", ...); ``state``, ``closing``
    and ``force`` are the histories of a run, each (n_steps, n_edges).
    """
    n_steps = len(state)
    log = []
    for edge, kind in enumerate(kinds):
        if kind == "stop":
            for start, steps in stretches(state[:, edge] == CLOSED):
                log.append(Episode(edge, "pounding", start, steps,
                                   peak=float(force[start:start + steps, edge].max()),
                                   complete=start + steps < n_steps))
        elif kind == "elastomer":
            lifted = state[:, edge] == LIFTED
            found = [Episode(edge, "uplift", start, steps,
                             peak=float(-closing[start:start + steps, edge].min()),
                             complete=start + steps < n_steps)
                     for start, steps in stretches(lifted)]
            found += [Episode(edge, "touchdown", start, steps,
                              peak=float(force[start:start + steps, edge].max()), complete=True)
                      for start, steps in stretches(~lifted)
                      if start > 0 and start + steps < n_steps]      # an uplift on both sides
            log += sorted(found, key=lambda episode: episode.start)
    return log


def contact_steps(log, kind: str, min_peak: float = 0.0) -> np.ndarray:
    """Durations [steps] of the complete episodes of ``kind`` ("touchdown" or "pounding") whose
    peak force is at least ``min_peak`` [N]: what the step rule is checked on. A grazing
    contact of a few steps and almost no force is left out by asking for a peak."""
    return np.array([episode.steps for episode in log
                     if episode.kind == kind and episode.complete and episode.peak >= min_peak], dtype=int)


def active(kinds, state: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per step of the state history ``state``: whether at least one elastomer bearing is lifted,
    and whether at least one stop is closed: active uplift and active pounding."""
    kinds = np.asarray(kinds)
    return (state[:, kinds == "elastomer"] == LIFTED).any(axis=1), (state[:, kinds == "stop"] == CLOSED).any(axis=1)


def summary(log: list[Episode], kinds, state: np.ndarray) -> dict:
    """What a run's contacts amount to: the share of steps with active uplift or pounding, and
    the steps per contact.

    Shares are fractions of all steps of the run on which at least one bearing is lifted
    (``share_uplift``), at least one stop is closed (``share_pounding``), or either
    (``share_contact``). The steps per contact are taken over all complete touchdown and
    pounding episodes, and are None if there is none. "All" includes grazing contacts of a few
    steps with almost no force and a bearing that rests for seconds between two uplifts, so the
    minimum is a lower bound and the median says little; :func:`contact_steps` with a peak gives
    the durations of the hard contacts.
    """
    lifted, pounding = active(kinds, state)

    def count(kind: str) -> int:
        return sum(episode.kind == kind for episode in log)

    lifts = [episode.peak for episode in log if episode.kind == "uplift"]
    durations = [*contact_steps(log, "touchdown").tolist(), *contact_steps(log, "pounding").tolist()]
    return {
        "share_uplift": float(lifted.mean()),
        "share_pounding": float(pounding.mean()),
        "share_contact": float((lifted | pounding).mean()),
        "uplift_events": count("uplift"),
        "touchdown_events": count("touchdown"),
        "pounding_events": count("pounding"),
        "max_lift_m": max(lifts, default=0.0),
        "min_steps_per_contact": min(durations, default=None),
        "median_steps_per_contact": float(np.median(durations)) if durations else None,
    }
