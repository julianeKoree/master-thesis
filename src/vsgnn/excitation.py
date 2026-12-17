"""Synthetic ground motion from the training records.

    made = excitation.synthetic(record, cfg.excitation, version=3, event=0)   # a new Record, at 5 ms
    motion = records.ground_motion(made, cfg)                                 # intensity rule, model step
    run = excitation.strung_run(record, cfg, version=3)                       # events strung to 180 s
    run = excitation.recorded_run(record, cfg)                                # the record itself, as one event

A synthetic version of a record keeps what a bridge is sensitive to and replaces the rest:

1. **Fourier amplitudes kept, phases drawn anew** (:func:`phase_randomised`). The result has the
   parent's amplitude spectrum exactly and is a new waveform, but it is as strong at its end as
   in its middle.
2. **The parent's smoothed envelope** (:func:`envelope`) puts the build-up, the strong phase and
   the decay back. ``excitation.envelope`` says how: ``imposed``, the baseline, or ``multiplied``
   on top.
3. **A taper at both ends, and the energy renormalised** to the parent's.

Horizontal and vertical component are treated separately, each with its own random stream. A
synthetic is made from the record as stored, at 5 ms, and compared with its parent there.
It is a :class:`vsgnn.records.Record` that knows its parent, and :func:`vsgnn.records.ground_motion`
brings it to the model step and scales it by the intensity rule as it does for a real record. One
thing differs: the two components get their phases separately, so the ratio of their peaks is a
matter of chance, and the vertical is therefore scaled to the vertical peak of the parent.

Known limit: one envelope serves all frequencies, so a synthetic has no drift of its
frequency content over time. The check of the spectrum is therefore read on band averages.

Training runs are long (:func:`strung_run`): several events of one record, each a synthetic
of its own, strung to ``excitation.run_s`` with rest between them.

The measures that hold a synthetic against its parent are in :mod:`vsgnn.verify`.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Iterator
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

from vsgnn import filtered_noise, records, seeds


# =========================================================================== #
#  A synthetic version of a record
# =========================================================================== #
def synthetic(record: records.Record, settings, version: int, event: int) -> records.Record:
    """Event ``event`` of the synthetic version ``version`` of the training record ``record``:
    a new record on the parent's time axis, not yet scaled. ``settings`` is the ``excitation``
    group of a config.

    Each component gets new phases from its own stream, the parent's smoothed envelope, a taper
    at both ends and the parent's energy. The same record, version and event give the same
    synthetic. A validation or a test record is refused: synthetics come from training records
    only.

    With ``generator: filtered_noise`` an alternative generator makes the motion instead
    (:mod:`vsgnn.filtered_noise`, fitted noise under an envelope; for comparison only). It gets the same streams and the same taper.
    """
    if record.role != "train":
        raise ValueError(f"{record.name!r} is a {record.role} record, not a training record: "
                         "synthetics are made from training records only")
    taper = _taper(len(record.horizontal), int(round(settings.taper_s / record.dt)))
    made = {}
    for component, parent in record.components.items():
        rng = seeds.rng("record_synthesis", record.name, version, event, component)
        if settings.generator == "filtered_noise":
            fit_rng = seeds.rng("record_synthesis", record.name, "filtered noise fit", component)
            made[component] = taper * filtered_noise.synthetic_component(parent, record.dt, record.native_dt, fit_rng, rng)
        else:
            made[component] = _shaped_like(parent, record.dt, settings, taper, rng)
    return dataclasses.replace(record, realisation=(version, event), parent=record, **made)


def _shaped_like(parent: np.ndarray, dt: float, settings, taper: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """One component by phase randomisation: the parent's Fourier amplitudes under new phases,
    with the parent's smoothed envelope, tapered at both ends, at the parent's energy."""
    surrogate = phase_randomised(parent, rng)
    shaped = taper * surrogate * envelope(parent, dt, settings.envelope_window_s)
    if settings.envelope == "imposed":
        # The surrogate has an envelope of its own, flat on average but not in any one draw;
        # dividing by it first leaves the synthetic with the parent's envelope, not the product
        # of the two.
        shaped = shaped / envelope(surrogate, dt, settings.envelope_window_s)
    return shaped * np.sqrt(np.sum(parent**2) / np.sum(shaped**2))


def _taper(n: int, n_ramp: int) -> np.ndarray:
    """Weights that rise from 0 to 1 over the first ``n_ramp`` samples along half a cosine and
    fall back to 0 over the last ones."""
    weights = np.ones(n)
    ramp = 0.5 * (1.0 - np.cos(np.pi * np.arange(n_ramp) / max(n_ramp, 1)))
    weights[:n_ramp] = ramp
    weights[n - n_ramp:] = ramp[::-1]
    return weights


# =========================================================================== #
#  Events strung into a long run
# =========================================================================== #
class StrungEvent(NamedTuple):
    """One event of a strung run: where it sits and how it was scaled."""

    first: int                         # its first sample in the run
    stop: int                          # the sample after its last
    motion: records.GroundMotion       # the event on its own, scaled by the intensity rule, at the model step


@dataclass(frozen=True, eq=False)
class StrungRun:
    """What excites one run: the events of one record, in one ground motion. Either synthetic
    events of one version, strung with rest between them (:func:`strung_run`), or the record as
    recorded, which is its one event (:func:`recorded_run`)."""

    record: str                        # the record every event comes from
    version: int | None                # the synthetic version; None for the record as recorded
    dt: float                          # [s] the model step
    ground: np.ndarray                 # (n_steps, 2) [m/s^2] horizontal, vertical
    events: tuple[StrungEvent, ...]    # from the first to the last

    @property
    def at_rest(self) -> np.ndarray:
        """(n_steps,) True where the run lies outside its events."""
        quiet = np.ones(len(self.ground), dtype=bool)
        for event in self.events:
            quiet[event.first:event.stop] = False
        return quiet


def _strung_samples(cfg) -> int:
    """Samples of ``excitation.run_s`` at the model step: sample 0 at t = 0, the last at t = run_s."""
    return int(round(cfg.excitation.run_s / cfg.time.model_dt)) + 1


def _tail_samples(cfg) -> int:
    return int(round(cfg.data.tail_s / cfg.time.model_dt))


def run_samples(record: records.Record, cfg, version: int | None) -> int:
    """How many samples the run of ``record`` has at the model step, without making it: the
    record as recorded (``version`` None, :func:`recorded_run`) or one of its strung runs
    (:func:`strung_run`), each with its tail of rest."""
    own = (records.samples_at(len(record.horizontal), record.dt, cfg.time.model_dt) if version is None
           else _strung_samples(cfg))
    return own + _tail_samples(cfg)


def strung_run(record: records.Record, cfg, version: int) -> StrungRun:
    """Version ``version`` of the long training run of ``record``: synthetic events 0, 1, 2, ...
    of that version, each scaled by the intensity rule, at the model step, strung to exactly
    ``excitation.run_s`` (sample 0 at t = 0, the last at t = run_s), and followed by
    ``data.tail_s`` of rest.

    As many whole events as fit when each is followed by at least ``excitation.min_gap_s`` of
    rest. The rest that is then left over is shared out at random between the time before the
    first event and the gaps, so that every version has its events at other times. The same
    record and version give the same run. A validation or a test record is refused.
    """
    dt = cfg.time.model_dt
    n_run = _strung_samples(cfg)
    min_gap = int(np.ceil(cfg.excitation.min_gap_s / dt - 1e-9))       # whole steps, never short of the rest asked for

    def scaled(event: int) -> records.GroundMotion:
        # Every event is scaled on its own: its horizontal peak to the level of the intensity
        # rule, its vertical peak to the record's.
        return records.at_intensity(synthetic(record, cfg.excitation, version, event), cfg)

    first_motion = scaled(0)
    n_event = len(first_motion.ground)
    n_events = n_run // (n_event + min_gap)
    if n_events < 1:
        raise ValueError(f"an event of {record.name!r} lasts {(n_event - 1) * dt:.2f} s and does not fit into "
                         f"a run of {cfg.excitation.run_s:g} s with {cfg.excitation.min_gap_s:g} s of rest after it")
    motions = [first_motion] + [scaled(event) for event in range(1, n_events)]

    # The rest beyond the shortest gaps is shared out between the time before
    # the first event and the gap after each event, in random proportions of the version's own.
    spare = n_run - n_events * (n_event + min_gap)
    shares = seeds.rng("record_synthesis", record.name, version, "gaps").dirichlet(np.ones(n_events + 1))
    extra = np.floor(shares * spare).astype(int)       # whole samples; the last gap also takes the rounding

    ground = np.zeros((n_run + _tail_samples(cfg), 2))
    events, first = [], int(extra[0])
    for motion, gap in zip(motions, min_gap + extra[1:]):
        ground[first:first + n_event] = motion.ground
        events.append(StrungEvent(first, first + n_event, motion))
        first += n_event + int(gap)
    return StrungRun(record=record.name, version=version, dt=float(dt), ground=ground, events=tuple(events))


def recorded_run(record: records.Record, cfg) -> StrungRun:
    """``record`` as recorded, scaled by the intensity rule, at the model step, as a run of one
    event, followed by ``data.tail_s`` of rest."""
    motion = records.at_intensity(record, cfg)
    ground = records.ground_motion(record, cfg).ground
    return StrungRun(record=record.name, version=None, dt=motion.dt, ground=ground,
                     events=(StrungEvent(0, len(motion.ground), motion),))


def strung_runs(record: records.Record, cfg) -> Iterator[StrungRun]:
    """Every version of the long training run of ``record``: ``excitation.versions_per_record``
    of them, numbered from 0."""
    for version in range(cfg.excitation.versions_per_record):
        yield strung_run(record, cfg, version)


# =========================================================================== #
#  Steps 1 and 2 of the generator: new phases, and the envelope
# =========================================================================== #
def phase_randomised(series: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """``series`` with every Fourier amplitude kept and every phase drawn anew, uniform on the
    circle. The mean and, for an even number of samples, the Nyquist bin are left as they are:
    both have to stay real for the result to be real."""
    spectrum = np.fft.rfft(series)
    randomised = np.abs(spectrum) * np.exp(1j * rng.uniform(0.0, 2.0 * np.pi, len(spectrum)))
    randomised[0] = spectrum[0]
    if len(series) % 2 == 0:
        randomised[-1] = spectrum[-1]
    return np.fft.irfft(randomised, len(series))


def envelope(series: np.ndarray, dt: float, window_s: float) -> np.ndarray:
    """Smoothed envelope of ``series``: its root mean square over a window of ``window_s``
    seconds centred on each sample. At the two ends the series is mirrored."""
    n_window = max(1, int(round(window_s / dt))) | 1          # odd, so that the window is centred
    half = n_window // 2
    squares = np.pad(np.square(series, dtype=float), half, mode="reflect")
    return np.sqrt(np.convolve(squares, np.full(n_window, 1.0 / n_window), mode="valid"))
