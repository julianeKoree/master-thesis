"""An alternative generator of synthetic records, selected by ``excitation.generator: filtered_noise``.

The thesis makes its synthetic records by phase randomisation (:mod:`vsgnn.excitation`). This
generator is there for comparison only: it missed El Centro's horizontal
energy between 0.4 and 1.5 s. :func:`synthetic_component` is the one entry point; the fit and the
draw take their random generators from the caller.

What it is: a fitted stochastic model per recorded component, after the structure of Rezaeian
and Der Kiureghian's site-based model. Unit white noise is passed through a one-mass filter whose
natural frequency drifts linearly in time, normalised to unit variance, modulated by a time
envelope, then high-passed so that velocity and displacement return to zero.

    a(t) = HP{ q(t) * x(t) / sigma_x(t) },
    x(t) = sum_{tau <= t} h(t - tau; omega_f(tau), zeta_f) w(tau)
    q(t) = c * { (t/t1)^2  for t < t1;  1  for t1..t2;  exp(-k (t - t2)) after }
    omega_f(tau) = omega_mid + omega_slope * (tau - t_mid)

Everything is fitted and simulated at the record's native time step, then brought to the
record's stored step by linear interpolation. Fitted per component: the envelope (t1, t2, k, c)
to the Husid curve, omega_mid and omega_slope to the rate of zero up-crossings over time, and
zeta_f to the rate of positive minima and negative maxima.

Limit: the model follows the general description of that model family, not the publication in
its details.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares

G = 9.80665


# --------------------------------------------------------------------------- #
#  Record measures — used both to fit and to check realisations
# --------------------------------------------------------------------------- #
def husid(a: np.ndarray, dt: float) -> np.ndarray:
    """Cumulative Arias intensity [m/s]."""
    return np.cumsum(a ** 2) * dt * np.pi / (2.0 * G)


def arias_times(a: np.ndarray, dt: float, qs=(0.05, 0.45, 0.95)) -> list:
    ia = husid(a, dt)
    t = np.arange(len(a)) * dt
    return [float(t[min(np.searchsorted(ia, q * ia[-1]), len(a) - 1)]) for q in qs]


def upcrossings(a: np.ndarray) -> np.ndarray:
    """Indices of zero-level up-crossings."""
    return np.flatnonzero((a[:-1] < 0) & (a[1:] >= 0))


def wrong_side_extrema(a: np.ndarray) -> np.ndarray:
    """Indices of positive minima and negative maxima -- their rate measures the
    filter's bandwidth (zeta): a narrow-band signal has almost none."""
    d0, d1 = a[1:-1] - a[:-2], a[2:] - a[1:-1]
    mn = (d0 < 0) & (d1 >= 0) & (a[1:-1] > 0)
    mx = (d0 > 0) & (d1 <= 0) & (a[1:-1] < 0)
    return np.flatnonzero(mn | mx) + 1


# --------------------------------------------------------------------------- #
#  Model pieces
# --------------------------------------------------------------------------- #
def envelope(t, t1, t2, k, c):
    q = np.ones_like(t)
    rise = t < t1
    q[rise] = (t[rise] / t1) ** 2
    q[t > t2] = np.exp(-k * (t[t > t2] - t2))
    return c * q


def _filtered_noise(w: np.ndarray, dt: float, omega: np.ndarray, zeta: float,
                    kernel_s: float | None = None) -> np.ndarray:
    """x(t)/sigma_x(t): white noise through the time-varying SDOF filter, with
    the filter frequency set by the time of each pulse (tau), normalised to unit
    variance. Truncated kernel, accumulated lag by lag (O(N*M), vectorised)."""
    n = len(w)
    if kernel_s is None:
        kernel_s = 7.0 / (zeta * omega.min())          # e^-7 ~ 1e-3
    m = min(n, int(kernel_s / dt) + 1)
    wd = omega * np.sqrt(1.0 - zeta ** 2)
    x = np.zeros(n)
    var = np.zeros(n)
    for j in range(m):
        tj = j * dt
        h = omega / np.sqrt(1 - zeta ** 2) * np.exp(-zeta * omega * tj) * np.sin(wd * tj)
        # pulse at index i = k - j contributes h(t_k - tau_i; omega_i)
        x[j:] += h[: n - j] * w[: n - j]
        var[j:] += h[: n - j] ** 2
    return x / np.sqrt(np.maximum(var, 1e-30))


def high_pass(a: np.ndarray, dt: float, fc: float = 0.2) -> np.ndarray:
    """Critically damped oscillator high-pass: returns the oscillator's absolute
    acceleration, whose velocity and displacement return to zero after the
    motion ends (the post-processing used with this model family)."""
    wc = 2.0 * np.pi * fc
    u = v = 0.0
    out = np.empty_like(a)
    for k, ak in enumerate(a):                    # semi-implicit, dt << 1/fc
        acc = ak - 2.0 * wc * v - wc ** 2 * u
        v += acc * dt
        u += v * dt
        out[k] = acc
    return out


# --------------------------------------------------------------------------- #
#  Fit
# --------------------------------------------------------------------------- #
def fit_component(a_out: np.ndarray, dt_out: float, native_dt: float, rng) -> dict:
    """Fit the model to one recorded component, at its native time step."""
    step = int(round(native_dt / dt_out))
    a, dt = a_out[::step], native_dt
    n = len(a)
    t = np.arange(n) * dt
    ia = husid(a, dt)
    t5, t45, t95 = arias_times(a, dt)

    # --- envelope: match the normalised Husid curve, total Arias by c ---
    target = ia / ia[-1]

    def env_res(p):
        t1, dt2, k = p
        q = envelope(t, t1, t1 + dt2, k, 1.0)
        cum = np.cumsum(q ** 2)
        return cum / max(cum[-1], 1e-30) - target

    p = least_squares(env_res, x0=[max(t5, 0.5), max(t45 - t5, 1.0), 0.2],
                      bounds=([0.05, 0.0, 1e-3], [t45, t95, 5.0])).x
    t1, t2, k = p[0], p[0] + p[1], p[2]
    q1 = envelope(t, t1, t2, k, 1.0)
    c = np.sqrt(ia[-1] / (np.sum(q1 ** 2) * dt * np.pi / (2 * G)))

    # --- frequency: up-crossing rate in strong-motion windows, linear in t ---
    up = upcrossings(a)
    win = 2.0
    centres = np.arange(t5 + win / 2, t95 - win / 2, 0.5)
    rates = np.array([np.sum((t[up] >= tc - win / 2) & (t[up] < tc + win / 2)) / win
                      for tc in centres])
    slope, mid = np.polyfit(centres - t45, 2 * np.pi * rates, 1)

    # --- bandwidth: zeta by matching the wrong-side-extrema rate (simulated) ---
    strong = (t >= t5) & (t <= t95)

    def ws_rate(sig):
        idx = wrong_side_extrema(sig)
        return np.sum(strong[idx]) / (t95 - t5)

    target_ws = ws_rate(a)
    omega = np.clip(mid + slope * (t - t45), 2 * np.pi * 0.3, None)
    best = None
    for zeta in (0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
        sims = [ws_rate(_filtered_noise(rng.standard_normal(n), dt, omega, zeta))
                for _ in range(3)]
        err = abs(np.mean(sims) - target_ws)
        if best is None or err < best[0]:
            best = (err, zeta)
    zeta = best[1]

    params = dict(t1=float(t1), t2=float(t2), k=float(k), c=float(c),
                  omega_mid=float(mid), omega_slope=float(slope), zeta=float(zeta),
                  t_mid=float(t45), dt=float(dt), n=int(n),
                  dt_out=float(dt_out), n_out=int(len(a_out)),
                  target=dict(arias=float(ia[-1]), t5=t5, t45=t45, t95=t95,
                              pga=float(np.abs(a).max()), ws_rate=float(target_ws)))
    return params


# --------------------------------------------------------------------------- #
#  Simulate
# --------------------------------------------------------------------------- #
def simulate(params: dict, rng, fc: float = 0.2) -> np.ndarray:
    """One realisation at the record's stored step (``params['dt_out']``)."""
    n, dt = params["n"], params["dt"]
    t = np.arange(n) * dt
    omega = np.clip(params["omega_mid"] + params["omega_slope"] * (t - params["t_mid"]),
                    2 * np.pi * 0.3, None)
    x = _filtered_noise(rng.standard_normal(n), dt, omega, params["zeta"])
    q = envelope(t, params["t1"], params["t2"], params["k"], params["c"])
    a = high_pass(q * x, dt, fc)
    t_out = np.arange(params["n_out"]) * params["dt_out"]
    return np.interp(t_out, t, a)


# --------------------------------------------------------------------------- #
#  Entry point
# --------------------------------------------------------------------------- #
def synthetic_component(component: np.ndarray, dt: float, native_dt: float, fit_rng, rng) -> np.ndarray:
    """One synthetic motion for a recorded ``component`` stored at the step ``dt``: the model is
    fitted to it at ``native_dt`` (``fit_rng`` drives the search for the bandwidth) and one
    motion is drawn from the fit with ``rng``. Same length and step as ``component``."""
    return simulate(fit_component(component, dt, native_dt, rng=fit_rng), rng)
