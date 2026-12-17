"""Convert the raw strong-motion records into the arrays the simulations read.

    python scripts/convert_records.py

Reads the files in data/seismic_records/raw/ and writes, for every record,

    data/seismic_records/processed/{tag}.npz
        dt        : float            common time step [s]
        H1, H2, V : (n,) float64     acceleration [m/s^2] on the common time grid
        meta      : dict (JSON str)  event, date, magnitude, station, source, peak accelerations
    data/seismic_records/processed/records_manifest.csv

Choices:
  * One time step (GLOBAL_DT) for every record, so that all simulations share a time base.
  * SI units (m/s^2) in storage.
  * The true, unscaled amplitude is stored. The intensity is set when a record is loaded
    (vsgnn.records), so one processed record can drive several intensity levels.

Components: H1 and H2 are the two horizontals (H1 drives the in-plane x of the model), V is
the vertical.

Raw formats:
  * Caltech EERL Volume II ("CORRECTED ACCELEROGRAM", one file per component):
        El Centro 1940, Kern County 1952, San Fernando 1971
  * CSMIP / CDMG .V2 (three channels in one file):
        Hector Mine 1999, Landers 1992, Loma Prieta 1989
  * NIED K-NET (.NS/.EW/.UD, raw counts and a scale factor):
        Tohoku 2011. Its raw files are not part of this repository, so that entry of the
        registry is skipped with a [FAIL] line.
"""

from __future__ import annotations
import re
import csv
import math
import json
from pathlib import Path

import numpy as np

# Optional: cubic resampling needs scipy. DEFAULT is linear (numpy-only),
# which is preferred here (see resample()).
try:
    from scipy.interpolate import CubicSpline
    _HAVE_SCIPY = True
except Exception:                       # pragma: no cover
    _HAVE_SCIPY = False

# --------------------------------------------------------------------------- #
GLOBAL_DT = 0.005          # [s] common sampling step for the whole dataset
G_ACCEL   = 9.80665        # [m/s^2] standard gravity (for PGA-in-g reporting)
CM_TO_M   = 0.01           # 1 cm/s^2 (gal) -> m/s^2
# --------------------------------------------------------------------------- #


# ========================================================================== #
#  Low-level helpers                                                          #
# ========================================================================== #
def _read_fixed_width(lines, start, npts, width=10, stop=()):
    """Read `npts` floats from `lines[start:]`, fixed-width `width` columns.

    Robust to values that touch (no separating space) and to CR/LF endings.
    Stops early if a line matching any regex in `stop` is hit.
    """
    vals = []
    for ln in lines[start:]:
        if any(s.search(ln) for s in stop):
            break
        s = ln.rstrip("\r\n").rstrip()
        for j in range(0, len(s), width):
            f = s[j:j + width].strip()
            if f:
                vals.append(float(f))
        if len(vals) >= npts:
            break
    out = np.asarray(vals[:npts], dtype=np.float64)
    if out.size != npts:
        raise ValueError(f"expected {npts} pts, read {out.size}")
    return out


def _classify(orient: str) -> str:
    """Map an orientation label to 'V' (vertical) or 'H' (horizontal)."""
    o = orient.strip().lower()
    if any(k in o for k in ("up", "down", "vert", "u-d", "ud", "dwn")):
        return "V"
    return "H"


# ========================================================================== #
#  Format 1 — Caltech EERL Volume II   (one component per file)               #
# ========================================================================== #
_ACC_CALTECH = re.compile(
    r"^\s*(\d+)\s+POINTS OF ACC DATA EQUALLY SPACED AT\s+([\d.]+)\s*SEC",
    re.IGNORECASE)


def _parse_caltech_file(path: Path) -> tuple:
    """Return (accel_m_s2, dt, orient) for one Caltech Vol II component file."""
    lines = Path(path).read_text(errors="replace").splitlines()
    idx = dt = npts = None
    for i, ln in enumerate(lines):
        m = _ACC_CALTECH.match(ln)
        if m:
            npts, dt, idx = int(m.group(1)), float(m.group(2)), i + 1
            break
    if idx is None:
        raise ValueError(f"{path.name}: no Caltech ACC marker")
    stop = (re.compile("POINTS OF VEL"), re.compile("POINTS OF DIS"))
    accel = _read_fixed_width(lines, idx, npts, 10, stop) * CM_TO_M
    head = "\n".join(lines[:22])
    m = re.search(r"COMP\s+([A-Z0-9]+)", head)
    orient = m.group(1) if m else "?"
    return accel, dt, orient


def load_caltech(event_dir: Path, comp_files: dict) -> tuple:
    """Load the three Caltech component files of one record: ``comp_files`` = {'H1': fname, 'H2': fname, 'V': fname}.
    Returns (comps, meta)."""
    comps, az = {}, {}
    for key, fname in comp_files.items():
        accel, dt, orient = _parse_caltech_file(event_dir / fname)
        comps[key] = (accel, dt)
        az[key] = orient
    return comps, {"source": "Caltech EERL Vol II", "component_files": comp_files,
                   "component_azimuths": az}


# ========================================================================== #
#  Format 2 — CSMIP / CDMG .V2   (3 channels in a single file)               #
# ========================================================================== #
_CHAN_CSMIP = re.compile(r"^Corrected accelerogram.*Chan\s+\d+:\s*(.+?)\s+from",
                         re.IGNORECASE)
_ACC_CSMIP = re.compile(
    r"(\d+)\s+points of accel data equally spaced at\s+([\d.]+)\s*sec",
    re.IGNORECASE)


def load_csmip_v2(event_dir: Path, v2_file: str, pick: dict = None) -> tuple:
    """Parse a CSMIP .V2 file; classify channels into H1/H2/V.

    Works for free-field stations (exactly 3 channels). For multi-channel
    building/bridge arrays you MUST pass `pick={'H1': ch, 'H2': ch, 'V': ch}`
    (1-based channel numbers) — otherwise a clear error is raised instead of
    silently selecting arbitrary instrument locations.
    """
    lines = Path(event_dir / v2_file).read_text(errors="replace").splitlines()
    # channel start indices + orientation labels
    chans = [(i, m.group(1).strip()) for i, ln in enumerate(lines)
             if (m := _CHAN_CSMIP.match(ln))]
    n_ch = len(chans)
    chans.append((len(lines), None))     # sentinel for last block end

    if n_ch != 3 and pick is None:
        labels = [c[1] for c in chans[:-1]]
        raise ValueError(
            f"{v2_file}: {n_ch} channels found (not a free-field 3C record): "
            f"{labels}. Pass pick={{'H1':ch,'H2':ch,'V':ch}} (1-based) to select.")

    comps, az, horiz = {}, {}, []
    for c in range(len(chans) - 1):
        if pick is not None and (c + 1) not in pick.values():
            continue
        start, orient = chans[c]
        end = chans[c + 1][0]
        block = lines[start:end]
        am = next((j for j, ln in enumerate(block) if _ACC_CSMIP.search(ln)), None)
        if am is None:
            raise ValueError(f"{v2_file}: channel {c+1} has no accel block")
        mm = _ACC_CSMIP.search(block[am])
        npts, dt = int(mm.group(1)), float(mm.group(2))
        stop = (re.compile("points of veloc", re.I),
                re.compile("points of displ", re.I))
        accel = _read_fixed_width(block, am + 1, npts, 10, stop) * CM_TO_M

        if pick is not None:                       # explicit channel selection
            key = next(k for k, v in pick.items() if v == c + 1)
            comps[key] = (accel, dt); az[key] = f"ch{c+1}:{orient}"
        elif _classify(orient) == "V":
            comps["V"] = (accel, dt); az["V"] = orient
        else:
            horiz.append((accel, dt, orient))
    if pick is None:
        for k, (accel, dt, orient) in zip(("H1", "H2"), horiz):
            comps[k] = (accel, dt); az[k] = orient
    return comps, {"source": "CSMIP/CDMG .V2", "component_files": {"all": v2_file},
                   "component_azimuths": az}


# ========================================================================== #
#  Format 3 — NIED K-NET   (.NS / .EW / .UD, raw counts + Scale Factor)       #
# ========================================================================== #
def _parse_knet_file(path: Path) -> tuple:
    """Return (accel_m_s2, dt, orient) for one K-NET component file.

    K-NET data are raw counts. Convert: counts * (gal-scale) -> gal (cm/s^2),
    remove the DC offset (subtract the record mean), then -> m/s^2.
    """
    lines = Path(path).read_text(errors="replace").splitlines()
    hdr = {}
    data_start = 0
    for i, ln in enumerate(lines):
        if re.match(r"^\s*-?\d", ln):    # first numeric data line
            data_start = i
            break
        if len(ln) > 18:
            hdr[ln[:18].strip()] = ln[18:].strip()

    freq = float(re.search(r"([\d.]+)", hdr["Sampling Freq(Hz)"]).group(1))
    dt = 1.0 / freq
    num, den = re.search(r"([\d.]+)\(gal\)/(\d+)", hdr["Scale Factor"]).groups()
    gal_per_count = float(num) / float(den)
    orient = hdr.get("Dir.", "?")

    counts = np.array([float(x) for ln in lines[data_start:]
                       for x in ln.split()], dtype=np.float64)
    accel_gal = (counts - counts.mean()) * gal_per_count   # remove DC offset
    return accel_gal * CM_TO_M, dt, orient


def load_knet(event_dir: Path, comp_files: dict) -> tuple:
    """Load the three K-NET component files of one record: ``comp_files`` = {'H1': '*.NS', 'H2': '*.EW', 'V': '*.UD'}."""
    comps, az = {}, {}
    for key, fname in comp_files.items():
        accel, dt, orient = _parse_knet_file(event_dir / fname)
        comps[key] = (accel, dt); az[key] = orient
    return comps, {"source": "NIED K-NET (raw, DC-offset removed)",
                   "component_files": comp_files, "component_azimuths": az}


# ========================================================================== #
#  Resampling onto the global grid                                            #
# ========================================================================== #
def resample(accel: np.ndarray, dt_src: float, dt_dst: float,
             method: str = "linear") -> np.ndarray:
    """Resample an acceleration series from dt_src to dt_dst.

    method="linear" (DEFAULT, numpy-only) is recommended:
      * PGA preserved exactly (interpolated points never exceed the samples) ->
        important for amplitude scaling, and keeps stored PGA = native PGA.
      * no spurious peaks/ringing; no scipy dependency.
    method="cubic" (needs scipy) is smoother but OVERSHOOTS at sharp spikes,
    inflating PGA — avoid unless you specifically want it.
    """
    if abs(dt_src - dt_dst) < 1e-12:
        return accel.copy()
    t_src = np.arange(accel.size) * dt_src
    n_dst = int(math.floor(t_src[-1] / dt_dst)) + 1
    t_dst = np.arange(n_dst) * dt_dst
    if method == "cubic":
        if not _HAVE_SCIPY:
            raise RuntimeError("method='cubic' requires scipy; use 'linear'")
        return CubicSpline(t_src, accel)(t_dst)
    return np.interp(t_dst, t_src, accel)


# ========================================================================== #
#  Event-level conversion                                                     #
# ========================================================================== #
def convert_event(tag: str, components: dict, fmt_meta: dict,
                  static_meta: dict, out_dir: Path,
                  dt_global: float = GLOBAL_DT, amp_scale: float = 1.0) -> dict:
    """Resample/align a set of parsed components and write {tag}.npz.

    components : {'H1': (accel_m_s2, dt), 'H2': (...), 'V': (...)}  (any may be absent)
    amp_scale  : OPTIONAL factor baked into THIS file (default 1.0 = true amplitude).
                 Prefer scaling at load time; set >1 only for a pre-scaled record.
    """
    native_dt = next(iter(components.values()))[1]
    grids = {k: resample(a, dt, dt_global) for k, (a, dt) in components.items()}
    n = min(len(a) for a in grids.values())
    comps = {k: grids[k][:n] * amp_scale for k in grids}

    zeros = np.zeros(n, dtype=np.float64)
    H1 = comps.get("H1", zeros).copy()
    H2 = comps.get("H2", zeros).copy()
    V  = comps.get("V",  zeros).copy()

    pga = {f"pga_{k.lower()}_ms2": float(np.abs(comps[k]).max()) for k in comps}
    meta = {
        "tag": tag, "dt": dt_global, "npts": int(n),
        "duration_s": round((n - 1) * dt_global, 4),
        "native_dt": native_dt, "amp_scale": amp_scale,
        **fmt_meta, **static_meta, **pga,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / f"{tag}.npz",
                        dt=np.float64(dt_global), H1=H1, H2=H2, V=V,
                        meta=np.array(json.dumps(meta)))
    print(f"[ok] {tag:13s} n={n:6d} dt={dt_global} dur={meta['duration_s']:7.2f}s "
          f"PGA(g) H1={pga.get('pga_h1_ms2',0)/G_ACCEL:6.4f} "
          f"H2={pga.get('pga_h2_ms2',0)/G_ACCEL:6.4f} "
          f"V={pga.get('pga_v_ms2',0)/G_ACCEL:6.4f}  [{fmt_meta['source']}]")
    return meta


def write_manifest(rows: list, out_dir: Path) -> Path:
    cols = ["tag", "event", "date", "mag", "station", "source",
            "dt", "npts", "duration_s", "native_dt",
            "pga_h1_ms2", "pga_h2_ms2", "pga_v_ms2"]
    path = out_dir / "records_manifest.csv"
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(f"\n[manifest] {path}  ({len(rows)} records)")
    return path


# ========================================================================== #
#  Registry of events                                                        #
# ========================================================================== #
def build_registry(smc: Path) -> list:
    """The records to convert, one entry each: (tag, loader -> (components, fmt_meta), static_meta)."""
    return [
        # ---- Caltech EERL Vol II ----
        ("elcentro",
         lambda: load_caltech(smc / "ElCentro_18May1940_C_117p",
                              {"H1": "USACA47.034", "H2": "USACA47.035", "V": "USACA47.036"}),
         dict(event="Imperial Valley (El Centro)", date="1940-05-18", mag=6.9,
              station="El Centro #117")),
        ("kerncounty",
         lambda: load_caltech(smc / "KernCounty_21Jul1952_C_1095p",
                              {"H1": "USACA47.073", "H2": "USACA47.074", "V": "USACA47.075"}),
         dict(event="Kern County (Taft)", date="1952-07-21", mag=7.3,
              station="Taft Lincoln School")),
        ("sanfernando",
         lambda: load_caltech(smc / "SanFernando_09Feb1971_C_279p",
                              {"H1": "USACA49.006", "H2": "USACA49.007", "V": "USACA49.008"}),
         dict(event="San Fernando (Pacoima Dam)", date="1971-02-09", mag=6.6,
              station="Pacoima Dam")),
        # ---- CSMIP / CDMG .V2 ----
        ("hectormine",
         lambda: load_csmip_v2(smc / "HectorMine99_CE22170P", "CE22170.V2"),
         dict(event="Hector Mine", date="1999-10-16", mag=7.1,
              station="Joshua Tree Fire Station")),
        # Imperial Valley 1979 — ce01260 is the El Centro Imperial Co. SERVICES
        # BUILDING: a 13-channel structural array (CHAN 1-11/13 horizontals on
        # various floors, CHAN 12 = the only vertical), NOT a free-field 3C record.
        # It is left out of the registry on purpose. To use it anyway, pick a
        # base/foundation triaxial explicitly, e.g.:
        #   ("imperialvalley79",
        #    lambda: load_csmip_v2(smc/"imperialvalley79_ce01260p", "ce01260.V2",
        #                          pick={"H1": 1, "H2": 13, "V": 12}),
        #    dict(event="Imperial Valley 1979", date="1979-10-15", mag=6.5,
        #         station="El Centro Imperial Co. Services Bldg (array)")),
        ("landers",
         lambda: load_csmip_v2(smc / "landers92_ce22170p", "JOSHUA.V2"),
         dict(event="Landers", date="1992-06-28", mag=7.3,
              station="Joshua Tree")),
        ("lomaprieta",
         lambda: load_csmip_v2(smc / "lomaprieta_17oct1989_ce57007p", "CORRALIT.V2"),
         dict(event="Loma Prieta", date="1989-10-17", mag=6.9,
              station="Corralitos")),
        # ---- NIED K-NET ----
        ("tohoku",
         lambda: load_knet(smc / "japan_11mar2011_54623utc_jpmyg012r",
                          {"H1": "MYG0121103111446.NS", "H2": "MYG0121103111446.EW",
                           "V": "MYG0121103111446.UD"}),
         dict(event="Tohoku (Great East Japan)", date="2011-03-11", mag=9.0,
              station="MYG012")),
    ]


def main():
    records = Path(__file__).resolve().parents[1] / "data" / "seismic_records"
    smc_root = records / "raw"
    out_dir  = records / "processed"

    rows = []
    for tag, loader, static_meta in build_registry(smc_root):
        try:
            components, fmt_meta = loader()
            rows.append(convert_event(tag, components, fmt_meta, static_meta, out_dir))
        except Exception as e:                                  # keep going on failure
            print(f"[FAIL] {tag}: {type(e).__name__}: {e}")

    write_manifest(rows, out_dir)
    print(f"\nDone. {len(rows)} processed record(s) in: {out_dir}")


if __name__ == "__main__":
    main()
