"""Automatic detection of aberrant camera frames.

Two kinds of aberrant frames occur in the scans (checked on the seven runs of the paper):

* **mis-measured tilt of the fluid beam**: the transverse tilt (``ky_fluid``), which stays at zero during a
  scan along x, jumps to a sizeable fraction of c_s. The Mach number of the frame is then wrong and out of
  sequence with its neighbours (e.g. the last frame of a scan placed at beta ~ 0.07);
* **missing image**: the power of the fluid or impurity image drops to ~0.

``bad_frames`` returns these frames together with the hand-made list ``params.BAD_FRAMES``.
``observables._mask_bad`` sets them to NaN, so they disappear from every observable, threshold and figure.
The detection reads all images once per scan; its result is cached in ``cache/<scan>/bad_frames.json``.
"""

import json
from pathlib import Path

import numpy as np
from scipy.ndimage import median_filter

from . import params

CACHE_ROOT = Path(__file__).resolve().parents[1] / "cache"
_MEMO = {}


def _thresholds():
    return {"tilt_y": params.GLITCH_TILT_Y, "beta_jump": params.GLITCH_BETA_JUMP, "power": params.GLITCH_POWER}


def frame_diagnostics(scan_dir) -> dict:
    """Per-frame quantities used by the detection.

    Returns a dict of arrays: ``beta`` and ``beta_y`` (tilt of the fluid beam along and across the flow, in
    units of c_s), ``jump`` (|beta - running median of 5 frames| in units of the median step of the scan),
    ``power_fluid`` and ``power_impurity`` (image power divided by its running median of 5 frames).
    """
    scan_dir = Path(scan_dir)
    cs = float(np.load(scan_dir / "cs_quench.npy"))
    beta = np.abs(2 * np.pi * np.load(scan_dir / "kx_fluid.npy") / (params.K0 * cs))
    beta_y = 2 * np.pi * np.load(scan_dir / "ky_fluid.npy") / (params.K0 * cs)
    step = np.median(np.abs(np.diff(beta)))
    jump = np.abs(beta - median_filter(beta, size=5, mode="nearest")) / step
    ff = np.load(scan_dir / "field_fluid.npy", mmap_mode="r")
    fd = np.load(scan_dir / "field_defect.npy", mmap_mode="r")
    p_f = np.array([np.sum(np.abs(np.asarray(ff[i])) ** 2) for i in range(ff.shape[0])])
    p_d = np.array([np.sum(np.abs(np.asarray(fd[i])) ** 2) for i in range(fd.shape[0])])
    return {"beta": beta, "beta_y": beta_y, "jump": jump,
            "power_fluid": p_f / median_filter(p_f, size=5, mode="nearest"),
            "power_impurity": p_d / median_filter(p_d, size=5, mode="nearest")}


def detect_bad_frames(scan_dir, use_cache: bool = True) -> dict:
    """Aberrant frames of one scan, as {frame: [reasons]} (see the module docstring for the criteria)."""
    scan_dir = Path(scan_dir)
    cache = CACHE_ROOT / scan_dir.name / "bad_frames.json"
    if use_cache and cache.exists():
        stored = json.loads(cache.read_text())
        if stored.get("thresholds") == _thresholds():
            return {int(k): v for k, v in stored["frames"].items()}
    diag = frame_diagnostics(scan_dir)
    tilt = np.abs(diag["beta_y"] - np.median(diag["beta_y"]))
    tests = {
        "tilt of the fluid beam mis-measured (beta_y)": tilt > params.GLITCH_TILT_Y,
        "beta out of sequence": diag["jump"] > params.GLITCH_BETA_JUMP,
        "empty fluid image": diag["power_fluid"] < params.GLITCH_POWER,
        "empty impurity image": diag["power_impurity"] < params.GLITCH_POWER,
    }
    frames = {}
    for reason, flag in tests.items():
        for i in np.flatnonzero(flag):
            frames.setdefault(int(i), []).append(reason)
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps({"thresholds": _thresholds(), "frames": frames}, indent=1))
    return dict(sorted(frames.items()))


def bad_frames(scan_dir) -> list:
    """Frames to discard: automatic detection plus ``params.BAD_FRAMES`` (sorted, memoised per scan)."""
    key = str(Path(scan_dir).resolve())
    if key not in _MEMO:
        auto = detect_bad_frames(scan_dir)
        manual = params.BAD_FRAMES.get(Path(scan_dir).name, [])
        _MEMO[key] = sorted(set(auto) | set(manual))
    return _MEMO[key]


def report(scan_dir) -> list:
    """Rows (scan, frame, beta, reasons) describing the discarded frames of one scan, for logs and tables."""
    scan_dir = Path(scan_dir)
    auto = detect_bad_frames(scan_dir)
    manual = params.BAD_FRAMES.get(scan_dir.name, [])
    cs = float(np.load(scan_dir / "cs_quench.npy"))
    beta = np.abs(2 * np.pi * np.load(scan_dir / "kx_fluid.npy") / (params.K0 * cs))
    rows = []
    for i in bad_frames(scan_dir):
        reasons = list(auto.get(i, []))
        if i in manual:
            reasons.append("listed in params.BAD_FRAMES")
        rows.append({"scan": scan_dir.name, "frame": i, "beta_recorded": round(float(beta[i]), 3),
                     "reasons": "; ".join(reasons)})
    return rows
