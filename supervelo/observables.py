"""The three observables of the paper, computed from one scan folder.

A scan folder (``Data_defect/<MMDDhhmm>_scan_k_defect``) must contain
``kx_fluid.npy``, ``kx_defect.npy``, ``cs_quench.npy``, ``field_fluid.npy``,
``field_fluid_ref.npy`` and ``field_defect.npy``.

Axis convention: the code's x axis is the flow axis, which is the y axis of the
paper. ``F_flow`` is the force along the flow (F_y in the paper) and
``F_trans`` the transverse one (F_x in the paper).

Expensive results are cached in ``cache/<scan>/``. The cache is keyed by the scan
name, unlike the legacy ``load_cached_array``, so scans can never be mixed up.
"""

import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

from . import params, quality

CACHE_ROOT = Path(__file__).resolve().parents[1] / "cache"


def _cache(scan_dir: Path, name: str) -> Path:
    path = CACHE_ROOT / Path(scan_dir).name
    path.mkdir(parents=True, exist_ok=True)
    return path / name


def _mask_bad(scan_dir, values):
    """Copy of per-frame ``values`` with the aberrant frames of the scan set to NaN.

    The frames are those of ``quality.bad_frames`` (automatic detection plus ``params.BAD_FRAMES``).
    ``thresholds.sort_by_beta`` drops non-finite points, so masked frames disappear
    from every threshold and plot as soon as beta (or the signal) is NaN there.
    """
    values = np.array(values, dtype=float)
    bad = quality.bad_frames(scan_dir)
    values[bad] = np.nan
    return values


def mach_number(scan_dir) -> np.ndarray:
    """Mach number beta = 2 pi kx_fluid / (k0 c_s) of every frame (positive-oriented).

    Aberrant frames (``quality.bad_frames``) are NaN.
    """
    scan_dir = Path(scan_dir)
    kx = np.load(scan_dir / "kx_fluid.npy")
    cs = np.load(scan_dir / "cs_quench.npy")
    if kx[-1] < 0:
        kx = -kx
    return _mask_bad(scan_dir, 2 * np.pi * kx / (params.K0 * cs))


def defect_velocity(scan_dir, clean: bool = False):
    """Impurity velocity relative to the flow, Delta v_i / c_s = beta - 2 pi kx_defect / (ki c_s).

    The defect tilt is referenced to its first frame, as in ``defect_velocity_2``.
    Both tilts are oriented as in ``mach_number`` (beta > 0 at the end of the scan).
    Returns (beta, delta_v), both in the original frame order.
    """
    scan_dir = Path(scan_dir)
    kx_fluid = np.load(scan_dir / "kx_fluid.npy")
    kx_def = np.load(scan_dir / "kx_defect.npy")
    if kx_fluid[-1] < 0:
        kx_fluid, kx_def = -kx_fluid, -kx_def
    kx_def = kx_def - kx_def[0]
    cs = np.load(scan_dir / "cs_quench.npy")
    beta = 2 * np.pi * kx_fluid / (params.K0 * cs)
    delta_v = beta - 2 * np.pi * kx_def / (params.KI * cs)
    if clean:
        # Display filter of ``defect_velocity_2``: drop frames where the tilt of the
        # impurity or of the fluid jumps by more than 3x the median step.
        d_beta = np.abs(np.diff(beta, append=0))
        d_kx = np.abs(np.diff(kx_def, append=0))
        glitch = (d_kx >= 3 * np.median(d_kx)) | (d_beta >= 3 * np.median(d_beta))
        beta, delta_v = np.where(glitch, np.nan, beta), np.where(glitch, np.nan, delta_v)
    return _mask_bad(scan_dir, beta), _mask_bad(scan_dir, delta_v)


def _aligned_defect(frame, shift):
    """Flip the impurity image (mirror imaging) and shift it onto the fluid image."""
    return np.roll(np.flip(frame, axis=0)[:, ::-1], shift, axis=(0, 1))


def _fixed_shift():
    """Legacy shift, identical for all scans (``params.BARY_*``): only valid for the runs it was tuned on."""
    sx = params.BARY_FLUID_PX[0] - params.BARY_DEFECT_PX[0]
    sy = params.BARY_FLUID_PX[1] - params.BARY_DEFECT_PX[1]
    return sy, sx


def registration_shift(scan_dir, use_cache: bool = True):
    """Shift (rows, cols) that places the impurity image on the fluid image, fitted on each scan.

    The two cameras are not registered identically from one run to the next (the shift differs by up to
    ~25 px, i.e. ~3 xi, between the runs of the paper), and a wrong shift biases the force. On the frame
    closest to rest (smallest |beta| among the valid frames) the fluid density is smoothed and its minimum
    (the hole left by the impurity) is taken as the centre; the maximum of the smoothed impurity-beam
    intensity (after the mirror flip) is its centre. The shift is the difference of the two. Both are searched
    in a window around the image centre. Cached in ``cache/<scan>/registration.json``.
    """
    scan_dir = Path(scan_dir)
    cache = _cache(scan_dir, "registration.json")
    if use_cache and cache.exists():
        return tuple(json.loads(cache.read_text())["shift"])
    ff = np.load(scan_dir / "field_fluid.npy", mmap_mode="r")
    fd = np.load(scan_dir / "field_defect.npy", mmap_mode="r")
    beta = mach_number(scan_dir)
    frame = int(np.nanargmin(np.abs(beta)))
    rho_f = gaussian_filter(np.abs(np.asarray(ff[frame])) ** 2, params.REGISTRATION_SMOOTH)
    rho_d = gaussian_filter(np.abs(np.flip(np.asarray(fd[frame]), axis=0)[:, ::-1]) ** 2,
                            params.REGISTRATION_SMOOTH)
    cy, cx = rho_f.shape[0] // 2, rho_f.shape[1] // 2
    ry, rx = params.REGISTRATION_WINDOW
    win = (slice(cy - ry, cy + ry), slice(cx - rx, cx + rx))
    origin = np.array([cy - ry, cx - rx])
    hole = np.array(np.unravel_index(np.argmin(rho_f[win]), rho_f[win].shape)) + origin
    peak = np.array(np.unravel_index(np.argmax(rho_d[win]), rho_d[win].shape)) + origin
    shift = tuple(int(v) for v in hole - peak)
    cache.write_text(json.dumps({"shift": shift, "frame": frame, "hole": hole.tolist(), "peak": peak.tolist(),
                                 "fixed_shift": _fixed_shift()}))
    return shift


def _shift(scan_dir=None):
    """Registration shift of one scan (fitted), or the legacy fixed shift when no scan is given."""
    return _fixed_shift() if scan_dir is None else registration_shift(scan_dir)


def force_density(scan_dir, frame: int) -> np.ndarray:
    """Surface force density rho(x,y) d rho_i / d(flow axis) of one frame (Fig. 2d)."""
    scan_dir = Path(scan_dir)
    ff = np.load(scan_dir / "field_fluid.npy", mmap_mode="r")
    fr = np.load(scan_dir / "field_fluid_ref.npy", mmap_mode="r")
    fd = np.load(scan_dir / "field_defect.npy", mmap_mode="r")
    fluid = ff[frame] * np.exp(-1j * np.angle(fr[frame]))
    rho_f = np.abs(fluid) ** 2
    rho_d = np.abs(_aligned_defect(fd[frame], _shift(scan_dir))) ** 2
    d_dy, d_dx = np.gradient(rho_d, params.D_DEF)
    return -d_dx * rho_f


def drag_force(scan_dir, use_cache: bool = True):
    """Hydrodynamic force on the impurity for every frame (Eq. 4 of the paper).

    Returns (F_flow, F_trans). Same operation as ``drag_force_crit`` of
    ``myrann_processing.py``, done one frame at a time to limit memory.
    """
    scan_dir = Path(scan_dir)
    shift = _shift(scan_dir)
    cache = _cache(scan_dir, "drag_force_registered.npz")
    if use_cache and cache.exists():
        z = np.load(cache)
        if tuple(z["shift"]) == shift:
            return _mask_bad(scan_dir, z["F_flow"]), _mask_bad(scan_dir, z["F_trans"])
    ff = np.load(scan_dir / "field_fluid.npy", mmap_mode="r")
    fr = np.load(scan_dir / "field_fluid_ref.npy", mmap_mode="r")
    fd = np.load(scan_dir / "field_defect.npy", mmap_mode="r")
    f_flow = np.empty(ff.shape[0])
    f_trans = np.empty(ff.shape[0])
    for i in range(ff.shape[0]):
        rho_f = np.abs(ff[i] * np.exp(-1j * np.angle(fr[i]))) ** 2
        rho_d = np.abs(_aligned_defect(fd[i], shift)) ** 2
        d_dy, d_dx = np.gradient(rho_d, params.D_DEF)
        f_flow[i] = -np.sum(d_dx * rho_f)
        f_trans[i] = -np.sum(d_dy * rho_f)
    np.savez(cache, F_flow=f_flow, F_trans=f_trans, shift=np.array(shift))  # cached unmasked
    return _mask_bad(scan_dir, f_flow), _mask_bad(scan_dir, f_trans)


def _vortex_counts(scan_dir, use_cache: bool = True, rho_min=None) -> np.ndarray:
    """Counts of (+1, -1) vortices near the impurity for every frame, shape (2, n_frames).

    Circulation on a plaquette of radius ``VORTEX_PLAQUETTE_RADIUS`` (see
    ``velocity.vortex_detection``), counted in a window around the impurity, as
    in ``scan_k_tur_setup.vortices``.
    """
    from . import velocity  # imported lazily (slow: numba/pyfftw)

    scan_dir = Path(scan_dir)
    from scipy.ndimage import gaussian_filter

    rho_min = params.VORTEX_RHO_MIN if rho_min is None else rho_min
    cache = _cache(scan_dir, f"vortex_counts_rho{rho_min}.npy")
    if use_cache and cache.exists():
        return np.load(cache)
    ff = np.load(scan_dir / "field_fluid.npy", mmap_mode="r")
    counts = np.zeros((2, ff.shape[0]))
    for i in range(ff.shape[0]):
        field = np.asarray(ff[i])
        phi = np.angle(field)
        vort = velocity.vortex_detection(phi, r=params.VORTEX_PLAQUETTE_RADIUS)
        x = (vort[:, 0] - phi.shape[-1] / 2) * 2 * params.D_REAL
        y = (vort[:, 1] - phi.shape[-2] / 2) * 2 * params.D_REAL
        w = params.VORTEX_WINDOW
        inside = (np.abs(x) < w) & (np.abs(y) < w)
        rho = gaussian_filter(np.abs(field) ** 2, params.VORTEX_RHO_SMOOTH)
        half = int(params.VORTEX_WINDOW / (2 * params.D_REAL))
        cy, cx = phi.shape[0] // 2, phi.shape[1] // 2
        rho0 = np.percentile(rho[cy - half : cy + half, cx - half : cx + half], 90)
        iy = np.clip(vort[:, 1].astype(int), 0, phi.shape[0] - 1)
        ix = np.clip(vort[:, 0].astype(int), 0, phi.shape[1] - 1)
        inside &= rho[iy, ix] > rho_min * rho0
        counts[0, i] = np.sum(inside & (vort[:, 2] > 0))
        counts[1, i] = np.sum(inside & (vort[:, 2] < 0))
    np.save(cache, counts)
    return counts


def vortex_number(scan_dir, use_cache: bool = True, rho_min=None) -> np.ndarray:
    """Total number of vortices near the impurity in every frame (Fig. 2a)."""
    return _mask_bad(scan_dir, _vortex_counts(scan_dir, use_cache, rho_min).sum(axis=0))


def vortex_pairs(scan_dir, use_cache: bool = True, rho_min=None) -> np.ndarray:
    """Number of vortex-antivortex pairs, min(N+, N-), in every frame.

    Phase noise produces isolated detections of a single charge; requiring both
    charges rejects most of them.
    """
    return _mask_bad(scan_dir, _vortex_counts(scan_dir, use_cache, rho_min).min(axis=0))


def impurity_center(scan_dir, frame: int = 0, smooth: float = 6.0):
    """Pixel position (row, col) of the impurity in the fluid image of one frame.

    Taken as the maximum of the (aligned) impurity-beam intensity.
    """
    from scipy.ndimage import gaussian_filter

    fd = np.load(Path(scan_dir) / "field_defect.npy", mmap_mode="r")
    rho = gaussian_filter(np.abs(_aligned_defect(np.asarray(fd[frame]), _shift(scan_dir))) ** 2, smooth)
    return np.unravel_index(np.argmax(rho), rho.shape)
