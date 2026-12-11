"""Critical-velocity onset criteria.

All three observables (vortex count, drag force, impurity velocity) are reduced
to the same question: at which Mach number beta does a signal first leave its
sub-critical behaviour? ``find_onset`` answers it for any signal.

* The hydrodynamic force (Fig. 2c) and the impurity velocity (Fig. 3) use the
  same criterion, ``excess_onset``: the signal must exceed its sub-critical level
  by ``n_sigma`` standard deviations of its sub-critical fluctuations, for three
  successive points.
* The vortex count (Fig. 2a) is an integer signal: the onset is the first pair
  seen in two successive frames (``vortex_onset``).
"""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import median_filter

from . import params


@dataclass
class Onset:
    """Critical Mach number found for one scan.

    ``first`` is the first beta at which the criterion is met (``consecutive``
    successive points); it is the value quoted and plotted. ``last_before`` is the
    point just before it, used for the sampling uncertainty (``uncertainty.py``).
    """

    first: float
    last_before: float

    @property
    def found(self) -> bool:
        return not np.isnan(self.first)


def sort_by_beta(beta, *signals):
    """Sort all signals by increasing beta and drop non-finite points."""
    beta = np.asarray(beta, dtype=float)
    keep = np.isfinite(beta)
    for s in signals:
        keep &= np.isfinite(s)
    order = np.argsort(beta[keep])
    return (beta[keep][order],) + tuple(np.asarray(s, float)[keep][order] for s in signals)


def find_onset(beta, excess, threshold, consecutive=3, beta_min=0.0) -> Onset:
    """First beta where ``excess > threshold`` for ``consecutive`` points in a row.

    Args:
        beta: increasing Mach numbers.
        excess: signal minus its baseline.
        threshold: scalar or array, same units as ``excess``.
        consecutive: number of successive points required (rejects isolated spikes).
        beta_min: ignore points below this Mach number.
    """
    above = excess > threshold
    for i in range(len(beta) - consecutive + 1):
        if beta[i] >= beta_min and above[i : i + consecutive].all():
            return Onset(beta[i], beta[i - 1] if i > 0 else np.nan)
    return Onset(np.nan, np.nan)


def robust_line(x, y, n_iter=5):
    """Straight-line fit with iterative 3-sigma (MAD) clipping. Returns (slope, offset)."""
    keep = np.ones_like(x, dtype=bool)
    for _ in range(n_iter):
        p = np.polyfit(x[keep], y[keep], 1)
        res = y - np.polyval(p, x)
        sigma = 1.4826 * np.median(np.abs(res[keep] - np.median(res[keep])))
        keep = np.abs(res) < 3 * max(sigma, 1e-3)
    return p


def excess_onset(
    beta,
    signal,
    n_sigma=params.ONSET_NSIGMA,
    noise_window=params.ONSET_NOISE_WINDOW,
    consecutive=params.ONSET_CONSECUTIVE,
) -> Onset:
    """Common onset criterion of the force and of the impurity velocity.

    The sub-critical level and the noise are the mean and the standard deviation
    of the signal for ``beta < noise_window`` (superfluid regime). The onset is the
    first ``beta >= noise_window`` at which the signal departs from this level by
    more than ``n_sigma`` times the noise, for ``consecutive`` successive points.
    The threshold thus adapts to the noise of each scan, whatever the units of the
    signal (arbitrary units for the force, units of c_s for the velocity).

    The direction of the departure is that of the largest excursion of the signal
    (after a 5-point running median, so that a single spike cannot decide it), which
    makes the criterion independent of the sign convention of the signal.
    """
    beta, signal = sort_by_beta(beta, signal)
    quiet = beta < noise_window
    base, noise = signal[quiet].mean(), signal[quiet].std()
    smooth = median_filter(signal, size=5, mode="nearest")
    sign = np.sign(smooth[np.argmax(np.abs(smooth - base))] - base)
    return find_onset(beta, sign * (signal - base), n_sigma * noise, consecutive, beta_min=noise_window)


def force_onset(beta, force, **kwargs) -> Onset:
    """Onset of the hydrodynamic force along the flow (Fig. 2c), see ``excess_onset``."""
    return excess_onset(beta, force, **kwargs)


def velocity_onset(beta, delta_v, **kwargs) -> Onset:
    """Onset of the impurity upstream motion (Fig. 3), see ``excess_onset``.

    The signal is the deviation ``delta_v - beta`` of Delta v_i / c_s from the
    superfluid line Delta v_i / c_s = beta (black line of Fig. 3).
    """
    beta = np.asarray(beta, dtype=float)
    return excess_onset(beta, np.asarray(delta_v, dtype=float) - beta, **kwargs)


def vortex_onset(beta, pairs, consecutive=2, beta_min=0.05) -> Onset:
    """Onset of vortex nucleation (Fig. 2a): first emission of a vortex-antivortex pair.

    ``pairs`` is the number of pairs per frame. A pair must be seen in
    ``consecutive`` successive frames above ``beta_min`` to count; isolated
    detections are phase noise.
    """
    beta, pairs = sort_by_beta(beta, pairs)
    return find_onset(beta, pairs, 0.5, consecutive, beta_min)
