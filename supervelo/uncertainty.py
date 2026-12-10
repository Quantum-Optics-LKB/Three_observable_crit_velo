"""Uncertainty on the critical Mach numbers, propagated from measurement limits.

For one scan and one observable, beta_c is obtained with a single, fixed criterion
(``thresholds``: 3 standard deviations for the force and the impurity velocity, a pair
in two successive images for the vortex count). Its standard uncertainty combines, in
quadrature, two independent contributions:

* **sampling**: beta_c is only known to within the gap between the last point
  below and the first point above the criterion (rectangular distribution,
  half-width = gap / 2, divided by sqrt(3) to give a standard uncertainty);
* **calibration**: beta = v0 / c_s, so a relative error ``cs_rel_error`` on the
  sound velocity moves beta_c proportionally (systematic, common to the three
  observables of a scan).

The sensitivity of beta_c to the choice of the threshold is not included in the
error bar; it is reported separately by ``scripts/onset_sensitivity.py``.
"""

from dataclasses import dataclass

import numpy as np


@dataclass
class Uncertainty:
    sampling: float
    calibration: float

    @property
    def total(self) -> float:
        return float(np.sqrt(self.sampling**2 + self.calibration**2))


def beta_c_uncertainty(nominal, cs_rel_error: float = 0.0) -> Uncertainty:
    """Combine the two contributions.

    Args:
        nominal: ``thresholds.Onset`` obtained with the criterion.
        cs_rel_error: relative uncertainty on the sound velocity c_s.
    """
    gap = nominal.first - nominal.last_before
    sampling = 0.0 if np.isnan(gap) else abs(gap) / 2 / np.sqrt(3)
    return Uncertainty(sampling, abs(nominal.first) * cs_rel_error)
