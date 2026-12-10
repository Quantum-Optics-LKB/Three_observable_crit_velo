"""Sensitivity of the force and impurity-velocity onsets (Figs. 2c, 3 and 4) to the threshold n_sigma.

Both observables use the same criterion (``thresholds.excess_onset``); the paper uses n_sigma = 3 for every
run. The error bars on beta_c do not include this sensitivity, which is reported here separately.

    python scripts/onset_sensitivity.py --data-root Data_defect
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from supervelo import observables, params, thresholds  # noqa: E402

N_SIGMAS = (2.0, 2.5, 3.0, 3.5, 4.0, 5.0)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", type=Path, default=ROOT / "Data_defect")
    args = p.parse_args()

    scans = params.SCANS_FIG4 + [params.SCAN_FIG2]
    signals = {}
    for scan in scans:
        d = args.data_root / scan
        signals[scan] = {"force": (observables.mach_number(d), observables.drag_force(d)[0]),
                         "velocity": observables.defect_velocity(d)}
    for name, onset in (("force", thresholds.force_onset), ("velocity", thresholds.velocity_onset)):
        print(f"\n{name}: beta_c versus n_sigma")
        print("scan".ljust(26), *[f"{n:7.1f}" for n in N_SIGMAS])
        for scan in scans:
            beta, sig = signals[scan][name]
            print(scan.ljust(26), *[f"{onset(beta, sig, n_sigma=n).first:7.3f}" for n in N_SIGMAS])


if __name__ == "__main__":
    main()
