"""Compute the critical Mach numbers of the three observables and redraw Figs. 3 and 4.

Usage (from the repository root):

    python scripts/run_analysis.py --data-root Data_defect

Outputs ``results/critical_betas.csv`` and ``figures/fig{3,4}.{png,pdf}`` (Fig. 2: ``scripts/fig2.py``).
Nothing in the data folder is modified; heavy intermediate results go to ``cache/``.
"""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from supervelo import figures, observables, params, quality, thresholds, uncertainty  # noqa: E402

OBSERVABLES = ("vortex", "force", "velocity")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", type=Path, default=ROOT / "Data_defect")
    p.add_argument("--results", type=Path, default=ROOT / "results")
    p.add_argument("--figures", type=Path, default=ROOT / "figures")
    p.add_argument("--n-sigma", type=float, default=params.ONSET_NSIGMA,
                   help="onset of the force and of the impurity velocity: departure from the sub-critical "
                        "level in standard deviations of the sub-critical fluctuations (beta < "
                        f"{params.ONSET_NOISE_WINDOW}); see scripts/onset_sensitivity.py for other values")
    p.add_argument("--cs-rel-error", type=float, default=0.05,
                   help="ASSUMED relative uncertainty on the sound velocity c_s "
                        "(calibration error on beta); to be replaced by the measured value")
    p.add_argument("--no-figures", action="store_true")
    return p.parse_args()


def scan_onsets(scan_dir, args):
    """Critical Mach numbers of one scan: dict observable -> ``Onset``.

    The criterion is the same for every run: ``n_sigma`` standard deviations for the force and the
    impurity velocity (thresholds.excess_onset), a pair in two successive images for the vortex count.
    """
    beta, dv = observables.defect_velocity(scan_dir)
    f_flow, _ = observables.drag_force(scan_dir)
    beta_m = observables.mach_number(scan_dir)
    return {"vortex": thresholds.vortex_onset(beta_m, observables.vortex_pairs(scan_dir)),
            "force": thresholds.force_onset(beta_m, f_flow, n_sigma=args.n_sigma),
            "velocity": thresholds.velocity_onset(beta, dv, n_sigma=args.n_sigma)}


def scan_uncertainties(onsets, args):
    return {k: uncertainty.beta_c_uncertainty(onsets[k], args.cs_rel_error) for k in onsets}


def row(scan, power, s, onsets, unc):
    out = {"scan": scan, "power_mW": power, "sigma_over_xi": f"{s:.3f}"}
    for k in OBSERVABLES:
        out[f"{k}_first"] = f"{onsets[k].first:.3f}"
        out[f"{k}_last_before"] = f"{onsets[k].last_before:.3f}"
        out[f"{k}_err"] = f"{unc[k].total:.3f}"
        out[f"{k}_err_sampling"] = f"{unc[k].sampling:.3f}"
        out[f"{k}_err_calibration"] = f"{unc[k].calibration:.3f}"
    return out


def discard_aberrant_frames(scan_dirs, out_csv):
    """Detect the aberrant frames of every scan (quality.detect_bad_frames), report them and write a table.

    The detected frames are then dropped automatically by every observable (observables._mask_bad).
    """
    rows = []
    for d in scan_dirs:
        r = quality.report(d)
        rows += r
        print(f"[{d.name}] {len(r)} aberrant frame(s) discarded:", [x["frame"] for x in r], flush=True)
        for x in r:
            print(f"    frame {x['frame']:3d} (recorded beta {x['beta_recorded']:.3f}): {x['reasons']}")
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["scan", "frame", "beta_recorded", "reasons"])
        w.writeheader()
        w.writerows(rows)


def report_registration(scan_dirs, out_csv):
    """Registration of the impurity image on the fluid image, fitted on each scan (observables.registration_shift)."""
    rows = []
    for d in scan_dirs:
        s = observables.registration_shift(d)
        fixed = observables._fixed_shift()
        rows.append({"scan": d.name, "shift_rows": s[0], "shift_cols": s[1],
                     "legacy_fixed_rows": fixed[0], "legacy_fixed_cols": fixed[1]})
        print(f"[{d.name}] impurity image registration (rows, cols): {s} (legacy fixed shift {fixed})", flush=True)
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    args = parse_args()
    args.results.mkdir(exist_ok=True)
    args.figures.mkdir(exist_ok=True)
    all_scans = [args.data_root / s for s in params.SCANS_FIG4 + [params.SCAN_FIG2]]
    discard_aberrant_frames(all_scans, args.results / "bad_frames.csv")
    report_registration(all_scans, args.results / "registration.csv")
    sigma = np.loadtxt(ROOT / "data" / "pot_size.txt")

    rows = []
    table = {k: [] for k in OBSERVABLES}
    err = {k: [] for k in OBSERVABLES}
    velocity_bc = {}
    for scan, power, s in zip(params.SCANS_FIG4, params.POWERS_MW, sigma):
        print(f"[{scan}] {power} mW, sigma/xi = {s:.2f}", flush=True)
        on = scan_onsets(args.data_root / scan, args)
        unc = scan_uncertainties(on, args)
        rows.append(row(scan, power, s, on, unc))
        for k in OBSERVABLES:
            table[k].append(on[k].first)
            err[k].append(unc[k].total)
        velocity_bc[scan] = on["velocity"].first
        print("   ", {k: f"{on[k].first:.3f} +- {unc[k].total:.3f}" for k in OBSERVABLES})

    with open(args.results / "critical_betas.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    # Fig. 2 data set
    fig2_dir = args.data_root / params.SCAN_FIG2
    on2 = scan_onsets(fig2_dir, args)
    unc2 = scan_uncertainties(on2, args)
    print(f"[{params.SCAN_FIG2}] (Fig. 2)",
          {k: f"{on2[k].first:.3f} +- {unc2[k].total:.3f}" for k in OBSERVABLES})
    with open(args.results / "critical_betas_fig2_run.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row(params.SCAN_FIG2, "", params.SIGMA_FIG2, on2, unc2)))
        w.writeheader()
        w.writerow(row(params.SCAN_FIG2, "", params.SIGMA_FIG2, on2, unc2))

    if args.no_figures:
        return
    labels = [f"{sigma[params.SCANS_FIG4.index(s)]:.1f}" for s in params.SCANS_FIG3]
    figures.fig3(args.data_root, params.SCANS_FIG3, labels, velocity_bc, args.figures / "fig3.png")
    figures.fig4({k: np.array(v) for k, v in table.items()},
                 {k: np.array(v) for k, v in err.items()}, sigma, args.figures / "fig4.png",
                 extra={k: (params.SIGMA_FIG2, on2[k].first, unc2[k].total) for k in OBSERVABLES})


if __name__ == "__main__":
    main()
