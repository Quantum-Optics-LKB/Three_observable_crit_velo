"""Fig. 1(d): impurity radius sigma/xi versus the impurity-beam power P_i, with its error bars.

sigma/xi is the value of ``data/pot_size.txt`` (Gaussian fit of the reconstructed potential on frame
``potential.FRAME``, see ``scripts/impurity_radius.py``). The error bar is the standard deviation of sigma/xi when
the same fit is repeated on frames 0 to 6 of the run (fluid nearly at rest), aberrant frames excluded.

Usage (from the repository root):

    python scripts/fig1_sigma.py --data-root Data_defect

Outputs ``results/sigma_over_xi.csv`` and ``figures/fig1d.{png,pdf}``. Panels (a)-(c) of Fig. 1 are drawings and an example image; they are not redrawn here.
"""

import argparse
import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from supervelo import params, potential, quality  # noqa: E402
from supervelo.figures import _soft  # noqa: E402

FRAMES = range(7)  # frames 0-6: fluid nearly at rest (beta <~ 0.1)


def sigma_spread(scan_dir):
    """Frames used, mean and standard deviation (ddof=1) of sigma/xi over frames 0-6, aberrant frames excluded."""
    bad = quality.bad_frames(scan_dir)
    frames = [f for f in FRAMES if f not in bad]
    s = np.array([potential.impurity_radius(scan_dir, frame=f) for f in frames])
    return frames, s.mean(), s.std(ddof=1)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", type=Path, default=ROOT / "Data_defect")
    p.add_argument("--results", type=Path, default=ROOT / "results")
    p.add_argument("--figures", type=Path, default=ROOT / "figures")
    args = p.parse_args()
    args.results.mkdir(exist_ok=True)
    args.figures.mkdir(exist_ok=True)

    sigma = dict(zip(params.SCANS_FIG4, np.loadtxt(ROOT / "data" / "pot_size.txt")))
    sigma[params.SCAN_FIG2] = params.SIGMA_FIG2
    power = dict(zip(params.SCANS_FIG4, params.POWERS_MW))
    rows = []
    for scan in params.SCANS_FIG4 + [params.SCAN_FIG2]:
        frames, mean, std = sigma_spread(args.data_root / scan)
        rows.append({"scan": scan, "power_mW": power.get(scan, ""), "sigma_over_xi": f"{sigma[scan]:.4f}",
                     "frames_used": " ".join(map(str, frames)), "mean_frames0-6": f"{mean:.4f}",
                     "std_frames0-6": f"{std:.4f}"})
        print(rows[-1], flush=True)
    with open(args.results / "sigma_over_xi.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    # Fig. 1(d): the six runs of Fig. 4 (P_i of the run of Fig. 2 is not known)
    r6 = rows[:len(params.SCANS_FIG4)]
    x = np.array([float(r["power_mW"]) for r in r6])
    y = np.array([float(r["sigma_over_xi"]) for r in r6])
    e = np.array([float(r["std_frames0-6"]) for r in r6])
    c = "tab:blue"
    fig, ax = plt.subplots(figsize=(2.6, 3.0), layout="constrained")
    ax.errorbar(x, y, yerr=e, color=c, marker="o", ms=7, mew=1.5, mfc=_soft(c), mec=c, lw=2, capsize=3,
                elinewidth=1.5)
    ax.set_xlabel(r"$P_\mathrm{i}$ (mW)")
    ax.set_ylabel(r"$\sigma/\xi$")
    ax.yaxis.set_label_position("right")
    ax.yaxis.tick_right()
    ax.set_xticks([80, 100])
    ax.set_yticks([4.5, 5.0, 5.5, 6.0, 6.5], ["4.5", "", "", "", "6.5"])
    ax.set_title("(d) Impurity radius", loc="left")
    fig.savefig(args.figures / "fig1d.png", dpi=300)
    fig.savefig(args.figures / "fig1d.pdf")
    print("saved", args.figures / "fig1d.pdf")


if __name__ == "__main__":
    main()
