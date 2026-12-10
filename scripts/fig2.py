"""Fig. 2 of the paper (run 08301817, sigma/xi = 5.63), in the format of the published figure (473 x 370 pt).

(a) number of vortices vs beta (current detection, core rejection), dashed line = beta_c(vortex)
(b) sqrt(rho)/sqrt(rho_0) at beta = 0 and a few frames after the onset, vortices with their sense of rotation
(c) force F_y (along the flow) and F_x (transverse), dashed line = beta_c(force)
(d) force density rho * d(rho_i)/dy at the same two frames

The critical Mach numbers are read from ``results/critical_betas_fig2_run.csv``: run ``scripts/run_analysis.py``
first. Usage (from the repository root):

    python scripts/fig2.py --data-root Data_defect

Output: ``figures/fig2.{pdf,png,svg}``.
"""

import argparse
import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from supervelo import observables, params, thresholds, velocity  # noqa: E402
from supervelo.thresholds import sort_by_beta  # noqa: E402

XI = 48e-6  # m, healing length of the exit plane
PX = params.D_REAL  # fluid camera pixel (m)
HALF_ROW, HALF_COL = 94, 188  # crop half-sizes (px): +-13.5 xi across the flow, +-27 xi along it
FRAMES_AFTER_ONSET = 2  # example image taken this many frames (in beta order) after the first pair

# --- format read in the published PDF -------------------------------------------------------------
W_PT, H_PT = 473.0, 370.0
FS_TICK, FS_LABEL, FS_SMALL = 20.7, 21.3, 19.7  # tick labels, panel labels, titles / colour-bar labels
FS_YLONG, FS_RTICK, FS_LEGEND = 15.5, 17.0, 16.0  # long y labels (as measured on the published figure), right-hand ticks
LW_CURVE, LW_DASH, LW_SPINE = 3.3, 2.36, 1.48
C_BLACK, C_GREEN, C_NAVY = "#272728", "#6ccd59", "#424186"
C_PLUS, C_MINUS = "#0084ff", "#ff313a"
AX_LEFT = dict(x=52.5, w=168.0, a_top=22.7, c_top=181.7, h=136.2)
AX_RIGHT = dict(x=(280.1, 357.1), w=69.0, top=(22.1, 179.8), h=137.4)
CBAR = dict(x=436.5, w=7.0, top=(22.0, 179.5), h=138.0)


def axes_pt(x, top, w, h):
    """Axes from a box given in points, measured from the top-left corner of the figure."""
    return plt.axes([x / W_PT, 1 - (top + h) / H_PT, w / W_PT, h / H_PT])


def crop(img, center):
    cy, cx = int(center[0]), int(center[1])
    return img[cy - HALF_ROW : cy + HALF_ROW, cx - HALF_COL : cx + HALF_COL]


def to_paper(a, sy, sx):
    """Code array [row, col] (col = flow axis) -> image with the paper axes (x horizontal, y vertical, up)."""
    z = a.T
    if sy < 0:
        z = z[::-1]
    if sx < 0:
        z = z[:, ::-1]
    return z


def vortices_in_frame(field, center):
    """Vortices of one frame near the impurity: rows, cols (px) and charges, core rejected."""
    phi = np.angle(field)
    vort = velocity.vortex_detection(phi, r=params.VORTEX_PLAQUETTE_RADIUS)
    rho = gaussian_filter(np.abs(field) ** 2, params.VORTEX_RHO_SMOOTH)
    half = int(params.VORTEX_WINDOW / (2 * PX))
    cy, cx = phi.shape[0] // 2, phi.shape[1] // 2
    rho0 = np.percentile(rho[cy - half : cy + half, cx - half : cx + half], 90)
    cols, rows, q = vort[:, 0], vort[:, 1], vort[:, 2]
    iy = np.clip(rows.astype(int), 0, phi.shape[0] - 1)
    ix = np.clip(cols.astype(int), 0, phi.shape[1] - 1)
    keep = (rho[iy, ix] > params.VORTEX_RHO_MIN * rho0) & (np.abs(rows - center[0]) < HALF_ROW) \
        & (np.abs(cols - center[1]) < HALF_COL)
    return rows[keep], cols[keep], q[keep]


def rotation_arrow(ax, x, y, ccw, color, radius=2.9):
    """Arc of ~260 degrees around (x, y) ending with an arrow head: sense of rotation of the vortex (y up).

    Counter-clockwise for the '+' vortex, clockwise for the '-' one; the arc opens on the side of the other
    vortex so that the two arcs do not overlap.
    """
    if ccw:
        t = np.deg2rad(np.linspace(-40, 220, 80))  # '+' on the left, opening towards the other vortex (right)
    else:
        t = np.deg2rad(np.linspace(220, -40, 80))
    px, py = x + radius * np.cos(t), y + radius * np.sin(t)
    ax.plot(px[:-2], py[:-2], color=color, lw=2.2, solid_capstyle="butt", zorder=5)
    ax.annotate("", xy=(px[-1], py[-1]), xytext=(px[-6], py[-6]), zorder=6,
                arrowprops=dict(arrowstyle="-|>", mutation_scale=9, color=color, lw=2.2, shrinkA=0, shrinkB=0))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", type=Path, default=ROOT / "Data_defect")
    ap.add_argument("--figures", type=Path, default=ROOT / "figures")
    ap.add_argument("--beta-max", type=float, default=0.8, help="upper limit of the beta axis")
    args = ap.parse_args()
    bmax = args.beta_max
    OUT = args.figures
    OUT.mkdir(parents=True, exist_ok=True)
    d = args.data_root / params.SCAN_FIG2

    with open(ROOT / "results" / "critical_betas_fig2_run.csv") as f:
        row = list(csv.DictReader(f))[0]
    bc_v, bc_f = float(row["vortex_first"]), float(row["force_first"])

    beta = observables.mach_number(d)
    n_vort = observables.vortex_number(d)
    pairs = observables.vortex_pairs(d)
    f_flow, f_trans = observables.drag_force(d)
    shift = observables.registration_shift(d)  # fitted on this run (supervelo)
    quiet = (beta < 0.2) & (beta > 0)
    f_flow, f_trans = f_flow - np.nanmean(f_flow[quiet]), f_trans - np.nanmean(f_trans[quiet])
    sign = np.sign(f_flow[np.nanargmax(np.abs(f_flow))])
    in_range = np.isfinite(beta) & (beta <= bmax)
    scale = 5.0 / np.nanmax(np.abs(f_flow[in_range]))  # arbitrary units: F_y maximum over the plotted range set to 5

    # example frames: beta = 0, and a few frames (in beta order) after the first pair
    order = [i for i in np.argsort(np.where(np.isfinite(beta), beta, np.inf)) if np.isfinite(beta[i])]
    onset_pos = next(k for k, i in enumerate(order) if pairs[i] >= 1 and beta[i] >= bc_v - 1e-6)
    frames = [order[0], order[onset_pos + FRAMES_AFTER_ONSET]]
    ff = np.load(d / "field_fluid.npy", mmap_mode="r")
    rho_0 = gaussian_filter(np.abs(np.asarray(ff[frames[0]])) ** 2, 6)
    cy0, cx0 = rho_0.shape[0] // 2, rho_0.shape[1] // 2
    window = rho_0[cy0 - 100 : cy0 + 100, cx0 - 150 : cx0 + 150]
    center = np.array(np.unravel_index(np.argmin(window), window.shape)) + np.array([cy0 - 100, cx0 - 150])  # hole at rest
    print(f"frames {frames} (beta {beta[frames[0]]:.3f}, {beta[frames[1]]:.3f}); onset at {bc_v}")

    # orientation: flow downward (the wake is below the hole), '+' vortex on the left
    f1 = np.asarray(ff[frames[1]])
    vr, vc, vq = vortices_in_frame(f1, center)
    rho_c = gaussian_filter(np.abs(crop(f1, center)) ** 2, 6)
    hole_col = np.unravel_index(np.argmin(rho_c), rho_c.shape)[1] + center[1] - HALF_COL
    sy = -1 if np.mean(vc) > hole_col else 1
    plus = vq > 0
    sx = -1 if (plus.any() and np.mean(vr[plus]) > center[0]) else 1
    print("vortices (row, col, charge):", [(int(a), int(b), int(c)) for a, b, c in zip(vr, vc, vq)], " sy, sx =", sy, sx)

    ext = (-HALF_ROW * PX / XI, HALF_ROW * PX / XI, -HALF_COL * PX / XI, HALF_COL * PX / XI)
    def force_density(i):
        rho_f = np.abs(np.asarray(ff[i])) ** 2
        fdi = np.load(d / "field_defect.npy", mmap_mode="r")[i]
        rd = np.roll(np.abs(np.flip(np.asarray(fdi), axis=0)[:, ::-1]) ** 2, shift, axis=(0, 1))
        return -np.gradient(rd, params.D_DEF)[1] * rho_f

    dens = [gaussian_filter(crop(force_density(i), center), 2) for i in frames]
    dens_max = np.percentile(np.abs(dens[1]), 99.8)

    plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "font.size": FS_TICK,
                         "axes.linewidth": LW_SPINE, "xtick.major.width": LW_SPINE, "ytick.major.width": LW_SPINE,
                         "xtick.major.size": 7, "ytick.major.size": 7, "mathtext.fontset": "custom",
                         "mathtext.rm": "Arial", "mathtext.it": "Arial:italic", "mathtext.default": "it"})
    fig = plt.figure(figsize=(W_PT / 72, H_PT / 72))

    # ---- (a) vortex number
    ax_a = axes_pt(AX_LEFT["x"], AX_LEFT["a_top"], AX_LEFT["w"], AX_LEFT["h"])
    b_s, n_s = sort_by_beta(beta, n_vort)
    ax_a.plot(b_s, n_s, color=C_BLACK, lw=LW_CURVE, solid_joinstyle="round")
    ax_a.axvline(bc_v, color=C_BLACK, lw=LW_DASH, ls=(0, (3.94, 0.98)))
    ax_a.set_xlim(0.0, bmax)
    ax_a.set_ylim(-1.08, max(8.5, np.nanmax(n_s[b_s <= bmax]) + 0.5))
    ax_a.set_yticks([0, 4, 8])
    ax_a.set_xticks([])
    ax_a.set_ylabel("Number of vortices", fontsize=FS_YLONG)
    ax_a.text(0.075, 0.82, "(a)", transform=ax_a.transAxes, fontsize=FS_LABEL, va="baseline")

    # ---- (c) force
    ax_c = axes_pt(AX_LEFT["x"], AX_LEFT["c_top"], AX_LEFT["w"], AX_LEFT["h"])
    b_s, fy, fx = sort_by_beta(beta, sign * f_flow * scale, sign * f_trans * scale)
    ax_c.plot(b_s, fy, color=C_GREEN, lw=LW_CURVE, label=r"$F_y$", solid_joinstyle="round")
    ax_c.plot(b_s, fx, color=C_NAVY, lw=LW_CURVE - 0.1, label=r"$F_x$", solid_joinstyle="round")
    ax_c.axvline(bc_f, color=C_GREEN, lw=LW_DASH, ls=(0, (3.94, 0.98)))
    ax_c.set_xlim(0.0, bmax)
    ax_c.set_ylim(-1.9, 5.45)
    ax_c.set_xticks([0.0, 0.7] if bmax <= 0.8 else [0.0, 0.5, 1.0])
    ax_c.set_yticks([0, 5])
    ax_c.set_xlabel(r"$\beta$", fontsize=FS_LABEL, labelpad=2)
    ax_c.set_ylabel(r"$F_{x,y}$ (a.u.)", fontsize=FS_YLONG)
    ax_c.text(0.075, 0.82, "(c)", transform=ax_c.transAxes, fontsize=FS_LABEL, va="baseline")
    ax_c.legend(loc="center left", bbox_to_anchor=(0.03, 0.5), frameon=False, fontsize=FS_LEGEND,
                handlelength=0.9, handletextpad=0.4, labelspacing=0.1)

    # ---- (b), (d) maps
    im_b = im_d = None
    for k, i in enumerate(frames):
        rho = np.abs(np.asarray(ff[i])) ** 2
        c = crop(rho, center)
        bg = np.percentile(gaussian_filter(rho, params.VORTEX_RHO_SMOOTH)[
            int(center[0]) - 120 : int(center[0]) + 120, int(center[1]) - 260 : int(center[1]) + 260], 90)
        amp = np.sqrt(np.clip(c / bg, 0, None))
        ax_b = axes_pt(AX_RIGHT["x"][k], AX_RIGHT["top"][0], AX_RIGHT["w"], AX_RIGHT["h"])
        im_b = ax_b.imshow(to_paper(amp, sy, sx), cmap="gray", vmin=0, vmax=1, origin="lower", extent=ext,
                           interpolation="none", aspect="auto")
        ax_b.set_title(r"$\beta=0$" if k == 0 else rf"$\beta\simeq{beta[i]:.1f}$", fontsize=FS_SMALL, pad=3)
        ax_d = axes_pt(AX_RIGHT["x"][k], AX_RIGHT["top"][1], AX_RIGHT["w"], AX_RIGHT["h"])
        im_d = ax_d.imshow(to_paper(sign * dens[k] / dens_max, sy, sx), cmap="viridis", vmin=0, vmax=1,
                           origin="lower", extent=ext, interpolation="none", aspect="auto")
        for a in (ax_b, ax_d):
            a.set_xlim(ext[0], ext[1])
            a.set_ylim(ext[2], ext[3])
            a.set_xticks([-10, 0, 10] if a is ax_d else [])
            a.set_yticks([-20, 0, 20])
            a.tick_params(axis="y", labelsize=FS_RTICK, length=5)
            a.tick_params(axis="x", labelsize=14.5, length=5, pad=2)  # small enough to keep "10" and "-10" apart
            if k == 1:
                a.set_yticklabels([])
        ax_d.set_xlabel(r"$x/\xi$", fontsize=FS_LABEL, labelpad=2)
        if k == 0:
            ax_b.set_ylabel(r"$y/\xi$", fontsize=FS_LABEL, labelpad=-2)
            ax_d.set_ylabel(r"$y/\xi$", fontsize=FS_LABEL, labelpad=-2)
            ax_b.text(0.14, 0.83, "(b)", transform=ax_b.transAxes, fontsize=FS_LABEL, color="k", va="baseline")
            ax_d.text(0.14, 0.83, "(d)", transform=ax_d.transAxes, fontsize=FS_LABEL, color="w", va="baseline")
        else:
            for ax_, color in ((ax_b, "k"), (ax_d, "w")):
                ax_.annotate("", xy=(0, 10.5), xytext=(0, 19.5), zorder=7,
                             arrowprops=dict(arrowstyle="-|>,head_length=0.6,head_width=0.35", color=color, lw=3,
                                             shrinkA=0, shrinkB=0))
            for r_, c_, q_ in zip(vr, vc, vq):
                x_p = sx * (r_ - center[0]) * PX / XI
                y_p = sy * (c_ - center[1]) * PX / XI
                col = C_PLUS if q_ > 0 else C_MINUS
                ax_b.plot(x_p, y_p, "v", ms=9, color=col, zorder=8)
                rotation_arrow(ax_b, x_p, y_p, ccw=q_ > 0, color=col)
                ax_b.text(x_p + (-4.6 if q_ > 0 else 4.6), y_p - 5.2, "+" if q_ > 0 else "−", fontsize=FS_LABEL,
                          color=col, ha="center", va="center", fontweight="bold")

    cb_b = fig.colorbar(im_b, cax=axes_pt(CBAR["x"], CBAR["top"][0], CBAR["w"], CBAR["h"]), ticks=[0, 1])
    cb_d = fig.colorbar(im_d, cax=axes_pt(CBAR["x"], CBAR["top"][1], CBAR["w"], CBAR["h"]), ticks=[0, 1])
    cb_b.set_label(r"$\sqrt{\rho}$", rotation=270, labelpad=18, fontsize=FS_SMALL)
    cb_d.set_label(r"$\rho\,\partial_y\rho_\mathrm{i}$", rotation=270, labelpad=18, fontsize=FS_SMALL)
    for cb in (cb_b, cb_d):
        cb.outline.set_linewidth(LW_SPINE)
        cb.ax.tick_params(width=LW_SPINE, length=4)

    name = "fig2"
    fig.savefig(OUT / f"{name}.pdf")
    plt.rcParams["svg.fonttype"] = "none"  # keep the text editable (Inkscape / Illustrator)
    fig.savefig(OUT / f"{name}.svg")
    fig.savefig(OUT / f"{name}.png", dpi=200)
    print("saved", OUT / f"{name}.pdf", "| beta_c vortex", bc_v, "force", bc_f, "| beta max", bmax)


if __name__ == "__main__":
    main()
