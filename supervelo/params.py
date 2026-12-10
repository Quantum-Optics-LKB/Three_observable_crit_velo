"""Experimental constants and scan lists shared by the analysis.

Every number that used to be hard-coded in ``myrann_processing.py`` lives here.
"""

import numpy as np

# Optics
K0 = 2 * np.pi / 780e-9  # fluid beam wavenumber (rad/m)
KI = 2 * np.pi / 795e-9  # impurity beam wavenumber (rad/m)

# Pixel sizes (m)
D_REAL = 3.45e-6 * 2  # fluid camera, 2x binned
D_DEF = 1.1e-6  # impurity camera

# Registration of the impurity image on the fluid image. It is fitted on every scan
# (``observables.registration_shift``: impurity-beam maximum placed on the density hole at rest), because the
# alignment differs from run to run (up to ~25 px between the runs of the paper). The legacy shift of the
# original code, identical for all scans, is kept below for reference only.
REGISTRATION_SMOOTH = 6  # px, Gaussian smoothing of the images before locating the hole and the beam
REGISTRATION_WINDOW = (150, 200)  # (rows, cols) half-size of the search window around the image centre
# Legacy: the defect image is shifted by (BARY_FLUID - BARY_DEFECT) along each axis.
BARY_FLUID_PX = (614, 515)  # (x, y)
BARY_DEFECT_PX = (606, 523)  # (x, y)

# Scans of Fig. 1(d), 3 and 4, in order of increasing impurity power.
SCANS_FIG4 = [
    "08291714_scan_k_defect",
    "08291746_scan_k_defect",
    "08291752_scan_k_defect",
    "08291758_scan_k_defect",
    "08291809_scan_k_defect",
    "08291816_scan_k_defect",
]
POWERS_MW = [72, 77, 82, 88, 100, 104]

# Scan of Fig. 2 (a different data set from Fig. 4; to be confirmed by the authors).
SCAN_FIG2 = "08301817_scan_k_defect"

# Scans shown in Fig. 3 (indices into SCANS_FIG4: sigma/xi = 4.3, 5.8, 6.4).
SCANS_FIG3 = [SCANS_FIG4[0], SCANS_FIG4[3], SCANS_FIG4[5]]

# sigma / xi of the Fig. 2 run, from ``scripts/impurity_radius.py`` (same method as Fig. 1d)
SIGMA_FIG2 = 5.63

# Aberrant frames are detected automatically by ``quality.detect_bad_frames`` (mis-measured tilt of the
# fluid beam, empty fluid or impurity image) and set to NaN by ``observables``, so that they are dropped
# from every analysis. The thresholds below separate them unambiguously on the seven runs of the paper
# (valid frames: |beta_y| < 0.04 and image power within 2% of the neighbouring frames).
GLITCH_TILT_Y = 0.1  # |beta_y - median|, in units of c_s: transverse tilt of the fluid beam mis-measured
GLITCH_BETA_JUMP = 10.0  # |beta - running median of 5 frames|, in units of the median step of the scan
GLITCH_POWER = 0.5  # power of the fluid or impurity image below this fraction of its running median

# Frames to discard by hand, in addition to the automatic detection. The five frames of the Fig. 2 scan
# identified by eye are all found by the detection; the list is kept as a safeguard.
BAD_FRAMES = {
    SCAN_FIG2: [38, 56, 64, 70, 95],
}

# Vortex detection (see ``scan_k_tur_setup.vortices``)
VORTEX_PLAQUETTE_RADIUS = 5  # px
VORTEX_WINDOW = 1.5e-3  # m, half-width of the counting window around the impurity
# Detections inside the impurity core (phase undefined there) are rejected: the density
# smoothed over VORTEX_RHO_SMOOTH pixels must exceed VORTEX_RHO_MIN times the background.
# Smoothing is wide enough to keep the impurity hole but not the small vortex cores.
VORTEX_RHO_MIN = 0.1
VORTEX_RHO_SMOOTH = 8  # px

# Onset criterion shared by the hydrodynamic force (Fig. 2c) and the impurity velocity (Fig. 3), see
# ``thresholds.excess_onset``: departure from the mean sub-critical level by ONSET_NSIGMA standard deviations of
# the sub-critical fluctuations (both measured for beta < ONSET_NOISE_WINDOW), for ONSET_CONSECUTIVE points.
ONSET_NOISE_WINDOW = 0.2
ONSET_NSIGMA = 3.0
ONSET_CONSECUTIVE = 3

# Asymptotic critical Mach number of an impenetrable disk of large radius (Pham et al. 2005, Eq. 6 of the
# paper), drawn as the dashed line of Fig. 4.
BETA_C_INF = 0.36969705259
