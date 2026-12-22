"""
RING_DETECT_2.0.py
==============
Detection of the Einstein ring on FITS images from the SLSim dataset.

NO Monte Carlo. NO MCMC. NO PSO.

The code:
  1. Reads the dataset FITS files
  2. Uses FULL_OBS (full image) or RING_ONLY (without source)
  3. Detects the ring via radial profile I(r) + angular sectors (ridge)
  4. Fits a circle (Taubin) or ellipse (Fitzgibbon) to the ridge -> yellow line
  5. The black dots are the flux maxima per sector
  6. Saves all detection parameters for comparison with true values

Adaptive parameters (computed automatically from each image):
  - r_max       -> 1.8 × detected theta_E_obs
  - umbral_ridge -> max(config, 10% of the ring peak)
  - LIM_IMG     -> (numPix/2) × pixel_scale (always the full image)

Ring selection:
  - r_excluir is FIXED and small (R_EXCLUIR_FACTOR x pixel_scale)
  - Among the candidate peaks of the radial profile, the one with
    the greatest azimuthal coverage (ring shape) is chosen, not just
    the one with the highest SNR. This avoids confusing core remnants
    with the real Einstein ring.
  - Empty bins in the radial profile (no pixels, common at small
    radii) are interpolated, avoiding spurious peaks from "false valleys".
  - If no genuine local peak exists in the radial profile
    (monotonic profile, no ring visible in that band), it is reported
    as es_anillo=False and theta_E_obs=NaN — no value is invented.

Output structure:
  Resultados_lentes_real/
  ├── sistema_000_/
  │   ├── tablas/deteccion_todas_bandas.csv
  │   ├── imagenes/
  │   │   ├── imagen_banda_g.npy
  │   │   └── ridge_banda_g.npz
  │   └── graficas/deteccion_banda_g.png
  └── GLOBAL_deteccion.csv
"""

import os, time
import numpy as np
import pandas as pd
from pathlib import Path
from astropy.io import fits
from scipy.ndimage import zoom as _ndi_zoom
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec


# ╔══════════════════════════════════════════════════════════════════╗
# ║   SECTION 1 — MAIN CONFIGURATION                                ║
# ╚══════════════════════════════════════════════════════════════════╝

# ── Paths ─────────────────────────────────────────────────────────
FITS_DIR  = Path("lens_synth_output")
SAVE_ROOT = Path("Resultados_lentes_mioos")

# ── How many systems to process ─────────────────────────────────────
# None = all | 2 = only the first 2
N_SISTEMAS = 39999

# ── Global CSV checkpoint ──────────────────────────────────────────
# How often (in number of systems) the PARTIAL GLOBAL_deteccion.csv is
# flushed to disk. RING_DETECT normally only writes the CSV at the END:
# if the job is cut off midway (walltime, cancellation), ALL progress
# was lost. With this, you lose at most the last CHECKPOINT_EVERY
# systems worth of progress.
# None or 0 = disabled (original behavior).
CHECKPOINT_EVERY = 1000

# ── Bands to analyze ─────────────────────────────────────────────
BANDS_TO_RUN = ["g", "r", "i", "z", "y"]
ALL_BANDS    = ["g", "r", "i", "z", "y"]

# ── Use RING_ONLY or FULL_OBS ─────────────────────────────────────
# False -> FULL_OBS (lens + source) — more realistic
# True  -> RING_ONLY (without the central lens galaxy)
USAR_RING_ONLY = False

# ── Detection parameters ───────────────────────────────────────
#
# Those marked [FIXED] are used the same for all systems.
# Those marked [MINIMUM] are the floor — the code can raise their value
# automatically depending on each image.

# [FIXED] Detection threshold in multiples of the background RMS.
#   3.0 -> astronomical standard
#   2.0 -> more sensitive (useful for bands Z, Y)
THRESHOLD_SIGMA = 3.0

# [MINIMUM] Ridge threshold in multiples of the RMS.
# The code uses max(this value × RMS, 10% of the ring peak).
UMBRAL_RIDGE_VIZ = 1.0

# [FIXED] Angular sectors for the ridge (black dots).
#   180 -> resolution of 2° per sector
#   360 -> resolution of 1° (more detail, slower)
N_SECTORES = 360

# [FIXED] Resolution of the radial profile I(r).
#   200 -> high resolution, better locates the peak
N_RBINS = 200

# [FIXED] Core exclusion radius in multiples of pixel_scale.
# Excludes only the point-like core of the lens galaxy (central PSF).
# Must be SMALLER than the dataset's minimum theta_E (0.501") to avoid
# accidentally excluding the ring in systems with small rings.
#   2.0 -> excludes 0.2 arcsec from the center (recommended)
R_EXCLUIR_FACTOR = 2.0

# [MINIMUM] Fraction of the half-width to search initially.
# After detecting the ring, r_max is recalculated as 1.8×theta_E_obs.
R_MAX_FACTOR = 0.85

# [FIXED] Gaussian smoothing of the yellow line (in number of points).
#   1.5 -> standard smoothing
SIGMA_SUAVIZADO = 1.5

# ── Image oversampling (upsampling) ─────────────────────────
# The data is noise-free with PSF=DELTA: the brightness profile is a
# smooth analytic function sampled at pixel_scale (0.1"/px). For
# small rings (theta_E ~ 0.5"-0.9", ring FWHM~0.1"), the ring
# occupies only 1-2 pixels, and the ridge position (pixel of maximum
# flux per sector) becomes quantized to that pixel size.
#
# Interpolating the image onto a finer grid (cubic spline) BEFORE
# detecting reconstructs that smooth function at higher resolution,
# without adding information -- it reduces ridge quantization for
# small rings. It does not create false positives: if there is no
# genuine local maximum in the original image, there is none in the
# interpolated version either (it is just a finer reconstruction of
# the same function).
#
# [FIXED] Oversampling factor. 1 = no change (original image).
#   4 -> 201x201 (0.1"/px) -> 804x804 (0.025"/px)
UPSAMPLE_FACTOR = 4

# ── Consensus across bands ──────────────────────────────────────────
# theta_E is ACHROMATIC: the ring is at the same radius in all 5 bands.
# After detecting all 5 bands of a system, theta_E_obs of the band with
# the HIGHEST SNR (among those with es_anillo=True) is taken as anchor.
# (The median is not used: if 3+ of 5 bands share the same spurious
# bias, the median would vote toward the wrong value. The highest-SNR
# band is the individual measurement least prone to contamination.)
# The other bands that deviate more than REFINEMENT_THRESHOLD from that
# anchor are re-processed, restricting the search to the corona
# [PRIOR_FACTOR_LO, PRIOR_FACTOR_HI] * anchor. This does NOT use
# theta_E_true — only information from the other bands of the SAME
# observation.

# [FIXED] Maximum relative deviation from the consensus allowed
# before re-processing a band.
#   0.15 -> 15%
REFINEMENT_THRESHOLD = 0.15

# [FIXED] Search corona around the consensus for reprocessing.
# Must be narrow enough to EXCLUDE spurious structures unrelated
# to the ring (e.g. the edge of the galaxy profile at ~3x theta_E),
# but wide enough to cover the normal dispersion between bands
# (~1-5% in correct detections).
#   [0.75, 1.3] -> allows +/-25-30%, much more than the typical dispersion
PRIOR_FACTOR_LO = 0.75
PRIOR_FACTOR_HI = 1.3

# ── Physical detector parameters (fixed for the whole dataset) ──
PIXEL_SCALE = 0.1    # arcsec/pixel
FWHM        = 0.05   # arcsec (delta PSF -> narrow Gaussian)

# ── Visual ────────────────────────────────────────────────────────
BG_COLOR     = '#000000'
TEXT_COLOR   = '#E8EEF4'
CMAP_LENSING = 'inferno'
COLOR_RIDGE  = 'black'
COLOR_FIT_LINE = 'yellow'

# LIM_IMG is calculated automatically from the size of each image:
#   LIM_IMG = (numPix / 2) * pixel_scale
# For 201×201 px at 0.1 arcsec/px -> LIM_IMG = 10.05 arcsec (full image)
# No need to configure it.

# ── Show additional panels in the figure ──────────────────────
MOSTRAR_PLANO_FUENTE = True   # False = only image + radial profile

# ── DPI of the figures ────────────────────────────────────────────
DPI = 150

plt.rcParams.update({
    'figure.facecolor': BG_COLOR, 'axes.facecolor': BG_COLOR,
    'axes.edgecolor': TEXT_COLOR, 'axes.labelcolor': TEXT_COLOR,
    'xtick.color': TEXT_COLOR, 'ytick.color': TEXT_COLOR,
    'text.color': TEXT_COLOR, 'legend.facecolor': '#111111',
    'legend.edgecolor': '#333333', 'legend.labelcolor': TEXT_COLOR,
    'savefig.facecolor': BG_COLOR, 'grid.color': '#333333',
})

BAND_COLORS = {"g":"#4FC3F7","r":"#81C784","i":"#FFD54F","z":"#FF8A65","y":"#CE93D8"}


# ╔══════════════════════════════════════════════════════════════════╗
# ║   SECTION 2 — GEOMETRIC FUNCTIONS (Taubin + Fitzgibbon)         ║
# ╚══════════════════════════════════════════════════════════════════╝

def _taubin_circle_fit(x, y, w=None):
    """Weighted algebraic circle fit (Taubin 1991)."""
    x = np.asarray(x, dtype=float); y = np.asarray(y, dtype=float)
    n = len(x)
    if n < 3: return float('nan'), float('nan'), float('nan'), float('nan')
    if w is None: w = np.ones(n)
    w = np.asarray(w, dtype=float) / np.sum(w)
    mx = float(np.sum(w*x)); my = float(np.sum(w*y))
    u = x - mx; v = y - my
    Suu = float(np.sum(w*u**2)); Svv = float(np.sum(w*v**2))
    Suv = float(np.sum(w*u*v))
    Suuu = float(np.sum(w*u**3)); Svvv = float(np.sum(w*v**3))
    Suvv = float(np.sum(w*u*v**2)); Svuu = float(np.sum(w*v*u**2))
    A = np.array([[Suu, Suv], [Suv, Svv]])
    b = np.array([0.5*(Suuu+Suvv), 0.5*(Svvv+Svuu)])
    try: uc, vc = np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        return float('nan'), float('nan'), float('nan'), float('nan')
    cx = uc+mx; cy = vc+my
    r = float(np.sqrt(uc**2+vc**2+Suu+Svv))
    dist = np.sqrt((x-cx)**2+(y-cy)**2)
    resid = float(np.sqrt(np.mean(w*(dist-r)**2)))
    return cx, cy, r, resid


def _fitzgibbon_ellipse_fit(x, y, w=None):
    """Guaranteed algebraic ellipse fit (Fitzgibbon 1999)."""
    x = np.asarray(x, dtype=float); y = np.asarray(y, dtype=float)
    n = len(x)
    if n < 5: return None
    if w is None: w = np.ones(n)
    W = np.diag(np.asarray(w, dtype=float)/np.sum(w)*n)
    D = np.column_stack([x**2, x*y, y**2, x, y, np.ones(n)])
    S = D.T @ W @ D
    C = np.zeros((6,6)); C[0,2]=2.0; C[2,0]=2.0; C[1,1]=-1.0
    try: eigvals, eigvecs = np.linalg.eig(np.linalg.inv(S)@C)
    except np.linalg.LinAlgError: return None
    eigvals = np.real(eigvals); eigvecs = np.real(eigvecs)
    mask = eigvals > 1e-10
    if not mask.any(): return None
    idx = np.argmin(eigvals[mask])
    a_vec = eigvecs[:, np.where(mask)[0][idx]]
    a, b, c, d, e, f = a_vec
    denom = b**2 - 4*a*c
    if abs(denom) < 1e-14 or denom >= 0: return None
    cx_e = (2*c*d-b*e)/denom; cy_e = (2*a*e-b*d)/denom
    num = 2*(a*e**2+c*d**2-b*d*e+denom*f)
    fac1 = np.sqrt((a-c)**2+b**2)
    ap = -np.sqrt(num*(a+c+fac1))/denom
    bp_ = -np.sqrt(num*(a+c-fac1))/denom
    if np.isnan(ap) or np.isnan(bp_) or ap<=0 or bp_<=0: return None
    sma = max(ap, bp_); smb = min(ap, bp_)
    theta_e = (0.0 if abs(b)<1e-14 and a<c
               else (np.pi/2 if abs(b)<1e-14 else 0.5*np.arctan2(b,a-c)))
    ecc = float(np.sqrt(max(1.0-(smb/sma)**2, 0.0))) if sma>0 else float('nan')
    r_ell = np.sqrt(
        ((x-cx_e)*np.cos(theta_e)+(y-cy_e)*np.sin(theta_e))**2/sma**2
      + (-(x-cx_e)*np.sin(theta_e)+(y-cy_e)*np.cos(theta_e))**2/smb**2)
    resid_e = float(np.sqrt(np.mean((r_ell-1.0)**2))*sma)
    return {"cx":float(cx_e),"cy":float(cy_e),"sma":float(sma),"smb":float(smb),
            "theta":float(theta_e),"ecc":ecc,"resid":resid_e}


# ╔══════════════════════════════════════════════════════════════════╗
# ║   SECTION 3 — RING DETECTION                                    ║
# ╚══════════════════════════════════════════════════════════════════╝

def detect_einstein_ring(image, pixel_scale, fwhm,
                         threshold_sigma=3.0,
                         n_rbins=200,
                         n_sectores=180,
                         r_excluir_factor=6.0,
                         r_max_factor=0.85,
                         umbral_ridge=1.0,
                         r_prior=None,
                         prior_factor_lo=0.75,
                         prior_factor_hi=1.3,
                         upsample_factor=1):
    """
    Einstein ring detection — radial profile I(r) + sectorial ridge.
    All key parameters adapt automatically to each image.

    r_prior: if provided (radius in arcsec — comes from the CONSENSUS
    among the other bands of the SAME system, not from theta_E_true),
    restricts the candidate peaks to the corona
    [prior_factor_lo, prior_factor_hi]*r_prior.
    theta_E is achromatic: the ring is at the same radius in all
    bands, so this is information from the observation itself, not
    from the true value.

    upsample_factor: if > 1, interpolates the image (cubic spline) onto
    a finer grid before detecting, and adjusts pixel_scale
    accordingly. Reduces ridge quantization for small rings
    (see UPSAMPLE_FACTOR in the configuration). Does not add
    information: if there is no signal in the original image, there
    is none after interpolating either.
    """
    _pixel_scale_orig = pixel_scale
    if upsample_factor and upsample_factor > 1:
        image       = _ndi_zoom(image, upsample_factor, order=3)
        pixel_scale = pixel_scale / float(upsample_factor)

    ny, nx = image.shape
    _nan   = float("nan")

    # Coordinate grid in arcsec
    cx0, cy0 = nx/2.0, ny/2.0
    x_arr = (np.arange(nx)-cx0)*pixel_scale
    y_arr = (np.arange(ny)-cy0)*pixel_scale
    xx, yy = np.meshgrid(x_arr, y_arr)
    rr     = np.sqrt(xx**2+yy**2)
    phi    = np.arctan2(yy, xx)

    # Background RMS (image edges)
    margin        = max(int(0.08*min(ny,nx)), 3)
    borde         = np.concatenate([
        image[:margin,:].ravel(), image[-margin:,:].ravel(),
        image[:,:margin].ravel(), image[:,-margin:].ravel()])
    rms_borde       = max(float(np.std(borde)), 1e-12)
    npix_brillantes = int((image>threshold_sigma*rms_borde).sum())

    # Initial r_max: fraction of the half-width
    r_max_img = (min(nx,ny)/2.0 * r_max_factor) * pixel_scale
    img_pos   = np.clip(image, 0.0, None)

    _ret_false = {
        "es_anillo":False,"theta_E_obs":_nan,"cx_fit":_nan,"cy_fit":_nan,
        "shape_fit":"none","sma_fit":_nan,"smb_fit":_nan,"theta_fit":0.0,
        "excentricidad":0.0,"residuo_fit":_nan,"n_blobs":0,
        "lente_x_est":0.0,"lente_y_est":0.0,
        "anillo_cx_est":0.0,"anillo_cy_est":0.0,
        "snr_anillo":0.0,"contraste_anillo":0.0,
        "circularidad":0.0,"fraccion_arco":0.0,
        "anchura_pico":_nan,"npix_brillantes":npix_brillantes,
        "ridge_coverage":0.0,"perfil_azimuthal":np.zeros(72).tolist(),
        "ridge_x":np.array([]),"ridge_y":np.array([]),
        "ridge_phi":np.array([]),"ridge_w":np.array([]),
        "rms_borde":rms_borde,"r_excluir":r_excluir_factor*_pixel_scale_orig,
        "r_inner_corona":_nan,"r_outer_corona":_nan,
        "corona_halfwidth":_nan,"r_max_img":r_max_img,
        "profile_I":np.zeros(n_rbins),"r_cents":np.zeros(n_rbins),
        "snr_I":np.zeros(n_rbins),
    }

    # ── STEP 0: Core exclusion radius ────────────────────
    # FIXED and small value: excludes only the point-like core of the
    # lens galaxy (central PSF). Adaptive logic is not used because
    # for systems with small theta_E (~0.5"), an adaptive r_excluir
    # based on "first minimum of the profile" can fall in the outer halo
    # (3-6 arcsec) and exclude the real ring from the search.
    r_excluir = r_excluir_factor * _pixel_scale_orig

    # ── STEP 1: Fine radial profile I(r) ──────────────────────────
    r_edges   = np.linspace(0.0, r_max_img, n_rbins+1)
    r_cents   = 0.5*(r_edges[:-1]+r_edges[1:])
    profile_I = np.zeros(n_rbins)
    _counts   = np.zeros(n_rbins, dtype=int)
    for k in range(n_rbins):
        mk = (rr>=r_edges[k])&(rr<r_edges[k+1])
        _counts[k] = int(mk.sum())
        if _counts[k]>0: profile_I[k] = float(np.mean(img_pos[mk]))

    # At small radii, the bin width can be smaller than the pixel grid
    # spacing, leaving empty bins (count=0) with profile_I=0. Those
    # artificial zeros create "false valleys" that generate spurious
    # local peaks right after r_excluir (this was the cause of the
    # theta_E_obs~0.4-0.46" cluster in bands I/Z/Y). They are linearly
    # interpolated from the nearest non-empty bins.
    _empty = _counts == 0
    if _empty.any() and (~_empty).any():
        _valid = np.where(~_empty)[0]
        profile_I[_empty] = np.interp(np.where(_empty)[0], _valid, profile_I[_valid])

    snr_I  = profile_I / rms_borde
    i_exc  = int(np.searchsorted(r_cents, r_excluir))
    i_max  = int(0.90 * n_rbins)
    if i_exc >= i_max: return _ret_false

    snr_anular = snr_I[i_exc:i_max]
    r_anular   = r_cents[i_exc:i_max]
    if len(snr_anular) < 3: return _ret_false

    _soft = max(1.5, threshold_sigma*0.5)
    if snr_anular.max() < _soft: return _ret_false

    # Find all local peaks outside the core
    picos = []
    for k in range(1, len(snr_anular)-1):
        if (snr_anular[k] > snr_anular[k-1] and
                snr_anular[k] > snr_anular[k+1] and
                snr_anular[k] >= _soft):
            picos.append((k, float(snr_anular[k]), float(r_anular[k])))
    if not picos:
        # No genuine local peaks = no detectable ring in this
        # band/image. Do NOT use argmax as a fallback: the argmax of a
        # monotonically decreasing profile (galaxy without a visible
        # ring) always falls right after r_excluir, giving false positives.
        return _ret_false

    # Prefer peaks that exceed the full threshold_sigma
    picos_fuertes = [p for p in picos if p[1] >= threshold_sigma]
    if picos_fuertes:
        picos = picos_fuertes
    picos.sort(key=lambda t: -t[1])

    # ── Cross-band consensus filter (r_prior) ────────────────
    # If r_prior is provided (median of theta_E_obs from the other bands
    # of the same system), restrict the candidates to the corona
    # [prior_factor_lo, prior_factor_hi]*r_prior. theta_E is achromatic,
    # so the real ring MUST be in that corona in all bands.
    # If no candidate falls in the corona, the original list is kept
    # (a detection is not forced where there is nothing).
    if r_prior is not None and r_prior > 0:
        _r_lo = prior_factor_lo * r_prior
        _r_hi = prior_factor_hi * r_prior
        _picos_en_prior = [p for p in picos if _r_lo <= p[2] <= _r_hi]
        if _picos_en_prior:
            picos = _picos_en_prior
        else:
            # No candidate falls where the consensus (another band)
            # indicates the ring should be: this band has no
            # measurable signal there. Better to report no detection
            # than to return the spurious peak without restriction.
            return _ret_false

    # ── Final selection by azimuthal coverage ────────────────────
    # An Einstein ring is an ANNULAR structure: flux is present at
    # (nearly) all angles at that radius. A core remnant or a point
    # asymmetry does NOT cover all angles. Among the strongest
    # candidate peaks, the azimuthal coverage of each is computed and
    # the one with ring shape is prioritized
    # (coverage >= 0.15, same criterion used in es_anillo).
    _n_quick = 36
    _sec_w_q = 2.0 * np.pi / _n_quick

    def _cobertura_pico(k_rel):
        i_abs    = i_exc + k_rel
        peak_val = float(profile_I[i_abs])
        r_pk     = float(r_anular[k_rel])
        half     = 0.5 * peak_val
        l_, r_   = i_abs, i_abs
        for j in range(i_abs, max(i_exc-1, 0), -1):
            if profile_I[j] < half: l_ = j; break
        for j in range(i_abs, min(i_max+1, n_rbins)):
            if profile_I[j] < half: r_ = j; break
        hw = max(0.5*(r_cents[r_]-r_cents[l_]), 3.0*_pixel_scale_orig)
        r_in  = max(r_pk-hw, r_excluir)
        r_out = min(r_pk+hw, r_max_img)
        region_q = (rr>=r_in) & (rr<=r_out)
        if not region_q.any(): return 0.0
        umbral_q = max(umbral_ridge*rms_borde, peak_val*0.10)
        cov = 0
        for kk in range(_n_quick):
            phi0=-np.pi+kk*_sec_w_q; phi1=phi0+_sec_w_q
            sm = region_q & (phi>=phi0) & (phi<phi1)
            if not sm.any(): continue
            if img_pos[sm].max() >= umbral_q: cov += 1
        return cov / _n_quick

    _candidatos = picos[:5]   # evaluate at most the 5 strongest peaks
    _evaluados  = [(p, _cobertura_pico(p[0])) for p in _candidatos]
    _buenos     = [(p,c) for p,c in _evaluados if c >= 0.15]
    if _buenos:
        _buenos.sort(key=lambda pc: -pc[0][1])  # highest SNR among the annular candidates
        k_pk, snr_ring, theta_E_obs = _buenos[0][0]
    else:
        k_pk, snr_ring, theta_E_obs = _candidatos[0]

    i_pk_abs = i_exc + k_pk
    peak_I   = float(profile_I[i_pk_abs])

    # Peak contrast and width
    centro_I  = float(np.mean(img_pos[rr<=r_excluir])) if (rr<=r_excluir).any() else rms_borde
    contraste = peak_I / max(centro_I, rms_borde, 1e-12)
    half_I    = 0.5 * peak_I
    l_I, r_I  = i_pk_abs, i_pk_abs
    for j in range(i_pk_abs, max(i_exc-1, 0), -1):
        if profile_I[j] < half_I: l_I = j; break
    for j in range(i_pk_abs, min(i_max+1, n_rbins)):
        if profile_I[j] < half_I: r_I = j; break
    anchura_pico = float(r_cents[r_I] - r_cents[l_I])

    # ── Post-detection adaptive parameters ─────────────────────
    # r_max: only search up to 1.8× the detected ring radius
    r_max_img = min(r_max_img, theta_E_obs * 1.8)
    # umbral_ridge: max(configured minimum, 10% of the ring peak)
    _umbral_ridge_adaptativo = max(umbral_ridge * rms_borde, peak_I * 0.10)

    # ── STEP 2: Sectorial ridge (black dots) ───────────────────
    # Searches within a narrow radial corona around the ring.
    _corona_hw     = max(anchura_pico * 0.65, 3.0 * _pixel_scale_orig)
    r_inner_corona = max(theta_E_obs - _corona_hw, r_excluir)
    r_outer_corona = min(theta_E_obs + _corona_hw, r_max_img)

    sec_w         = 2.0 * np.pi / n_sectores
    region_valida = (rr >= r_inner_corona) & (rr <= r_outer_corona)
    ridge_x=[]; ridge_y=[]; ridge_phi=[]; ridge_w=[]; perfil_az=np.zeros(72)

    for k in range(n_sectores):
        phi0     = -np.pi + k*sec_w; phi1 = phi0+sec_w; phi_mid = 0.5*(phi0+phi1)
        sec_mask = region_valida & (phi>=phi0) & (phi<phi1)
        if not sec_mask.any(): continue
        flujos   = img_pos[sec_mask]
        idx_max  = int(np.argmax(flujos)); f_max = float(flujos[idx_max])
        if f_max < _umbral_ridge_adaptativo: continue
        xc = float(xx[sec_mask][idx_max]); yc = float(yy[sec_mask][idx_max])
        rc = float(np.sqrt(xc**2+yc**2))
        if rc < r_excluir or rc > r_max_img: continue
        ridge_x.append(xc); ridge_y.append(yc)
        ridge_phi.append(phi_mid); ridge_w.append(f_max)
        bin72 = int((phi_mid+np.pi)/(2*np.pi)*72) % 72
        perfil_az[bin72] = max(perfil_az[bin72], f_max)

    pmax = float(perfil_az.max())
    if pmax > 0: perfil_az = perfil_az / pmax

    n_ridge        = len(ridge_x)
    ridge_coverage = n_ridge / n_sectores
    circularidad   = float(ridge_coverage)
    fraccion_arco  = circularidad
    anillo_cx      = float(np.mean(ridge_x)) if ridge_x else 0.0
    anillo_cy      = float(np.mean(ridge_y)) if ridge_y else 0.0

    # ── STEP 3: Geometric fit -> yellow line ────────────────
    cx_fit=0.0; cy_fit=0.0; sma_fit=float(theta_E_obs); smb_fit=float(theta_E_obs)
    theta_fit=0.0; ecc_fit=0.0; resid_fit=_nan; shape_fit="circle"

    if n_ridge >= 3:
        rx=np.array(ridge_x); ry=np.array(ridge_y); rw=np.array(ridge_w)

        cx_c, cy_c, r_c, resid_c = _taubin_circle_fit(rx, ry, w=rw)
        if not np.isnan(r_c) and r_excluir < r_c < r_max_img*1.1:
            cx_fit=float(cx_c); cy_fit=float(cy_c); sma_fit=float(r_c)
            smb_fit=float(r_c); resid_fit=float(resid_c)
            theta_E_obs=float(r_c); shape_fit="circle"

        if n_ridge >= 5:
            ell = _fitzgibbon_ellipse_fit(rx, ry, w=rw)
            if (ell is not None and not np.isnan(ell["resid"])
                    and ell["sma"]>r_excluir and ell["sma"]<r_max_img*1.2
                    and ell["ecc"]<0.95 and ell["smb"]>r_excluir*0.3):
                resid_ref = resid_c if not np.isnan(resid_c) else 999.0
                if ell["resid"] < 0.99*resid_ref:
                    cx_fit=float(ell["cx"]); cy_fit=float(ell["cy"])
                    sma_fit=float(ell["sma"]); smb_fit=float(ell["smb"])
                    theta_fit=float(ell["theta"]); ecc_fit=float(ell["ecc"])
                    resid_fit=float(ell["resid"])
                    theta_E_obs=float(np.sqrt(max(sma_fit*smb_fit, 0.0)))
                    shape_fit="ellipse"

    _min_r    = max(r_excluir, 5.0*fwhm)
    es_anillo = (snr_ring>=threshold_sigma and theta_E_obs>_min_r and ridge_coverage>=0.15)

    return {
        "es_anillo"        : es_anillo,
        "theta_E_obs"      : float(theta_E_obs),
        "cx_fit"           : float(cx_fit),
        "cy_fit"           : float(cy_fit),
        "shape_fit"        : shape_fit,
        "sma_fit"          : float(sma_fit),
        "smb_fit"          : float(smb_fit),
        "theta_fit"        : float(theta_fit),
        "excentricidad"    : float(ecc_fit),
        "residuo_fit"      : float(resid_fit) if not np.isnan(resid_fit) else _nan,
        "n_blobs"          : n_ridge,
        "lente_x_est"      : 0.0, "lente_y_est": 0.0,
        "anillo_cx_est"    : anillo_cx, "anillo_cy_est": anillo_cy,
        "snr_anillo"       : float(snr_ring),
        "contraste_anillo" : float(contraste),
        "circularidad"     : float(circularidad),
        "fraccion_arco"    : float(circularidad),
        "anchura_pico"     : float(anchura_pico),
        "npix_brillantes"  : npix_brillantes,
        "ridge_coverage"   : float(ridge_coverage),
        "perfil_azimuthal" : perfil_az.tolist(),
        "ridge_x"          : np.array(ridge_x),
        "ridge_y"          : np.array(ridge_y),
        "ridge_phi"        : np.array(ridge_phi),
        "ridge_w"          : np.array(ridge_w),
        "rms_borde"        : rms_borde,
        "r_excluir"        : r_excluir,
        "r_inner_corona"   : r_inner_corona,
        "r_outer_corona"   : r_outer_corona,
        "corona_halfwidth"  : _corona_hw,
        "r_max_img"        : r_max_img,
        "profile_I"        : profile_I,
        "r_cents"          : r_cents,
        "snr_I"            : snr_I,
    }


# ╔══════════════════════════════════════════════════════════════════╗
# ║   SECTION 4 — SMOOTHING (yellow line)                          ║
# ╚══════════════════════════════════════════════════════════════════╝

def _smooth_gaussian(a, sig=1.5, wrap=True):
    """1D Gaussian smoothing with optional circular edge wrapping."""
    k = max(3, int(4*sig)|1); h = k//2
    kern = np.exp(-0.5*(np.arange(-h,h+1)/sig)**2); kern /= kern.sum()
    if wrap: ext = np.concatenate([a[-h:], a, a[:h]])
    else:    ext = np.concatenate([a[:h][::-1], a, a[-h:][::-1]])
    return np.convolve(ext, kern, mode='valid')


# ╔══════════════════════════════════════════════════════════════════╗
# ║   SECTION 5 — PLOTTING                                          ║
# ╚══════════════════════════════════════════════════════════════════╝

def plot_deteccion(image, ring_info, band, sys_id, theta_E_true,
                   save_path, usar_ring_only=False):
    """
    Figure with 3 panels:
      Left   : observed image + black dots + yellow line
      Center : radial profile SNR(r)
      Right  : azimuthal profile (angular coverage)
    """
    # Field of view calculated from the actual image size
    ny_img, nx_img = image.shape
    LIM_IMG = (min(ny_img, nx_img) / 2.0) * PIXEL_SCALE
    ext = [-LIM_IMG, LIM_IMG, -LIM_IMG, LIM_IMG]

    if MOSTRAR_PLANO_FUENTE:
        fig = plt.figure(figsize=(16, 5.5), constrained_layout=True)
        gs  = gridspec.GridSpec(1, 3, figure=fig, width_ratios=[2, 1.4, 1.2],
                                wspace=0.3)
        ax_img = fig.add_subplot(gs[0])
        ax_rad = fig.add_subplot(gs[1])
        ax_az  = fig.add_subplot(gs[2], projection='polar')
    else:
        fig, (ax_img, ax_rad) = plt.subplots(1, 2, figsize=(12, 5.5),
                                              constrained_layout=True)
        ax_az = None

    # ── Left panel: image + detection ──────────────────────
    img_log = np.log10(np.clip(image, 1e-10, None))
    im = ax_img.imshow(img_log, origin='lower', cmap=CMAP_LENSING, extent=ext)
    plt.colorbar(im, ax=ax_img, label='log₁₀(flux)', fraction=0.046)

    if not np.isnan(theta_E_true):
        th = np.linspace(0, 2*np.pi, 400)
        ax_img.plot(theta_E_true*np.cos(th), theta_E_true*np.sin(th),
                    color='red', lw=1.2, ls=':', alpha=0.7,
                    label=f'θ_E_true={theta_E_true:.3f}"')

    rx = ring_info.get('ridge_x', np.array([]))
    ry = ring_info.get('ridge_y', np.array([]))
    rp = ring_info.get('ridge_phi', np.array([]))
    n_ridge   = len(rx)
    ridge_cov = ring_info.get('ridge_coverage', 0.0)

    if n_ridge >= 3:
        _ord = np.argsort(rp)
        _rx  = rx[_ord]; _ry = ry[_ord]; _rp = rp[_ord]

        ax_img.scatter(_rx, _ry, c=COLOR_RIDGE, s=10, alpha=0.85,
                       zorder=8, label=f'Detected ring ({ridge_cov*100:.0f}%)')

        if ridge_cov > 0.55:
            _xs = _smooth_gaussian(_rx, sig=SIGMA_SUAVIZADO, wrap=True)
            _ys = _smooth_gaussian(_ry, sig=SIGMA_SUAVIZADO, wrap=True)
            _xp = np.append(_xs, _xs[0]); _yp = np.append(_ys, _ys[0])
        else:
            _t0 = np.linspace(0,1,len(_rx)); _t1 = np.linspace(0,1,len(_rx)*12)
            _xd = np.interp(_t1,_t0,_rx); _yd = np.interp(_t1,_t0,_ry)
            _xp = _smooth_gaussian(_xd, sig=1.0, wrap=False)[:len(_xd)]
            _yp = _smooth_gaussian(_yd, sig=1.0, wrap=False)[:len(_yd)]

        ax_img.plot(_xp, _yp, color=COLOR_FIT_LINE, lw=2.2, alpha=0.92,
                    zorder=9, label=f'Ring shape ({ridge_cov*100:.0f}%)')

    tE_obs  = ring_info.get('theta_E_obs', float('nan'))
    shape   = ring_info.get('shape_fit', 'none')
    sma     = ring_info.get('sma_fit', float('nan'))
    smb     = ring_info.get('smb_fit', float('nan'))
    cx_f    = ring_info.get('cx_fit', 0.0)
    cy_f    = ring_info.get('cy_fit', 0.0)
    theta_f = ring_info.get('theta_fit', 0.0)

    if not np.isnan(tE_obs) and tE_obs > 0:
        th = np.linspace(0, 2*np.pi, 400)
        if shape=='ellipse' and not np.isnan(sma) and not np.isnan(smb):
            x_ell=sma*np.cos(th); y_ell=smb*np.sin(th)
            x_rot=cx_f+x_ell*np.cos(theta_f)-y_ell*np.sin(theta_f)
            y_rot=cy_f+x_ell*np.sin(theta_f)+y_ell*np.cos(theta_f)
            ax_img.plot(x_rot, y_rot, color='cyan', lw=1.5, ls='--',
                        alpha=0.7, label=f'Fitted ellipse θ_E={tE_obs:.3f}"')
        else:
            ax_img.plot(tE_obs*np.cos(th), tE_obs*np.sin(th),
                        color='cyan', lw=1.5, ls='--', alpha=0.7,
                        label=f'Fitted circle θ_E={tE_obs:.3f}"')

    es    = ring_info.get('es_anillo', False)
    snr   = ring_info.get('snr_anillo', float('nan'))
    cov   = ring_info.get('ridge_coverage', float('nan'))
    exc   = ring_info.get('excentricidad', float('nan'))
    err   = (abs(tE_obs-theta_E_true)
             if not np.isnan(tE_obs) and not np.isnan(theta_E_true)
             else float('nan'))

    def _fv(v, d=4):
        try: vv=float(v); return f"{vv:.{d}f}" if not np.isnan(vv) else "N/A"
        except: return "N/A"

    txt = (f"es_anillo   : {es}\n"
           f"θ_E_obs     : {_fv(tE_obs)} arcsec\n"
           f"θ_E_true    : {_fv(theta_E_true)} arcsec\n"
           f"Δ           : {_fv(err)} arcsec\n"
           f"SNR         : {_fv(snr,1)}\n"
           f"coverage    : {_fv(cov,2)}\n"
           f"shape       : {shape}\n"
           f"eccen.      : {_fv(exc,4)}\n"
           f"n_sectores  : {n_ridge}/{N_SECTORES}")

    ax_img.text(0.98, 0.02, txt, transform=ax_img.transAxes,
                fontsize=7, va='bottom', ha='right',
                bbox=dict(boxstyle='round,pad=0.4', facecolor='#050510',
                          edgecolor='#4a90d9', alpha=0.88),
                color='#e0e8ff', family='monospace')

    ax_img.set_xlim([-LIM_IMG, LIM_IMG]); ax_img.set_ylim([-LIM_IMG, LIM_IMG])
    ax_img.set_xlabel("arcsec"); ax_img.set_ylabel("arcsec")
    src_label = "RING_ONLY" if usar_ring_only else "FULL_OBS"
    ax_img.set_title(f"Image plane — Band {band.upper()} ({src_label})\n"
                     f"(black=ridge · yellow=fit · red=θ_E_true · cyan=fit)",
                     fontsize=8)
    ax_img.legend(loc='upper left', fontsize=6.5, markerscale=3)

    # ── Center panel: radial profile SNR(r) ──────────────────────
    profile_I = ring_info.get('profile_I', None)
    r_cents_p = ring_info.get('r_cents', None)
    snr_I     = ring_info.get('snr_I', None)
    r_excluir = ring_info.get('r_excluir', 0.0)
    r_max_p   = ring_info.get('r_max_img', LIM_IMG)
    r_in      = ring_info.get('r_inner_corona', float('nan'))
    r_out     = ring_info.get('r_outer_corona', float('nan'))

    if profile_I is not None and r_cents_p is not None:
        ax_rad.plot(r_cents_p, snr_I if snr_I is not None else profile_I,
                    color='white', lw=1.2, label='SNR(r)')
        ax_rad.axvline(r_excluir, color='gray', lw=0.8, ls=':',
                       label=f'r_excluir={r_excluir:.2f}"')
        if not np.isnan(tE_obs):
            ax_rad.axvline(tE_obs, color='yellow', lw=1.5, ls='--',
                           label=f'θ_E_obs={tE_obs:.3f}"')
            # Show the radial corona used for the ridge
            if not np.isnan(r_in) and not np.isnan(r_out):
                ax_rad.axvspan(r_in, r_out, alpha=0.15, color='yellow',
                               label='Ridge corona')
        if not np.isnan(theta_E_true):
            ax_rad.axvline(theta_E_true, color='red', lw=1.2, ls=':',
                           label=f'θ_E_true={theta_E_true:.3f}"')
        ax_rad.set_xlabel("r [arcsec]"); ax_rad.set_ylabel("SNR(r)")
        ax_rad.set_title("Radial profile I(r)", fontsize=8)
        ax_rad.legend(fontsize=6); ax_rad.grid(True, lw=0.3, alpha=0.5)
        ax_rad.set_xlim([0, r_max_p * 1.1])
    else:
        ax_rad.set_visible(False)

    # ── Right panel: azimuthal profile ────────────────────────────
    if ax_az is not None:
        perf_az = np.array(ring_info.get('perfil_azimuthal', np.zeros(72)))
        n_az    = len(perf_az)
        phi_az  = np.linspace(0, 2*np.pi, n_az, endpoint=False)
        ax_az.bar(phi_az, perf_az, width=2*np.pi/n_az,
                  color=BAND_COLORS.get(band,'white'), alpha=0.75)
        ax_az.set_title(f"Azimuthal profile\ncoverage={ridge_cov*100:.0f}%",
                        fontsize=8)
        ax_az.set_yticklabels([])

    plt.suptitle(f"{sys_id}  |  Band {band.upper()}  |  Ring detection",
                 fontsize=10, y=1.02)
    plt.savefig(save_path, dpi=DPI, bbox_inches='tight')
    plt.close(fig)


# ╔══════════════════════════════════════════════════════════════════╗
# ║   SECTION 6 — FIND FITS FILES AND PREPARE                       ║
# ╚══════════════════════════════════════════════════════════════════╝

if not FITS_DIR.exists():
    raise FileNotFoundError(f"Not found: {FITS_DIR}")

fits_files = sorted(FITS_DIR.glob("*.fits"))
if not fits_files:
    raise FileNotFoundError(f"No .fits files in {FITS_DIR}")
if N_SISTEMAS is not None:
    fits_files = fits_files[:N_SISTEMAS]

print("=" * 60)
print(f"  RING_DETECT.py — Ring detection only")
print(f"  FITS_DIR  : {FITS_DIR}")
print(f"  Systems   : {len(fits_files)}")
print(f"  Bands     : {BANDS_TO_RUN}")
print(f"  Source    : {'RING_ONLY' if USAR_RING_ONLY else 'FULL_OBS'}")
print(f"  N_sectores: {N_SECTORES}  | Threshold: {THRESHOLD_SIGMA}σ")
print(f"  [Adaptive] r_excluir, r_max, umbral_ridge, LIM_IMG")
print("=" * 60)

SAVE_ROOT.mkdir(exist_ok=True)


# ╔══════════════════════════════════════════════════════════════════╗
# ║   SECTION 7 — MAIN LOOP                                         ║
# ╚══════════════════════════════════════════════════════════════════╝

all_rows = []
_nan     = float('nan')

for sys_idx, fits_path in enumerate(fits_files):

    sys_id = fits_path.stem
    print(f"\n{'='*60}")
    print(f"  System {sys_idx+1}/{len(fits_files)}: {sys_id}")
    print(f"{'='*60}")

    with fits.open(fits_path, memmap=False) as hdul:
        full_obs  = np.asarray(hdul['FULL_OBS'].data,  dtype=np.float32)
        ring_only = np.asarray(hdul['RING_ONLY'].data, dtype=np.float32)
        header    = hdul[0].header.copy()

    theta_E_true = float(header.get('REIN',    _nan))
    zlens_true   = float(header.get('ZLENS',   _nan))
    zsrc_true    = float(header.get('ZSRC',    _nan))
    src_x_true   = float(header.get('SRCX',    0.0))
    src_y_true   = float(header.get('SRCY',    0.0))
    veldisp_true = float(header.get('VELDISP', _nan))

    print(f"  θ_E_true={theta_E_true:.4f}\"  z_lens={zlens_true:.3f}  z_src={zsrc_true:.3f}")

    sys_dir  = SAVE_ROOT / f"sistema_{sys_idx:03d}_{sys_id}"
    tab_dir  = sys_dir / "tablas"
    img_dir  = sys_dir / "imagenes"
    graf_dir = sys_dir / "graficas"
    for d in [tab_dir, img_dir, graf_dir]: d.mkdir(parents=True, exist_ok=True)

    band_rows = []

    # ── PASS 1: independent detection of the 5 bands ───────────
    imgs = {}
    resultados = {}

    for band in BANDS_TO_RUN:
        band_idx = ALL_BANDS.index(band)
        img_raw  = (ring_only if USAR_RING_ONLY else full_obs)[band_idx].astype(np.float64)
        img      = np.nan_to_num(img_raw, nan=0.0, posinf=0.0, neginf=0.0)
        imgs[band] = img

        ring_info = detect_einstein_ring(
            image            = img,
            pixel_scale      = PIXEL_SCALE,
            fwhm             = FWHM,
            threshold_sigma  = THRESHOLD_SIGMA,
            n_rbins          = N_RBINS,
            n_sectores       = N_SECTORES,
            r_excluir_factor = R_EXCLUIR_FACTOR,
            r_max_factor     = R_MAX_FACTOR,
            umbral_ridge     = UMBRAL_RIDGE_VIZ,
            upsample_factor  = UPSAMPLE_FACTOR,
        )
        resultados[band] = ring_info

    # ── CONSENSUS: theta_E_obs of the band with HIGHEST SNR ────────────
    # theta_E is achromatic — the ring is at the same radius in all 5
    # bands. The band with the highest SNR is the most reliable
    # measurement, and is used as the anchor for the others. This does
    # NOT use theta_E_true, only detections from the other bands of the
    # SAME observation.
    #
    # (A simple median fails when several bands share the same
    # systematic bias and "vote" toward an incorrect value; the band
    # with the highest SNR is the least prone to contamination.)
    _validos = [(resultados[b]['snr_anillo'], resultados[b]['theta_E_obs'], b)
                for b in BANDS_TO_RUN
                if resultados[b].get('es_anillo', False)
                and not np.isnan(resultados[b]['theta_E_obs'])]
    if _validos:
        _validos.sort(key=lambda t: -t[0])
        consenso     = _validos[0][1]
        banda_ancla  = _validos[0][2]
    else:
        consenso    = _nan
        banda_ancla = None

    print(f"  Consensus θ_E (anchor=band {banda_ancla.upper() if banda_ancla else 'N/A'}, "
          f"highest SNR of {len(_validos)}/{len(BANDS_TO_RUN)} valid bands): "
          f"{consenso:.4f}\"" if not np.isnan(consenso) else "  Consensus θ_E: no valid bands")

    # ── PASS 2: refinement of bands that deviate from the consensus ──
    theta_E_pass1 = {b: resultados[b]['theta_E_obs'] for b in BANDS_TO_RUN}
    intento_refinamiento  = {b: False for b in BANDS_TO_RUN}
    refinamiento_exitoso  = {b: False for b in BANDS_TO_RUN}

    if not np.isnan(consenso) and consenso > 0:
        for band in BANDS_TO_RUN:
            tE1 = theta_E_pass1[band]
            es1 = resultados[band].get('es_anillo', False)
            necesita_refinamiento = (not es1) or (
                not np.isnan(tE1) and
                abs(tE1-consenso)/consenso > REFINEMENT_THRESHOLD
            )
            if not necesita_refinamiento:
                continue

            ring_info2 = detect_einstein_ring(
                image            = imgs[band],
                pixel_scale      = PIXEL_SCALE,
                fwhm             = FWHM,
                threshold_sigma  = THRESHOLD_SIGMA,
                n_rbins          = N_RBINS,
                n_sectores       = N_SECTORES,
                r_excluir_factor = R_EXCLUIR_FACTOR,
                r_max_factor     = R_MAX_FACTOR,
                umbral_ridge     = UMBRAL_RIDGE_VIZ,
                r_prior          = consenso,
                prior_factor_lo  = PRIOR_FACTOR_LO,
                prior_factor_hi  = PRIOR_FACTOR_HI,
                upsample_factor  = UPSAMPLE_FACTOR,
            )
            # The pass-2 result is ALWAYS adopted, whether it succeeded
            # (es_anillo=True, theta_E within the consensus corona) or
            # not (es_anillo=False -> NaN). Keeping the spurious pass-1
            # result (outside the consensus corona, i.e. incompatible
            # with achromatic theta_E) would be worse than honestly
            # reporting "not detected".
            intento_refinamiento[band] = True
            resultados[band]           = ring_info2
            refinamiento_exitoso[band] = ring_info2.get('es_anillo', False)

    band_rows = []

    for band in BANDS_TO_RUN:

        print(f"\n  ── Band {band.upper()} ──────────────────────────────────")
        t0 = time.time()

        img       = imgs[band]
        ring_info = resultados[band]

        np.save(img_dir / f"imagen_banda_{band}.npy", img)

        tE_obs    = ring_info.get('theta_E_obs', _nan)
        es_anillo = ring_info.get('es_anillo',   False)
        err_abs   = abs(tE_obs-theta_E_true) if not np.isnan(tE_obs) else _nan
        err_rel   = err_abs/theta_E_true if (not np.isnan(err_abs) and theta_E_true>0) else _nan

        print(f"    es_anillo = {es_anillo}"
              + ("  [reproc. successful]" if refinamiento_exitoso[band]
                 else "  [reproc. no candidate in corona]" if intento_refinamiento[band]
                 else ""))
        if intento_refinamiento[band]:
            print(f"    θ_E_obs (pass 1) = {theta_E_pass1[band]:.4f}\"  "
                  f"θ_E_obs (pass 2)  = {tE_obs:.4f}\"  consensus={consenso:.4f}\"")
        print(f"    θ_E_obs   = {tE_obs:.4f}\"  θ_E_true={theta_E_true:.4f}\"  Δ={err_abs:.4f}\"")
        print(f"    r_excluir = {ring_info.get('r_excluir',_nan):.3f}\" (adaptive)")
        print(f"    corona    = [{ring_info.get('r_inner_corona',_nan):.3f}\", {ring_info.get('r_outer_corona',_nan):.3f}\"]")
        print(f"    SNR={ring_info.get('snr_anillo',_nan):.1f}  cov={ring_info.get('ridge_coverage',_nan):.2f}  shape={ring_info.get('shape_fit','N/A')}")
        print(f"    time      = {time.time()-t0:.1f}s")

        np.savez_compressed(
            img_dir / f"ridge_banda_{band}.npz",
            x   = ring_info.get('ridge_x',   np.array([])),
            y   = ring_info.get('ridge_y',   np.array([])),
            phi = ring_info.get('ridge_phi', np.array([])),
            w   = ring_info.get('ridge_w',   np.array([])),
        )

        plot_deteccion(
            image        = img,
            ring_info    = ring_info,
            band         = band,
            sys_id       = sys_id,
            theta_E_true = theta_E_true,
            save_path    = graf_dir / f"deteccion_banda_{band}.png",
            usar_ring_only = USAR_RING_ONLY,
        )
        print(f"    deteccion_banda_{band}.png saved")

        row = {
            'sistema'         : sys_id,
            'banda'           : band,
            'fuente_imagen'   : 'RING_ONLY' if USAR_RING_ONLY else 'FULL_OBS',
            'theta_E_true'    : theta_E_true,
            'zlens_true'      : zlens_true,
            'zsrc_true'       : zsrc_true,
            'src_x_true'      : src_x_true,
            'src_y_true'      : src_y_true,
            'veldisp_true'    : veldisp_true,
            'es_anillo'       : es_anillo,
            'theta_E_obs'     : tE_obs,
            'err_abs_arcsec'  : err_abs,
            'err_rel_pct'     : err_rel*100 if not np.isnan(err_rel) else _nan,
            'snr_anillo'      : ring_info.get('snr_anillo',      _nan),
            'contraste'       : ring_info.get('contraste_anillo', _nan),
            'shape_fit'       : ring_info.get('shape_fit',       'N/A'),
            'sma_fit'         : ring_info.get('sma_fit',          _nan),
            'smb_fit'         : ring_info.get('smb_fit',          _nan),
            'excentricidad'   : ring_info.get('excentricidad',    _nan),
            'residuo_fit'     : ring_info.get('residuo_fit',      _nan),
            'ridge_coverage'  : ring_info.get('ridge_coverage',   _nan),
            'n_puntos_ridge'  : ring_info.get('n_blobs',          0),
            'n_sectores'      : N_SECTORES,
            'anchura_pico'    : ring_info.get('anchura_pico',     _nan),
            'npix_brillantes' : ring_info.get('npix_brillantes',  0),
            'cx_fit'          : ring_info.get('cx_fit',           _nan),
            'cy_fit'          : ring_info.get('cy_fit',           _nan),
            'theta_fit'       : ring_info.get('theta_fit',        _nan),
            'circularidad'    : ring_info.get('circularidad',     _nan),
            'r_excluir_usado' : ring_info.get('r_excluir',        _nan),
            'r_inner_corona'  : ring_info.get('r_inner_corona',   _nan),
            'r_outer_corona'  : ring_info.get('r_outer_corona',   _nan),
            'theta_E_consenso'    : consenso,
            'theta_E_obs_pase1'   : theta_E_pass1[band],
            'intento_refinamiento': intento_refinamiento[band],
            'refinamiento_exitoso': refinamiento_exitoso[band],
            'threshold_sigma' : THRESHOLD_SIGMA,
            'umbral_ridge'    : UMBRAL_RIDGE_VIZ,
            'r_excluir_factor': R_EXCLUIR_FACTOR,
            'sigma_suavizado' : SIGMA_SUAVIZADO,
        }
        band_rows.append(row)
        all_rows.append(row)


    df_sys = pd.DataFrame(band_rows)
    df_sys.to_csv(tab_dir / "deteccion_todas_bandas.csv", index=False)

    print(f"\n  ┌─ SUMMARY {sys_id} ─────────────────────────────────┐")
    print(f"  │  {'Band':<5} {'θE_true':>8} {'θE_obs':>8} {'Δ':>7} {'SNR':>7} {'cov':>5} {'shape':<8}")
    print(f"  │  {'─'*53}")
    for r in band_rows:
        def _fv(v, d=4):
            try: return f"{float(v):.{d}f}" if not np.isnan(float(v)) else "  NaN"
            except: return "  N/A"
        print(f"  │  {r['banda']:<5} {_fv(r['theta_E_true']):>8} {_fv(r['theta_E_obs']):>8} "
              f"{_fv(r['err_abs_arcsec']):>7} {_fv(r['snr_anillo'],1):>7} "
              f"{_fv(r['ridge_coverage'],2):>5} {str(r['shape_fit']):<8}")
    print(f"  └───────────────────────────────────────────────────────┘")

    # ── Checkpoint: flush the partial GLOBAL CSV every CHECKPOINT_EVERY systems ──
    if CHECKPOINT_EVERY and (sys_idx + 1) % CHECKPOINT_EVERY == 0:
        pd.DataFrame(all_rows).to_csv(SAVE_ROOT / "GLOBAL_deteccion.csv", index=False)
        print(f"  [checkpoint] partial GLOBAL_deteccion.csv saved "
              f"({sys_idx+1}/{len(fits_files)} systems, {len(all_rows)} rows)",
              flush=True)


# ╔══════════════════════════════════════════════════════════════════╗
# ║   SECTION 8 — GLOBAL TABLE                                      ║
# ╚══════════════════════════════════════════════════════════════════╝

df_global = pd.DataFrame(all_rows)
df_global.to_csv(SAVE_ROOT / "GLOBAL_deteccion.csv", index=False)

print(f"\n{'='*60}")
print(f"  ANALYSIS COMPLETE")
print(f"  Systems  : {len(fits_files)}  |  Bands   : {len(BANDS_TO_RUN)}")
print(f"  Total rows: {len(all_rows)}")

if not df_global.empty:
    det_rate = df_global['es_anillo'].astype(str).str.lower().eq('true').mean()
    print(f"\n  Global detection rate: {det_rate*100:.1f}%")
    for band in BANDS_TO_RUN:
        sub = df_global[df_global['banda']==band]
        if sub.empty: continue
        err_m = sub['err_abs_arcsec'].dropna().mean()
        snr_m = sub['snr_anillo'].dropna().mean()
        det_b = sub['es_anillo'].astype(str).str.lower().eq('true').mean()
        print(f"  Band {band.upper()}: det={det_b*100:.0f}%  "
              f"Δθ_E_mean={err_m:.4f}\"  SNR_mean={snr_m:.1f}")

print(f"\n  GLOBAL_deteccion.csv -> {SAVE_ROOT}")
print("=" * 60)
