"""
LENS_SYNTH_GEN_1_0.py
======================
Generator of synthetic gravitational lens systems using lenstronomy.

Philosophy:
  - Generates systems with the SAME file structure as the curated SLSim
    dataset (FITS with PRIMARY/FULL_OBS/RING_ONLY/PARAMS extensions), so
    that it is compatible with RING_DETECT_1_0.py and PLOT_DETECT.py without
    modifying them.
  - Unlike the curated dataset (visually selected to look
    "pretty"), this generator SAMPLES randomly over wide
    physical ranges -- it includes partial rings, weak signal, realistic PSF,
    and noise. The goal is for a CNN trained here to generalize to
    ANY lens image, not just clean rings.
  - The 100 curated SLSim systems are reserved as the
    VALIDATION set (already well characterized with RING_DETECT), and are
    not used for training.

Saved ground-truth labels (for training the CNN):
  theta_E, shear (gamma1,gamma2 and magnitude+PA), mass ellipticity
  (e1,e2 and magnitude+PA), source position, redshifts, light profiles.
"""

import os, time, json
import numpy as np
import pandas as pd
from pathlib import Path
from astropy.io import fits

from lenstronomy.LensModel.lens_model import LensModel
from lenstronomy.LightModel.light_model import LightModel
from lenstronomy.ImSim.image_model import ImageModel
from lenstronomy.Data.imaging_data import ImageData
from lenstronomy.Data.psf import PSF
from lenstronomy.Util import util

# ╔══════════════════════════════════════════════════════════════════╗
# ║   SECTION 1 — CONFIGURATION (edit here, no abstractions)          ║
# ╚══════════════════════════════════════════════════════════════════╝

# [FIXED] Image geometry — same as the curated SLSim dataset, so
# that RING_DETECT_1_0.py works without changes on these systems.
NUM_PIX     = 201
PIXEL_SCALE = 0.1          # arcsec/pixel
BANDS       = ['g', 'r', 'i', 'z', 'y']

# [EDITABLE] How many systems to generate and where to save them.
# Two-stage plan (see chat message for more context):
#   Pilot stage: N_SYSTEMS=2000  -> validates that the CNN training
#     loop works end to end before investing hours of
#     compute time on the large set.
#   Final stage: N_SYSTEMS=25000 (or more) -> the real training set.
N_SYSTEMS  = 40000
# Path relative to where you run the script (with sbatch, that's ~/lensgrav/7)
OUTPUT_DIR = Path("lens_synth_output")
SEED       = 42

# [EDITABLE] CPU cores to use in parallel. Generation is 100% CPU
# (lenstronomy does not use GPU), so this does NOT compete with training
# of the network. Set N_WORKERS=1 to disable parallelism (easier to
# debug if something fails). If you run this under Slurm with --cpus-per-task,
# it adjusts automatically to that value; otherwise it uses the default below (e.g. on your Mac).
N_WORKERS = int(os.environ.get("SLURM_CPUS_PER_TASK", 8))

# ── Sampling ranges (priors) — ALL directly editable ──────

# Einstein radius [arcsec]. Wider range than the curated dataset
# (0.5"-2.1") to force the network to generalize at the extremes.
THETA_E_RANGE = (0.30, 3.20)

# Ellipticity of the MASS (what really shapes the ring).
# Uniform magnitude + uniform position angle [0°,180°).
ELL_MASS_MAG_RANGE = (0.0, 0.30)

# External shear: magnitude + position angle.
SHEAR_MAG_RANGE = (0.0, 0.12)

# Source offset, as a FRACTION of theta_E. Small values give
# nearly complete rings; large values give partial arcs or no
# useful image — both cases should be represented in training.
SRC_OFFSET_FRAC_RANGE       = (0.0, 0.55)   # typical case (visible ring/arc)
PROB_SRC_OFFSET_GRANDE      = 0.15          # fraction of "difficult" systems
SRC_OFFSET_FRAC_RANGE_DIFICIL = (0.55, 1.30)

# Sersic light profiles (early-type elliptical lens; more compact source)
REFF_LENS_RANGE    = (0.40, 1.40)
N_SERSIC_LENS_RANGE = (2.5, 5.5)
REFF_SOURCE_RANGE  = (0.05, 0.45)
N_SERSIC_SOURCE_RANGE = (0.5, 2.5)
ELL_LIGHT_MAG_RANGE = (0.0, 0.35)   # light ellipticity (lens and source)

# Redshifts (saved as metadata; not used for rendering with
# lenstronomy since theta_E is sampled directly)
ZLENS_RANGE = (0.20, 0.90)
ZSRC_BUFFER_RANGE = (0.30, 1.80)    # zsrc = zlens + buffer

# PSF: mix of delta PSF (like the curated dataset) and realistic
# Gaussian PSF, so the network does not depend on having a perfect PSF.
PROB_PSF_DELTA   = 0.25
PSF_FWHM_RANGE   = (0.05, 1.00)     # arcsec, if not delta

# Noise: mix of noise-free (like the curated dataset) and realistic
# noise (Poisson + sky background), approximating the Rubin/LSST regime.
# ZEROPOINT_MAG = 27.0 was empirically VERIFIED (it is not an assumption):
# it was derived by comparing lens_flux = FULL_OBS-RING_ONLY against mag_lens in
# two real systems from the curated SLSim dataset (zp=27.00 and zp=26.98 in the
# 5 bands) -- the lens galaxy is never lensed, so its observed flux
# is compared directly against its real magnitude with no magnification ambiguity.
# *** SKY_MAG_RANGE and EXPTIME_RANGE ARE still approximate: the
# *** real dataset is noise-free (NOISE=False), so there is no way to derive the
# *** real noise model from it. If you get the real noise/exptime
# *** specs for Rubin, this needs to be updated.
PROB_NOISE_FREE   = 0.30
ZEROPOINT_MAG     = 27.00           # empirically verified, see above
SKY_MAG_RANGE     = (20.0, 22.5)    # sky background brightness [mag/arcsec^2] -- APPROX.
EXPTIME_RANGE     = (15.0, 60.0)    # seconds -- APPROX.

# Base magnitudes per band (approx. red elliptical-type lens, source
# with more varied color). Offsets relative to a sampled base magnitude.
MAG_LENS_BASE_RANGE = (19.5, 23.5)
MAG_LENS_COLOR_OFFSET = {'g': +1.6, 'r': +0.8, 'i': 0.0, 'z': -0.3, 'y': -0.5}
MAG_SRC_BASE_RANGE  = (20.5, 23.0)
MAG_SRC_COLOR_OFFSET = {'g': -0.3, 'r': -0.1, 'i': 0.0, 'z': +0.1, 'y': +0.2}


# ╔══════════════════════════════════════════════════════════════════╗
# ║   SECTION 2 — PARAMETER SAMPLING                                  ║
# ╚══════════════════════════════════════════════════════════════════╝

def _sample_ellip_components(mag_range, rng):
    """Samples (e1,e2) or (gamma1,gamma2) from uniform magnitude+PA."""
    mag = rng.uniform(*mag_range)
    pa_deg = rng.uniform(0.0, 180.0)
    phi = np.deg2rad(pa_deg)
    c1 = mag * np.cos(2 * phi)
    c2 = mag * np.sin(2 * phi)
    return c1, c2, mag, pa_deg


def sample_system_params(rng, sys_id):
    """Samples all physical parameters of a synthetic system."""
    theta_E = rng.uniform(*THETA_E_RANGE)

    e1_m, e2_m, ell_m, ell_m_PA = _sample_ellip_components(ELL_MASS_MAG_RANGE, rng)
    g1, g2, sh, sh_PA           = _sample_ellip_components(SHEAR_MAG_RANGE, rng)

    if rng.random() < PROB_SRC_OFFSET_GRANDE:
        off_frac = rng.uniform(*SRC_OFFSET_FRAC_RANGE_DIFICIL)
    else:
        off_frac = rng.uniform(*SRC_OFFSET_FRAC_RANGE)
    off_ang = rng.uniform(0, 2 * np.pi)
    srcx = theta_E * off_frac * np.cos(off_ang)
    srcy = theta_E * off_frac * np.sin(off_ang)

    Reff_l = rng.uniform(*REFF_LENS_RANGE)
    n_l    = rng.uniform(*N_SERSIC_LENS_RANGE)
    Reff_s = rng.uniform(*REFF_SOURCE_RANGE)
    n_s    = rng.uniform(*N_SERSIC_SOURCE_RANGE)

    e1_l, e2_l, ell_l, ell_l_PA = _sample_ellip_components(ELL_LIGHT_MAG_RANGE, rng)
    e1_s, e2_s, ell_s, ell_s_PA = _sample_ellip_components(ELL_LIGHT_MAG_RANGE, rng)

    zlens = rng.uniform(*ZLENS_RANGE)
    zsrc  = zlens + rng.uniform(*ZSRC_BUFFER_RANGE)

    psf_delta = rng.random() < PROB_PSF_DELTA
    psf_fwhm  = 0.0 if psf_delta else rng.uniform(*PSF_FWHM_RANGE)

    noise_free = rng.random() < PROB_NOISE_FREE
    sky_mag    = rng.uniform(*SKY_MAG_RANGE)
    exptime    = rng.uniform(*EXPTIME_RANGE)

    mag_lens_base = rng.uniform(*MAG_LENS_BASE_RANGE)
    mag_src_base  = rng.uniform(*MAG_SRC_BASE_RANGE)
    mag_lens = {b: mag_lens_base + MAG_LENS_COLOR_OFFSET[b] for b in BANDS}
    mag_src  = {b: mag_src_base + MAG_SRC_COLOR_OFFSET[b] for b in BANDS}

    return {
        "sys_id": sys_id, "theta_E": theta_E,
        "e1_m": e1_m, "e2_m": e2_m, "ell_m": ell_m, "ell_m_PA": ell_m_PA,
        "gamma1": g1, "gamma2": g2, "sh": sh, "sh_PA": sh_PA,
        "srcx": srcx, "srcy": srcy, "src_offset_frac": off_frac,
        "Reff_l": Reff_l, "n_l_sers": n_l, "Reff_s": Reff_s, "n_s_sers": n_s,
        "e1_l": e1_l, "e2_l": e2_l, "ell_l": ell_l, "ell_l_PA": ell_l_PA,
        "e1_s": e1_s, "e2_s": e2_s, "ell_s": ell_s, "ell_s_PA": ell_s_PA,
        "zlens": zlens, "zsrc": zsrc,
        "psf_fwhm": psf_fwhm, "noise_free": noise_free,
        "sky_mag": sky_mag, "exptime": exptime,
        **{f"mag_lens_{b}": mag_lens[b] for b in BANDS},
        **{f"mag_src_{b}": mag_src[b] for b in BANDS},
    }


# ╔══════════════════════════════════════════════════════════════════╗
# ║   SECTION 3 — RENDERING WITH LENSTRONOMY                          ║
# ╚══════════════════════════════════════════════════════════════════╝

def _mag_to_amp(mag, zeropoint, R_sersic):
    """Approximate magnitude -> Sersic amplitude conversion (total flux ~ amp).
    Simple approximation to get a reasonable physical order of magnitude;
    it is not an exact Rubin photometric conversion."""
    flux_total = 10 ** (-0.4 * (mag - zeropoint))
    return flux_total / (2 * np.pi * R_sersic ** 2 * 1.5)


def _make_grid_compat(num_pix, delta_pix):
    """Compatible with new (num_pix/delta_pix) and old
    (numPix/deltapix) versions of lenstronomy.Util.util.make_grid_with_coordtransform
    -- the name of these arguments changed between library versions."""
    try:
        return util.make_grid_with_coordtransform(num_pix=num_pix, delta_pix=delta_pix)
    except TypeError:
        return util.make_grid_with_coordtransform(numPix=num_pix, deltapix=delta_pix)


def build_render_objects():
    """Builds once the grid/lens objects that do not change
    between systems (speeds up bulk generation)."""
    _, _, ra0, dec0, _, _, Mpix2coord, _ = _make_grid_compat(NUM_PIX, PIXEL_SCALE)
    data_class = ImageData(image_data=np.zeros((NUM_PIX, NUM_PIX)),
                           ra_at_xy_0=ra0, dec_at_xy_0=dec0,
                           transform_pix2angle=Mpix2coord)
    return data_class


def render_system(params, data_class, rng):
    """Renders FULL_OBS and RING_ONLY in the 5 bands for a system."""
    lens_model_class = LensModel(lens_model_list=['SIE', 'SHEAR'])
    kwargs_lens = [
        {'theta_E': params['theta_E'], 'e1': params['e1_m'], 'e2': params['e2_m'],
         'center_x': 0.0, 'center_y': 0.0},
        {'gamma1': params['gamma1'], 'gamma2': params['gamma2']},
    ]
    lens_light_class = LightModel(light_model_list=['SERSIC_ELLIPSE'])
    source_class     = LightModel(light_model_list=['SERSIC_ELLIPSE'])

    psf_fwhm = params['psf_fwhm']
    if psf_fwhm <= 1e-6:
        psf_class = PSF(psf_type='NONE')
    else:
        psf_class = PSF(psf_type='GAUSSIAN', fwhm=psf_fwhm, pixel_size=PIXEL_SCALE)

    full_cube = np.zeros((len(BANDS), NUM_PIX, NUM_PIX), dtype=np.float32)
    ring_cube = np.zeros((len(BANDS), NUM_PIX, NUM_PIX), dtype=np.float32)

    image_model_ring = ImageModel(data_class, psf_class, lens_model_class,
                                  source_class, lens_light_model_class=None,
                                  kwargs_numerics={'supersampling_factor': 2})
    image_model_full = ImageModel(data_class, psf_class, lens_model_class,
                                  source_class, lens_light_class,
                                  kwargs_numerics={'supersampling_factor': 2})

    for bi, band in enumerate(BANDS):
        kwargs_lens_light = [{
            'amp': _mag_to_amp(params[f'mag_lens_{band}'], ZEROPOINT_MAG, params['Reff_l']),
            'R_sersic': params['Reff_l'], 'n_sersic': params['n_l_sers'],
            'e1': params['e1_l'], 'e2': params['e2_l'],
            'center_x': 0.0, 'center_y': 0.0,
        }]
        kwargs_source = [{
            'amp': _mag_to_amp(params[f'mag_src_{band}'], ZEROPOINT_MAG, params['Reff_s']),
            'R_sersic': params['Reff_s'], 'n_sersic': params['n_s_sers'],
            'e1': params['e1_s'], 'e2': params['e2_s'],
            'center_x': params['srcx'], 'center_y': params['srcy'],
        }]

        ring = image_model_ring.image(kwargs_lens, kwargs_source, None, kwargs_ps=None)
        full = image_model_full.image(kwargs_lens, kwargs_source, kwargs_lens_light, kwargs_ps=None)

        if not params['noise_free']:
            sky_flux_per_pix = 10 ** (-0.4 * (params['sky_mag'] - ZEROPOINT_MAG)) * PIXEL_SCALE**2
            exptime = params['exptime']
            counts_full = np.clip(full, 0, None) * exptime
            sky_counts  = sky_flux_per_pix * exptime
            noisy = rng.poisson(counts_full + sky_counts).astype(np.float64) - sky_counts
            full = (noisy / exptime).astype(np.float32)

        full_cube[bi] = full
        ring_cube[bi] = ring

    return full_cube, ring_cube


# ╔══════════════════════════════════════════════════════════════════╗
# ║   SECTION 4 — SAVING TO FITS (same structure as SLSim)            ║
# ╚══════════════════════════════════════════════════════════════════╝

def save_system_fits(path, params, full_cube, ring_cube):
    hdr = fits.Header()
    hdr['DATASET']  = 'SYNTH_LENSTRONOMY'
    hdr['VERSION']  = 'v1_0'
    hdr['SYSID']    = str(params['sys_id'])
    hdr['NUMPIX']   = NUM_PIX
    hdr['PIXSCALE'] = PIXEL_SCALE
    hdr['PSFFWHM']  = params['psf_fwhm']
    hdr['NOISE']    = not params['noise_free']
    hdr['ZLENS']    = params['zlens']
    hdr['ZSRC']     = params['zsrc']
    hdr['REIN']     = params['theta_E']
    hdr['SRCX']     = params['srcx']
    hdr['SRCY']     = params['srcy']
    hdr['SHEAR']    = params['sh']
    hdr['SHEARPA']  = params['sh_PA']
    hdr['ELLMASS']  = params['ell_m']

    primary = fits.PrimaryHDU(header=hdr)
    full_hdu = fits.ImageHDU(data=full_cube, name='FULL_OBS')
    ring_hdu = fits.ImageHDU(data=ring_cube, name='RING_ONLY')

    params_table = fits.BinTableHDU.from_columns([
        fits.Column(name=k, format='D' if isinstance(v, float) else 'K',
                    array=np.array([v]))
        for k, v in params.items() if isinstance(v, (int, float, np.floating, np.integer))
    ], name='PARAMS')

    hdul = fits.HDUList([primary, full_hdu, ring_hdu, params_table])
    hdul.writeto(path, overwrite=True)


# ╔══════════════════════════════════════════════════════════════════╗
# ║   SECTION 5 — MAIN LOOP (parallelized by processes)               ║
# ╚══════════════════════════════════════════════════════════════════╝

def _generar_uno(args):
    """Generates and saves ONE system. Each process builds its own
    lenstronomy objects (they are not easily shareable between processes)
    and uses its own independent random generator."""
    idx, base_seed = args
    rng = np.random.default_rng(base_seed + idx)
    data_class = build_render_objects()

    sys_id = f"SYNTH_{idx:05d}"
    params = sample_system_params(rng, sys_id)
    full_cube, ring_cube = render_system(params, data_class, rng)

    fits_path = OUTPUT_DIR / f"{sys_id}.fits"
    save_system_fits(fits_path, params, full_cube, ring_cube)
    return {**params, "fits_path": str(fits_path)}


if __name__ == "__main__":
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    tasks = [(i, SEED) for i in range(N_SYSTEMS)]
    # Reports every 1% of progress (instead of 5%) and forces flush=True on each
    # print -- without this, when redirecting stdout to a file (as Slurm does),
    # Python uses block buffering instead of line buffering, and "tail -f" appears
    # frozen for long stretches and then jumps several lines at once.
    REPORT_EVERY = max(1, N_SYSTEMS // 100)
    # Every CHECKPOINT_EVERY systems, the PARTIAL manifest is flushed to disk.
    # Without this, the manifest was only written at the end: if the job hits
    # the --time limit halfway through, the FITS files remain on disk but ALL
    # labels are lost (and without labels, the FITS files are useless for training).
    # With the checkpoint, you lose at most the last CHECKPOINT_EVERY rows.
    CHECKPOINT_EVERY = max(REPORT_EVERY, 1000)
    manifest_path = OUTPUT_DIR / "manifest_synth.csv"

    def _volcar_manifest(rows):
        (pd.DataFrame(rows).sort_values("sys_id").reset_index(drop=True)
           .to_csv(manifest_path, index=False))

    manifest_rows = []
    if N_WORKERS > 1:
        import multiprocessing as mp
        with mp.Pool(N_WORKERS) as pool:
            for n_done, row in enumerate(pool.imap_unordered(_generar_uno, tasks), 1):
                manifest_rows.append(row)
                if n_done % REPORT_EVERY == 0 or n_done == N_SYSTEMS:
                    dt = time.time() - t0
                    print(f"  [{n_done}/{N_SYSTEMS}] generated — {dt:.1f}s "
                          f"({dt/n_done:.3f}s/effective system, {N_WORKERS} workers)",
                          flush=True)
                if n_done % CHECKPOINT_EVERY == 0:
                    _volcar_manifest(manifest_rows)
                    print(f"  [checkpoint] partial manifest saved "
                          f"({n_done} rows)", flush=True)
    else:
        for n_done, task in enumerate(tasks, 1):
            manifest_rows.append(_generar_uno(task))
            if n_done % REPORT_EVERY == 0 or n_done == N_SYSTEMS:
                dt = time.time() - t0
                print(f"  [{n_done}/{N_SYSTEMS}] generated — {dt:.1f}s "
                      f"({dt/n_done:.3f}s/system)", flush=True)
            if n_done % CHECKPOINT_EVERY == 0:
                _volcar_manifest(manifest_rows)
                print(f"  [checkpoint] partial manifest saved "
                      f"({n_done} rows)", flush=True)

    _volcar_manifest(manifest_rows)
    dt_total = time.time() - t0
    print(f"\nDone. {N_SYSTEMS} systems in {OUTPUT_DIR}  ({dt_total/60:.1f} min total)", flush=True)
    print(f"Manifest: {OUTPUT_DIR/'manifest_synth.csv'}", flush=True)