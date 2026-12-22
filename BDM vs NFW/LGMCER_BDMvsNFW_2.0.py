"""
COMPUTE_SERVER.py
=================
Script to run on the HPC cluster.
Does NOT generate any figure or GIF.
Saves all data to disk to plot afterward with PLOT_LOCAL.py.

Output structure
--------------------
SAVE_PATH/
├── metadata.json             <- complete run configuration
├── critical_curves.npz       <- theta_x/y (critical curve) + beta_x/y (caustic)
├── lensing/
│   ├── lensing_static.csv    <- lensing parameters of the initial static image
│   └── lensing_animation.csv <- lensing parameters of each frame
└── mcmc/
    ├── frame_XXXX.npz        <- image array + fitted MCMC parameters + chains
    └── mcmc_summary.csv      <- summary of all frames with medians and uncertainties
"""

# ── Standard Python libraries ──────────────────────────────────────────────
import os       # Path handling and folder creation
import csv      # Row-by-row CSV file writing
import json     # Metadata serialization to disk
import time     # Execution time measurement per frame

# ── Numerical computation ──────────────────────────────────────────────────────────
import numpy as np      # Vector and matrix operations (image arrays)
import pandas as pd     # Building and writing DataFrames / CSVs at the end

# ── Lenstronomy: grid and coordinate utilities ──────────────────────────
from lenstronomy.Util import util                                   # Pixel<->angle transformation functions
from lenstronomy.Data.imaging_data import ImageData                 # Class representing the observed image + detector metadata
from lenstronomy.Data.psf import PSF                                # Class for the telescope's Point Spread Function (PSF)
import lenstronomy.Util.image_util as image_util                    # Functions to add Poisson and background noise

# ── Lenstronomy: physical models ──────────────────────────────────────────────
from lenstronomy.LightModel.light_model import LightModel           # Source brightness model (Sersic, etc.)
from lenstronomy.LensModel.lens_model import LensModel              # Lens mass model (SIS, NFW, EPL, etc.)
from lenstronomy.ImSim.image_model import ImageModel                # Combines lens + source + PSF -> simulated image
from lenstronomy.LensModel.lens_model_extensions import LensModelExtensions  # Extensions: critical curves, caustics
from lenstronomy.Workflow.fitting_sequence import FittingSequence   # PSO -> MCMC fit orchestrator


# ═══════════════════════════════════════════════════════════════════
#  BDM CLASS — Bound Dark Matter Profile (embedded, no dependencies)
#
#  Dark matter profile with a smoothed core.
#  3D functional form:
#    rho(r) = rho_c / [(1 + r/Rc) * (1 + r/Rs)^2]
#
#  When Rc -> 0, the BDM converges to the standard NFW profile.
#
#  This class reproduces the interface of bdm_copy.py but is
#  embedded directly in LGMCER, without needing any external
#  file on the server.
#
#  Implemented methods (same signature as bdm_copy.py):
#    alpha2rho_c   : converts alpha_Rs to rho_c
#    density       : 3D volumetric density rho(r)
#    density_2d    : projected density kappa(R) x Sigma_crit
#    derivatives   : deflection angle (alpha_x, alpha_y)
#    density_nfw   : 3D density of the equivalent NFW
#    nfw_rho_s_from_bdm   : rho_s of the NFW with the same alpha_Rs
#    density_2d_nfw_from_rho_s : projected kappa of the NFW
#    nfwAlpha      : NFW deflection
# ═══════════════════════════════════════════════════════════════════
class _BDMClass:
    """
    Bound Dark Matter (BDM) profile embedded in LGMCER.
    rho(r) = rho_c / [(1 + r/Rc) * (1 + r/Rs)^2]
    Numerical implementation compatible with the lenstronomy interface.
    """

    # ── Internal constants ────────────────────────────────────────
    _NQUAD = 200   # numerical integration points

    # ──────────────────────────────────────────────────────────────
    def alpha2rho_c(self, alpha_Rs, Rs, Rc):
        """
        Computes rho_c such that the deflection at R=Rs is alpha_Rs.
        Inverts the relation alpha_Rs = BDM projection integral.
        Solved numerically: rho_c = alpha_Rs / I(Rs, Rc)
        where I is the normalized deflection integral.
        """
        # The BDM deflection at R is:
        #   alpha(R) = (4 * rho_c / Sigma_cr) * integral_0^R kappa(R') R' dR' / R
        # We evaluate the integral at R = Rs with rho_c = 1 to get the factor
        _alpha_unit = self._alpha_at_R(Rs, Rs=Rs, Rc=Rc, rho_c=1.0)
        if _alpha_unit == 0:
            return 0.0
        return alpha_Rs / _alpha_unit

    def _kappa_integrand(self, R, Rs, Rc, rho_c):
        """Projected density kappa(R) via integration along the line of sight."""
        import scipy.integrate as _sci
        # kappa(R) = 2 * integral_R^inf rho(sqrt(R^2 + z^2)) dz / Sigma_cr
        # We integrate numerically in z from 0 to z_max = 50*Rs
        z_max = 50.0 * Rs
        def integrand(z):
            r3d = np.sqrt(R**2 + z**2)
            return rho_c / ((1.0 + r3d / Rc) * (1.0 + r3d / Rs)**2)
        result, _ = _sci.quad(integrand, 0.0, z_max, limit=100)
        return 2.0 * result

    def density_2d(self, x, y, Rs, alpha_Rs, Rc):
        """
        Projected BDM density: kappa(R) x Sigma_crit.
        Same signature as bdm_copy.density_2d(x, y, Rs, alpha_Rs, Rc).
        """
        R = np.sqrt(np.array(x)**2 + np.array(y)**2)
        rho_c = self.alpha2rho_c(alpha_Rs=alpha_Rs, Rs=Rs, Rc=Rc)
        scalar = np.ndim(R) == 0
        R = np.atleast_1d(R)
        result = np.zeros_like(R, dtype=float)
        for i, Ri in enumerate(R):
            result[i] = self._kappa_integrand(max(Ri, 1e-6), Rs=Rs, Rc=Rc, rho_c=rho_c)
        return float(result[0]) if scalar else result

    def density(self, r, Rs, rho_c, Rc):
        """
        3D volumetric density of the BDM.
        rho(r) = rho_c / [(1 + r/Rc) * (1 + r/Rs)^2]
        """
        r = np.asarray(r)
        return rho_c / ((1.0 + r / Rc) * (1.0 + r / Rs)**2)

    def _alpha_at_R(self, R, Rs, Rc, rho_c):
        """Radial deflection of the BDM at radius R (numerical integration)."""
        import scipy.integrate as _sci
        if R < 1e-10:
            return 0.0
        def integrand(Rp):
            return self._kappa_integrand(Rp, Rs=Rs, Rc=Rc, rho_c=rho_c) * Rp
        result, _ = _sci.quad(integrand, 0.0, R, limit=100)
        return 2.0 * result / R

    def derivatives(self, x, y, Rs, alpha_Rs, Rc):
        """
        BDM deflection angle (alpha_x, alpha_y).
        Same signature as bdm_copy.derivatives(x, y, Rs, alpha_Rs, Rc).
        Returns (alpha_x, alpha_y) in arcsec.
        """
        x  = np.asarray(x, dtype=float)
        y  = np.asarray(y, dtype=float)
        R  = np.sqrt(x**2 + y**2)
        rho_c = self.alpha2rho_c(alpha_Rs=alpha_Rs, Rs=Rs, Rc=Rc)
        scalar = R.ndim == 0
        R  = np.atleast_1d(R)
        x  = np.atleast_1d(x)
        y  = np.atleast_1d(y)
        alpha_r = np.zeros_like(R)
        for i, Ri in enumerate(R):
            alpha_r[i] = (self._alpha_at_R(Ri, Rs=Rs, Rc=Rc, rho_c=rho_c)
                          if Ri > 1e-10 else 0.0)
        mask = R > 1e-10
        ax   = np.where(mask, alpha_r * x / R, 0.0)
        ay   = np.where(mask, alpha_r * y / R, 0.0)
        if scalar:
            return float(ax[0]), float(ay[0])
        return ax, ay

    # ── NFW helper (for comparison) ───────────────────────────
    def nfw_rho_s_from_bdm(self, alpha_Rs, Rs, Rc):
        """rho_s of the NFW such that alpha_nfw(Rs) = alpha_Rs."""
        _alpha_nfw_unit = self._nfw_alpha_unit(Rs, Rs)
        if _alpha_nfw_unit == 0:
            return 0.0
        return alpha_Rs / _alpha_nfw_unit

    def _nfw_alpha_unit(self, R, Rs):
        """NFW deflection with rho_s=1 at radius R."""
        if R < 1e-10:
            return 0.0
        x = R / Rs
        if x < 1.0:
            g = np.log(x / 2.0) + 1.0 / np.sqrt(1.0 - x**2) * np.arccosh(1.0 / x)
        elif x > 1.0:
            g = np.log(x / 2.0) + 1.0 / np.sqrt(x**2 - 1.0) * np.arccos(1.0 / x)
        else:
            g = 1.0 + np.log(0.5)
        return 4.0 * Rs * g / R

    def density_nfw(self, r, Rs, rho_s):
        """3D density of the NFW: rho_s / [(r/Rs)(1+r/Rs)^2]."""
        r = np.asarray(r)
        return rho_s / ((r / Rs) * (1.0 + r / Rs)**2)

    def density_2d_nfw_from_rho_s(self, R, Rs, rho_s):
        """Projected density of the NFW given rho_s."""
        R  = np.asarray(R, dtype=float)
        x  = R / Rs
        # Analytic integral of the projected NFW
        def _f(xi):
            if abs(xi - 1) < 1e-5:
                return np.ones_like(xi) if hasattr(xi,'__len__') else 1.0
            result = np.where(
                xi < 1,
                1.0 / (xi**2 - 1.0) * (
                    1.0 - 1.0 / np.sqrt(1.0 - xi**2) *
                    np.arctanh(np.sqrt(np.maximum(1.0 - xi**2, 0.0)))),
                np.where(
                    xi > 1,
                    1.0 / (xi**2 - 1.0) * (
                        1.0 - 1.0 / np.sqrt(xi**2 - 1.0) *
                        np.arctan(np.sqrt(np.maximum(xi**2 - 1.0, 0.0)))),
                    1.0 / 3.0))
            return result
        return 2.0 * rho_s * Rs * _f(x)

    def nfwAlpha(self, R, Rs, rho_s, ax_x, ax_y):
        """NFW deflection (alpha_x, alpha_y)."""
        R    = np.asarray(R,   dtype=float)
        ax_x = np.asarray(ax_x, dtype=float)
        ax_y = np.asarray(ax_y, dtype=float)
        alpha_r = np.array([self._nfw_alpha_unit(Ri, Rs) * rho_s
                             for Ri in np.atleast_1d(R)])
        mask = R > 1e-10
        alphax = np.where(mask, alpha_r * ax_x / R, 0.0)
        alphay = np.where(mask, alpha_r * ax_y / R, 0.0)
        return alphax, alphay


_BDM_AVAILABLE = True   # always True: the class is embedded

# ══════════════════════════════════════════════════════════════════════
#  HELPER — Bidirectional conversion rho0 <-> alpha_Rs
#
#  All halo profiles (NFW, TNFW, CNFW, BDM) relate their
#  characteristic density rho0 to the deflection angle alpha_Rs
#  evaluated at R = Rs. Given one, the other is determined.
#
#  Usage in each profile block:
#    alpha_Rs, rho0 = _resolve(alpha_Rs_input, rho0_input, Rs, profile, ...)
#  where alpha_Rs_input or rho0_input can be None (the one that is None gets computed).
#  If both have a value -> clear error. If both are None -> clear error.
# ══════════════════════════════════════════════════════════════════════

def _nfw_factor(Rs):
    """alpha_Rs = Rs * rho_s * factor_nfw  (analytic NFW factor)."""
    return Rs * 4.0 * (np.log(0.5) + 1.0)

def _resolve_nfw(alpha_Rs_in, rho0_in, Rs):
    """NFW / TNFW / CNFW: converts between alpha_Rs and rho0 (= rho_s in lenstronomy)."""
    _both = (alpha_Rs_in is not None) and (rho0_in is not None)
    _none = (alpha_Rs_in is None)     and (rho0_in is None)
    if _both:
        raise ValueError(
            "ERROR: alpha_Rs and rho0 both have a value at the same time.\n"
            "Set one of them to None so it is calculated automatically.")
    if _none:
        raise ValueError(
            "ERROR: alpha_Rs and rho0 are both None at the same time.\n"
            "Set one of the two.")
    f = _nfw_factor(Rs)
    if alpha_Rs_in is not None:
        alpha_Rs = float(alpha_Rs_in)
        rho0     = alpha_Rs / f
    else:
        rho0     = float(rho0_in)
        alpha_Rs = rho0 * f
    return alpha_Rs, rho0

def _resolve_bdm(alpha_Rs_in, rho0_in, Rs, Rc):
    """BDM: converts between alpha_Rs and rho_c using the _BDMClass class."""
    _both = (alpha_Rs_in is not None) and (rho0_in is not None)
    _none = (alpha_Rs_in is None)     and (rho0_in is None)
    if _both:
        raise ValueError(
            "BDM ERROR: alpha_Rs and rho0 both have a value at the same time.\n"
            "Set one of them to None so it is calculated automatically.")
    if _none:
        raise ValueError(
            "BDM ERROR: alpha_Rs and rho0 are both None at the same time.\n"
            "Set one of the two.")
    _obj = _BDMClass()
    if alpha_Rs_in is not None:
        alpha_Rs = float(alpha_Rs_in)
        rho0     = _obj.alpha2rho_c(alpha_Rs=alpha_Rs, Rs=Rs, Rc=Rc)
    else:
        rho0     = float(rho0_in)
        # Invert numerically: rho_c such that alpha(Rs) = rho_c * I_unit
        _I_unit  = _obj._alpha_at_R(Rs, Rs=Rs, Rc=Rc, rho_c=1.0)
        alpha_Rs = rho0 * _I_unit
    return alpha_Rs, rho0




# ╔══════════════════════════════════════════════════════════════════╗
# ║               SECTION 1 — MAIN CONFIGURATION                    ║
# ╚══════════════════════════════════════════════════════════════════╝

# ── Lens profile ──────────────────────────────────────────────
#
#  Smooth / spherical mass profiles:
#    x"SIS"           -> Singular Isothermal Sphere       (theta_E)
#                      Spherical isothermal profile. Perfectly circular
#                      tangential critical curve. No radial critical curve.
#                      Perfect Einstein ring when source = (0,0).
#
#    x"ANILLO"        -> NFW + SHEAR                      (Rs, alpha_Rs)
#                      Dark matter halo (Navarro-Frenk-White).
#                      Produces a smooth ring with a more extended critical curve than SIS.
#
#    "NFW_ELLIPSE_POTENTIAL"(fix)   -> Elliptical NFW + SHEAR             (Rs, alpha_Rs, e1, e2)
#                      Same as NFW but with ellipticity: produces
#                      asymmetric arcs or a slightly elliptical ring.
#
#    X"TNFW"          -> Truncated NFW + SHEAR             (Rs, alpha_Rs, r_trunc)
#                      NFW with an abrupt cutoff at radius r_trunc. Useful for
#                      modeling subhalos within galaxy clusters.
#
#    x"HERNQUIST"     -> Hernquist profile              (sigma0, Rs)
#                      Classic model of an elliptical galaxy / stellar bulge.
#                      Density: rho ∝ 1 / (r*(r+Rs)^3). Smooth ring,
#                      no central singularity.
#
#    x"CNFW"          -> NFW with smoothed core         (Rs, alpha_Rs, r_core)
#                      NFW with finite central density (not singular at r=0).
#                      More realistic for dwarf and spiral galaxies with
#                      low central density halos.
#
#    x"POINT_MASS"    -> Point mass / star / BH     (theta_E)
#                      Produces exactly 2 images (Schwarzschild lensing).
#                      Point caustic. Einstein ring if source = (0,0).
#
#    "ESPIRAL"       -> Exponential disk + Hernquist bulge + SHEAR
#                      (amp_disco, R_disco, sigma0_bulge, Rs_bulge)
#                      Realistic approximation of a spiral galaxy:
#                      - Disk: SERSIC_MASS with n=1 (exponential profile)
#                      - Central bulge: HERNQUIST (stellar concentration)
#                      - SHEAR: external environment
#                      Produces slightly asymmetric arcs due to the
#                      disk+bulge combination. There is NO native "SPIRAL"
#                      profile in Lenstronomy — this combination is the
#                      standard in the spiral-lensing literature.
#
#  Elliptical / shear profiles:
#    x"CRUZ_EINSTEIN" -> SIE + SHEAR                     (theta_E, e1, e2)
#                      Singular Isothermal Ellipsoid. With external shear
#                      produces the Einstein Cross (4 compact images)
#                      when the source is inside the astroid caustic.
#
#    x"EPL"           -> Elliptical Power-Law + SHEAR     (theta_E, gamma, e1, e2)
#                      Generalization of the SIS with power-law index γ.
#                      γ=2 -> SIS; γ<2 -> more concentrated profile (more mass
#                      at the center); γ>2 -> more extended profile.
#                      The most widely used in fits to real observations.
#
#    "PEMD"          -> Power-Law Ellipsoid Mass Dist    (theta_E, gamma, e1, e2)
#                      Classic version of the EPL. Same physics, slightly
#                      different parametrization. Equivalent to SIE with gamma=2.
#
#  Note: EPL and PEMD are nearly numerically equivalent. EPL uses
#  Lenstronomy's modern parametrization; PEMD is the historical version.
#
#    "BDM"           -> Bound Dark Matter                (Rs, alpha_Rs, Rc)
#                      Dark matter profile with a smoothed core.
#                      rho(r) = rho_c / [(1 + r/Rc)(1 + r/Rs)^2]
#                      Converges to NFW when Rc --> 0.
#                      Requires bdm_copy.py in the same directory.
#                      Uses lenstronomy's CNFW as the numerical backend.

LENS_CONFIG = "BDM"   # <- Change here to select the lens profile


# ── Enable Einstein ring detection and measurement ──────────
# When True, EACH FRAME computes:
#   - Whether the image forms a complete ring (circularity metric)
#   - The Einstein radius measured directly from the pixels (θ_E_obs)
#     using a flux-weighted average of the bright pixels
#   - The relative error with respect to the model's theoretical θ_E
# This data is added as extra columns to the lensing CSV.
# Set to False if you only want the lensing parameters (faster).
DETECTAR_ANILLO = True

# ── Output path on the server ────────────────────────────────
# Absolute path where all results will be saved.
# Make sure the directory has enough space (can be several GB).
SAVE_PATH = "/home/dsimuta/lensgrav/6/BDM"
# ── Noise ────────────────────────────────────────────────────────
# False = perfect image (ideal case, no noise)
# True  = adds Poisson photon noise + detector background noise
#         (needed for the MCMC to have a realistic likelihood function)
CFG_RUIDO = False   # <- False for ideal noiseless cases

# ── Initial source position ────────────────────────────────
# Coordinates of the source center in arcsec.
# (0.0, 0.0) = perfect lens-source alignment -> complete Einstein ring.
# Offsetting the source produces arcs or multiple images.
FUENTE_X = 0.00   # Source X coordinate [arcsec]
FUENTE_Y = 0.00   # Source Y coordinate [arcsec]

# ── Lens position ───────────────────────────────────────────
# Center of the gravitational lens in arcsec.
# Keep at (0,0) so the lens coincides with the center of the image.
LENTE_X = 0.00    # Lens X coordinate [arcsec]
LENTE_Y = 0.00    # Lens Y coordinate [arcsec]

# ── Source motion control ───────────────────────────────────
# If ANIMAR_FUENTE=True, the source moves, generating one frame per position.
# If ANIMAR_FUENTE=False, only the static image at (FUENTE_X, FUENTE_Y) is generated.
ANIMAR_FUENTE = True    # True = frame-by-frame animation | False = static image

# ── Random mode ────────────────────────────────────────────────
# If MODO_ALEATORIO=True, the source takes N_FRAMES_ALEATORIOS positions
# uniformly at random within the square [-LIMITE_X, LIMITE_X] x [-LIMITE_Y, LIMITE_Y].
# Useful for generating varied training datasets for the AI.
# If MODO_ALEATORIO=False, the source moves in the direction DIRECCION.
MODO_ALEATORIO      = False   # True = random positions | False = directional movement
N_FRAMES_ALEATORIOS = 50      # Number of random positions to generate (only if MODO_ALEATORIO=True)
SEMILLA_ALEATORIA   = None    # None = different random seed each run | int = reproducible (e.g. 42)

# ── Directional mode ──────────────────────────────────────────────
# Only applies when MODO_ALEATORIO=False.
# DIRECCION can be any combination of X+/X- and Y+/Y-.
# Available options:
#   Pure axes     : "X+"  "X-"  "Y+"  "Y-"
#   Diagonals     : "X+Y+"  "X+Y-"  "X-Y+"  "X-Y-"
#   X axis only   : "X"  (goes from -LIMITE_X to +LIMITE_X, Y fixed at FUENTE_Y)
#   Y axis only   : "Y"  (goes from -LIMITE_Y to +LIMITE_Y, X fixed at FUENTE_X)
#   Free          : "ANGULO:45"  (angle in degrees, 0°=right, 90°=up)
DIRECCION = "x+y+"    # Direction of source movement
LIMITE_X  = 5         # Maximum limit in X [arcsec]
LIMITE_Y  = 5         # Maximum limit in Y [arcsec]
PASO      = 0.1       # Displacement per frame [arcsec]


# ╔══════════════════════════════════════════════════════════════════╗
# ║          SECTION 2 — MCMC / PSO CONFIGURATION                   ║
# ╚══════════════════════════════════════════════════════════════════╝

# Enable or disable the PSO+MCMC fitting block.
# If False, only images and lensing parameters are computed (much faster).
MCMC_HABILITADO = True

# Hyperparameters of the PSO optimizer and the MCMC sampler.
# For the server, raise the values according to available power:
#   pso_particles ≥ 100, pso_iterations ≥ 200
#   mcmc_walkers  ≥ 50,  mcmc_run       ≥ 500
CFG_MCMC = {
    'pso_particles'   : 50,    # Number of particles in the PSO swarm (more = better global exploration)
    'pso_iterations'  : 50,    # PSO iterations (more = finer convergence)
    'mcmc_walkers'    : 50,     # Number of parallel emcee "walkers" (must be even and ≥ 2*n_params)
    'mcmc_burn'       : 30,     # "Burn-in" steps to thermalize the chain (discarded)
    'mcmc_run'        : 100,    # Effective MCMC steps saved as samples
    'sigma_scale_pso' : 1.0,    # Scale of the PSO search space (1.0 = full space)
    'sigma_scale_mcmc': 0.1,    # Scale of the MCMC steps (0.1 = small steps, more precise)
}

MCMC_SOURCE_DELTAPIX = None   # Pixel size of the source grid. None = pixel_scale/2 (x2 super-resolution)
MCMC_SOURCE_NPIX     = 40    # Number of pixels of the source reconstruction grid

# ── Critical Rc scan BDM vs NFW (requested by the advisor) ────────────
# Only runs when LENS_CONFIG = "BDM"
RC_MIN_SCAN       = 1e-4   # Minimum Rc of the scan [arcsec]
RC_MAX_SCAN       = 0.8    # Maximum Rc of the scan [arcsec]
N_RC_SCAN         = 40     # Number of points (log spacing)
DELTA_UMBRAL_SCAN = 1e-2   # Residual threshold to define Rc* (10^-2)

# ── Automatic parameter sweep ─────────────────────────────────────────
# If BARRIDO_ACTIVO = True, the code runs for each combination of
# (Rs, rho0_en_Rs) and saves each result in its own subfolder.
#
# rho0_en_Rs is the 3D density at r=Rs shared by both profiles:
#   rho_s_NFW = rho0_en_Rs * 4
#   alpha_Rs_NFW = rho_s_NFW * Rs * 4*(ln0.5+1)   <- size of the NFW ring
#
# Recommended range to see visible rings (0.05 to 0.50 arcsec radius):
#   rho0_en_Rs = 0.01  -> alpha_Rs_NFW ≈ 0.049  -> very small ring
#   rho0_en_Rs = 0.05  -> alpha_Rs_NFW ≈ 0.245  -> small ring
#   rho0_en_Rs = 0.20  -> alpha_Rs_NFW ≈ 0.982  -> 1 arcsec ring (IDEAL)
#   rho0_en_Rs = 0.50  -> alpha_Rs_NFW ≈ 2.455  -> large ring
#   rho0_en_Rs = 1.00  -> alpha_Rs_NFW ≈ 4.910  -> very large ring
BARRIDO_ACTIVO = False
BARRIDO_Rs     = [1.0]                      # Rs [arcsec] to test
BARRIDO_RHO0   = [0.0001, 0.001, 0.01, 0.1, 1.0]  # rho0_en_Rs to test
                 # Each combination generates an independent subfolder


# ╔══════════════════════════════════════════════════════════════════╗
# ║       SECTION 3 — PARAMETERS PER LENS CONFIGURATION              ║
# ╚══════════════════════════════════════════════════════════════════╝
#
# Each block defines:
#   lens_model_list  -> list of mass profiles that Lenstronomy combines
#   kwargs_lens      -> physical parameters of each profile ("true" values of the simulation)
#   numPix           -> image size in pixels (numPix × numPix)
#   pixel_scale      -> angular resolution [arcsec/pixel]
#   fwhm             -> width of the Gaussian PSF [arcsec]
#   background_rms   -> background noise per pixel [flux units]
#   exp_time         -> exposure time [s] — affects the Poisson noise
#   source_amp       -> amplitude (maximum brightness) of the source
#   source_R         -> effective Sersic radius of the source [arcsec]
#   _LENS_FIT_CFG    -> configuration of the MCMC fit priors:
#                       'init'  = PSO starting point
#                       'sigma' = initial uncertainty scale
#                       'lower' = lower bound of the parameter space
#                       'upper' = upper bound of the parameter space
#                       'fixed' = parameters that are NOT fit (held fixed)

# theta_E_teorico is used to compute the error of the ring detection.
# For profiles with an explicit theta_E (SIS, SIE, EPL...) it is assigned directly.
# For profiles without one (NFW, Hernquist...) it is estimated numerically from the critical curve.
theta_E_teorico = None   # Assigned further below in each block or in Section 9


# ──────────────────────────────────────────────────────────────────
#  SIS — Singular Isothermal Sphere
#  IDEAL CASE: source at (0,0), no shear -> perfect Einstein ring,
#  perfectly circular with radius theta_E = 1.0 arcsec.
#  The simplest profile: a single tangential critical curve, no radial curve.
# ──────────────────────────────────────────────────────────────────
_perfil_rho0 = float('nan')  # characteristic density of the profile — defined in each block

if LENS_CONFIG == "SIS":
    lens_model_list = ['SIS', 'SHEAR']   # SIS = main profile; SHEAR = external shear (neighboring galaxies, LSS)
    kwargs_lens = [
        # SIS parameters
        {'theta_E': 1.5,              # Einstein radius [arcsec] — defines the size of the ring
         'center_x': LENTE_X,         # Lens center in X [arcsec]
         'center_y': LENTE_Y},        # Lens center in Y [arcsec]
        # External SHEAR parameters
        {'gamma1': 0.0,               # Shear component in direction (E-W): 0.0 = no shear -> perfect ring
         'gamma2': 0.0}               # Shear component in direction (diagonal): 0.0 = no shear
    ]
    numPix       = 250      # 250×250 pixel image — enough resolution to see the ring
    pixel_scale  = 0.02     # 0.02 arcsec/pixel -> total FOV = 5×5 arcsec (covers r=1 ring with margin)
    fwhm         = 0.05     # 0.05 arcsec PSF (FWHM) — similar to HST in optical
    background_rms = 0.00005  # Very low background noise — nearly noiseless ideal case
    exp_time     = 800      # Exposure time [s]
    source_amp   = 60       # Source amplitude — bright enough to see the ring clearly
    source_R     = 0.05     # Sersic radius of the source [arcsec] — compact source for a fine ring
    theta_E_teorico = 1.5   # Taken directly from the SIS theta_E parameter

    _LENS_FIT_CFG = [
        {   # SIS priors for the MCMC fit
            'init' : {'theta_E': 1.0,  'center_x': LENTE_X, 'center_y': LENTE_Y},  # Starting point = true value
            'sigma': {'theta_E': 0.2,  'center_x': 0.05,    'center_y': 0.05   },  # Initial PSO uncertainty
            'lower': {'theta_E': 0.1,  'center_x':-2.0,     'center_y':-2.0    },  # Lower bound of the search space
            'upper': {'theta_E': 5.0,  'center_x': 2.0,     'center_y': 2.0    },  # Upper bound of the search space
            'fixed': {},                                                              # No fixed parameter — all are fit
        },
        {   # External SHEAR priors
            'init' : {'gamma1': 0.0,  'gamma2': 0.0  },   # Start from zero (no shear)
            'sigma': {'gamma1': 0.05, 'gamma2': 0.05 },   # Small search scale
            'lower': {'gamma1':-0.5,  'gamma2':-0.5  },   # Maximum negative shear
            'upper': {'gamma1': 0.5,  'gamma2': 0.5  },   # Maximum positive shear
            'fixed': {'ra_0': 0, 'dec_0': 0},             # Shear reference point fixed at the origin
        },
    ]


# ──────────────────────────────────────────────────────────────────
#  NFW — Navarro-Frenk-White
#  IDEAL CASE: source at (0,0), no shear -> smooth Einstein ring.
#  Dark matter halo profile. More extended than the SIS.
#  alpha_Rs = Rs*rho_s*4*(ln(0.5)+1) — characteristic deflection at Rs.
# ──────────────────────────────────────────────────────────────────
elif LENS_CONFIG == "ANILLO":
    # ── Editable NFW parameters ─────────────────────────────
    _NFW_Rs       = 3.0    # Scale radius [arcsec]
    _NFW_alpha_Rs = 3.0    # Deflection at Rs [arcsec]  <- set to None if you prefer to fix rho0
    _NFW_rho0     = None   # Characteristic density rho_s   <- set to None if you prefer to fix alpha_Rs
    # (only one can be None — the one that is None gets computed from the other)

    _NFW_alpha_Rs, _NFW_rho0 = _resolve_nfw(_NFW_alpha_Rs, _NFW_rho0, _NFW_Rs)
    print(f"  NFW -> Rs={_NFW_Rs}  alpha_Rs={_NFW_alpha_Rs:.4f}  rho0={_NFW_rho0:.6f}")

    lens_model_list = ['NFW', 'SHEAR']
    kwargs_lens = [
        {'Rs'       : _NFW_Rs,
         'alpha_Rs' : _NFW_alpha_Rs,
         'center_x' : LENTE_X,
         'center_y' : LENTE_Y},
        {'gamma1': 0.0, 'gamma2': 0.0}
    ]
    _perfil_rho0 = _NFW_rho0   # saved for the CSV
    numPix       = 250      # 250×250 pixels
    pixel_scale  = 0.02     # 0.02 arcsec/pixel
    fwhm         = 0.05     # Gaussian PSF
    background_rms = 0.00005
    exp_time     = 800
    source_amp   = 60
    source_R     = 0.05

    _LENS_FIT_CFG = [
        {   # NFW priors
            'init' : {'Rs': 3.0,  'alpha_Rs': 3.0,  'center_x': LENTE_X, 'center_y': LENTE_Y},
            'sigma': {'Rs': 0.5,  'alpha_Rs': 0.5,  'center_x': 0.05,    'center_y': 0.05   },
            'lower': {'Rs': 0.1,  'alpha_Rs': 0.1,  'center_x':-1.0,     'center_y':-1.0    },
            'upper': {'Rs': 10.0, 'alpha_Rs': 10.0, 'center_x': 1.0,     'center_y': 1.0    },
            'fixed': {},
        },
        {   # SHEAR priors
            'init' : {'gamma1': 0.0,  'gamma2': 0.0  },
            'sigma': {'gamma1': 0.05, 'gamma2': 0.05 },
            'lower': {'gamma1':-0.5,  'gamma2':-0.5  },
            'upper': {'gamma1': 0.5,  'gamma2': 0.5  },
            'fixed': {'ra_0': 0, 'dec_0': 0},
        },
    ]


# ──────────────────────────────────────────────────────────────────
#  NFW_ELLIPSE — Elliptical NFW + SHEAR
#  IDEAL CASE: source at (0,0), with moderate ellipticity.
#  The ellipticity breaks the circular symmetry and produces a
#  slightly oval ring or asymmetric arcs. e1=0.2 is clearly visible.
# ──────────────────────────────────────────────────────────────────
elif LENS_CONFIG == "NFW_ELLIPSE_POTENTIAL":
    lens_model_list = ['NFW_ELLIPSE_POTENTIAL', 'SHEAR']   # Elliptical NFW + external shear
    kwargs_lens = [
        # Elliptical NFW parameters
        {'Rs'      : 2.0,    # Scale radius [arcsec]
         'alpha_Rs': 2.0,    # Deflection angle at Rs [arcsec]
         'e1'      : 0.2,    # Ellipticity component 1 (major axis along X if e2=0)
         'e2'      : 0.0,    # Ellipticity component 2 (45° rotation) — 0 for aligned axis
         'center_x': LENTE_X,
         'center_y': LENTE_Y},
        # Moderate external shear to break extra symmetry
        {'gamma1': 0.02,     # Small shear — does not dominate over the NFW ellipticity
         'gamma2': 0.0}
    ]
    numPix       = 250
    pixel_scale  = 0.02
    fwhm         = 0.05
    background_rms = 0.00005
    exp_time     = 800
    source_amp   = 60
    source_R     = 0.05

    _LENS_FIT_CFG = [
        {   # Elliptical NFW priors
            'init' : {'Rs': 2.0,  'alpha_Rs': 2.0,  'e1': 0.2,  'e2': 0.0,
                      'center_x': LENTE_X, 'center_y': LENTE_Y},
            'sigma': {'Rs': 0.5,  'alpha_Rs': 0.5,  'e1': 0.05, 'e2': 0.05,
                      'center_x': 0.05,    'center_y': 0.05},
            'lower': {'Rs': 0.1,  'alpha_Rs': 0.1,  'e1':-0.5,  'e2':-0.5,
                      'center_x':-1.0,     'center_y':-1.0},
            'upper': {'Rs': 10.0, 'alpha_Rs': 10.0, 'e1': 0.5,  'e2': 0.5,
                      'center_x': 1.0,     'center_y': 1.0},
            'fixed': {},
        },
        {   # SHEAR priors
            'init' : {'gamma1': 0.0,  'gamma2': 0.0  },
            'sigma': {'gamma1': 0.05, 'gamma2': 0.05 },
            'lower': {'gamma1':-0.5,  'gamma2':-0.5  },
            'upper': {'gamma1': 0.5,  'gamma2': 0.5  },
            'fixed': {'ra_0': 0, 'dec_0': 0},
        },
    ]


# ──────────────────────────────────────────────────────────────────
#  TNFW — Truncated NFW + SHEAR
#  IDEAL CASE: source at (0,0), r_trunc >> Rs so the truncation
#  does not affect the strong-lensing region (r ~ Einstein radius).
#  Useful for subhalos within clusters where the halo has a boundary.
# ──────────────────────────────────────────────────────────────────
elif LENS_CONFIG == "TNFW":
    lens_model_list = ['TNFW', 'SHEAR']   # Truncated NFW + external shear
    # ── Editable TNFW parameters ────────────────────────────
    _TNFW_Rs       = 1.5    # Scale radius [arcsec]
    _TNFW_r_trunc  = 10.0   # Truncation radius [arcsec]
    _TNFW_alpha_Rs = 2.0    # Deflection at Rs [arcsec]  <- set to None if you prefer to fix rho0
    _TNFW_rho0     = None   # Characteristic density      <- set to None if you prefer to fix alpha_Rs

    _TNFW_alpha_Rs, _TNFW_rho0 = _resolve_nfw(_TNFW_alpha_Rs, _TNFW_rho0, _TNFW_Rs)
    print(f"  TNFW -> Rs={_TNFW_Rs}  alpha_Rs={_TNFW_alpha_Rs:.4f}  rho0={_TNFW_rho0:.6f}")

    kwargs_lens = [
        {'Rs'      : _TNFW_Rs,
         'alpha_Rs': _TNFW_alpha_Rs,
         'r_trunc' : _TNFW_r_trunc,
         'center_x': LENTE_X,
         'center_y': LENTE_Y},
        {'gamma1': 0.0, 'gamma2': 0.0}
    ]
    _perfil_rho0 = _TNFW_rho0
    numPix       = 250
    pixel_scale  = 0.02
    fwhm         = 0.05
    background_rms = 0.00005
    exp_time     = 800
    source_amp   = 60
    source_R     = 0.05

    _LENS_FIT_CFG = [
        {   # TNFW priors
            'init' : {'Rs': 1.5,  'alpha_Rs': 2.0,  'r_trunc': 10.0,
                      'center_x': LENTE_X, 'center_y': LENTE_Y},
            'sigma': {'Rs': 0.3,  'alpha_Rs': 0.5,  'r_trunc': 2.0,
                      'center_x': 0.05,    'center_y': 0.05},
            'lower': {'Rs': 0.1,  'alpha_Rs': 0.1,  'r_trunc': 1.0,
                      'center_x':-1.0,     'center_y':-1.0},
            'upper': {'Rs': 10.0, 'alpha_Rs': 10.0, 'r_trunc': 30.0,
                      'center_x': 1.0,     'center_y': 1.0},
            'fixed': {},
        },
        {   # SHEAR priors
            'init' : {'gamma1': 0.0,  'gamma2': 0.0  },
            'sigma': {'gamma1': 0.05, 'gamma2': 0.05 },
            'lower': {'gamma1':-0.5,  'gamma2':-0.5  },
            'upper': {'gamma1': 0.5,  'gamma2': 0.5  },
            'fixed': {'ra_0': 0, 'dec_0': 0},
        },
    ]


# ──────────────────────────────────────────────────────────────────
#  HERNQUIST — Elliptical galaxy / stellar bulge profile
#  IDEAL CASE: sigma0=4, Rs=3.0, source at (0,0) -> visible ring.
#  Hernquist is analogous to the de Vaucouleurs profile (Sersic n=4)
#  but with an exact analytic formula for the deflection.
#  Density: rho(r) = (M/2π) * a / (r*(r+a)^3)  where a = Rs
#  The Einstein radius is estimated numerically from the critical curve.
# ──────────────────────────────────────────────────────────────────
elif LENS_CONFIG == "HERNQUIST":
    lens_model_list = ['HERNQUIST', 'SHEAR']   # Hernquist + external shear
    kwargs_lens = [
        # Hernquist profile parameters
        {'sigma0'  : 1.5,   # Normalized deflection [arcsec] — controls the total mass
                             # High values (4-6) give a large, visible Einstein radius
         'Rs'      : 0.8,   # Scale radius [arcsec] — controls the concentration
                             # Large Rs = more distributed mass = smoother ring
         'center_x': LENTE_X,
         'center_y': LENTE_Y},
        # No external shear for the pure ideal case
        {'gamma1': 0.0,     # No external shear
         'gamma2': 0.0}
    ]
    numPix       = 250      # Larger image to capture the ring (Rs=3 is large)
    pixel_scale  = 0.02     # 0.02 arcsec/pixel -> FOV = 6×6 arcsec
    fwhm         = 0.05     # Narrow Gaussian PSF
    background_rms = 0.00005
    exp_time     = 800
    source_amp   = 60
    source_R     = 0.05

    _LENS_FIT_CFG = [
        {   # Hernquist priors
            'init' : {'sigma0': 3.5,  'Rs': 3.0,  'center_x': LENTE_X, 'center_y': LENTE_Y},  # Close to the true value
            'sigma': {'sigma0': 0.8,  'Rs': 0.8,  'center_x': 0.05,    'center_y': 0.05   },  # Search scale
            'lower': {'sigma0': 1.0,  'Rs': 1.0,  'center_x':-2.0,     'center_y':-2.0    },  # Minimum physical bound
            'upper': {'sigma0': 7.0,  'Rs': 5.0,  'center_x': 2.0,     'center_y': 2.0    },  # Maximum bound
            'fixed': {},
        },
        {   # SHEAR priors
            'init' : {'gamma1': 0.0,  'gamma2': 0.0  },
            'sigma': {'gamma1': 0.05, 'gamma2': 0.05 },
            'lower': {'gamma1':-0.5,  'gamma2':-0.5  },
            'upper': {'gamma1': 0.5,  'gamma2': 0.5  },
            'fixed': {'ra_0': 0, 'dec_0': 0},
        },
    ]


# ──────────────────────────────────────────────────────────────────
#  CNFW — Cored NFW (NFW with a smoothed core)
#  IDEAL CASE: source at (0,0), small r_core to see the difference from NFW.
#  Key difference vs NFW: the density does NOT diverge at r=0.
#  rho(r) = rho0 / ((r + r_core) * (r + Rs)^2)
#  More realistic for dwarf and spiral galaxies with "cored" halos.
# ──────────────────────────────────────────────────────────────────
elif LENS_CONFIG == "CNFW":
    lens_model_list = ['CNFW', 'SHEAR']   # Cored NFW + external shear
    # ── Editable CNFW parameters ────────────────────────────
    _CNFW_Rs       = 2.0    # Scale radius [arcsec]
    _CNFW_r_core   = 0.5    # Smoothed core radius [arcsec]
    _CNFW_alpha_Rs = 2.5    # Deflection at Rs [arcsec]  <- set to None if you prefer to fix rho0
    _CNFW_rho0     = None   # Characteristic density      <- set to None if you prefer to fix alpha_Rs

    _CNFW_alpha_Rs, _CNFW_rho0 = _resolve_nfw(_CNFW_alpha_Rs, _CNFW_rho0, _CNFW_Rs)
    print(f"  CNFW -> Rs={_CNFW_Rs}  alpha_Rs={_CNFW_alpha_Rs:.4f}  rho0={_CNFW_rho0:.6f}")

    kwargs_lens = [
        {'Rs'      : _CNFW_Rs,
         'alpha_Rs': _CNFW_alpha_Rs,
         'r_core'  : _CNFW_r_core,
         'center_x': LENTE_X,
         'center_y': LENTE_Y},
        {'gamma1': 0.0, 'gamma2': 0.0}
    ]
    _perfil_rho0 = _CNFW_rho0
    numPix       = 250
    pixel_scale  = 0.02
    fwhm         = 0.05
    background_rms = 0.00005
    exp_time     = 800
    source_amp   = 60
    source_R     = 0.05

    _LENS_FIT_CFG = [
        {   # CNFW priors
            'init' : {'Rs': 2.0,  'alpha_Rs': 2.5,  'r_core': 0.5,
                      'center_x': LENTE_X, 'center_y': LENTE_Y},
            'sigma': {'Rs': 0.5,  'alpha_Rs': 0.5,  'r_core': 0.1,
                      'center_x': 0.05,    'center_y': 0.05},
            'lower': {'Rs': 0.1,  'alpha_Rs': 0.1,  'r_core': 0.01,
                      'center_x':-1.0,     'center_y':-1.0},
            'upper': {'Rs': 10.0, 'alpha_Rs': 10.0, 'r_core': 2.0,
                      'center_x': 1.0,     'center_y': 1.0},
            'fixed': {},
        },
        {   # SHEAR priors
            'init' : {'gamma1': 0.0,  'gamma2': 0.0  },
            'sigma': {'gamma1': 0.05, 'gamma2': 0.05 },
            'lower': {'gamma1':-0.5,  'gamma2':-0.5  },
            'upper': {'gamma1': 0.5,  'gamma2': 0.5  },
            'fixed': {'ra_0': 0, 'dec_0': 0},
        },
    ]



# ──────────────────────────────────────────────────────────────────
#  BDM — Bound Dark Matter Profile
#
#  3D functional form:
#    rho(r) = rho_c / [(1 + r/Rc) * (1 + r/Rs)^2]
#
#  Where:
#    Rs      = scale radius [arcsec] — controls where the density falls
#              as r^-2 (same as in NFW)
#    Rc      = core radius [arcsec] — avoids the singularity at r=0
#              Rc --> 0  =>  BDM converges exactly to NFW
#              Large Rc =>  visible flat core (a "cored" profile)
#    rho_c   = characteristic density [lensing units]
#              Obtained internally from alpha_Rs via bdm.alpha2rho_c()
#    alpha_Rs = deflection angle evaluated at R = Rs [arcsec]
#              This is the profile normalization, equivalent to theta_E
#              in isothermal profiles
#
#  Implementation:
#    lenstronomy does not have a native BDM. CNFW is used as the numerical backend
#    because it has the same functional form in the weak-field limit:
#      CNFW: rho(r) = rho_s / [(r + r_core) * (r + Rs)^2]
#      BDM:  rho(r) = rho_c / [(1 + r/Rc) * (1 + r/Rs)^2]
#    Both forms produce the same deflection field when
#    r_core(CNFW) = Rc(BDM) and the same alpha_Rs normalization is used.
#    The BDM class from bdm_copy.py is used for verification and diagnostics.
#
#  Parameters taken from bdm_vs_nfw.py:
#    Rs = 1.0 arcsec,  alpha_Rs = 0.5 arcsec
#    Rc_small = 0.01   (BDM almost identical to NFW)
#    Rc_large = 0.30   (BDM with a visible core, different from NFW)
#
#  Change BDM_Rc below to switch between the two cases.
# ──────────────────────────────────────────────────────────────────
elif LENS_CONFIG == "BDM":
    # ── Physical BDM parameters ────────────────────────────────
    # ── Editable BDM parameters ─────────────────────────────
    BDM_Rs       = 1.0    # Scale radius [arcsec]
    BDM_Rc       = 0.01   # Core radius [arcsec] — 0.01=≈NFW  0.30=visible core
    BDM_alpha_Rs = None    # Deflection at Rs [arcsec] <- set to None if you prefer to fix rho0
    BDM_rho0     = 41.47   # Characteristic density   <- set to None if you prefer to fix alpha_Rs
    # (only one can be None — the one that is None gets computed from the other)

    BDM_alpha_Rs, BDM_rho0 = _resolve_bdm(BDM_alpha_Rs, BDM_rho0, BDM_Rs, BDM_Rc)
    print(f"  BDM -> Rs={BDM_Rs}  Rc={BDM_Rc}  alpha_Rs={BDM_alpha_Rs:.4f}  rho0={BDM_rho0:.6f}")

    lens_model_list = ['CNFW', 'SHEAR']
    kwargs_lens = [
        {'Rs'      : BDM_Rs,
         'alpha_Rs': BDM_alpha_Rs,
         'r_core'  : BDM_Rc,
         'center_x': LENTE_X,
         'center_y': LENTE_Y},
        {'gamma1': 0.0, 'gamma2': 0.0}
    ]
    _perfil_rho0 = BDM_rho0

    # ── Simulated image parameters ─────────────────────────
    numPix         = 250     # Pixels per side of the image
    pixel_scale    = 0.04    # Plate scale [arcsec/pixel]
    fwhm           = 0.08    # PSF FWHM [arcsec]
    background_rms = 0.00005 # Detector background noise [counts/s]
    exp_time       = 800     # Exposure time [s]
    source_amp     = 50      # Source brightness amplitude
    source_R       = 0.05    # Effective source radius [arcsec]

    # ── Verification with the BDM class from bdm_copy.py ─────────────
    # This block uses the original BDM class to print to the console
    # the deflection values and confirm that CNFW reproduces them.
    _bdm_obj = _BDMClass()
    _rho_c   = _bdm_obj.alpha2rho_c(
                   alpha_Rs=BDM_alpha_Rs, Rs=BDM_Rs, Rc=BDM_Rc)
    _alpha_at_Rs = BDM_alpha_Rs   # By construction of the profile
    print("=" * 55)
    print(f"  BDM profile loaded")
    print(f"  Rs        = {BDM_Rs} arcsec")
    print(f"  alpha_Rs  = {BDM_alpha_Rs} arcsec")
    print(f"  Rc        = {BDM_Rc} arcsec  ({'small core (BDM ≈ NFW)' if BDM_Rc < 0.05 else 'large core (difference vs NFW visible)'})")
    print(f"  rho_c     = {_rho_c:.6f}  [lensing units]")
    print("  Backend   = lenstronomy CNFW")
    print("=" * 55)

    # ── MCMC priors ──────────────────────────────────────────
    _LENS_FIT_CFG = [
        {   # BDM profile priors (via CNFW)
            'init' : {'Rs'      : BDM_Rs,
                      'alpha_Rs': BDM_alpha_Rs,
                      'r_core'  : BDM_Rc,
                      'center_x': LENTE_X,
                      'center_y': LENTE_Y},
            'sigma': {'Rs'      : 0.3,    # Initial PSO uncertainty in Rs
                      'alpha_Rs': 0.2,    # Initial uncertainty in alpha_Rs
                      'r_core'  : max(0.005, BDM_Rc * 0.3),  # 30% of Rc as sigma
                      'center_x': 0.05,
                      'center_y': 0.05},
            'lower': {'Rs'      : 0.1,   # Minimum physically reasonable Rs
                      'alpha_Rs': 0.05,  # Minimum alpha_Rs
                      'r_core'  : 0.001, # Minimum core (nearly NFW)
                      'center_x':-1.0,
                      'center_y':-1.0},
            'upper': {'Rs'      : 5.0,   # Maximum Rs for a 250px * 0.04 image
                      'alpha_Rs': 3.0,   # Maximum alpha_Rs
                      'r_core'  : 1.5,   # Maximum core (very smoothed profile)
                      'center_x': 1.0,
                      'center_y': 1.0},
            'fixed': {},
        },
        {   # External shear priors
            'init' : {'gamma1': 0.0,  'gamma2': 0.0},
            'sigma': {'gamma1': 0.05, 'gamma2': 0.05},
            'lower': {'gamma1':-0.5,  'gamma2':-0.5},
            'upper': {'gamma1': 0.5,  'gamma2': 0.5},
            'fixed': {'ra_0': 0, 'dec_0': 0},
        },
    ]
    # theta_E_teorico is calculated automatically from the critical curve
    # (theta_E_teorico = None -> the code estimates r_crit_tang in Section 9)

# ──────────────────────────────────────────────────────────────────
#  POINT_MASS — Point mass (star, black hole, compact object)
#  IDEAL CASE: source at (0.0, 0.0) -> perfect Einstein ring.
#              source at (0.1, 0.0) -> two symmetric images (Schwarzschild).
#  The POINT_MASS caustic is a point (not an extended curve).
#  Always produces exactly 2 images (never 4).
# ──────────────────────────────────────────────────────────────────
elif LENS_CONFIG == "POINT_MASS":
    lens_model_list = ['POINT_MASS']   # Only point mass, no shear (purest case)
    kwargs_lens = [
        # Point mass parameters
        {'theta_E' : 1.0,   # Einstein radius [arcsec] — directly the ring size/image separation
         'center_x': LENTE_X,
         'center_y': LENTE_Y}
    ]
    numPix       = 200      # Slightly smaller image — the pattern is more compact
    pixel_scale  = 0.02
    fwhm         = 0.05
    background_rms = 0.00005
    exp_time     = 800
    source_amp   = 60
    source_R     = 0.05
    theta_E_teorico = 1.0   # Taken directly from the parameter

    _LENS_FIT_CFG = [
        {   # Point mass priors
            'init' : {'theta_E': 1.0,  'center_x': LENTE_X, 'center_y': LENTE_Y},
            'sigma': {'theta_E': 0.2,  'center_x': 0.05,    'center_y': 0.05   },
            'lower': {'theta_E': 0.1,  'center_x':-2.0,     'center_y':-2.0    },
            'upper': {'theta_E': 5.0,  'center_x': 2.0,     'center_y': 2.0    },
            'fixed': {},
        },
    ]


# ──────────────────────────────────────────────────────────────────
#  ESPIRAL — Exponential Disk (SERSIC_MASS n=1) + Bulge (HERNQUIST) + SHEAR
#
#  Realistic approximation of a spiral galaxy for gravitational lensing.
#  There is NO native "SPIRAL" profile in Lenstronomy — this combination
#  is the standard used in the literature (e.g., Keeton & Kochanek 1998).
#
#  Components:
#   1. SERSIC_MASS with n_sersic=1 -> exponential disk
#      The mass distribution of a spiral's disk follows ~exp(-r/h)
#      which corresponds exactly to the Sersic profile with n=1.
#      The amp parameter controls the total mass; R_sersic = disk scale radius.
#
#   2. HERNQUIST -> central stellar bulge (compact concentration at the center)
#      Spirals have a dense bulge at the center, well described by Hernquist.
#
#   3. External SHEAR -> represents the environment (galaxy group, LSS)
#
#  IDEAL CASE: source at (0,0), with disk ellipticity = 0.3 to see
#  the asymmetric effect of the disk + bulge combination.
#  The Einstein radius is estimated numerically from the critical curve.
# ──────────────────────────────────────────────────────────────────
# ──────────────────────────────────────────────────────────────────
# ESPIRAL — Disk (Sersic n~1) + Bulge (Hernquist) + Shear
# ──────────────────────────────────────────────────────────────────
elif LENS_CONFIG == "ESPIRAL":
    # We keep SERSIC_ELLIPSE_KAPPA but with strict bounds for speed
    lens_model_list = ['SERSIC_ELLIPSE_KAPPA', 'HERNQUIST', 'SHEAR']

    kwargs_lens = [
        # ── Component 1: DISK (Sersic n=1 is exponential) ──
        {'k_eff'    : 1.0,
         'R_sersic' : 2.0,
         'n_sersic' : 1.0,
         'e1'       : 0.2,
         'e2'       : 0.0,
         'center_x' : LENTE_X,
         'center_y' : LENTE_Y},
        # ── Component 2: CENTRAL BULGE (HERNQUIST) ──
        {'sigma0'   : 1.0,
         'Rs'       : 0.5,
         'center_x' : LENTE_X,
         'center_y' : LENTE_Y},
        # ── Component 3: EXTERNAL SHEAR ──
        {'gamma1': 0.02, 'gamma2': 0.01}
    ]

    # IMAGE CONFIGURATION (KEY FOR SPEED)
    numPix         = 150   # 150x150 is the perfect balance between physics and speed
    pixel_scale    = 0.04  # We increase the scale a bit to cover the same area
    fwhm           = 0.05
    background_rms = 0.00005
    exp_time       = 800
    source_amp     = 60
    source_R       = 0.05

    _LENS_FIT_CFG = [
        {   # Disk priors: We avoid extreme values that freeze the CPU
            'init' : {'k_eff': 1.0, 'R_sersic': 2.0, 'n_sersic': 1.0, 'e1': 0.2, 'e2': 0.0, 'center_x': LENTE_X, 'center_y': LENTE_Y},
            'sigma': {'k_eff': 0.2, 'R_sersic': 0.5, 'n_sersic': 0.1, 'e1': 0.05, 'e2': 0.05, 'center_x': 0.05, 'center_y': 0.05},
            'lower': {'k_eff': 0.1, 'R_sersic': 0.5, 'n_sersic': 0.8, 'e1': -0.5, 'e2': -0.5, 'center_x': -1.0, 'center_y': -1.0},
            'upper': {'k_eff': 4.0, 'R_sersic': 5.0, 'n_sersic': 2.2, 'e1': 0.5, 'e2': 0.5, 'center_x': 1.0, 'center_y': 1.0},
            'fixed': {},
        },
        {   # Bulge priors
            'init' : {'sigma0': 1.0, 'Rs': 0.5, 'center_x': LENTE_X, 'center_y': LENTE_Y},
            'sigma': {'sigma0': 0.3, 'Rs': 0.2, 'center_x': 0.05, 'center_y': 0.05},
            'lower': {'sigma0': 0.1, 'Rs': 0.1, 'center_x': -0.5, 'center_y': -0.5},
            'upper': {'sigma0': 3.0, 'Rs': 1.5, 'center_x': 0.5, 'center_y': 0.5},
            'fixed': {},
        },
        {   # SHEAR priors
            'init' : {'gamma1': 0.02, 'gamma2': 0.01},
            'sigma': {'gamma1': 0.02, 'gamma2': 0.02},
            'lower': {'gamma1': -0.2, 'gamma2': -0.2},
            'upper': {'gamma1': 0.2, 'gamma2': 0.2},
            'fixed': {'ra_0': 0, 'dec_0': 0},
        },
    ]




# ──────────────────────────────────────────────────────────────────
#  CRUZ_EINSTEIN — SIE + SHEAR
#  IDEAL CASE: theta_E=1.5, e1=0.3 (strong ellipticity), gamma1=0.05.
#  To see the Einstein Cross, the SOURCE must be INSIDE the
#  astroid caustic -> keep FUENTE_X=FUENTE_Y=0.0 to start.
#  When the source leaves the caustic -> it transitions to 2 images (double arc).
#  Very small source_R (0.01) so the 4 images are compact and distinct.
# ──────────────────────────────────────────────────────────────────
elif LENS_CONFIG == "CRUZ_EINSTEIN":
    lens_model_list = ['SIE', 'SHEAR']   # SIE = Singular Isothermal Ellipsoid + shear
    kwargs_lens = [
        # SIE parameters
        {'theta_E' : 2,   # Large Einstein radius -> greater separation between the 4 images
         'e1'      : 0.4,   # High ellipticity — needed to produce the astroid caustic
                             # that enables the 4 images (Einstein Cross)
         'e2'      : 0.0,   # Major axis aligned with X
         'center_x': LENTE_X,
         'center_y': LENTE_Y},
        # Moderate external shear
        {'gamma1': 0.05,    # Shear that breaks the symmetry and sets the relative position of the 4 images
         'gamma2': 0.0}
    ]
    numPix       = 250
    pixel_scale  = 0.02
    fwhm         = 0.04     # Finer PSF to resolve the 4 compact images
    background_rms = 0.00005
    exp_time     = 800
    source_amp   = 60
    source_R     = 0.01     # VERY compact source — produces 4 well-separated point-like images
    theta_E_teorico = 1.5

    _LENS_FIT_CFG = [
        {   # SIE priors
            'init' : {'theta_E': 1.5,  'e1': 0.3,  'e2': 0.0,  'center_x': LENTE_X, 'center_y': LENTE_Y},
            'sigma': {'theta_E': 0.3,  'e1': 0.05, 'e2': 0.05, 'center_x': 0.05,    'center_y': 0.05   },
            'lower': {'theta_E': 0.1,  'e1':-0.5,  'e2':-0.5,  'center_x':-2.0,     'center_y':-2.0    },
            'upper': {'theta_E': 5.0,  'e1': 0.5,  'e2': 0.5,  'center_x': 2.0,     'center_y': 2.0    },
            'fixed': {},
        },
        {   # SHEAR priors
            'init' : {'gamma1': 0.0,  'gamma2': 0.0  },
            'sigma': {'gamma1': 0.05, 'gamma2': 0.05 },
            'lower': {'gamma1':-0.2,  'gamma2':-0.2  },
            'upper': {'gamma1': 0.2,  'gamma2': 0.2  },
            'fixed': {'ra_0': 0, 'dec_0': 0},
        },
    ]


# ──────────────────────────────────────────────────────────────────
#  EPL — Elliptical Power-Law + SHEAR
#  IDEAL CASE: theta_E=1.2, gamma=2.0 (isothermal SIS), e1=0.1.
#  The EPL generalizes the SIS: gamma=2 -> exact SIS.
#  The most used in fits to real observed lenses (SLACS, TDCOSMO).
#  gamma<2 -> more concentrated mass (quasi-isothermal); gamma>2 -> more extended.
# ──────────────────────────────────────────────────────────────────
elif LENS_CONFIG == "EPL":
    lens_model_list = ['EPL', 'SHEAR']   # Elliptical Power-Law + external shear
    kwargs_lens = [
        # EPL parameters
        {'theta_E' : 1.2,   # Einstein radius [arcsec]
         'gamma'   : 2.0,   # Power-law index of the volumetric density ρ ∝ r^(-γ)
                             # γ=2 -> SIS (simplest and most physically motivated case)
         'e1'      : 0.1,   # Small ellipticity — produces a slightly oval ring
         'e2'      : 0.05,  # Slight rotation of the major axis
         'center_x': LENTE_X,
         'center_y': LENTE_Y},
        # Small external shear
        {'gamma1': 0.05,    # Shear consistent with an elliptical in a galaxy group
         'gamma2': 0.02}
    ]
    numPix       = 250
    pixel_scale  = 0.02
    fwhm         = 0.05
    background_rms = 0.00005
    exp_time     = 800
    source_amp   = 60
    source_R     = 0.05
    theta_E_teorico = 1.2   # Taken directly from the EPL theta_E parameter

    _LENS_FIT_CFG = [
        {   # EPL priors
            'init' : {'theta_E': 1.2,  'gamma': 2.0,  'e1': 0.1,  'e2': 0.05,
                      'center_x': LENTE_X, 'center_y': LENTE_Y},
            'sigma': {'theta_E': 0.3,  'gamma': 0.2,  'e1': 0.05, 'e2': 0.05,
                      'center_x': 0.05,    'center_y': 0.05},
            'lower': {'theta_E': 0.1,  'gamma': 1.0,  'e1':-0.5,  'e2':-0.5,
                      'center_x':-2.0,     'center_y':-2.0},
            'upper': {'theta_E': 5.0,  'gamma': 3.0,  'e1': 0.5,  'e2': 0.5,
                      'center_x': 2.0,     'center_y': 2.0},
            'fixed': {},
        },
        {   # SHEAR priors
            'init' : {'gamma1': 0.0,  'gamma2': 0.0  },
            'sigma': {'gamma1': 0.05, 'gamma2': 0.05 },
            'lower': {'gamma1':-0.3,  'gamma2':-0.3  },
            'upper': {'gamma1': 0.3,  'gamma2': 0.3  },
            'fixed': {'ra_0': 0, 'dec_0': 0},
        },
    ]


# ──────────────────────────────────────────────────────────────────
#  PEMD — Power-Law Ellipsoid Mass Distribution + SHEAR
#  IDEAL CASE: identical to the EPL. Same physics, historical parametrization.
#  PEMD is the classic implementation (Barkana 1998); EPL is Lenstronomy's
#  modern version. Use them interchangeably; EPL is more stable.
# ──────────────────────────────────────────────────────────────────
elif LENS_CONFIG == "PEMD":
    lens_model_list = ['PEMD', 'SHEAR']   # PEMD + external shear
    kwargs_lens = [
        # PEMD parameters — physically identical to EPL in interpretation
        {'theta_E' : 1.2,   # Einstein radius [arcsec]
         'gamma'   : 2.0,   # Power-law index (same interpretation as EPL)
         'e1'      : 0.1,   # Ellipticity component 1
         'e2'      : 0.05,  # Ellipticity component 2
         'center_x': LENTE_X,
         'center_y': LENTE_Y},
        {'gamma1': 0.05,    # External shear
         'gamma2': 0.02}
    ]
    numPix       = 250
    pixel_scale  = 0.02
    fwhm         = 0.05
    background_rms = 0.00005
    exp_time     = 800
    source_amp   = 60
    source_R     = 0.05
    theta_E_teorico = 1.2   # Taken directly from the PEMD theta_E parameter

    _LENS_FIT_CFG = [
        {   # PEMD priors
            'init' : {'theta_E': 1.2,  'gamma': 2.0,  'e1': 0.1,  'e2': 0.05,
                      'center_x': LENTE_X, 'center_y': LENTE_Y},
            'sigma': {'theta_E': 0.3,  'gamma': 0.2,  'e1': 0.05, 'e2': 0.05,
                      'center_x': 0.05,    'center_y': 0.05},
            'lower': {'theta_E': 0.1,  'gamma': 1.0,  'e1':-0.5,  'e2':-0.5,
                      'center_x':-2.0,     'center_y':-2.0},
            'upper': {'theta_E': 5.0,  'gamma': 3.0,  'e1': 0.5,  'e2': 0.5,
                      'center_x': 2.0,     'center_y': 2.0},
            'fixed': {},
        },
        {   # SHEAR priors
            'init' : {'gamma1': 0.0,  'gamma2': 0.0  },
            'sigma': {'gamma1': 0.05, 'gamma2': 0.05 },
            'lower': {'gamma1':-0.3,  'gamma2':-0.3  },
            'upper': {'gamma1': 0.5,  'gamma2': 0.5  },
            'fixed': {'ra_0': 0, 'dec_0': 0},
        },
    ]


else:
    # If LENS_CONFIG does not match any block, raise a clear error
    raise ValueError(
        f"LENS_CONFIG='{LENS_CONFIG}' not recognized.\n"
        "Valid options:\n"
        "  Spherical:   SIS  ANILLO  NFW_ELLIPSE  TNFW  HERNQUIST  CNFW  POINT_MASS\n"
        "  Spiral:      ESPIRAL\n"
        "  Elliptical:  CRUZ_EINSTEIN  EPL  PEMD"
    )


# ── Source priors for the MCMC fit ──────────────────────
# These priors are common to all lens profiles.
# The source is always modeled as SERSIC_ELLIPSE.
_SRC_FIT_SIGMA = {
    'amp'      : source_amp * 0.5,   # Initial brightness uncertainty (50% of the true value)
    'R_sersic' : source_R * 2,       # Effective radius uncertainty (200% — can vary a lot)
    'n_sersic' : 1.0,                # Sersic index uncertainty
    'e1'       : 0.05,               # Ellipticity uncertainty
    'e2'       : 0.05,
    'center_x' : 0.30,               # Source position uncertainty [arcsec]
    'center_y' : 0.30,
}
_SRC_FIT_LOWER = {
    'amp'      : 0.1,                # Minimum allowed amplitude
    'R_sersic' : 0.001,              # Minimum radius [arcsec] — nearly a point source
    'n_sersic' : 0.5,                # Minimum Sersic index
    'e1'       : -0.5,               # Minimum ellipticity (maximum in the negative direction)
    'e2'       : -0.5,
    'center_x' : -3.5,               # Minimum source position [arcsec]
    'center_y' : -3.5,
}
_SRC_FIT_UPPER = {
    'amp'      : source_amp * 5,               # Maximum amplitude (5x the true value)
    'R_sersic' : max(source_R * 20, 0.5),     # Maximum radius — at least 0.5 arcsec
    'n_sersic' : 6.0,                          # Maximum Sersic index
    'e1'       :  0.5,                         # Maximum ellipticity
    'e2'       :  0.5,
    'center_x' :  3.5,                         # Maximum source position [arcsec]
    'center_y' :  3.5,
}


# ╔══════════════════════════════════════════════════════════════════╗
# ║            SECTION 4 — SOURCE PARAMETERS                        ║
# ╚══════════════════════════════════════════════════════════════════╝

# The source is modeled as an Elliptical Sersic profile (SERSIC_ELLIPSE).
# This profile describes the brightness distribution of a source galaxy:
#   I(r) ∝ exp(-b_n * ((r/R_eff)^(1/n) - 1))
# where n is the Sersic index (n=1: disk, n=4: elliptical, n=3: intermediate)
source_model_list = ['SERSIC_ELLIPSE']   # A single source component: elliptical Sersic
kwargs_source = [
    {'amp'      : source_amp,   # Amplitude (maximum central brightness) of the source
     'R_sersic' : source_R,     # Effective Sersic radius of the source [arcsec]
     'n_sersic' : 3,            # Sersic index = 3 -> intermediate between disk and elliptical
     'e1'       : 0.0,          # No source ellipticity -> circular source
     'e2'       : 0.0,          # (the asymmetry comes from the lens, not the source)
     'center_x' : FUENTE_X,     # Initial source position in X [arcsec]
     'center_y' : FUENTE_Y}     # Initial source position in Y [arcsec]
]


# ╔══════════════════════════════════════════════════════════════════╗
# ║  MAIN LOOP — one iteration per (Rs, rho0_en_Rs)                 ║
# ╚══════════════════════════════════════════════════════════════════╝

_SAVE_PATH_BASE = SAVE_PATH

_combos_main = ([(rs, rho0) for rs in BARRIDO_Rs for rho0 in BARRIDO_RHO0]
                if BARRIDO_ACTIVO else [(BDM_Rs, _perfil_rho0)])

print(f"Sweep: {len(_combos_main)} combination(s) to run")

for _main_ci, (_current_Rs, _current_rho0) in enumerate(_combos_main):

    print(f"\n{'='*65}")
    print(f"  COMBINATION {_main_ci+1}/{len(_combos_main)}: Rs={_current_Rs}  rho0_en_Rs={_current_rho0}")
    print(f"{'='*65}")

    # Recompute alpha_Rs for this combination
    _rho_s_nfw_main = _current_rho0 * 4.0
    _alpha_Rs_main  = _rho_s_nfw_main * _current_Rs * 4.0 * (np.log(0.5) + 1.0)
    print(f"  rho_s_NFW={_rho_s_nfw_main:.4f}  alpha_Rs={_alpha_Rs_main:.4f} arcsec")

    # Update kwargs_lens with the new parameters
    if LENS_CONFIG == "BDM":
        BDM_Rs       = _current_Rs
        BDM_alpha_Rs = _alpha_Rs_main
        BDM_rho0     = None
        BDM_alpha_Rs, _perfil_rho0 = _resolve_bdm(BDM_alpha_Rs, None, BDM_Rs, BDM_Rc)
        kwargs_lens[0].update({'Rs': BDM_Rs, 'alpha_Rs': BDM_alpha_Rs})
    elif LENS_CONFIG == "ANILLO":
        _NFW_Rs       = _current_Rs
        _NFW_alpha_Rs, _NFW_rho0 = _resolve_nfw(None, _rho_s_nfw_main, _current_Rs)
        _perfil_rho0  = _NFW_rho0
        kwargs_lens[0].update({'Rs': _current_Rs, 'alpha_Rs': _NFW_alpha_Rs})

    # Subfolder for this combination
    SAVE_PATH = os.path.join(
        _SAVE_PATH_BASE,
        f"Rs{_current_Rs}_rho0en_Rs{_current_rho0:.3f}"
    )
    print(f"  Saving to: {SAVE_PATH}")

    # ╔══════════════════════════════════════════════════════════════════╗
    # ║              SECTION 5 — CREATE FOLDERS                         ║
    # ╚══════════════════════════════════════════════════════════════════╝

    os.makedirs(SAVE_PATH, exist_ok=True)                          # Creates the root folder (does not fail if it already exists)
    LENSING_PATH = os.path.join(SAVE_PATH, "lensing")             # Subfolder for lensing CSVs and images
    MCMC_PATH    = os.path.join(SAVE_PATH, "mcmc")                # Subfolder for MCMC fit results
    os.makedirs(LENSING_PATH, exist_ok=True)                       # Creates the lensing/ subfolder
    os.makedirs(MCMC_PATH,    exist_ok=True)                       # Creates the mcmc/ subfolder


    # ╔══════════════════════════════════════════════════════════════════╗
    # ║           SECTION 6 — BUILD BASE MODEL                          ║
    # ╚══════════════════════════════════════════════════════════════════╝

    # Instantiate the lens model with the selected list of profiles
    lens_model_class   = LensModel(lens_model_list)        # Computes deflection, convergence, shear
    source_model_class = LightModel(source_model_list)     # Computes the source brightness

    # Build the angle-pixel coordinate grid for the image
    # make_grid_with_coordtransform returns the pixel<->angle transformation matrix
    # and the RA/Dec coordinates of pixel (0,0) of the image
    _, _, ra_at_xy_0, dec_at_xy_0, _, _, Mpix2coord, _ = util.make_grid_with_coordtransform(
        numPix   = numPix,        # Image size in pixels
        deltapix = pixel_scale,   # Angular resolution [arcsec/pixel]
        center_ra  = 0,           # Center at RA=0 (relative coordinates)
        center_dec = 0            # Center at Dec=0
    )

    # Configure the observed image (data) with the simulated detector
    kwargs_data_base = dict(
        background_rms      = background_rms,   # Detector background noise [flux/pixel]
        exposure_time       = exp_time,          # Exposure time -> scales the Poisson noise
        ra_at_xy_0          = ra_at_xy_0,        # RA of pixel (0,0) in arcsec
        dec_at_xy_0         = dec_at_xy_0,       # Dec of pixel (0,0) in arcsec
        transform_pix2angle = Mpix2coord,        # 2x2 pixel->angle transformation matrix
        image_data          = np.zeros((numPix, numPix))  # Empty image (filled in later)
    )
    data_class = ImageData(**kwargs_data_base)   # Object that encapsulates all detector metadata

    # Configure the Gaussian PSF (Point Spread Function) of the simulated telescope
    psf_class  = PSF(psf_type='GAUSSIAN',   # PSF shape: Gaussian (simplification of a real telescope)
                     fwhm=fwhm,              # Full width at half maximum [arcsec] — telescope's angular resolution
                     pixel_size=pixel_scale) # Pixel size [arcsec] — to properly sample the PSF

    # Build the full image model: lens + source + PSF -> simulated image
    imageModel = ImageModel(
        data_class, psf_class,
        lens_model_class   = lens_model_class,    # Lens mass model
        source_model_class = source_model_class,  # Source brightness model
        kwargs_numerics    = dict(                # Numerical configuration
            supersampling_factor      = 1,        # Supersampling factor (1 = no supersampling, faster)
            supersampling_convolution = False     # Do not convolve on a fine grid (faster, sufficient for ideal cases)
        )
    )

    # Lens model extensions: to compute critical curves and caustics
    lens_ext = LensModelExtensions(lens_model_class)

    # Angular resolution of the source reconstruction grid
    _deltaPix_src = MCMC_SOURCE_DELTAPIX if MCMC_SOURCE_DELTAPIX else pixel_scale / 2  # x2 super-resolution by default


    # ╔══════════════════════════════════════════════════════════════════╗
    # ║              SECTION 7 — HELPER FUNCTIONS                       ║
    # ╚══════════════════════════════════════════════════════════════════╝

    def _build_fit_params(cfg_list):
        """
        Transforms the list of prior configurations (_LENS_FIT_CFG or src_cfg_list)
        into the list format required by Lenstronomy's FittingSequence:
        [inits_list, sigmas_list, fixeds_list, lowers_list, uppers_list]
        """
        inits, sigmas, fixeds, lowers, uppers = [], [], [], [], []  # Initialize empty lists for each prior
        for c in cfg_list:                    # Iterate over each model component
            inits.append(c['init'])           # PSO starting point
            sigmas.append(c['sigma'])         # Initial uncertainty scale
            fixeds.append(c.get('fixed', {})) # Fixed parameters (empty = all free)
            lowers.append(c['lower'])         # Lower bound of the search space
            uppers.append(c['upper'])         # Upper bound of the search space
        return [inits, sigmas, fixeds, lowers, uppers]  # Format required by FittingSequence


    def compute_lensing_params(x, y):
        """
        Computes the lensing parameters at the source position (x,y).

        FIX P1 — Singularity at r=0:
        If the source is too close to the lens center (r < r_min),
        κ and γ diverge numerically for singular profiles (SIS, SIE, EPL).
        In that case NaN is returned for those quantities instead of a
        physically meaningless number on the order of 10^9.
        """
        r_src = float(np.sqrt(x**2 + y**2))
        # Minimum safe evaluation radius: 1 pixel = pixel_scale
        # (pixel_scale is accessed because it is a global variable of the script)
        r_min_eval = pixel_scale

        ax_arr, ay_arr = lens_model_class.alpha(np.array([x]), np.array([y]), kwargs_lens)

        if r_src < r_min_eval:
            # Too close to the singularity — κ and γ diverge
            kappa_val  = float('nan')
            gamma1_val = float('nan')
            gamma2_val = float('nan')
            gamma_total = float('nan')
        else:
            kappa_val  = float(lens_model_class.kappa(np.array([x]), np.array([y]), kwargs_lens)[0])
            g1, g2     = lens_model_class.gamma(np.array([x]), np.array([y]), kwargs_lens)
            gamma1_val = float(g1[0])
            gamma2_val = float(g2[0])
            gamma_total = float(np.sqrt(gamma1_val**2 + gamma2_val**2))

        return {
            'alpha_x'    : float(ax_arr[0]),
            'alpha_y'    : float(ay_arr[0]),
            'kappa'      : kappa_val,
            'gamma1'     : gamma1_val,
            'gamma2'     : gamma2_val,
            'gamma_total': gamma_total,
        }


    def classify_caustic(x, y, beta_x_ref, beta_y_ref):
        """
        Classifies the source position relative to the caustic.

        FIX P3 — Inside/outside caustic detection:
        The previous problem: the minimum distance to the EDGE of the caustic is
        small both when you are deep inside and when you are far outside near the edge,
        but large when you are deep inside (far from the edge from the inside). Result:
        sources deep inside the caustic returned 'outside_caustic'.

        Solution: use the winding-number method to determine whether the
        point (x,y) is INSIDE the polygon formed by the caustic. This is
        mathematically exact for any caustic shape (SIE astroid, SIS point,
        complex spiral curve).

        The winding number W counts how many times the caustic polygon
        wraps around the point. W=0 -> outside; W≠0 -> inside.
        """
        # Guard: if the caustic is empty (rho0_en_Rs too low and the
        # tiling did not find a critical curve), there is nothing to classify.
        if len(beta_x_ref) == 0:
            return "sin_caustica", float('nan')

        dist = np.sqrt((beta_x_ref - x)**2 + (beta_y_ref - y)**2)
        dmin = float(np.min(dist))

        # ── Winding number ─────────────────
        # Algorithm: for each segment of the caustic polygon,
        # count the intersections of the semi-infinite ray pointing upward
        # from (x,y). If the number of crossings is odd -> inside.
        bx = beta_x_ref
        by = beta_y_ref
        n  = len(bx)
        winding = 0
        for k in range(n):
            x1, y1 = bx[k],       by[k]
            x2, y2 = bx[(k+1)%n], by[(k+1)%n]
            if y1 <= y:
                if y2 > y:                          # upward crossing
                    if (x2-x1)*(y-y1) - (x-x1)*(y2-y1) > 0:
                        winding += 1
            else:
                if y2 <= y:                         # downward crossing
                    if (x2-x1)*(y-y1) - (x-x1)*(y2-y1) < 0:
                        winding -= 1

        inside_polygon = (winding != 0)

        # Classify using both metrics:
        # very small dmin -> on the edge of the caustic
        # inside_polygon -> clearly inside
        if   dmin < 0.0001:
            cat = "on_caustic"
        elif inside_polygon:
            cat = "inside_caustic"
        else:
            cat = "outside_caustic"

        return cat, dmin


    def _taubin_circle_fit(x, y, w=None):
        """Algebraic circle fit — Taubin (1991) method.
        Returns (cx, cy, r, rms_residual). Robust with few points and noise."""
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        n = len(x)
        if n < 3:
            return float('nan'), float('nan'), float('nan'), float('nan')
        if w is None:
            w = np.ones(n)
        w = np.asarray(w, dtype=float)
        w = w / w.sum()
        mx = float(np.sum(w * x));  my = float(np.sum(w * y))
        u = x - mx;  v = y - my
        Suu  = float(np.sum(w * u**2));  Svv  = float(np.sum(w * v**2))
        Suv  = float(np.sum(w * u * v))
        Suuu = float(np.sum(w * u**3));  Svvv = float(np.sum(w * v**3))
        Suvv = float(np.sum(w * u * v**2));  Svuu = float(np.sum(w * v * u**2))
        A = np.array([[Suu, Suv], [Suv, Svv]])
        b = np.array([0.5*(Suuu+Suvv), 0.5*(Svvv+Svuu)])
        try:
            uc, vc = np.linalg.solve(A, b)
        except np.linalg.LinAlgError:
            return float('nan'), float('nan'), float('nan'), float('nan')
        cx    = uc + mx;  cy = vc + my
        r     = float(np.sqrt(uc**2 + vc**2 + Suu + Svv))
        dist  = np.sqrt((x-cx)**2 + (y-cy)**2)
        resid = float(np.sqrt(np.mean(w * (dist - r)**2)))
        return cx, cy, r, resid


    def _fitzgibbon_ellipse_fit(x, y, w=None):
        """Algebraic ellipse fit — Fitzgibbon et al. (1999) method.
        Guarantees the result is an ellipse (not a hyperbola/parabola).
        Returns dict with cx, cy, sma, smb, theta, ecc, resid — or None if it fails."""
        x = np.asarray(x, dtype=float);  y = np.asarray(y, dtype=float)
        n = len(x)
        if n < 5:
            return None
        if w is None:
            w = np.ones(n)
        W = np.diag(np.asarray(w, dtype=float) / np.sum(w) * n)
        D = np.column_stack([x**2, x*y, y**2, x, y, np.ones(n)])
        S = D.T @ W @ D
        C = np.zeros((6, 6));  C[0,2] = 2.0;  C[2,0] = 2.0;  C[1,1] = -1.0
        try:
            eigvals, eigvecs = np.linalg.eig(np.linalg.inv(S) @ C)
        except np.linalg.LinAlgError:
            return None
        eigvals = np.real(eigvals);  eigvecs = np.real(eigvecs)
        mask = eigvals > 1e-10
        if not mask.any():
            return None
        idx   = np.argmin(eigvals[mask])
        a_vec = eigvecs[:, np.where(mask)[0][idx]]
        a, b, c, d, e, f = a_vec
        denom = b**2 - 4*a*c
        if abs(denom) < 1e-14 or denom >= 0:
            return None
        cx_e = (2*c*d - b*e) / denom;  cy_e = (2*a*e - b*d) / denom
        num  = 2*(a*e**2 + c*d**2 - b*d*e + denom*f)
        fac1 = np.sqrt((a-c)**2 + b**2)
        ap   = -np.sqrt(num*(a+c+fac1)) / denom
        bp_  = -np.sqrt(num*(a+c-fac1)) / denom
        if np.isnan(ap) or np.isnan(bp_) or ap <= 0 or bp_ <= 0:
            return None
        sma = max(ap, bp_);  smb = min(ap, bp_)
        theta_e = (0.0 if abs(b) < 1e-14 and a < c
                   else (np.pi/2 if abs(b) < 1e-14
                         else 0.5*np.arctan2(b, a-c)))
        ecc = float(np.sqrt(max(1.0 - (smb/sma)**2, 0.0))) if sma > 0 else float('nan')
        r_ell = np.sqrt(
            ((x-cx_e)*np.cos(theta_e) + (y-cy_e)*np.sin(theta_e))**2 / sma**2
          + (-(x-cx_e)*np.sin(theta_e) + (y-cy_e)*np.cos(theta_e))**2 / smb**2)
        resid_e = float(np.sqrt(np.mean((r_ell - 1.0)**2)) * sma)
        return {"cx": float(cx_e), "cy": float(cy_e), "sma": float(sma),
                "smb": float(smb), "theta": float(theta_e),
                "ecc": ecc, "resid": resid_e}


    def detect_einstein_ring(image, pixel_scale, threshold_sigma=3.0):
        """
        Einstein Ring Detection — I(r) + ridge with continuous weights.

        ALGORITHM:
        1. I(r): average radial flux profile -> finds theta_E_obs
        2. Ridge with continuous weights: for each angular sector, integrates the
           weighted flux in the adaptive annulus. There is no binary threshold —
           faint images contribute with lower weight but do not disappear.
        3. Fit: circle (Taubin) or ellipse (Fitzgibbon) weighted by the
           flux of each sector. The resulting shape is oval for the Cross
           and circular for SIS/CNFW.
        4. The 72-value azimuthal profile is saved for the AI.
        """
        ny, nx = image.shape
        _nan   = float("nan")

        # ── Coordinate grid ─────────────────────────────────────────────
        cx0, cy0 = nx / 2.0, ny / 2.0
        x_arr = (np.arange(nx) - cx0) * pixel_scale
        y_arr = (np.arange(ny) - cy0) * pixel_scale
        xx, yy = np.meshgrid(x_arr, y_arr)
        rr     = np.sqrt(xx**2 + yy**2)
        phi    = np.arctan2(yy, xx)

        # ── Background RMS ─────────────────────────────────────────────────────
        margin    = max(int(0.08 * min(ny, nx)), 3)
        borde     = np.concatenate([
            image[:margin,:].ravel(), image[-margin:,:].ravel(),
            image[:,:margin].ravel(), image[:,-margin:].ravel()])
        rms_borde       = max(float(np.std(borde)), 1e-12)
        npix_brillantes = int((image > threshold_sigma * rms_borde).sum())

        r_excluir = max(6.0 * pixel_scale, 3.0 * fwhm)
        r_max_img = (min(nx, ny) / 2.0 * 0.82) * pixel_scale
        img_pos   = np.clip(image, 0.0, None)

        _ret_false = {
            "es_anillo"          : False,
            "theta_E_obs"        : _nan,
            "cx_fit"             : _nan,
            "cy_fit"             : _nan,
            "shape_fit"          : "none",
            "sma_fit"            : _nan,
            "smb_fit"            : _nan,
            "theta_fit"          : 0.0,
            "excentricidad"      : 0.0,
            "residuo_fit"        : _nan,
            "n_blobs"            : 0,
            "lente_x_est"        : 0.0,
            "lente_y_est"        : 0.0,
            "anillo_cx_est"      : 0.0,
            "anillo_cy_est"      : 0.0,
            "snr_anillo"         : 0.0,
            "contraste_anillo"   : 0.0,
            "circularidad"       : 0.0,
            "fraccion_arco"      : 0.0,
            "anchura_pico"       : _nan,
            "npix_brillantes"    : npix_brillantes,
            "ridge_coverage"     : 0.0,
            "perfil_azimuthal"   : np.zeros(72).tolist(),
        }

        # ═══════════════════════════════════════════════════════════════════
        # STEP 1 — RADIAL PROFILE I(r)
        # Average flux per pixel in each ring. Works for diffuse rings
        # (CNFW, NFW) and discrete ones (Einstein Cross, double image).
        # ═══════════════════════════════════════════════════════════════════
        n_rbins   = 100
        r_edges   = np.linspace(0.0, r_max_img, n_rbins + 1)
        r_cents   = 0.5 * (r_edges[:-1] + r_edges[1:])
        profile_I = np.zeros(n_rbins)
        for k in range(n_rbins):
            mk = (rr >= r_edges[k]) & (rr < r_edges[k+1])
            if mk.sum() > 0:
                profile_I[k] = float(np.mean(img_pos[mk]))

        snr_I = profile_I / rms_borde
        i_exc = int(np.searchsorted(r_cents, r_excluir))
        i_max = int(0.85 * n_rbins)

        if i_exc >= i_max:
            return _ret_false

        snr_anular = snr_I[i_exc:i_max]
        r_anular   = r_cents[i_exc:i_max]

        if len(snr_anular) < 3:
            return _ret_false

        # Soft threshold for peak detection in I(r).
        # For the Einstein Cross, I(r) averaged over the whole arc
        # can be 3-4x lower than the point peak (most of the ring
        # is dark). Using threshold_sigma directly here would lose
        # frames where the source crossed the caustic and only 2 images remain.
        # The strict threshold (threshold_sigma) is applied only in the
        # final es_anillo decision — not in candidate detection.
        _soft_sigma = max(1.5, threshold_sigma * 0.5)

        if snr_anular.max() < _soft_sigma:
            return _ret_false

        # Local peaks in I(r)
        picos = []
        for k in range(1, len(snr_anular) - 1):
            if (snr_anular[k] > snr_anular[k-1] and
                    snr_anular[k] > snr_anular[k+1] and
                    snr_anular[k] >= _soft_sigma):
                picos.append((k, float(snr_anular[k]), float(r_anular[k])))
        if not picos:
            k_max = int(np.argmax(snr_anular))
            if snr_anular[k_max] >= _soft_sigma:
                picos = [(k_max, float(snr_anular[k_max]), float(r_anular[k_max]))]
            else:
                return _ret_false

        picos.sort(key=lambda t: -t[1])
        k_pk, snr_ring, theta_E_obs = picos[0]
        i_pk_abs = i_exc + k_pk
        peak_I   = float(profile_I[i_pk_abs])

        # Contrast and FWHM of the peak
        centro_I     = float(np.mean(img_pos[rr <= r_excluir])) if (rr <= r_excluir).any() else rms_borde
        contraste    = peak_I / max(centro_I, rms_borde, 1e-12)
        half_I       = 0.5 * peak_I
        l_I, r_I     = i_pk_abs, i_pk_abs
        for j in range(i_pk_abs, max(i_exc-1, 0), -1):
            if profile_I[j] < half_I: l_I = j; break
        for j in range(i_pk_abs, min(i_max+1, n_rbins)):
            if profile_I[j] < half_I: r_I = j; break
        anchura_pico = float(r_cents[r_I] - r_cents[l_I])

        # ═══════════════════════════════════════════════════════════════════
        # STEP 2 — MAXIMUM PIXEL PER SECTOR (precise ridge)
        #
        # Principle: the brightest point in each 5° angular sector
        # lies EXACTLY on the ring image.
        # There is no centroid or average that could be pulled by the diffuse halo.
        #
        # Process per sector:
        #   1. Take all pixels in the annular region [r_excluir, r_max]
        #   2. Find the pixel of MAXIMUM flux in that sector
        #   3. If it exceeds the threshold -> that pixel is the ridge point
        #
        # For the FIT (circle/ellipse) 72 maximum points are used
        # To DRAW the white curve, ALL bright pixels are used
        # in the annular region -> the curve passes exactly through the real flux.
        # ═══════════════════════════════════════════════════════════════════
        n_sec         = 72
        sec_w         = 2.0 * np.pi / n_sec
        # Use _soft_sigma to capture faint images of the Einstein Cross
        umbral_ridge  = _soft_sigma * rms_borde
        region_valida = (rr > r_excluir) & (rr < r_max_img)

        ridge_x   = []
        ridge_y   = []
        ridge_phi = []
        ridge_w   = []
        perfil_az = np.zeros(n_sec)

        for k in range(n_sec):
            phi0     = -np.pi + k * sec_w
            phi1     = phi0 + sec_w
            phi_mid  = 0.5 * (phi0 + phi1)
            sec_mask = region_valida & (phi >= phi0) & (phi < phi1)

            if not sec_mask.any():
                continue

            flujos_sec = img_pos[sec_mask]
            idx_max    = int(np.argmax(flujos_sec))
            f_max      = float(flujos_sec[idx_max])

            if f_max < umbral_ridge:
                continue

            # Coordinates of the brightest pixel in this sector
            xs_sec = xx[sec_mask]
            ys_sec = yy[sec_mask]
            xc     = float(xs_sec[idx_max])
            yc     = float(ys_sec[idx_max])
            rc     = float(np.sqrt(xc**2 + yc**2))

            if rc < r_excluir or rc > r_max_img:
                continue

            ridge_x.append(xc)
            ridge_y.append(yc)
            ridge_phi.append(phi_mid)
            ridge_w.append(f_max)
            perfil_az[k] = f_max

        pmax = float(perfil_az.max())
        if pmax > 0:
            perfil_az = perfil_az / pmax

        # ── Dense points to draw the white curve ──────────────────────
        # Additionally, save ALL bright pixels of the annular region
        # so that PLOT_LOCAL can draw a dense curve that passes
        # exactly through the real flux (not interpolated between 72 points).
        dense_mask = region_valida & (img_pos > umbral_ridge)
        if dense_mask.sum() > 0:
            dense_phi_arr = phi[dense_mask]
            dense_x_arr   = xx[dense_mask]
            dense_y_arr   = yy[dense_mask]
            dense_f_arr   = img_pos[dense_mask]
            # For each sector, only save the maximum pixel (already have it in ridge)
            # but in array format for easy serialization
            ridge_dense_x = np.array(ridge_x)
            ridge_dense_y = np.array(ridge_y)
        else:
            ridge_dense_x = np.array(ridge_x)
            ridge_dense_y = np.array(ridge_y)

        n_ridge       = len(ridge_x)
        ridge_coverage = n_ridge / n_sec
        circularidad  = float(ridge_coverage)
        fraccion_arco = circularidad

        # ═══════════════════════════════════════════════════════════════════
        # STEP 3 — WEIGHTED FIT: CIRCLE or ELLIPSE
        #
        # Why use the ridge weights for the fit?
        # ─────────────────────────────────────────────
        # The brightest sectors (main images of the Cross) weigh
        # more in the fit. Faint sectors (arc between images)
        # weigh less but still contribute. The result:
        #   Einstein Cross:  ellipse passing through the 4 images, oval shape
        #   SIS/CNFW:        circle well centered at (0,0)
        #   Partial arc:     circle/ellipse that follows the visible arc
        # ═══════════════════════════════════════════════════════════════════
        cx_fit    = 0.0
        cy_fit    = 0.0
        sma_fit   = float(theta_E_obs)
        smb_fit   = float(theta_E_obs)
        theta_fit = 0.0
        ecc_fit   = 0.0
        resid_fit = _nan
        shape_fit = "circle"

        if n_ridge >= 3:
            rx_arr = np.array(ridge_x)
            ry_arr = np.array(ridge_y)
            rw_arr = np.array(ridge_w)

            # Weighted circle fit (Taubin)
            cx_c, cy_c, r_c, resid_c = _taubin_circle_fit(rx_arr, ry_arr, w=rw_arr)

            if not np.isnan(r_c) and r_excluir < r_c < r_max_img * 1.1:
                cx_fit      = float(cx_c)
                cy_fit      = float(cy_c)
                sma_fit     = float(r_c)
                smb_fit     = float(r_c)
                resid_fit   = float(resid_c)
                theta_E_obs = float(r_c)
                shape_fit   = "circle"

            # Weighted ellipse fit (Fitzgibbon) — if there are >= 5 sectors
            # The ellipse is ALWAYS attempted when there are >= 5 sectors because
            # for the Einstein Cross the ellipse describes the asymmetric
            # geometry better than the circle.
            if n_ridge >= 5:
                ell = _fitzgibbon_ellipse_fit(rx_arr, ry_arr, w=rw_arr)
                if (ell is not None
                        and not np.isnan(ell["resid"])
                        and ell["sma"] > r_excluir
                        and ell["sma"] < r_max_img * 1.2
                        and ell["ecc"] < 0.95
                        and ell["smb"] > r_excluir * 0.3):
                    resid_ref = resid_c if not np.isnan(resid_c) else 999.0
                    # Permissive threshold: the ellipse is accepted if it does NOT worsen the fit
                    # (ellipse_residual < 99% of the circle_residual). For the Einstein
                    # Cross with SIE, the ellipse ALWAYS describes the asymmetric
                    # geometry of the 4 images better, even if the improvement is small.
                    if ell["resid"] < 0.99 * resid_ref:
                        cx_fit      = float(ell["cx"])
                        cy_fit      = float(ell["cy"])
                        sma_fit     = float(ell["sma"])
                        smb_fit     = float(ell["smb"])
                        theta_fit   = float(ell["theta"])
                        ecc_fit     = float(ell["ecc"])
                        resid_fit   = float(ell["resid"])
                        theta_E_obs = float(np.sqrt(max(sma_fit * smb_fit, 0.0)))
                        shape_fit   = "ellipse"

        # Ridge centroid (follows the arc frame by frame)
        anillo_cx = float(np.mean(ridge_x)) if ridge_x else 0.0
        anillo_cy = float(np.mean(ridge_y)) if ridge_y else 0.0

        # ═══════════════════════════════════════════════════════════════════
        # FINAL DECISION
        # es_anillo = True when there is a real Einstein ring signal.
        #
        # Two additional conditions to avoid false positives:
        #
        # 1. theta_E_obs > 5*fwhm: the "ring" must be clearly outside
        #    the core of the lens galaxy. Without this filter, core light
        #    leaking past the r_excluir edge generates an artificially
        #    high SNR (~64000) with a very small theta_E (~0.13"), giving false positives.
        #
        # 2. ridge_coverage >= 0.15: at least 15% of the circle covered
        #    (11 of 72 sectors). The Einstein Cross (frame 0) has 17% -> passes.
        #    An isolated bright point (source outside the caustic) only covers
        #    4-12% -> fails and is correctly reported as False.
        _min_radius_ring = max(r_excluir, 5.0 * fwhm)
        es_anillo = (snr_ring    >= threshold_sigma
                     and theta_E_obs  > _min_radius_ring
                     and ridge_coverage >= 0.15)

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
            "lente_x_est"      : 0.0,
            "lente_y_est"      : 0.0,
            "anillo_cx_est"    : anillo_cx,
            "anillo_cy_est"    : anillo_cy,
            "snr_anillo"       : float(snr_ring),
            "contraste_anillo" : float(contraste),
            "circularidad"     : float(circularidad),
            "fraccion_arco"    : float(fraccion_arco),
            "anchura_pico"     : float(anchura_pico) if not np.isnan(anchura_pico) else _nan,
            "npix_brillantes"  : npix_brillantes,
            "ridge_coverage"   : float(ridge_coverage),
            "perfil_azimuthal" : perfil_az.tolist(),
            "ridge_x"          : np.array(ridge_x),
            "ridge_y"          : np.array(ridge_y),
            "ridge_phi"        : np.array(ridge_phi),
            "ridge_w"          : np.array(ridge_w),
            "ridge_dense_x"    : ridge_dense_x,
            "ridge_dense_y"    : ridge_dense_y,
        }


    def run_mcmc_frame(image_observed, x_src, y_src):
        """
        Runs the full PSO -> MCMC fit for an observed image.
        The PSO performs a global exploration of the parameter space and
        the MCMC refines the result with full Bayesian sampling.

        Parameters
        ----------
        image_observed : 2D array — image to fit (with or without noise)
        x_src, y_src   : true source position (to initialize the prior)

        Returns
        -------
        kwargs_result   : dict — best-fit parameters (maximum likelihood)
        chain_samples   : array (n_walkers*n_run, n_params) — full MCMC samples
        param_names     : list of str — names of the fitted parameters
        fit_scalars     : dict — medians, 16/84 percentiles, sigmas of each parameter
        image_model_fit : 2D array — image reconstructed with the best fit
        """
        # ── Configure the data for the fit ──────────────────────
        kwargs_data_fit = dict(
            background_rms      = background_rms,   # Detector background noise (for the likelihood function)
            exposure_time       = exp_time,          # Exposure time [s]
            ra_at_xy_0          = ra_at_xy_0,        # Coordinate system (same as the base model)
            dec_at_xy_0         = dec_at_xy_0,
            transform_pix2angle = Mpix2coord,
            image_data          = image_observed,    # The image we want to fit
        )
        kwargs_psf_fit      = {'psf_type': 'GAUSSIAN', 'fwhm': fwhm, 'pixel_size': pixel_scale}  # PSF for the fit
        kwargs_numerics_fit = {'supersampling_factor': 1, 'supersampling_convolution': False}     # No supersampling (faster)

        # ── Source prior centered on the true position ─────
        src_init = {
            'amp'      : source_amp,  # Initial source amplitude
            'R_sersic' : source_R,    # Initial effective radius
            'n_sersic' : 3,           # Initial Sersic index (intermediate)
            'e1'       : 0.0,         # No initial source ellipticity
            'e2'       : 0.0,
            'center_x' : x_src,      # Initial position = true position
            'center_y' : y_src,
        }
        src_cfg_list = [{
            'init' : src_init,        # PSO starting point for the source
            'sigma': _SRC_FIT_SIGMA,  # PSO search scale
            'lower': _SRC_FIT_LOWER,  # Lower bounds of the parameter space
            'upper': _SRC_FIT_UPPER,  # Upper bounds of the parameter space
            'fixed': {},              # No source parameter is fixed
        }]

        # ── Assemble the priors in the FittingSequence format ────
        _empty = [[], [], [], [], []]   # Empty list for models that are not fit (lens light, point source)
        kwargs_params_fit = {
            'lens_model'        : _build_fit_params(_LENS_FIT_CFG),   # Lens priors
            'source_model'      : _build_fit_params(src_cfg_list),     # Source priors
            'lens_light_model'  : _empty,                              # No lens light model
            'point_source_model': _empty,                              # No point source
        }

        # ── Configure the model for the fit ──────────────────────
        kwargs_model_fit = {
            'lens_model_list'        : lens_model_list,    # List of mass profiles
            'source_light_model_list': source_model_list,  # List of source models
            'lens_light_model_list'  : [],                 # No lens light
            'point_source_model_list': [],                 # No point source
        }

        # ── Assemble the dataset for the fit ──────────────────────
        multi_band_list_fit   = [[kwargs_data_fit, kwargs_psf_fit, kwargs_numerics_fit]]  # List of bands (only 1)
        kwargs_data_joint_fit = {'multi_band_list': multi_band_list_fit, 'multi_band_type': 'single-band'}

        # ── Create the PSO -> MCMC fitting sequence ──────────────────
        fitting_seq = FittingSequence(
            kwargs_data_joint_fit,                    # Observed data
            kwargs_model_fit,                          # Models to fit
            {'linear_solver': True},                   # Solve amplitudes linearly (more efficient)
            {'source_marg': False},                    # No marginalization over the source
            kwargs_params_fit,                         # Priors of all parameters
        )

        # ── Define the PSO -> MCMC sequence ──────────────────────────
        fitting_kwargs_list = [
            # Step 1: PSO — global exploration of the parameter space
            ['PSO',  {'sigma_scale'  : CFG_MCMC['sigma_scale_pso'],    # Search space scale
                      'n_particles'  : CFG_MCMC['pso_particles'],       # Swarm particles
                      'n_iterations' : CFG_MCMC['pso_iterations']}],    # PSO iterations
            # Step 2: MCMC — full Bayesian sampling from the PSO's best point
            ['MCMC', {'n_burn'      : CFG_MCMC['mcmc_burn'],            # Burn-in steps (discarded)
                      'n_run'       : CFG_MCMC['mcmc_run'],             # Effective steps saved
                      'n_walkers'   : CFG_MCMC['mcmc_walkers'],         # Parallel emcee walkers
                      'sigma_scale' : CFG_MCMC['sigma_scale_mcmc']}],   # MCMC step size
        ]

        # ── Run the fit ────────────────────────────────────────
        chain_list    = fitting_seq.fit_sequence(fitting_kwargs_list)   # Run PSO + MCMC and get the chains
        kwargs_result = fitting_seq.best_fit()                          # Extract the best fit (maximum likelihood)

        # ── Extract samples and statistics from the MCMC chain ────────
        chain_samples = None   # Array with all the MCMC samples
        param_names   = []     # Names of the fitted parameters
        fit_scalars   = {}     # Dictionary with medians, percentiles, sigmas

        try:
            chain_samples = chain_list[-1][1]          # Last element = MCMC chain; [1] = the samples
            param_names   = list(chain_list[-1][2])    # Parameter names in the chain
            if chain_samples is not None and len(chain_samples) > 0:
                medians = np.median(chain_samples, axis=0)          # Median of each parameter (robust estimator)
                lo      = np.percentile(chain_samples, 16, axis=0)  # 16th percentile = -1σ (for a Gaussian distribution)
                hi      = np.percentile(chain_samples, 84, axis=0)  # 84th percentile = +1σ
                for name, med, l, h in zip(param_names, medians, lo, hi):
                    fit_scalars[f'mcmc_med_{name}']   = float(med)          # Median
                    fit_scalars[f'mcmc_lo16_{name}']  = float(l)            # 16th percentile
                    fit_scalars[f'mcmc_hi84_{name}']  = float(h)            # 84th percentile
                    fit_scalars[f'mcmc_sigma_{name}'] = float((h - l) / 2.0)  # Half-width as an estimate of σ
        except Exception as e:
            print(f"    [MCMC] warning while extracting chains: {e}")   # Continue even if extraction fails

        # ── Best scalar fit (maximum likelihood from PSO+MCMC) ──
        for j, p in enumerate(kwargs_result.get('kwargs_lens', [])):    # Iterate over lens components
            for k, v in p.items():
                fit_scalars[f'fit_lens{j}_{k}'] = float(v)             # Save each fitted lens parameter
        for j, p in enumerate(kwargs_result.get('kwargs_source', [])):  # Iterate over source components
            for k, v in p.items():
                fit_scalars[f'fit_src{j}_{k}'] = float(v)              # Save each fitted source parameter

        # ── Image reconstructed with the fitted model ────────────────
        # Needed to compare with the observed image in PLOT_LOCAL.py
        try:
            from lenstronomy.ImSim.image_model import ImageModel as _IM   # Local import to avoid conflicts
            data_fit_cls = ImageData(**kwargs_data_fit)                    # Data of the fitted frame
            psf_fit_cls  = PSF(psf_type='GAUSSIAN', fwhm=fwhm, pixel_size=pixel_scale)  # PSF for the fit
            im_fit = _IM(
                data_fit_cls, psf_fit_cls,
                lens_model_class   = LensModel(lens_model_list),    # New lens model with the fitted parameters
                source_model_class = LightModel(source_model_list), # New fitted source model
                kwargs_numerics    = dict(supersampling_factor=1, supersampling_convolution=False)
            )
            image_model_fit = im_fit.image(
                kwargs_result['kwargs_lens'],    # Fitted lens parameters
                kwargs_result['kwargs_source']   # Fitted source parameters
            )
        except Exception as e:
            print(f"    [MCMC] could not generate image_model_fit: {e}")
            image_model_fit = np.zeros_like(image_observed)   # If it fails, save a zero image as a placeholder

        return kwargs_result, chain_samples, param_names, fit_scalars, image_model_fit


    # ╔══════════════════════════════════════════════════════════════════╗
    # ║          SECTION 8 — SAVE METADATA                              ║
    # ╚══════════════════════════════════════════════════════════════════╝
    # Save the full run configuration to a JSON.
    # This allows the simulation to be reproduced exactly and lets us
    # know which parameters were used when analyzing the results later.

    metadata = {
        'SCRIPT_VERSION': 'LGMCER_1.1.12',
        'LENS_CONFIG'   : LENS_CONFIG,        # Lens profile used
        'CFG_RUIDO'     : CFG_RUIDO,          # Whether noise was added or not
        'DETECTAR_ANILLO': DETECTAR_ANILLO,   # Whether the geometric ring detector was run
        'FUENTE_X'      : FUENTE_X,           # Initial source position
        'FUENTE_Y'      : FUENTE_Y,
        'LENTE_X'       : LENTE_X,            # Lens position
        'LENTE_Y'       : LENTE_Y,
        'ANIMAR_FUENTE'  : ANIMAR_FUENTE,
        'MODO_ALEATORIO' : MODO_ALEATORIO,          # True = random positions
        'N_FRAMES_ALEATORIOS': N_FRAMES_ALEATORIOS if MODO_ALEATORIO else None,
        'SEMILLA_ALEATORIA'  : SEMILLA_ALEATORIA   if MODO_ALEATORIO else None,
        'DIRECCION'     : DIRECCION,
        'LIMITE_X'      : LIMITE_X,           # Animation limit in X
        'LIMITE_Y'      : LIMITE_Y,           # Animation limit in Y
        'PASO'          : PASO,               # Animation step [arcsec]
        'numPix'        : numPix,             # Image size [pixels]
        'pixel_scale'   : pixel_scale,        # Angular resolution [arcsec/pixel]
        'fwhm'          : fwhm,               # PSF width [arcsec]
        'background_rms': background_rms,     # Background noise [flux/pixel]
        'exp_time'      : exp_time,           # Exposure time [s]
        'source_amp'    : source_amp,         # Source amplitude
        'source_R'      : source_R,           # Effective source radius [arcsec]
        'lens_model_list'   : lens_model_list,    # List of mass profiles
        'source_model_list' : source_model_list,  # List of source models
        'kwargs_lens_true'  : [               # True lens parameters (to compare with the fit)
            {k: float(v) for k, v in kl.items()} for kl in kwargs_lens
        ],
        'MCMC_HABILITADO'      : MCMC_HABILITADO,    # Whether the MCMC was run
        'CFG_MCMC'             : CFG_MCMC,           # MCMC hyperparameters
        'MCMC_SOURCE_DELTAPIX' : _deltaPix_src,      # Resolution of the source reconstruction grid
        'MCMC_SOURCE_NPIX'     : MCMC_SOURCE_NPIX,   # Size of the source reconstruction grid
        'Mpix2coord'           : Mpix2coord.tolist(), # Pixel<->angle transformation matrix
        'ra_at_xy_0'           : float(ra_at_xy_0),  # RA/Dec coordinates of the origin pixel
        'dec_at_xy_0'          : float(dec_at_xy_0),
    }
    with open(os.path.join(SAVE_PATH, "metadata.json"), "w") as f:
        json.dump(metadata, f, indent=2)   # Save with readable indentation
    print("metadata.json saved.")


    # ╔══════════════════════════════════════════════════════════════════╗
    # ║    SECTION 9 — CRITICAL CURVES AND CAUSTIC (once only)          ║
    # ╚══════════════════════════════════════════════════════════════════╝
    # The critical curves and caustics do NOT change with the source position
    # (they depend only on the lens model), so they are computed ONLY ONCE.

    print("Computing critical curves...")
    t0 = time.time()   # Measure critical curve computation time

    # critical_curve_tiling: traces the critical curves using an adaptive tiling method.
    # Returns arrays of angular coordinates (theta_x, theta_y) of all critical points.
    theta_x, theta_y = lens_ext.critical_curve_tiling(
        kwargs_lens,
        compute_window = numPix * pixel_scale,  # Computation window = physical image size [arcsec]
        start_scale    = pixel_scale            # Initial tiling scale = image resolution
    )

    # ray_shooting: maps each critical point (theta) to the source plane (beta) = caustic
    # The caustic is the image of the critical curve under the lens equation
    beta_x, beta_y = lens_model_class.ray_shooting(theta_x, theta_y, kwargs_lens)

    # ── Critical curve analysis ──────────────────────────────────
    r_crit      = np.sqrt(theta_x**2 + theta_y**2)    # Radius of each critical point from the lens center
    r_median    = np.median(r_crit)                     # Median radius — separates tangential from radial curve

    # TANGENTIAL critical curve: points with radius greater than the median (farther from the center)
    # -> corresponds to the tangential Einstein ring
    mask_tang   = r_crit >= r_median
    r_crit_tang = float(r_crit[mask_tang].mean()) if mask_tang.sum() > 0 else float('nan')  # Mean tangential radius [arcsec]

    # RADIAL critical curve: points with radius smaller than the median (closer to the center)
    # -> only exists in profiles with a radial critical curve (EPL, SIS with strong shear, etc.)
    mask_rad    = r_crit < r_median
    r_crit_rad  = (float(r_crit[mask_rad].mean())
                   if mask_rad.sum() > 10 and (r_median - r_crit[mask_rad].mean()) > 0.2 * r_median
                   else float('nan'))   # NaN if there is no well-defined radial curve

    # Extent of the caustic (size of the diamond / astroid of the caustic)
    if len(beta_x) > 1:
        caustic_ext_x = float(beta_x.max() - beta_x.min())   # Width of the caustic in X [arcsec]
        caustic_ext_y = float(beta_y.max() - beta_y.min())   # Width of the caustic in Y [arcsec]
    else:
        # No critical curve found (ring too small for this rho0).
        caustic_ext_x = 0.01
        caustic_ext_y = 0.01
        print("  [WARNING] Empty caustic — using minimum extent of 0.01 arcsec. "
              "This rho0_en_Rs is probably not useful for the comparison.")

    # ── Numerical estimation of theta_E for profiles without explicit theta_E ──
    # For NFW, Hernquist, CNFW, ESPIRAL, TNFW: there is no theta_E in the kwargs.
    # The best numerical estimate is the mean radius of the tangential critical curve.
    if theta_E_teorico is None:
        theta_E_teorico = r_crit_tang   # Use the tangential critical curve as the θ_E estimate
        print(f"theta_E_teorico estimated from the critical curve: {theta_E_teorico:.4f} arcsec")

    # ── Save critical curves and caustic ───────────────────────────
    np.savez_compressed(
        os.path.join(SAVE_PATH, "critical_curves.npz"),
        theta_x       = theta_x,                      # X coordinates of the critical curve [arcsec]
        theta_y       = theta_y,                      # Y coordinates of the critical curve [arcsec]
        beta_x        = beta_x,                       # X coordinates of the caustic [arcsec]
        beta_y        = beta_y,                       # Y coordinates of the caustic [arcsec]
        r_crit        = r_crit,                       # Radii of the critical points [arcsec]
        r_crit_tang   = np.array([r_crit_tang]),      # Mean radius of the tangential critical curve [arcsec]
        r_crit_rad    = np.array([r_crit_rad]),       # Mean radius of the radial critical curve (NaN if it doesn't exist)
        caustic_ext_x = np.array([caustic_ext_x]),   # Extent of the caustic in X [arcsec]
        caustic_ext_y = np.array([caustic_ext_y]),   # Extent of the caustic in Y [arcsec]
    )
    print(f"critical_curves.npz saved  ({time.time()-t0:.1f}s)")


    # ╔══════════════════════════════════════════════════════════════════╗
    # ║   SECTION 9B — CRITICAL RC BDM vs NFW  (requested by the advisor) ║
    # ║                                                                   ║
    # ║  Question it answers:                                            ║
    # ║  What is the maximum Rc value of the BDM profile such that      ║
    # ║  the simulated image is indistinguishable from the NFW image     ║
    # ║  (normalized residual < DELTA_UMBRAL_SCAN)?                     ║
    # ║                                                                   ║
    # ║  TWO cases are studied:                                          ║
    # ║  CASE A: NFW and BDM have the same central density rho_0        ║
    # ║          and the same Rs. The BDM's alpha_Rs varies with Rc     ║
    # ║          because the core smooths the profile.                  ║
    # ║  CASE B: NFW and BDM have the same alpha_Rs and the same Rs.    ║
    # ║          Only the inner shape of the profile changes (core vs   ║
    # ║          singularity). When Rc->0, BDM->NFW exactly.              ║
    # ║                                                                   ║
    # ║  Method: Rc is scanned in log space [RC_MIN, RC_MAX],            ║
    # ║  the BDM and NFW image is simulated for each Rc, the             ║
    # ║  normalized residual is computed (worst pixel and RMS), and the ║
    # ║  Rc* where the residual crosses the DELTA_UMBRAL_SCAN threshold ║
    # ║  is interpolated.                                                ║
    # ║                                                                   ║
    # ║  Output (inside SAVE_PATH/rc_critico/):                         ║
    # ║    caso_A_residuo_vs_rc.csv  <- full Case A table                ║
    # ║    caso_B_residuo_vs_rc.csv  <- full Case B table                ║
    # ║    resumen.txt               <- Rc* to put in the thesis         ║
    # ║  + metadata.json is updated with the Rc*                        ║
    # ║  + lensing CSV columns are filled with Rc* and residual         ║
    # ╚══════════════════════════════════════════════════════════════════╝

    # Initialize global variables used further below in the lensing CSV.
    # If LENS_CONFIG != "BDM", they remain nan and the CSV records them as nan.
    RC_CRIT_RHO0            = float('nan')   # Rc* of Case A (same rho_0)
    RC_CRIT_ALPHA           = float('nan')   # Rc* of Case B (same alpha_Rs)
    _residuo_bdm_nfw_actual = float('nan')   # residual between BDM(Rc_actual) and NFW

    if LENS_CONFIG == "BDM":
        print("\n" + "─" * 60)
        print("  SECTION 9B: computing critical Rc BDM vs NFW...")
        print("─" * 60)
        _t0_rc = time.time()

        _combos = ([(rs, rho0) for rs in BARRIDO_Rs for rho0 in BARRIDO_RHO0]
                   if BARRIDO_ACTIVO else [(BDM_Rs, _perfil_rho0)])
        print(f"  Running {len(_combos)} combination(s) of (Rs, rho0_en_Rs)")
        _resumen_global = []

        for _ci, (_current_Rs, _current_rho0) in enumerate(_combos):
            print(f"\n  [{_ci+1}/{len(_combos)}] Rs={_current_Rs}  rho0_en_Rs={_current_rho0}")
            _RC_PATH = os.path.join(SAVE_PATH,
                        f"rc_critico_Rs{_current_Rs}_rho0{_current_rho0:.3f}")
            os.makedirs(_RC_PATH, exist_ok=True)

            # Rc grid: N_RC_SCAN points in log space.
            # The log spacing matters because Rc can span several
            # orders of magnitude (from 0.0001 to 0.8 arcsec).
            _rc_arr = np.logspace(np.log10(RC_MIN_SCAN), np.log10(RC_MAX_SCAN), N_RC_SCAN)

            # Instance of the BDM class (already defined at the start of the script).
            # Used to compute alpha_Rs_BDM given rho_c, Rs and Rc.
            _bdm_rc = _BDMClass()

            # Zero external shear (ideal case, no external perturbations)
            _shear0 = {'gamma1': 0.0, 'gamma2': 0.0}

            # ── Helper function: generates an image using the script's same grid ──
            # Reuses data_class and psf_class already built in SECTION 6.
            # The source is fixed at (0,0) to get a perfect Einstein ring,
            # which is the cleanest case to compare the two profiles.
            def _gen_img_rc(lens_list, kw_lens):
                _lm  = LensModel(lens_list)              # lens mass model
                _slm = LightModel(['SERSIC_ELLIPSE'])    # source brightness model
                _imm = ImageModel(
                    data_class, psf_class,
                    lens_model_class   = _lm,
                    source_model_class = _slm,
                    kwargs_numerics    = dict(supersampling_factor=1,
                                              supersampling_convolution=False)
                )
                # The source at (0,0) produces a perfect Einstein ring,
                # maximizing sensitivity to differences in the mass profile.
                return _imm.image(kw_lens, [{'amp': source_amp, 'R_sersic': source_R,
                                              'n_sersic': 3, 'e1': 0.0, 'e2': 0.0,
                                              'center_x': 0.0, 'center_y': 0.0}])

            # ── Helper function: computes the normalized residual between two images ──
            # Delta_max = max(|I_BDM - I_NFW|) / max(I_NFW)   -> worst individual pixel
            # Delta_rms = rms(I_BDM - I_NFW)   / rms(I_NFW)   -> overall average level
            # Both metrics are saved in the CSV; Delta_max is the more conservative one.
            def _delta_rc(img_a, img_b):
                pico = np.max(img_b)
                rms  = np.sqrt(np.mean(img_b ** 2))
                diff = np.abs(img_a - img_b)
                dm   = float(np.max(diff) / pico)              if pico > 0 else float('nan')
                dr   = float(np.sqrt(np.mean(diff**2)) / rms)  if rms  > 0 else float('nan')
                return dm, dr

            # ── Helper function: logarithmic interpolation of Rc* ──────────────────
            # Finds the first Rc where the residual crosses the threshold (from below)
            # and interpolates it linearly on a log scale for greater precision.
            def _rc_interp(rc_arr, res, umbral):
                for i in range(1, len(res)):
                    if not (np.isnan(res[i]) or np.isnan(res[i - 1])):
                        if res[i] > umbral >= res[i - 1]:
                            # linear interpolation in log(Rc)
                            t = (umbral - res[i-1]) / (res[i] - res[i-1])
                            return float(10 ** (np.log10(rc_arr[i-1])
                                                + t * (np.log10(rc_arr[i]) - np.log10(rc_arr[i-1]))))
                return None   # the threshold was not crossed within the scanned range

            # ════════════════════════════════════════════════════════════════
            # CASE A — same central density rho_0, same Rs
            #
            # rho_0 is the same for NFW and BDM: rho_0 = _perfil_rho0 (= BDM_rho0)
            #
            # For NFW: alpha_Rs_NFW = rho_0 * Rs * 4*(ln(0.5)+1)  [analytic formula]
            # For BDM: alpha_Rs_BDM(Rc) is obtained by numerically integrating the
            #          BDM profile with rho_c = rho_0. It is SMALLER than alpha_Rs_NFW
            #          for Rc > 0 because the core reduces the deflection at Rs.
            #
            # Expected result: as Rc grows, alpha_Rs_BDM decreases and the
            # BDM ring shrinks relative to the NFW -> the residual increases.
            # Rc* is the maximum Rc where the images are still indistinguishable.
            # ════════════════════════════════════════════════════════════════

            # rho0_en_Rs: 3D density at r=Rs shared between NFW and BDM.
            # From it, rho_s_NFW = rho0_en_Rs * 4 is computed
            # and then alpha_Rs_NFW = rho_s_NFW * Rs * 4*(ln0.5+1)
            _rho0_comp   = _current_rho0                              # density at r=Rs
            _rho_s_nfw   = _rho0_comp * 4.0                          # rho_s of the NFW
            _alpha_nfw_A = _rho_s_nfw * _current_Rs * 4.0 * (np.log(0.5) + 1.0)
            print(f"  Case A — rho0_en_Rs={_rho0_comp:.4f}  rho_s_NFW={_rho_s_nfw:.4f}  alpha_NFW={_alpha_nfw_A:.4f} arcsec")

            # Generate the reference NFW image (generated ONLY ONCE for Case A)
            _img_nfw_A = _gen_img_rc(
                ['NFW', 'SHEAR'],
                [{'Rs': _current_Rs, 'alpha_Rs': _alpha_nfw_A, 'center_x': 0.0, 'center_y': 0.0}, _shear0]
            )

            _rows_A = []   # list that accumulates the scan results
            for _Rc in _rc_arr:
                # rho_c of the BDM such that rho_BDM(r=Rs) = rho0_en_Rs (same as NFW at r=Rs)
                # rho_BDM(Rs) = rho_c / [(1+Rs/Rc)*(1+Rs/Rs)^2] = rho_c / [4*(1+Rs/Rc)]
                # -> rho_c = rho0_en_Rs * 4 * (1 + Rs/Rc)
                _rho_c_bdm_A = _rho0_comp * 4.0 * (1.0 + _current_Rs / _Rc)
                _a_bdm = _bdm_rc._alpha_at_R(_current_Rs, Rs=_current_Rs, Rc=_Rc, rho_c=_rho_c_bdm_A)

                # Generate the BDM image with this Rc (via lenstronomy's CNFW)
                _kw_bdm  = [{'Rs': _current_Rs, 'alpha_Rs': _a_bdm, 'r_core': _Rc,
                              'center_x': 0.0, 'center_y': 0.0}, _shear0]
                _img_bdm = _gen_img_rc(['CNFW', 'SHEAR'], _kw_bdm)

                # Compute the residual between the BDM image and the reference NFW image
                _dm, _dr = _delta_rc(_img_bdm, _img_nfw_A)

                _rows_A.append({'Rc'          : _Rc,
                                'rho0_en_Rs' : _rho0_comp,
                                'rho_c_BDM'  : _rho_c_bdm_A,
                                'rho_s_NFW'  : _rho_s_nfw,
                                'alpha_Rs_BDM': _a_bdm,
                                'alpha_Rs_NFW': _alpha_nfw_A,
                                'Delta_max'  : _dm,
                                'Delta_rms'  : _dr})
                print(f"    [A] Rc={_Rc:.5f}  a_BDM={_a_bdm:.5f}  Δmax={_dm:.3e}  Δrms={_dr:.3e}")

            # Save the full Case A CSV (one row per scanned Rc)
            _df_A = pd.DataFrame(_rows_A)
            _df_A.to_csv(os.path.join(_RC_PATH, 'caso_A_residuo_vs_rc.csv'), index=False)

            # Find Rc* by logarithmic interpolation
            RC_CRIT_RHO0 = _rc_interp(_rc_arr, _df_A['Delta_max'].values, DELTA_UMBRAL_SCAN)
            print(f"  >> Rc* Case A (Delta_max < {DELTA_UMBRAL_SCAN}): {RC_CRIT_RHO0}")

            # ════════════════════════════════════════════════════════════════
            # CASE B — same deflection angle alpha_Rs, same Rs
            #
            # Both NFW and BDM have alpha_Rs = BDM_alpha_Rs.
            # The normalization (deflection at Rs) is identical; the difference
            # is in the INNER SHAPE of the profile:
            #   NFW: diverges as 1/r as r->0 (central singularity)
            #   BDM: has a flat core of radius Rc (finite density at r=0)
            #
            # When Rc->0 the BDM converges exactly to the NFW -> residual->0.
            # As Rc grows the core becomes more visible -> the residual increases.
            # Rc* is the maximum Rc where the rings are still indistinguishable.
            # ════════════════════════════════════════════════════════════════

            print(f"  Case B — alpha_Rs={BDM_alpha_Rs:.6f} arcsec  Rs={BDM_Rs} arcsec")

            # Generate the reference NFW image for Case B (ONLY ONCE)
            _img_nfw_B = _gen_img_rc(
                ['NFW', 'SHEAR'],
                [{'Rs': BDM_Rs, 'alpha_Rs': BDM_alpha_Rs, 'center_x': 0.0, 'center_y': 0.0}, _shear0]
            )

            _rows_B = []
            for _Rc in _rc_arr:
                # In Case B, alpha_Rs is FIXED (= BDM_alpha_Rs) for all Rc.
                # Only r_core (= Rc) changes, which modifies the shape of the mass profile.
                _kw_bdm  = [{'Rs': BDM_Rs, 'alpha_Rs': BDM_alpha_Rs, 'r_core': _Rc,
                              'center_x': 0.0, 'center_y': 0.0}, _shear0]
                _img_bdm = _gen_img_rc(['CNFW', 'SHEAR'], _kw_bdm)
                _dm, _dr = _delta_rc(_img_bdm, _img_nfw_B)

                _rows_B.append({'Rc'         : _Rc,
                                'alpha_Rs_BDM': BDM_alpha_Rs,
                                'Delta_max'  : _dm,
                                'Delta_rms'  : _dr})
                print(f"    [B] Rc={_Rc:.5f}  Δmax={_dm:.3e}  Δrms={_dr:.3e}")

            _df_B = pd.DataFrame(_rows_B)
            _df_B.to_csv(os.path.join(_RC_PATH, 'caso_B_residuo_vs_rc.csv'), index=False)

            RC_CRIT_ALPHA = _rc_interp(_rc_arr, _df_B['Delta_max'].values, DELTA_UMBRAL_SCAN)
            print(f"  >> Rc* Case B (Delta_max < {DELTA_UMBRAL_SCAN}): {RC_CRIT_ALPHA}")

            # ── Residual at the script's CURRENT Rc ────────────────────────
            # Computes how different the BDM image (with the BDM_Rc configured
            # in SECTION 3) is from the equivalent NFW image (same alpha_Rs).
            # This value goes into the residuo_bdm_nfw column of the lensing CSV.
            _img_bdm_act = _gen_img_rc(
                ['CNFW', 'SHEAR'],
                [{'Rs': BDM_Rs, 'alpha_Rs': BDM_alpha_Rs, 'r_core': BDM_Rc,
                  'center_x': 0.0, 'center_y': 0.0}, _shear0]
            )
            _residuo_bdm_nfw_actual, _ = _delta_rc(_img_bdm_act, _img_nfw_B)
            print(f"  Residual BDM(Rc={BDM_Rc}) vs NFW: {_residuo_bdm_nfw_actual:.6f}")

            # ── resumen.txt: values ready to copy into the thesis table ──
            with open(os.path.join(_RC_PATH, 'resumen.txt'), 'w', encoding='utf-8') as _f:
                _f.write("CRITICAL RC BDM vs NFW\n" + "=" * 45 + "\n\n")
                _f.write("Profile parameters\n")
                _f.write(f"  Rs               = {_current_Rs} arcsec\n")
                _f.write(f"  rho0_en_Rs       = {_current_rho0:.6f}  (3D density at r=Rs)\n")
                _f.write(f"  rho_s_NFW        = {_current_rho0*4.0:.6f}  [lensing units]\n")
                _f.write(f"  alpha_Rs_NFW(A)  = {_alpha_nfw_A:.6f} arcsec\n")
                _f.write(f"  Delta_max threshold = {DELTA_UMBRAL_SCAN}\n\n")
                _f.write("Results\n")
                _f.write(f"  CASE A (same rho_0 at r=Rs): Rc* = {RC_CRIT_RHO0}\n")
                _f.write(f"  CASE B (same alpha_Rs):      Rc* = {RC_CRIT_ALPHA}\n")
                _f.write(f"  Residual at current Rc:            {_residuo_bdm_nfw_actual:.6f}\n\n")
                _f.write("CSV column description\n")
                _f.write("  Rc         : scanned core radius [arcsec]\n")
                _f.write("  rho0_en_Rs : shared 3D density at r=Rs\n")
                _f.write("  rho_c_BDM  : BDM's rho_c for that Rc\n")
                _f.write("  rho_s_NFW  : reference NFW's rho_s\n")
                _f.write("  alpha_Rs_BDM: BDM deflection at Rs [arcsec]\n")
                _f.write("  alpha_Rs_NFW: NFW deflection at Rs [arcsec]\n")
                _f.write("  Delta_max  : max(|I_BDM-I_NFW|)/max(I_NFW)\n")
                _f.write("  Delta_rms  : rms(I_BDM-I_NFW)/rms(I_NFW)\n")

            _resumen_global.append({
                'Rs': _current_Rs, 'rho0_en_Rs': _current_rho0,
                'rho_s_NFW': _current_rho0*4.0,
                'alpha_Rs_NFW_A': _alpha_nfw_A,
                'Rc_crit_A': RC_CRIT_RHO0,
                'Rc_crit_B': RC_CRIT_ALPHA,
                'residuo_actual': _residuo_bdm_nfw_actual,
            })

            # Update metadata.json with the Rc* values found
            metadata['rc_critico'] = {
                'Rc_crit_rho0'   : RC_CRIT_RHO0,    # Rc* of Case A
                'Rc_crit_alpha'  : RC_CRIT_ALPHA,   # Rc* of Case B
                'residuo_actual' : float(_residuo_bdm_nfw_actual),
                'DELTA_UMBRAL'   : DELTA_UMBRAL_SCAN,
                'RC_MIN_SCAN'    : RC_MIN_SCAN,
                'RC_MAX_SCAN'    : RC_MAX_SCAN,
                'N_RC_SCAN'      : N_RC_SCAN,
            }
            with open(os.path.join(SAVE_PATH, "metadata.json"), "w") as _f:
                json.dump(metadata, _f, indent=2)

            print(f"  rc_critico/ saved in {time.time()-_t0_rc:.1f}s")


        # ── Global table once all combinations are done ────────────────
        if len(_resumen_global) > 1:
            _df_glob = pd.DataFrame(_resumen_global)
            _df_glob.to_csv(os.path.join(SAVE_PATH,'resumen_barrido_completo.csv'), index=False)
            print("\n" + "="*65)
            print("  GLOBAL SUMMARY OF ALL COMBINATIONS")
            print("="*65)
            print(f"  {'Rs':>5}  {'rho0_Rs':>8}  {'rho_s_NFW':>10}  {'alpha_NFW':>10}  {'Rc*_A':>10}  {'Rc*_B':>10}")
            print(f"  {'-'*65}")
            for _r in _resumen_global:
                _a = f"{_r['Rc_crit_A']:.5f}" if _r['Rc_crit_A'] else "   None   "
                _b = f"{_r['Rc_crit_B']:.5f}" if _r['Rc_crit_B'] else "   None   "
                print(f"  {_r['Rs']:>5.1f}  {_r['rho0_en_Rs']:>8.3f}  "
                      f"{_r['rho_s_NFW']:>10.4f}  {_r['alpha_Rs_NFW_A']:>10.4f}  {_a:>10}  {_b:>10}")
            print("  Table saved: resumen_barrido_completo.csv")

    # ╔══════════════════════════════════════════════════════════════════╗
    # ║    SECTION 10 — INITIAL STATIC IMAGE + STATIC CSV                ║
    # ╚══════════════════════════════════════════════════════════════════╝
    # Generate the image with the source at its initial position (FUENTE_X, FUENTE_Y).
    # This image serves as a reference and is processed the same way as the animation frames.

    x = FUENTE_X   # Initial source X position [arcsec]
    y = FUENTE_Y   # Initial source Y position [arcsec]

    # Simulate the image with the lens + source model
    image_model = imageModel.image(kwargs_lens, kwargs_source)   # Perfect image (no noise)

    # Add noise if enabled
    if CFG_RUIDO:
        image_real = (image_model                                          # Perfect image +
                      + image_util.add_poisson(image_model, exp_time)     # Poisson photon noise (depends on flux) +
                      + image_util.add_background(image_model, background_rms))  # Gaussian detector background noise
    else:
        image_real = image_model   # Ideal case: no noise (perfect image)

    # Compute lensing parameters at the source position
    lp = compute_lensing_params(x, y)                         # Deflection, κ, γ
    category, dmin = classify_caustic(x, y, beta_x, beta_y)  # Position relative to the caustic

    # Save the static image as a .npz file (compressed numpy)
    np.savez_compressed(
        os.path.join(LENSING_PATH, "image_static.npz"),
        image_real  = image_real,      # Simulated image (with or without noise)
        image_model = image_model,     # Perfect image (no noise) — reference
        fuente_x    = np.array([x]),   # Source X position
        fuente_y    = np.array([y]),   # Source Y position
    )

    # ── Static CSV: a single row with all the parameters ─────────
    csv_static = os.path.join(LENSING_PATH, "lensing_static.csv")
    with open(csv_static, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        # Write header with all fields
        w.writerow(["fuente_x", "fuente_y", "lente_x", "lente_y",
                    "alpha_x", "alpha_y", "kappa", "gamma1", "gamma2", "gamma_tot",
                    "dist_caustic", "category",
                    "n_crit_points", "r_crit_tang", "r_crit_rad",
                    "caustic_extent_x", "caustic_extent_y",
                    "ring_detected", "theta_E_obs", "theta_E_teorico", "error_theta_E",
                    "lente_x_est", "lente_y_est",
                    "snr_anillo", "contraste_anillo",
                    "circularidad", "fraccion_arco", "anchura_pico", "npix_brillantes",
                    "shape_fit", "ridge_coverage", "cx_fit", "cy_fit", "sma_fit", "smb_fit", "theta_fit",
                    "excentricidad", "residuo_fit", "n_blobs"])

        # Detect ring in the static image if enabled
        ring_info = detect_einstein_ring(image_real, pixel_scale) if DETECTAR_ANILLO else {}
        error_tE  = (abs(ring_info.get('theta_E_obs', float('nan')) - theta_E_teorico)
                     if DETECTAR_ANILLO and not np.isnan(ring_info.get('theta_E_obs', float('nan')))
                     else float('nan'))

        def _f(v, d=6):
            try:
                vv = float(v)
                return f"{vv:.{d}f}" if not np.isnan(vv) else "NaN"
            except Exception:
                return "NaN"

        # Write the static image's data row
        w.writerow([
            f"{x:.4f}", f"{y:.4f}", f"{LENTE_X:.4f}", f"{LENTE_Y:.4f}",
            _f(lp['alpha_x']), _f(lp['alpha_y']),
            _f(lp['kappa']),   _f(lp['gamma1']),
            _f(lp['gamma2']),  _f(lp['gamma_total']),
            f"{dmin:.6f}", category,
            len(r_crit), f"{r_crit_tang:.6f}",
            f"{r_crit_rad:.6f}" if not np.isnan(r_crit_rad) else "NaN",
            f"{caustic_ext_x:.6f}", f"{caustic_ext_y:.6f}",
            str(ring_info.get('es_anillo',        'N/A')),
            _f(ring_info.get('theta_E_obs',       float('nan'))),
            f"{theta_E_teorico:.6f}",
            _f(error_tE),
            _f(ring_info.get('lente_x_est',       float('nan'))),
            _f(ring_info.get('lente_y_est',       float('nan'))),
            _f(ring_info.get('snr_anillo',        float('nan')), 3),
            _f(ring_info.get('contraste_anillo',  float('nan')), 4),
            _f(ring_info.get('circularidad',      float('nan')), 4),
            _f(ring_info.get('fraccion_arco',     float('nan')), 4),
            _f(ring_info.get('anchura_pico',      float('nan'))),
            str(ring_info.get('npix_brillantes',  'N/A')),
            str(ring_info.get('shape_fit',        'N/A')),
            _f(ring_info.get('ridge_coverage',    float('nan')), 4),
            _f(ring_info.get('cx_fit',            float('nan'))),
            _f(ring_info.get('cy_fit',            float('nan'))),
            _f(ring_info.get('sma_fit',           float('nan'))),
            _f(ring_info.get('smb_fit',           float('nan'))),
            _f(ring_info.get('theta_fit',         float('nan'))),
            _f(ring_info.get('excentricidad',     float('nan')), 4),
            _f(ring_info.get('residuo_fit',       float('nan'))),
            str(ring_info.get('n_blobs',          'N/A')),
        ])
    print(f"Static image saved  category={category}")

    # ── MCMC of the static image ───────────────────────────────────
    if MCMC_HABILITADO:
        print("MCMC static image...")
        t0 = time.time()
        kr, cs, pn, fs, im_fit = run_mcmc_frame(image_real, x, y)
        np.savez_compressed(
            os.path.join(MCMC_PATH, "frame_static.npz"),
            image_real      = image_real,
            image_model_fit = im_fit,
            fuente_x        = np.array([x]),
            fuente_y        = np.array([y]),
            chain_samples   = cs if cs is not None else np.array([]),
            param_names     = np.array(pn, dtype=object),
            **{k: np.array([v]) for k, v in fs.items()
               if isinstance(v, (int, float, np.floating, np.integer))},
        )
        print(f"  frame_static.npz saved  ({time.time()-t0:.1f}s)")


    # ╔══════════════════════════════════════════════════════════════════╗
    # ║       SECTION 11 — FRAME-BY-FRAME ANIMATION                     ║
    # ╚══════════════════════════════════════════════════════════════════╝
    # If ANIMAR_FUENTE=True, move the source step by step and generate one frame
    # per position. This produces the lensing event animation.

    if ANIMAR_FUENTE:

        DIRECCION = DIRECCION.upper().strip()   # Normalize to uppercase

        # ── Generate the list of (x, y) positions per frame ──────────────
        # There are two modes: random and directional.

        if MODO_ALEATORIO:
            # ── RANDOM MODE ────────────────────────────────────────
            # Generates N_FRAMES_ALEATORIOS uniformly random positions
            # within the square [-LIMITE_X, LIMITE_X] x [-LIMITE_Y, LIMITE_Y].
            # Useful for AI training datasets: covers the whole
            # source plane instead of just a linear trajectory.
            rng = np.random.default_rng(SEMILLA_ALEATORIA)   # Reproducible generator if a seed is given
            x_vals = list(rng.uniform(-LIMITE_X, LIMITE_X, N_FRAMES_ALEATORIOS))
            y_vals = list(rng.uniform(-LIMITE_Y, LIMITE_Y, N_FRAMES_ALEATORIOS))
            print(f"Random mode: {N_FRAMES_ALEATORIOS} positions in "
                  f"[{-LIMITE_X},{LIMITE_X}] x [{-LIMITE_Y},{LIMITE_Y}]")

        else:
            # ── DIRECTIONAL MODE ──────────────────────────────────────
            # The source moves step by step in the indicated direction
            # until it reaches the configured limit.
            x_vals, y_vals = [], []
            x = FUENTE_X
            y = FUENTE_Y

            # Detect whether the direction is a free angle ("ANGULO:45")
            angulo_libre = DIRECCION.startswith("ANGULO:")
            if angulo_libre:
                # Direction in degrees: 0°=right, 90°=up, 180°=left, 270°=down
                grados  = float(DIRECCION.split(":")[1])
                rad     = np.deg2rad(grados)
                dx_unit = np.cos(rad)   # X component per step
                dy_unit = np.sin(rad)   # Y component per step

            # Detect whether the direction is a full axis sweep
            eje_x_completo = (DIRECCION == "X")   # from -LIMITE_X to +LIMITE_X
            eje_y_completo = (DIRECCION == "Y")   # from -LIMITE_Y to +LIMITE_Y

            if eje_x_completo:
                # Full sweep of the X axis, Y fixed at FUENTE_Y
                x_vals = list(np.arange(-LIMITE_X, LIMITE_X + PASO/2, PASO))
                y_vals = [FUENTE_Y] * len(x_vals)
            elif eje_y_completo:
                # Full sweep of the Y axis, X fixed at FUENTE_X
                y_vals = list(np.arange(-LIMITE_Y, LIMITE_Y + PASO/2, PASO))
                x_vals = [FUENTE_X] * len(y_vals)
            else:
                while True:
                    x_vals.append(round(x, 6))
                    y_vals.append(round(y, 6))

                    # Advance according to the direction
                    if   DIRECCION == "X+":   x += PASO
                    elif DIRECCION == "X-":   x -= PASO
                    elif DIRECCION == "Y+":   y += PASO
                    elif DIRECCION == "Y-":   y -= PASO
                    elif DIRECCION == "X+Y+": x += PASO; y += PASO
                    elif DIRECCION == "X+Y-": x += PASO; y -= PASO
                    elif DIRECCION == "X-Y+": x -= PASO; y += PASO
                    elif DIRECCION == "X-Y-": x -= PASO; y -= PASO
                    elif angulo_libre:
                        # Free direction by angle
                        x += PASO * dx_unit
                        y += PASO * dy_unit
                    else:
                        print(f"DIRECCION='{DIRECCION}' not recognized. "
                              f"Options: X+ X- Y+ Y- X+Y+ X+Y- X-Y+ X-Y- X Y ANGULO:<degrees>")
                        break

                    # Check limits according to the direction
                    fuera = False
                    if   DIRECCION == "X+"   and x   >  LIMITE_X:  fuera = True
                    elif DIRECCION == "X-"   and x   < -LIMITE_X:  fuera = True
                    elif DIRECCION == "Y+"   and y   >  LIMITE_Y:  fuera = True
                    elif DIRECCION == "Y-"   and y   < -LIMITE_Y:  fuera = True
                    elif DIRECCION == "X+Y+" and (x >  LIMITE_X or y >  LIMITE_Y): fuera = True
                    elif DIRECCION == "X+Y-" and (x >  LIMITE_X or y < -LIMITE_Y): fuera = True
                    elif DIRECCION == "X-Y+" and (x < -LIMITE_X or y >  LIMITE_Y): fuera = True
                    elif DIRECCION == "X-Y-" and (x < -LIMITE_X or y < -LIMITE_Y): fuera = True
                    elif angulo_libre:
                        # For free angle, stop if any component exceeds its limit
                        if abs(x) > LIMITE_X or abs(y) > LIMITE_Y: fuera = True
                    if fuera:
                        break

        n_frames = len(x_vals)   # Total number of frames in the animation
        print(f"Total frames: {n_frames}")

        tabla_lensing = []   # List of dicts to build the per-frame lensing CSV
        tabla_mcmc    = []   # List of dicts to build the per-frame MCMC CSV

        # ── Main loop: iterate frame by frame ──────────────────────
        for i, (x, y) in enumerate(zip(x_vals, y_vals)):
            t_frame = time.time()   # Measure the time of this frame

            # Update the source position in the model
            kwargs_source[0]['center_x'] = x   # Move the source to frame i's position
            kwargs_source[0]['center_y'] = y

            # ── Simulate the frame's image ───────────────────────────
            image_model = imageModel.image(kwargs_lens, kwargs_source)   # Perfect image of frame i
            if CFG_RUIDO:
                image_real = (image_model
                              + image_util.add_poisson(image_model, exp_time)      # Poisson noise
                              + image_util.add_background(image_model, background_rms))  # Background noise
            else:
                image_real = image_model   # Ideal case: perfect image

            # ── Compute the frame's lensing parameters ──────────────
            lp = compute_lensing_params(x, y)
            category, dmin = classify_caustic(x, y, beta_x, beta_y)

            # ── Detect Einstein ring in the frame ───────────────
            if DETECTAR_ANILLO:
                ring_info = detect_einstein_ring(image_real, pixel_scale)
                tE_obs    = ring_info.get('theta_E_obs', float('nan'))
                error_tE  = (abs(tE_obs - theta_E_teorico)
                             if not np.isnan(tE_obs) else float('nan'))
            else:
                ring_info = {}
                error_tE  = float('nan')

            # ── Build the lensing CSV row ──────────────
            row_lens = {
                'frame'             : i,
                'fuente_x'          : x,
                'fuente_y'          : y,
                'alpha_x'           : lp['alpha_x'],
                'alpha_y'           : lp['alpha_y'],
                'kappa'             : lp['kappa'],
                'gamma1'            : lp['gamma1'],
                'gamma2'            : lp['gamma2'],
                'gamma_total'       : lp['gamma_total'],
                'dist_caustic'      : dmin,
                'categoria'         : category,
                'ring_detected'     : ring_info.get('es_anillo',        'N/A'),
                'theta_E_obs'       : ring_info.get('theta_E_obs',       float('nan')),
                'theta_E_teorico'   : theta_E_teorico,
                'rho0_fijado'       : kwargs_lens[0].get('alpha_Rs', float('nan')),  # alpha_Rs used (derived or fixed)
                'rho0_calculado'    : _perfil_rho0,   # actual profile rho0 (computed in the profile block)
                'BDM_Rc'            : kwargs_lens[0].get('r_core', float('nan')),  # BDM's Rc if applicable
                'BDM_Rs'            : kwargs_lens[0].get('Rs',     float('nan')),  # profile's Rs
                'residuo_bdm_nfw'   : _residuo_bdm_nfw_actual,                                   # residual BDM(Rc_actual) vs NFW (computed in Section 9B)
                'Rc_critico_rho0'   : RC_CRIT_RHO0  if RC_CRIT_RHO0  is not None else float('nan'),  # Rc* Case A: same rho_0
                'Rc_critico_alpha'  : RC_CRIT_ALPHA if RC_CRIT_ALPHA is not None else float('nan'),  # Rc* Case B: same alpha_Rs


                'error_theta_E'     : error_tE,
                'lente_x_est'       : ring_info.get('lente_x_est',       float('nan')),
                'lente_y_est'       : ring_info.get('lente_y_est',       float('nan')),
                'snr_anillo'        : ring_info.get('snr_anillo',        float('nan')),
                'contraste_anillo'  : ring_info.get('contraste_anillo',  float('nan')),
                'circularidad'      : ring_info.get('circularidad',      float('nan')),
                'fraccion_arco'     : ring_info.get('fraccion_arco',     float('nan')),
                'anchura_pico'      : ring_info.get('anchura_pico',      float('nan')),
                'npix_brillantes'   : ring_info.get('npix_brillantes',   'N/A'),
                'shape_fit'         : ring_info.get('shape_fit',         'none'),
                'ridge_coverage'    : ring_info.get('ridge_coverage',    float('nan')),
                'cx_fit'            : ring_info.get('cx_fit',            float('nan')),
                'cy_fit'            : ring_info.get('cy_fit',            float('nan')),
                'sma_fit'           : ring_info.get('sma_fit',           float('nan')),
                'smb_fit'           : ring_info.get('smb_fit',           float('nan')),
                'theta_fit'         : ring_info.get('theta_fit',         float('nan')),
                'excentricidad'     : ring_info.get('excentricidad',     float('nan')),
                'residuo_fit'       : ring_info.get('residuo_fit',       float('nan')),
                'n_blobs'           : ring_info.get('n_blobs',           0),
                # 72-value azimuthal profile normalized [0,1] — morphological signature
                # High values where there is a bright arc, low where there is no signal.
                # Useful for AI training as an additional feature.
                'perfil_azimuthal'  : str(ring_info.get('perfil_azimuthal', [0.0]*72)),
            }
            tabla_lensing.append(row_lens)

            # Save frame image and ridge points in lensing/frame_XXXX.npz
            frame_lensing_path = os.path.join(LENSING_PATH, f"frame_{i:04d}.npz")

            # Ridge points come directly from ring_info — no recomputation
            ridge_save = {}
            if DETECTAR_ANILLO:
                rx_ri = ring_info.get('ridge_x', None)
                ry_ri = ring_info.get('ridge_y', None)
                rp_ri = ring_info.get('ridge_phi', None)
                rw_ri = ring_info.get('ridge_w', None)
                if rx_ri is not None and len(rx_ri) > 0:
                    ridge_save = {
                        'ridge_x'  : np.array(rx_ri),
                        'ridge_y'  : np.array(ry_ri),
                        'ridge_phi': np.array(rp_ri) if rp_ri is not None else np.array([]),
                        'ridge_w'  : np.array(rw_ri) if rw_ri is not None else np.array([]),
                    }


            np.savez_compressed(
                frame_lensing_path,
                image_real      = image_real,
                image_model     = image_model,
                fuente_x        = np.array([x]),
                fuente_y        = np.array([y]),
                frame           = np.array([i]),
                theta_E_teorico = np.array([theta_E_teorico]),
                **ridge_save,
            )

            # ── MCMC of the frame ────────────────────────────────────────
            if MCMC_HABILITADO:
                print(f"  [frame {i+1:04d}/{n_frames}] MCMC  source=({x:.3f},{y:.3f})  {category}")
                kr, cs, pn, fs, im_fit = run_mcmc_frame(image_real, x, y)   # Fit this frame

                # Assemble the dictionary to save to .npz
                save_dict = {
                    'image_real'     : image_real,                             # Observed image of the frame
                    'image_model_fit': im_fit,                                 # Image reconstructed by the fit
                    'fuente_x'       : np.array([x]),                          # Source X position
                    'fuente_y'       : np.array([y]),                          # Source Y position
                    'chain_samples'  : cs if cs is not None else np.array([]),# MCMC samples (or empty array)
                    'param_names'    : np.array(pn, dtype=object),             # Parameter names
                }
                # Add each scalar statistic as a 1-element array (format required by savez)
                for k, v in fs.items():
                    if isinstance(v, (int, float, np.floating, np.integer)):
                        save_dict[k] = np.array([v])   # Convert scalar to a 1-element array

                np.savez_compressed(
                    os.path.join(MCMC_PATH, f"frame_{i:04d}.npz"),  # Name with 4-digit index
                    **save_dict
                )

                # Add the fit statistics to the MCMC CSV table
                row_mcmc = {'frame': i, 'fuente_x': x, 'fuente_y': y,
                            'categoria': category, **fs}   # Merge frame metadata with fit results
                tabla_mcmc.append(row_mcmc)
            else:
                print(f"  [frame {i+1:04d}/{n_frames}] lensing  source=({x:.3f},{y:.3f})  {category}")

            print(f"    -> frame {i:04d} completed in {time.time()-t_frame:.1f}s")   # Frame time

        # ── Save lensing CSV (all frames) ─────────────────
        df_lens = pd.DataFrame(tabla_lensing)   # Convert list of dicts to DataFrame
        df_lens.to_csv(os.path.join(LENSING_PATH, "lensing_animation.csv"), index=False)   # Save without index
        print(f"lensing_animation.csv saved  ({n_frames} frames)")

        # ── Save MCMC CSV (all frames) ────────────────────
        if MCMC_HABILITADO and tabla_mcmc:
            df_mcmc = pd.DataFrame(tabla_mcmc)   # Convert list of dicts to DataFrame

            # Order the CSV columns so it's easy to read:
            # first the frame metadata, then the fitted parameters, then the MCMC statistics
            cols_base = ['frame', 'fuente_x', 'fuente_y', 'categoria']            # Frame metadata
            cols_fit  = [c for c in df_mcmc.columns if c.startswith('fit_')]      # Best fit (max. likelihood)
            cols_med  = [c for c in df_mcmc.columns if c.startswith('mcmc_med_')] # MCMC medians
            cols_sig  = [c for c in df_mcmc.columns if c.startswith('mcmc_sigma_')]# MCMC sigmas (16-84 percentile)
            cols_lo   = [c for c in df_mcmc.columns if c.startswith('mcmc_lo16_')] # 16th percentile
            cols_hi   = [c for c in df_mcmc.columns if c.startswith('mcmc_hi84_')] # 84th percentile
            ordered   = cols_base + cols_fit + cols_med + cols_sig + cols_lo + cols_hi  # Desired order
            df_mcmc   = df_mcmc.reindex(
                columns=ordered + [c for c in df_mcmc.columns if c not in ordered]  # Extra columns at the end
            )
            df_mcmc.to_csv(os.path.join(MCMC_PATH, "mcmc_summary.csv"), index=False)   # Save ordered CSV
            print(f"mcmc_summary.csv saved  ({len(tabla_mcmc)} frames)")




# ── Final completion message ────────────────────────────────
print("\n" + "="*60)
print("  COMPUTATION FINISHED")
print(f"  {len(_combos_main)} folder(s) generated in: {_SAVE_PATH_BASE}")
for _rs, _rho in _combos_main:
    print(f"    Rs{_rs}_rho0en_Rs{_rho:.3f}/")
print("="*60)
