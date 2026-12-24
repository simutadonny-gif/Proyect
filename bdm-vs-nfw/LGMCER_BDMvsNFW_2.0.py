import os
import csv
import json
import time

import numpy as np
import pandas as pd

from lenstronomy.Util import util
from lenstronomy.Data.imaging_data import ImageData
from lenstronomy.Data.psf import PSF
import lenstronomy.Util.image_util as image_util

from lenstronomy.LightModel.light_model import LightModel
from lenstronomy.LensModel.lens_model import LensModel
from lenstronomy.ImSim.image_model import ImageModel
from lenstronomy.LensModel.lens_model_extensions import LensModelExtensions
from lenstronomy.Workflow.fitting_sequence import FittingSequence


class _BDMClass:
    _NQUAD = 200

    def alpha2rho_c(self, alpha_Rs, Rs, Rc):
        _alpha_unit = self._alpha_at_R(Rs, Rs=Rs, Rc=Rc, rho_c=1.0)
        if _alpha_unit == 0:
            return 0.0
        return alpha_Rs / _alpha_unit

    def _kappa_integrand(self, R, Rs, Rc, rho_c):
        import scipy.integrate as _sci
        z_max = 50.0 * Rs
        def integrand(z):
            r3d = np.sqrt(R**2 + z**2)
            return rho_c / ((1.0 + r3d / Rc) * (1.0 + r3d / Rs)**2)
        result, _ = _sci.quad(integrand, 0.0, z_max, limit=100)
        return 2.0 * result

    def density_2d(self, x, y, Rs, alpha_Rs, Rc):
        R = np.sqrt(np.array(x)**2 + np.array(y)**2)
        rho_c = self.alpha2rho_c(alpha_Rs=alpha_Rs, Rs=Rs, Rc=Rc)
        scalar = np.ndim(R) == 0
        R = np.atleast_1d(R)
        result = np.zeros_like(R, dtype=float)
        for i, Ri in enumerate(R):
            result[i] = self._kappa_integrand(max(Ri, 1e-6), Rs=Rs, Rc=Rc, rho_c=rho_c)
        return float(result[0]) if scalar else result

    def density(self, r, Rs, rho_c, Rc):
        r = np.asarray(r)
        return rho_c / ((1.0 + r / Rc) * (1.0 + r / Rs)**2)

    def _alpha_at_R(self, R, Rs, Rc, rho_c):
        import scipy.integrate as _sci
        if R < 1e-10:
            return 0.0
        def integrand(Rp):
            return self._kappa_integrand(Rp, Rs=Rs, Rc=Rc, rho_c=rho_c) * Rp
        result, _ = _sci.quad(integrand, 0.0, R, limit=100)
        return 2.0 * result / R

    def derivatives(self, x, y, Rs, alpha_Rs, Rc):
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

    def nfw_rho_s_from_bdm(self, alpha_Rs, Rs, Rc):
        _alpha_nfw_unit = self._nfw_alpha_unit(Rs, Rs)
        if _alpha_nfw_unit == 0:
            return 0.0
        return alpha_Rs / _alpha_nfw_unit

    def _nfw_alpha_unit(self, R, Rs):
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
        r = np.asarray(r)
        return rho_s / ((r / Rs) * (1.0 + r / Rs)**2)

    def density_2d_nfw_from_rho_s(self, R, Rs, rho_s):
        R  = np.asarray(R, dtype=float)
        x  = R / Rs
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
        R    = np.asarray(R,   dtype=float)
        ax_x = np.asarray(ax_x, dtype=float)
        ax_y = np.asarray(ax_y, dtype=float)
        alpha_r = np.array([self._nfw_alpha_unit(Ri, Rs) * rho_s
                             for Ri in np.atleast_1d(R)])
        mask = R > 1e-10
        alphax = np.where(mask, alpha_r * ax_x / R, 0.0)
        alphay = np.where(mask, alpha_r * ax_y / R, 0.0)
        return alphax, alphay


_BDM_AVAILABLE = True


def _nfw_factor(Rs):
    return Rs * 4.0 * (np.log(0.5) + 1.0)

def _resolve_nfw(alpha_Rs_in, rho0_in, Rs):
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
        _I_unit  = _obj._alpha_at_R(Rs, Rs=Rs, Rc=Rc, rho_c=1.0)
        alpha_Rs = rho0 * _I_unit
    return alpha_Rs, rho0


LENS_CONFIG = "BDM"


DETECTAR_ANILLO = True

SAVE_PATH = "/home/dsimuta/lensgrav/6/BDM"
CFG_RUIDO = False

FUENTE_X = 0.00
FUENTE_Y = 0.00

LENTE_X = 0.00
LENTE_Y = 0.00

ANIMAR_FUENTE = True

MODO_ALEATORIO      = False
N_FRAMES_ALEATORIOS = 50
SEMILLA_ALEATORIA   = None

DIRECCION = "x+y+"
LIMITE_X  = 5
LIMITE_Y  = 5
PASO      = 0.1


MCMC_HABILITADO = True

CFG_MCMC = {
    'pso_particles'   : 50,
    'pso_iterations'  : 50,
    'mcmc_walkers'    : 50,
    'mcmc_burn'       : 30,
    'mcmc_run'        : 100,
    'sigma_scale_pso' : 1.0,
    'sigma_scale_mcmc': 0.1,
}

MCMC_SOURCE_DELTAPIX = None
MCMC_SOURCE_NPIX     = 40

RC_MIN_SCAN       = 1e-4
RC_MAX_SCAN       = 0.8
N_RC_SCAN         = 40
DELTA_UMBRAL_SCAN = 1e-2

BARRIDO_ACTIVO = False
BARRIDO_Rs     = [1.0]
BARRIDO_RHO0   = [0.0001, 0.001, 0.01, 0.1, 1.0]


theta_E_teorico = None


_perfil_rho0 = float('nan')

if LENS_CONFIG == "SIS":
    lens_model_list = ['SIS', 'SHEAR']
    kwargs_lens = [
        {'theta_E': 1.5,
         'center_x': LENTE_X,
         'center_y': LENTE_Y},
        {'gamma1': 0.0,
         'gamma2': 0.0}
    ]
    numPix       = 250
    pixel_scale  = 0.02
    fwhm         = 0.05
    background_rms = 0.00005
    exp_time     = 800
    source_amp   = 60
    source_R     = 0.05
    theta_E_teorico = 1.5

    _LENS_FIT_CFG = [
        {
            'init' : {'theta_E': 1.0,  'center_x': LENTE_X, 'center_y': LENTE_Y},
            'sigma': {'theta_E': 0.2,  'center_x': 0.05,    'center_y': 0.05   },
            'lower': {'theta_E': 0.1,  'center_x':-2.0,     'center_y':-2.0    },
            'upper': {'theta_E': 5.0,  'center_x': 2.0,     'center_y': 2.0    },
            'fixed': {},
        },
        {
            'init' : {'gamma1': 0.0,  'gamma2': 0.0  },
            'sigma': {'gamma1': 0.05, 'gamma2': 0.05 },
            'lower': {'gamma1':-0.5,  'gamma2':-0.5  },
            'upper': {'gamma1': 0.5,  'gamma2': 0.5  },
            'fixed': {'ra_0': 0, 'dec_0': 0},
        },
    ]


elif LENS_CONFIG == "ANILLO":
    _NFW_Rs       = 3.0
    _NFW_alpha_Rs = 3.0
    _NFW_rho0     = None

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
    _perfil_rho0 = _NFW_rho0
    numPix       = 250
    pixel_scale  = 0.02
    fwhm         = 0.05
    background_rms = 0.00005
    exp_time     = 800
    source_amp   = 60
    source_R     = 0.05

    _LENS_FIT_CFG = [
        {
            'init' : {'Rs': 3.0,  'alpha_Rs': 3.0,  'center_x': LENTE_X, 'center_y': LENTE_Y},
            'sigma': {'Rs': 0.5,  'alpha_Rs': 0.5,  'center_x': 0.05,    'center_y': 0.05   },
            'lower': {'Rs': 0.1,  'alpha_Rs': 0.1,  'center_x':-1.0,     'center_y':-1.0    },
            'upper': {'Rs': 10.0, 'alpha_Rs': 10.0, 'center_x': 1.0,     'center_y': 1.0    },
            'fixed': {},
        },
        {
            'init' : {'gamma1': 0.0,  'gamma2': 0.0  },
            'sigma': {'gamma1': 0.05, 'gamma2': 0.05 },
            'lower': {'gamma1':-0.5,  'gamma2':-0.5  },
            'upper': {'gamma1': 0.5,  'gamma2': 0.5  },
            'fixed': {'ra_0': 0, 'dec_0': 0},
        },
    ]


elif LENS_CONFIG == "NFW_ELLIPSE_POTENTIAL":
    lens_model_list = ['NFW_ELLIPSE_POTENTIAL', 'SHEAR']
    kwargs_lens = [
        {'Rs'      : 2.0,
         'alpha_Rs': 2.0,
         'e1'      : 0.2,
         'e2'      : 0.0,
         'center_x': LENTE_X,
         'center_y': LENTE_Y},
        {'gamma1': 0.02,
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
        {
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
        {
            'init' : {'gamma1': 0.0,  'gamma2': 0.0  },
            'sigma': {'gamma1': 0.05, 'gamma2': 0.05 },
            'lower': {'gamma1':-0.5,  'gamma2':-0.5  },
            'upper': {'gamma1': 0.5,  'gamma2': 0.5  },
            'fixed': {'ra_0': 0, 'dec_0': 0},
        },
    ]


elif LENS_CONFIG == "TNFW":
    lens_model_list = ['TNFW', 'SHEAR']
    _TNFW_Rs       = 1.5
    _TNFW_r_trunc  = 10.0
    _TNFW_alpha_Rs = 2.0
    _TNFW_rho0     = None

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
        {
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
        {
            'init' : {'gamma1': 0.0,  'gamma2': 0.0  },
            'sigma': {'gamma1': 0.05, 'gamma2': 0.05 },
            'lower': {'gamma1':-0.5,  'gamma2':-0.5  },
            'upper': {'gamma1': 0.5,  'gamma2': 0.5  },
            'fixed': {'ra_0': 0, 'dec_0': 0},
        },
    ]


elif LENS_CONFIG == "HERNQUIST":
    lens_model_list = ['HERNQUIST', 'SHEAR']
    kwargs_lens = [
        {'sigma0'  : 1.5,
         'Rs'      : 0.8,
         'center_x': LENTE_X,
         'center_y': LENTE_Y},
        {'gamma1': 0.0,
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
        {
            'init' : {'sigma0': 3.5,  'Rs': 3.0,  'center_x': LENTE_X, 'center_y': LENTE_Y},
            'sigma': {'sigma0': 0.8,  'Rs': 0.8,  'center_x': 0.05,    'center_y': 0.05   },
            'lower': {'sigma0': 1.0,  'Rs': 1.0,  'center_x':-2.0,     'center_y':-2.0    },
            'upper': {'sigma0': 7.0,  'Rs': 5.0,  'center_x': 2.0,     'center_y': 2.0    },
            'fixed': {},
        },
        {
            'init' : {'gamma1': 0.0,  'gamma2': 0.0  },
            'sigma': {'gamma1': 0.05, 'gamma2': 0.05 },
            'lower': {'gamma1':-0.5,  'gamma2':-0.5  },
            'upper': {'gamma1': 0.5,  'gamma2': 0.5  },
            'fixed': {'ra_0': 0, 'dec_0': 0},
        },
    ]


elif LENS_CONFIG == "CNFW":
    lens_model_list = ['CNFW', 'SHEAR']
    _CNFW_Rs       = 2.0
    _CNFW_r_core   = 0.5
    _CNFW_alpha_Rs = 2.5
    _CNFW_rho0     = None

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
        {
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
        {
            'init' : {'gamma1': 0.0,  'gamma2': 0.0  },
            'sigma': {'gamma1': 0.05, 'gamma2': 0.05 },
            'lower': {'gamma1':-0.5,  'gamma2':-0.5  },
            'upper': {'gamma1': 0.5,  'gamma2': 0.5  },
            'fixed': {'ra_0': 0, 'dec_0': 0},
        },
    ]


elif LENS_CONFIG == "BDM":
    BDM_Rs       = 1.0
    BDM_Rc       = 0.01
    BDM_alpha_Rs = None
    BDM_rho0     = 41.47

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

    numPix         = 250
    pixel_scale    = 0.04
    fwhm           = 0.08
    background_rms = 0.00005
    exp_time       = 800
    source_amp     = 50
    source_R       = 0.05

    _bdm_obj = _BDMClass()
    _rho_c   = _bdm_obj.alpha2rho_c(
                   alpha_Rs=BDM_alpha_Rs, Rs=BDM_Rs, Rc=BDM_Rc)
    _alpha_at_Rs = BDM_alpha_Rs
    print("  BDM profile loaded")
    print(f"  Rs        = {BDM_Rs} arcsec")
    print(f"  alpha_Rs  = {BDM_alpha_Rs} arcsec")
    print(f"  Rc        = {BDM_Rc} arcsec  ({'small core (BDM ≈ NFW)' if BDM_Rc < 0.05 else 'large core (difference vs NFW visible)'})")
    print(f"  rho_c     = {_rho_c:.6f}  [lensing units]")
    print("  Backend   = lenstronomy CNFW")

    _LENS_FIT_CFG = [
        {
            'init' : {'Rs'      : BDM_Rs,
                      'alpha_Rs': BDM_alpha_Rs,
                      'r_core'  : BDM_Rc,
                      'center_x': LENTE_X,
                      'center_y': LENTE_Y},
            'sigma': {'Rs'      : 0.3,
                      'alpha_Rs': 0.2,
                      'r_core'  : max(0.005, BDM_Rc * 0.3),
                      'center_x': 0.05,
                      'center_y': 0.05},
            'lower': {'Rs'      : 0.1,
                      'alpha_Rs': 0.05,
                      'r_core'  : 0.001,
                      'center_x':-1.0,
                      'center_y':-1.0},
            'upper': {'Rs'      : 5.0,
                      'alpha_Rs': 3.0,
                      'r_core'  : 1.5,
                      'center_x': 1.0,
                      'center_y': 1.0},
            'fixed': {},
        },
        {
            'init' : {'gamma1': 0.0,  'gamma2': 0.0},
            'sigma': {'gamma1': 0.05, 'gamma2': 0.05},
            'lower': {'gamma1':-0.5,  'gamma2':-0.5},
            'upper': {'gamma1': 0.5,  'gamma2': 0.5},
            'fixed': {'ra_0': 0, 'dec_0': 0},
        },
    ]

elif LENS_CONFIG == "POINT_MASS":
    lens_model_list = ['POINT_MASS']
    kwargs_lens = [
        {'theta_E' : 1.0,
         'center_x': LENTE_X,
         'center_y': LENTE_Y}
    ]
    numPix       = 200
    pixel_scale  = 0.02
    fwhm         = 0.05
    background_rms = 0.00005
    exp_time     = 800
    source_amp   = 60
    source_R     = 0.05
    theta_E_teorico = 1.0

    _LENS_FIT_CFG = [
        {
            'init' : {'theta_E': 1.0,  'center_x': LENTE_X, 'center_y': LENTE_Y},
            'sigma': {'theta_E': 0.2,  'center_x': 0.05,    'center_y': 0.05   },
            'lower': {'theta_E': 0.1,  'center_x':-2.0,     'center_y':-2.0    },
            'upper': {'theta_E': 5.0,  'center_x': 2.0,     'center_y': 2.0    },
            'fixed': {},
        },
    ]


elif LENS_CONFIG == "ESPIRAL":
    lens_model_list = ['SERSIC_ELLIPSE_KAPPA', 'HERNQUIST', 'SHEAR']

    kwargs_lens = [
        {'k_eff'    : 1.0,
         'R_sersic' : 2.0,
         'n_sersic' : 1.0,
         'e1'       : 0.2,
         'e2'       : 0.0,
         'center_x' : LENTE_X,
         'center_y' : LENTE_Y},
        {'sigma0'   : 1.0,
         'Rs'       : 0.5,
         'center_x' : LENTE_X,
         'center_y' : LENTE_Y},
        {'gamma1': 0.02, 'gamma2': 0.01}
    ]

    numPix         = 150
    pixel_scale    = 0.04
    fwhm           = 0.05
    background_rms = 0.00005
    exp_time       = 800
    source_amp     = 60
    source_R       = 0.05

    _LENS_FIT_CFG = [
        {
            'init' : {'k_eff': 1.0, 'R_sersic': 2.0, 'n_sersic': 1.0, 'e1': 0.2, 'e2': 0.0, 'center_x': LENTE_X, 'center_y': LENTE_Y},
            'sigma': {'k_eff': 0.2, 'R_sersic': 0.5, 'n_sersic': 0.1, 'e1': 0.05, 'e2': 0.05, 'center_x': 0.05, 'center_y': 0.05},
            'lower': {'k_eff': 0.1, 'R_sersic': 0.5, 'n_sersic': 0.8, 'e1': -0.5, 'e2': -0.5, 'center_x': -1.0, 'center_y': -1.0},
            'upper': {'k_eff': 4.0, 'R_sersic': 5.0, 'n_sersic': 2.2, 'e1': 0.5, 'e2': 0.5, 'center_x': 1.0, 'center_y': 1.0},
            'fixed': {},
        },
        {
            'init' : {'sigma0': 1.0, 'Rs': 0.5, 'center_x': LENTE_X, 'center_y': LENTE_Y},
            'sigma': {'sigma0': 0.3, 'Rs': 0.2, 'center_x': 0.05, 'center_y': 0.05},
            'lower': {'sigma0': 0.1, 'Rs': 0.1, 'center_x': -0.5, 'center_y': -0.5},
            'upper': {'sigma0': 3.0, 'Rs': 1.5, 'center_x': 0.5, 'center_y': 0.5},
            'fixed': {},
        },
        {
            'init' : {'gamma1': 0.02, 'gamma2': 0.01},
            'sigma': {'gamma1': 0.02, 'gamma2': 0.02},
            'lower': {'gamma1': -0.2, 'gamma2': -0.2},
            'upper': {'gamma1': 0.2, 'gamma2': 0.2},
            'fixed': {'ra_0': 0, 'dec_0': 0},
        },
    ]


elif LENS_CONFIG == "CRUZ_EINSTEIN":
    lens_model_list = ['SIE', 'SHEAR']
    kwargs_lens = [
        {'theta_E' : 2,
         'e1'      : 0.4,
         'e2'      : 0.0,
         'center_x': LENTE_X,
         'center_y': LENTE_Y},
        {'gamma1': 0.05,
         'gamma2': 0.0}
    ]
    numPix       = 250
    pixel_scale  = 0.02
    fwhm         = 0.04
    background_rms = 0.00005
    exp_time     = 800
    source_amp   = 60
    source_R     = 0.01
    theta_E_teorico = 1.5

    _LENS_FIT_CFG = [
        {
            'init' : {'theta_E': 1.5,  'e1': 0.3,  'e2': 0.0,  'center_x': LENTE_X, 'center_y': LENTE_Y},
            'sigma': {'theta_E': 0.3,  'e1': 0.05, 'e2': 0.05, 'center_x': 0.05,    'center_y': 0.05   },
            'lower': {'theta_E': 0.1,  'e1':-0.5,  'e2':-0.5,  'center_x':-2.0,     'center_y':-2.0    },
            'upper': {'theta_E': 5.0,  'e1': 0.5,  'e2': 0.5,  'center_x': 2.0,     'center_y': 2.0    },
            'fixed': {},
        },
        {
            'init' : {'gamma1': 0.0,  'gamma2': 0.0  },
            'sigma': {'gamma1': 0.05, 'gamma2': 0.05 },
            'lower': {'gamma1':-0.2,  'gamma2':-0.2  },
            'upper': {'gamma1': 0.2,  'gamma2': 0.2  },
            'fixed': {'ra_0': 0, 'dec_0': 0},
        },
    ]


elif LENS_CONFIG == "EPL":
    lens_model_list = ['EPL', 'SHEAR']
    kwargs_lens = [
        {'theta_E' : 1.2,
         'gamma'   : 2.0,
         'e1'      : 0.1,
         'e2'      : 0.05,
         'center_x': LENTE_X,
         'center_y': LENTE_Y},
        {'gamma1': 0.05,
         'gamma2': 0.02}
    ]
    numPix       = 250
    pixel_scale  = 0.02
    fwhm         = 0.05
    background_rms = 0.00005
    exp_time     = 800
    source_amp   = 60
    source_R     = 0.05
    theta_E_teorico = 1.2

    _LENS_FIT_CFG = [
        {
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
        {
            'init' : {'gamma1': 0.0,  'gamma2': 0.0  },
            'sigma': {'gamma1': 0.05, 'gamma2': 0.05 },
            'lower': {'gamma1':-0.3,  'gamma2':-0.3  },
            'upper': {'gamma1': 0.3,  'gamma2': 0.3  },
            'fixed': {'ra_0': 0, 'dec_0': 0},
        },
    ]


elif LENS_CONFIG == "PEMD":
    lens_model_list = ['PEMD', 'SHEAR']
    kwargs_lens = [
        {'theta_E' : 1.2,
         'gamma'   : 2.0,
         'e1'      : 0.1,
         'e2'      : 0.05,
         'center_x': LENTE_X,
         'center_y': LENTE_Y},
        {'gamma1': 0.05,
         'gamma2': 0.02}
    ]
    numPix       = 250
    pixel_scale  = 0.02
    fwhm         = 0.05
    background_rms = 0.00005
    exp_time     = 800
    source_amp   = 60
    source_R     = 0.05
    theta_E_teorico = 1.2

    _LENS_FIT_CFG = [
        {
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
        {
            'init' : {'gamma1': 0.0,  'gamma2': 0.0  },
            'sigma': {'gamma1': 0.05, 'gamma2': 0.05 },
            'lower': {'gamma1':-0.3,  'gamma2':-0.3  },
            'upper': {'gamma1': 0.5,  'gamma2': 0.5  },
            'fixed': {'ra_0': 0, 'dec_0': 0},
        },
    ]


else:
    raise ValueError(
        f"LENS_CONFIG='{LENS_CONFIG}' not recognized.\n"
        "Valid options:\n"
        "  Spherical:   SIS  ANILLO  NFW_ELLIPSE  TNFW  HERNQUIST  CNFW  POINT_MASS\n"
        "  Spiral:      ESPIRAL\n"
        "  Elliptical:  CRUZ_EINSTEIN  EPL  PEMD"
    )


_SRC_FIT_SIGMA = {
    'amp'      : source_amp * 0.5,
    'R_sersic' : source_R * 2,
    'n_sersic' : 1.0,
    'e1'       : 0.05,
    'e2'       : 0.05,
    'center_x' : 0.30,
    'center_y' : 0.30,
}
_SRC_FIT_LOWER = {
    'amp'      : 0.1,
    'R_sersic' : 0.001,
    'n_sersic' : 0.5,
    'e1'       : -0.5,
    'e2'       : -0.5,
    'center_x' : -3.5,
    'center_y' : -3.5,
}
_SRC_FIT_UPPER = {
    'amp'      : source_amp * 5,
    'R_sersic' : max(source_R * 20, 0.5),
    'n_sersic' : 6.0,
    'e1'       :  0.5,
    'e2'       :  0.5,
    'center_x' :  3.5,
    'center_y' :  3.5,
}


source_model_list = ['SERSIC_ELLIPSE']
kwargs_source = [
    {'amp'      : source_amp,
     'R_sersic' : source_R,
     'n_sersic' : 3,
     'e1'       : 0.0,
     'e2'       : 0.0,
     'center_x' : FUENTE_X,
     'center_y' : FUENTE_Y}
]


_SAVE_PATH_BASE = SAVE_PATH

_combos_main = ([(rs, rho0) for rs in BARRIDO_Rs for rho0 in BARRIDO_RHO0]
                if BARRIDO_ACTIVO else [(BDM_Rs, _perfil_rho0)])

print(f"Sweep: {len(_combos_main)} combination(s) to run")

for _main_ci, (_current_Rs, _current_rho0) in enumerate(_combos_main):
    print(f"  COMBINATION {_main_ci+1}/{len(_combos_main)}: Rs={_current_Rs}  rho0_en_Rs={_current_rho0}")

    _rho_s_nfw_main = _current_rho0 * 4.0
    _alpha_Rs_main  = _rho_s_nfw_main * _current_Rs * 4.0 * (np.log(0.5) + 1.0)
    print(f"  rho_s_NFW={_rho_s_nfw_main:.4f}  alpha_Rs={_alpha_Rs_main:.4f} arcsec")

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

    SAVE_PATH = os.path.join(
        _SAVE_PATH_BASE,
        f"Rs{_current_Rs}_rho0en_Rs{_current_rho0:.3f}"
    )
    print(f"  Saving to: {SAVE_PATH}")


    os.makedirs(SAVE_PATH, exist_ok=True)
    LENSING_PATH = os.path.join(SAVE_PATH, "lensing")
    MCMC_PATH    = os.path.join(SAVE_PATH, "mcmc")
    os.makedirs(LENSING_PATH, exist_ok=True)
    os.makedirs(MCMC_PATH,    exist_ok=True)


    lens_model_class   = LensModel(lens_model_list)
    source_model_class = LightModel(source_model_list)

    _, _, ra_at_xy_0, dec_at_xy_0, _, _, Mpix2coord, _ = util.make_grid_with_coordtransform(
        numPix   = numPix,
        deltapix = pixel_scale,
        center_ra  = 0,
        center_dec = 0
    )

    kwargs_data_base = dict(
        background_rms      = background_rms,
        exposure_time       = exp_time,
        ra_at_xy_0          = ra_at_xy_0,
        dec_at_xy_0         = dec_at_xy_0,
        transform_pix2angle = Mpix2coord,
        image_data          = np.zeros((numPix, numPix))
    )
    data_class = ImageData(**kwargs_data_base)

    psf_class  = PSF(psf_type='GAUSSIAN',
                     fwhm=fwhm,
                     pixel_size=pixel_scale)

    imageModel = ImageModel(
        data_class, psf_class,
        lens_model_class   = lens_model_class,
        source_model_class = source_model_class,
        kwargs_numerics    = dict(
            supersampling_factor      = 1,
            supersampling_convolution = False
        )
    )

    lens_ext = LensModelExtensions(lens_model_class)

    _deltaPix_src = MCMC_SOURCE_DELTAPIX if MCMC_SOURCE_DELTAPIX else pixel_scale / 2


    def _build_fit_params(cfg_list):
        inits, sigmas, fixeds, lowers, uppers = [], [], [], [], []
        for c in cfg_list:
            inits.append(c['init'])
            sigmas.append(c['sigma'])
            fixeds.append(c.get('fixed', {}))
            lowers.append(c['lower'])
            uppers.append(c['upper'])
        return [inits, sigmas, fixeds, lowers, uppers]


    def compute_lensing_params(x, y):
        r_src = float(np.sqrt(x**2 + y**2))
        r_min_eval = pixel_scale

        ax_arr, ay_arr = lens_model_class.alpha(np.array([x]), np.array([y]), kwargs_lens)

        if r_src < r_min_eval:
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
        if len(beta_x_ref) == 0:
            return "sin_caustica", float('nan')

        dist = np.sqrt((beta_x_ref - x)**2 + (beta_y_ref - y)**2)
        dmin = float(np.min(dist))

        bx = beta_x_ref
        by = beta_y_ref
        n  = len(bx)
        winding = 0
        for k in range(n):
            x1, y1 = bx[k],       by[k]
            x2, y2 = bx[(k+1)%n], by[(k+1)%n]
            if y1 <= y:
                if y2 > y:
                    if (x2-x1)*(y-y1) - (x-x1)*(y2-y1) > 0:
                        winding += 1
            else:
                if y2 <= y:
                    if (x2-x1)*(y-y1) - (x-x1)*(y2-y1) < 0:
                        winding -= 1

        inside_polygon = (winding != 0)

        if   dmin < 0.0001:
            cat = "on_caustic"
        elif inside_polygon:
            cat = "inside_caustic"
        else:
            cat = "outside_caustic"

        return cat, dmin


    def _taubin_circle_fit(x, y, w=None):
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
        ny, nx = image.shape
        _nan   = float("nan")

        cx0, cy0 = nx / 2.0, ny / 2.0
        x_arr = (np.arange(nx) - cx0) * pixel_scale
        y_arr = (np.arange(ny) - cy0) * pixel_scale
        xx, yy = np.meshgrid(x_arr, y_arr)
        rr     = np.sqrt(xx**2 + yy**2)
        phi    = np.arctan2(yy, xx)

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

        _soft_sigma = max(1.5, threshold_sigma * 0.5)

        if snr_anular.max() < _soft_sigma:
            return _ret_false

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

        centro_I     = float(np.mean(img_pos[rr <= r_excluir])) if (rr <= r_excluir).any() else rms_borde
        contraste    = peak_I / max(centro_I, rms_borde, 1e-12)
        half_I       = 0.5 * peak_I
        l_I, r_I     = i_pk_abs, i_pk_abs
        for j in range(i_pk_abs, max(i_exc-1, 0), -1):
            if profile_I[j] < half_I: l_I = j; break
        for j in range(i_pk_abs, min(i_max+1, n_rbins)):
            if profile_I[j] < half_I: r_I = j; break
        anchura_pico = float(r_cents[r_I] - r_cents[l_I])

        n_sec         = 72
        sec_w         = 2.0 * np.pi / n_sec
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

        ridge_dense_x = np.array(ridge_x)
        ridge_dense_y = np.array(ridge_y)

        n_ridge       = len(ridge_x)
        ridge_coverage = n_ridge / n_sec
        circularidad  = float(ridge_coverage)
        fraccion_arco = circularidad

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

            cx_c, cy_c, r_c, resid_c = _taubin_circle_fit(rx_arr, ry_arr, w=rw_arr)

            if not np.isnan(r_c) and r_excluir < r_c < r_max_img * 1.1:
                cx_fit      = float(cx_c)
                cy_fit      = float(cy_c)
                sma_fit     = float(r_c)
                smb_fit     = float(r_c)
                resid_fit   = float(resid_c)
                theta_E_obs = float(r_c)
                shape_fit   = "circle"

            if n_ridge >= 5:
                ell = _fitzgibbon_ellipse_fit(rx_arr, ry_arr, w=rw_arr)
                if (ell is not None
                        and not np.isnan(ell["resid"])
                        and ell["sma"] > r_excluir
                        and ell["sma"] < r_max_img * 1.2
                        and ell["ecc"] < 0.95
                        and ell["smb"] > r_excluir * 0.3):
                    resid_ref = resid_c if not np.isnan(resid_c) else 999.0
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

        anillo_cx = float(np.mean(ridge_x)) if ridge_x else 0.0
        anillo_cy = float(np.mean(ridge_y)) if ridge_y else 0.0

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
        kwargs_data_fit = dict(
            background_rms      = background_rms,
            exposure_time       = exp_time,
            ra_at_xy_0          = ra_at_xy_0,
            dec_at_xy_0         = dec_at_xy_0,
            transform_pix2angle = Mpix2coord,
            image_data          = image_observed,
        )
        kwargs_psf_fit      = {'psf_type': 'GAUSSIAN', 'fwhm': fwhm, 'pixel_size': pixel_scale}
        kwargs_numerics_fit = {'supersampling_factor': 1, 'supersampling_convolution': False}

        src_init = {
            'amp'      : source_amp,
            'R_sersic' : source_R,
            'n_sersic' : 3,
            'e1'       : 0.0,
            'e2'       : 0.0,
            'center_x' : x_src,
            'center_y' : y_src,
        }
        src_cfg_list = [{
            'init' : src_init,
            'sigma': _SRC_FIT_SIGMA,
            'lower': _SRC_FIT_LOWER,
            'upper': _SRC_FIT_UPPER,
            'fixed': {},
        }]

        _empty = [[], [], [], [], []]
        kwargs_params_fit = {
            'lens_model'        : _build_fit_params(_LENS_FIT_CFG),
            'source_model'      : _build_fit_params(src_cfg_list),
            'lens_light_model'  : _empty,
            'point_source_model': _empty,
        }

        kwargs_model_fit = {
            'lens_model_list'        : lens_model_list,
            'source_light_model_list': source_model_list,
            'lens_light_model_list'  : [],
            'point_source_model_list': [],
        }

        multi_band_list_fit   = [[kwargs_data_fit, kwargs_psf_fit, kwargs_numerics_fit]]
        kwargs_data_joint_fit = {'multi_band_list': multi_band_list_fit, 'multi_band_type': 'single-band'}

        fitting_seq = FittingSequence(
            kwargs_data_joint_fit,
            kwargs_model_fit,
            {'linear_solver': True},
            {'source_marg': False},
            kwargs_params_fit,
        )

        fitting_kwargs_list = [
            ['PSO',  {'sigma_scale'  : CFG_MCMC['sigma_scale_pso'],
                      'n_particles'  : CFG_MCMC['pso_particles'],
                      'n_iterations' : CFG_MCMC['pso_iterations']}],
            ['MCMC', {'n_burn'      : CFG_MCMC['mcmc_burn'],
                      'n_run'       : CFG_MCMC['mcmc_run'],
                      'n_walkers'   : CFG_MCMC['mcmc_walkers'],
                      'sigma_scale' : CFG_MCMC['sigma_scale_mcmc']}],
        ]

        chain_list    = fitting_seq.fit_sequence(fitting_kwargs_list)
        kwargs_result = fitting_seq.best_fit()

        chain_samples = None
        param_names   = []
        fit_scalars   = {}

        try:
            chain_samples = chain_list[-1][1]
            param_names   = list(chain_list[-1][2])
            if chain_samples is not None and len(chain_samples) > 0:
                medians = np.median(chain_samples, axis=0)
                lo      = np.percentile(chain_samples, 16, axis=0)
                hi      = np.percentile(chain_samples, 84, axis=0)
                for name, med, l, h in zip(param_names, medians, lo, hi):
                    fit_scalars[f'mcmc_med_{name}']   = float(med)
                    fit_scalars[f'mcmc_lo16_{name}']  = float(l)
                    fit_scalars[f'mcmc_hi84_{name}']  = float(h)
                    fit_scalars[f'mcmc_sigma_{name}'] = float((h - l) / 2.0)
        except Exception as e:
            print(f"    [MCMC] warning while extracting chains: {e}")

        for j, p in enumerate(kwargs_result.get('kwargs_lens', [])):
            for k, v in p.items():
                fit_scalars[f'fit_lens{j}_{k}'] = float(v)
        for j, p in enumerate(kwargs_result.get('kwargs_source', [])):
            for k, v in p.items():
                fit_scalars[f'fit_src{j}_{k}'] = float(v)

        try:
            from lenstronomy.ImSim.image_model import ImageModel as _IM
            data_fit_cls = ImageData(**kwargs_data_fit)
            psf_fit_cls  = PSF(psf_type='GAUSSIAN', fwhm=fwhm, pixel_size=pixel_scale)
            im_fit = _IM(
                data_fit_cls, psf_fit_cls,
                lens_model_class   = LensModel(lens_model_list),
                source_model_class = LightModel(source_model_list),
                kwargs_numerics    = dict(supersampling_factor=1, supersampling_convolution=False)
            )
            image_model_fit = im_fit.image(
                kwargs_result['kwargs_lens'],
                kwargs_result['kwargs_source']
            )
        except Exception as e:
            print(f"    [MCMC] could not generate image_model_fit: {e}")
            image_model_fit = np.zeros_like(image_observed)

        return kwargs_result, chain_samples, param_names, fit_scalars, image_model_fit


    metadata = {
        'SCRIPT_VERSION': 'LGMCER_1.1.12',
        'LENS_CONFIG'   : LENS_CONFIG,
        'CFG_RUIDO'     : CFG_RUIDO,
        'DETECTAR_ANILLO': DETECTAR_ANILLO,
        'FUENTE_X'      : FUENTE_X,
        'FUENTE_Y'      : FUENTE_Y,
        'LENTE_X'       : LENTE_X,
        'LENTE_Y'       : LENTE_Y,
        'ANIMAR_FUENTE'  : ANIMAR_FUENTE,
        'MODO_ALEATORIO' : MODO_ALEATORIO,
        'N_FRAMES_ALEATORIOS': N_FRAMES_ALEATORIOS if MODO_ALEATORIO else None,
        'SEMILLA_ALEATORIA'  : SEMILLA_ALEATORIA   if MODO_ALEATORIO else None,
        'DIRECCION'     : DIRECCION,
        'LIMITE_X'      : LIMITE_X,
        'LIMITE_Y'      : LIMITE_Y,
        'PASO'          : PASO,
        'numPix'        : numPix,
        'pixel_scale'   : pixel_scale,
        'fwhm'          : fwhm,
        'background_rms': background_rms,
        'exp_time'      : exp_time,
        'source_amp'    : source_amp,
        'source_R'      : source_R,
        'lens_model_list'   : lens_model_list,
        'source_model_list' : source_model_list,
        'kwargs_lens_true'  : [
            {k: float(v) for k, v in kl.items()} for kl in kwargs_lens
        ],
        'MCMC_HABILITADO'      : MCMC_HABILITADO,
        'CFG_MCMC'             : CFG_MCMC,
        'MCMC_SOURCE_DELTAPIX' : _deltaPix_src,
        'MCMC_SOURCE_NPIX'     : MCMC_SOURCE_NPIX,
        'Mpix2coord'           : Mpix2coord.tolist(),
        'ra_at_xy_0'           : float(ra_at_xy_0),
        'dec_at_xy_0'          : float(dec_at_xy_0),
    }
    with open(os.path.join(SAVE_PATH, "metadata.json"), "w") as f:
        json.dump(metadata, f, indent=2)
    print("metadata.json saved.")


    print("Computing critical curves...")
    t0 = time.time()

    theta_x, theta_y = lens_ext.critical_curve_tiling(
        kwargs_lens,
        compute_window = numPix * pixel_scale,
        start_scale    = pixel_scale
    )

    beta_x, beta_y = lens_model_class.ray_shooting(theta_x, theta_y, kwargs_lens)

    r_crit      = np.sqrt(theta_x**2 + theta_y**2)
    r_median    = np.median(r_crit)

    mask_tang   = r_crit >= r_median
    r_crit_tang = float(r_crit[mask_tang].mean()) if mask_tang.sum() > 0 else float('nan')

    mask_rad    = r_crit < r_median
    r_crit_rad  = (float(r_crit[mask_rad].mean())
                   if mask_rad.sum() > 10 and (r_median - r_crit[mask_rad].mean()) > 0.2 * r_median
                   else float('nan'))

    if len(beta_x) > 1:
        caustic_ext_x = float(beta_x.max() - beta_x.min())
        caustic_ext_y = float(beta_y.max() - beta_y.min())
    else:
        caustic_ext_x = 0.01
        caustic_ext_y = 0.01
        print("  [WARNING] Empty caustic — using minimum extent of 0.01 arcsec. "
              "This rho0_en_Rs is probably not useful for the comparison.")

    if theta_E_teorico is None:
        theta_E_teorico = r_crit_tang
        print(f"theta_E_teorico estimated from the critical curve: {theta_E_teorico:.4f} arcsec")

    np.savez_compressed(
        os.path.join(SAVE_PATH, "critical_curves.npz"),
        theta_x       = theta_x,
        theta_y       = theta_y,
        beta_x        = beta_x,
        beta_y        = beta_y,
        r_crit        = r_crit,
        r_crit_tang   = np.array([r_crit_tang]),
        r_crit_rad    = np.array([r_crit_rad]),
        caustic_ext_x = np.array([caustic_ext_x]),
        caustic_ext_y = np.array([caustic_ext_y]),
    )
    print(f"critical_curves.npz saved  ({time.time()-t0:.1f}s)")


    RC_CRIT_RHO0            = float('nan')
    RC_CRIT_ALPHA           = float('nan')
    _residuo_bdm_nfw_actual = float('nan')

    if LENS_CONFIG == "BDM":
        print("  SECTION 9B: computing critical Rc BDM vs NFW...")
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

            _rc_arr = np.logspace(np.log10(RC_MIN_SCAN), np.log10(RC_MAX_SCAN), N_RC_SCAN)

            _bdm_rc = _BDMClass()

            _shear0 = {'gamma1': 0.0, 'gamma2': 0.0}

            def _gen_img_rc(lens_list, kw_lens):
                _lm  = LensModel(lens_list)
                _slm = LightModel(['SERSIC_ELLIPSE'])
                _imm = ImageModel(
                    data_class, psf_class,
                    lens_model_class   = _lm,
                    source_model_class = _slm,
                    kwargs_numerics    = dict(supersampling_factor=1,
                                              supersampling_convolution=False)
                )
                return _imm.image(kw_lens, [{'amp': source_amp, 'R_sersic': source_R,
                                              'n_sersic': 3, 'e1': 0.0, 'e2': 0.0,
                                              'center_x': 0.0, 'center_y': 0.0}])

            def _delta_rc(img_a, img_b):
                pico = np.max(img_b)
                rms  = np.sqrt(np.mean(img_b ** 2))
                diff = np.abs(img_a - img_b)
                dm   = float(np.max(diff) / pico)              if pico > 0 else float('nan')
                dr   = float(np.sqrt(np.mean(diff**2)) / rms)  if rms  > 0 else float('nan')
                return dm, dr

            def _rc_interp(rc_arr, res, umbral):
                for i in range(1, len(res)):
                    if not (np.isnan(res[i]) or np.isnan(res[i - 1])):
                        if res[i] > umbral >= res[i - 1]:
                            t = (umbral - res[i-1]) / (res[i] - res[i-1])
                            return float(10 ** (np.log10(rc_arr[i-1])
                                                + t * (np.log10(rc_arr[i]) - np.log10(rc_arr[i-1]))))
                return None


            _rho0_comp   = _current_rho0
            _rho_s_nfw   = _rho0_comp * 4.0
            _alpha_nfw_A = _rho_s_nfw * _current_Rs * 4.0 * (np.log(0.5) + 1.0)
            print(f"  Case A — rho0_en_Rs={_rho0_comp:.4f}  rho_s_NFW={_rho_s_nfw:.4f}  alpha_NFW={_alpha_nfw_A:.4f} arcsec")

            _img_nfw_A = _gen_img_rc(
                ['NFW', 'SHEAR'],
                [{'Rs': _current_Rs, 'alpha_Rs': _alpha_nfw_A, 'center_x': 0.0, 'center_y': 0.0}, _shear0]
            )

            _rows_A = []
            for _Rc in _rc_arr:
                _rho_c_bdm_A = _rho0_comp * 4.0 * (1.0 + _current_Rs / _Rc)
                _a_bdm = _bdm_rc._alpha_at_R(_current_Rs, Rs=_current_Rs, Rc=_Rc, rho_c=_rho_c_bdm_A)

                _kw_bdm  = [{'Rs': _current_Rs, 'alpha_Rs': _a_bdm, 'r_core': _Rc,
                              'center_x': 0.0, 'center_y': 0.0}, _shear0]
                _img_bdm = _gen_img_rc(['CNFW', 'SHEAR'], _kw_bdm)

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

            _df_A = pd.DataFrame(_rows_A)
            _df_A.to_csv(os.path.join(_RC_PATH, 'caso_A_residuo_vs_rc.csv'), index=False)

            RC_CRIT_RHO0 = _rc_interp(_rc_arr, _df_A['Delta_max'].values, DELTA_UMBRAL_SCAN)
            print(f"  >> Rc* Case A (Delta_max < {DELTA_UMBRAL_SCAN}): {RC_CRIT_RHO0}")


            print(f"  Case B — alpha_Rs={BDM_alpha_Rs:.6f} arcsec  Rs={BDM_Rs} arcsec")

            _img_nfw_B = _gen_img_rc(
                ['NFW', 'SHEAR'],
                [{'Rs': BDM_Rs, 'alpha_Rs': BDM_alpha_Rs, 'center_x': 0.0, 'center_y': 0.0}, _shear0]
            )

            _rows_B = []
            for _Rc in _rc_arr:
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

            _img_bdm_act = _gen_img_rc(
                ['CNFW', 'SHEAR'],
                [{'Rs': BDM_Rs, 'alpha_Rs': BDM_alpha_Rs, 'r_core': BDM_Rc,
                  'center_x': 0.0, 'center_y': 0.0}, _shear0]
            )
            _residuo_bdm_nfw_actual, _ = _delta_rc(_img_bdm_act, _img_nfw_B)
            print(f"  Residual BDM(Rc={BDM_Rc}) vs NFW: {_residuo_bdm_nfw_actual:.6f}")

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

            metadata['rc_critico'] = {
                'Rc_crit_rho0'   : RC_CRIT_RHO0,
                'Rc_crit_alpha'  : RC_CRIT_ALPHA,
                'residuo_actual' : float(_residuo_bdm_nfw_actual),
                'DELTA_UMBRAL'   : DELTA_UMBRAL_SCAN,
                'RC_MIN_SCAN'    : RC_MIN_SCAN,
                'RC_MAX_SCAN'    : RC_MAX_SCAN,
                'N_RC_SCAN'      : N_RC_SCAN,
            }
            with open(os.path.join(SAVE_PATH, "metadata.json"), "w") as _f:
                json.dump(metadata, _f, indent=2)

            print(f"  rc_critico/ saved in {time.time()-_t0_rc:.1f}s")


        if len(_resumen_global) > 1:
            _df_glob = pd.DataFrame(_resumen_global)
            _df_glob.to_csv(os.path.join(SAVE_PATH,'resumen_barrido_completo.csv'), index=False)
            print("  GLOBAL SUMMARY OF ALL COMBINATIONS")
            print(f"  {'Rs':>5}  {'rho0_Rs':>8}  {'rho_s_NFW':>10}  {'alpha_NFW':>10}  {'Rc*_A':>10}  {'Rc*_B':>10}")
            for _r in _resumen_global:
                _a = f"{_r['Rc_crit_A']:.5f}" if _r['Rc_crit_A'] else "   None   "
                _b = f"{_r['Rc_crit_B']:.5f}" if _r['Rc_crit_B'] else "   None   "
                print(f"  {_r['Rs']:>5.1f}  {_r['rho0_en_Rs']:>8.3f}  "
                      f"{_r['rho_s_NFW']:>10.4f}  {_r['alpha_Rs_NFW_A']:>10.4f}  {_a:>10}  {_b:>10}")
            print("  Table saved: resumen_barrido_completo.csv")


    x = FUENTE_X
    y = FUENTE_Y

    image_model = imageModel.image(kwargs_lens, kwargs_source)

    if CFG_RUIDO:
        image_real = (image_model
                      + image_util.add_poisson(image_model, exp_time)
                      + image_util.add_background(image_model, background_rms))
    else:
        image_real = image_model

    lp = compute_lensing_params(x, y)
    category, dmin = classify_caustic(x, y, beta_x, beta_y)

    np.savez_compressed(
        os.path.join(LENSING_PATH, "image_static.npz"),
        image_real  = image_real,
        image_model = image_model,
        fuente_x    = np.array([x]),
        fuente_y    = np.array([y]),
    )

    csv_static = os.path.join(LENSING_PATH, "lensing_static.csv")
    with open(csv_static, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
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


    if ANIMAR_FUENTE:
        DIRECCION = DIRECCION.upper().strip()


        if MODO_ALEATORIO:
            rng = np.random.default_rng(SEMILLA_ALEATORIA)
            x_vals = list(rng.uniform(-LIMITE_X, LIMITE_X, N_FRAMES_ALEATORIOS))
            y_vals = list(rng.uniform(-LIMITE_Y, LIMITE_Y, N_FRAMES_ALEATORIOS))
            print(f"Random mode: {N_FRAMES_ALEATORIOS} positions in "
                  f"[{-LIMITE_X},{LIMITE_X}] x [{-LIMITE_Y},{LIMITE_Y}]")

        else:
            x_vals, y_vals = [], []
            x = FUENTE_X
            y = FUENTE_Y

            angulo_libre = DIRECCION.startswith("ANGULO:")
            if angulo_libre:
                grados  = float(DIRECCION.split(":")[1])
                rad     = np.deg2rad(grados)
                dx_unit = np.cos(rad)
                dy_unit = np.sin(rad)

            eje_x_completo = (DIRECCION == "X")
            eje_y_completo = (DIRECCION == "Y")

            if eje_x_completo:
                x_vals = list(np.arange(-LIMITE_X, LIMITE_X + PASO/2, PASO))
                y_vals = [FUENTE_Y] * len(x_vals)
            elif eje_y_completo:
                y_vals = list(np.arange(-LIMITE_Y, LIMITE_Y + PASO/2, PASO))
                x_vals = [FUENTE_X] * len(y_vals)
            else:
                while True:
                    x_vals.append(round(x, 6))
                    y_vals.append(round(y, 6))

                    if   DIRECCION == "X+":   x += PASO
                    elif DIRECCION == "X-":   x -= PASO
                    elif DIRECCION == "Y+":   y += PASO
                    elif DIRECCION == "Y-":   y -= PASO
                    elif DIRECCION == "X+Y+": x += PASO; y += PASO
                    elif DIRECCION == "X+Y-": x += PASO; y -= PASO
                    elif DIRECCION == "X-Y+": x -= PASO; y += PASO
                    elif DIRECCION == "X-Y-": x -= PASO; y -= PASO
                    elif angulo_libre:
                        x += PASO * dx_unit
                        y += PASO * dy_unit
                    else:
                        print(f"DIRECCION='{DIRECCION}' not recognized. "
                              f"Options: X+ X- Y+ Y- X+Y+ X+Y- X-Y+ X-Y- X Y ANGULO:<degrees>")
                        break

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
                        if abs(x) > LIMITE_X or abs(y) > LIMITE_Y: fuera = True
                    if fuera:
                        break

        n_frames = len(x_vals)
        print(f"Total frames: {n_frames}")

        tabla_lensing = []
        tabla_mcmc    = []

        for i, (x, y) in enumerate(zip(x_vals, y_vals)):
            t_frame = time.time()

            kwargs_source[0]['center_x'] = x
            kwargs_source[0]['center_y'] = y

            image_model = imageModel.image(kwargs_lens, kwargs_source)
            if CFG_RUIDO:
                image_real = (image_model
                              + image_util.add_poisson(image_model, exp_time)
                              + image_util.add_background(image_model, background_rms))
            else:
                image_real = image_model

            lp = compute_lensing_params(x, y)
            category, dmin = classify_caustic(x, y, beta_x, beta_y)

            if DETECTAR_ANILLO:
                ring_info = detect_einstein_ring(image_real, pixel_scale)
                tE_obs    = ring_info.get('theta_E_obs', float('nan'))
                error_tE  = (abs(tE_obs - theta_E_teorico)
                             if not np.isnan(tE_obs) else float('nan'))
            else:
                ring_info = {}
                error_tE  = float('nan')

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
                'rho0_fijado'       : kwargs_lens[0].get('alpha_Rs', float('nan')),
                'rho0_calculado'    : _perfil_rho0,
                'BDM_Rc'            : kwargs_lens[0].get('r_core', float('nan')),
                'BDM_Rs'            : kwargs_lens[0].get('Rs',     float('nan')),
                'residuo_bdm_nfw'   : _residuo_bdm_nfw_actual,
                'Rc_critico_rho0'   : RC_CRIT_RHO0  if RC_CRIT_RHO0  is not None else float('nan'),
                'Rc_critico_alpha'  : RC_CRIT_ALPHA if RC_CRIT_ALPHA is not None else float('nan'),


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
                'perfil_azimuthal'  : str(ring_info.get('perfil_azimuthal', [0.0]*72)),
            }
            tabla_lensing.append(row_lens)

            frame_lensing_path = os.path.join(LENSING_PATH, f"frame_{i:04d}.npz")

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

            if MCMC_HABILITADO:
                print(f"  [frame {i+1:04d}/{n_frames}] MCMC  source=({x:.3f},{y:.3f})  {category}")
                kr, cs, pn, fs, im_fit = run_mcmc_frame(image_real, x, y)

                save_dict = {
                    'image_real'     : image_real,
                    'image_model_fit': im_fit,
                    'fuente_x'       : np.array([x]),
                    'fuente_y'       : np.array([y]),
                    'chain_samples'  : cs if cs is not None else np.array([]),
                    'param_names'    : np.array(pn, dtype=object),
                }
                for k, v in fs.items():
                    if isinstance(v, (int, float, np.floating, np.integer)):
                        save_dict[k] = np.array([v])

                np.savez_compressed(
                    os.path.join(MCMC_PATH, f"frame_{i:04d}.npz"),
                    **save_dict
                )

                row_mcmc = {'frame': i, 'fuente_x': x, 'fuente_y': y,
                            'categoria': category, **fs}
                tabla_mcmc.append(row_mcmc)
            else:
                print(f"  [frame {i+1:04d}/{n_frames}] lensing  source=({x:.3f},{y:.3f})  {category}")

            print(f"    -> frame {i:04d} completed in {time.time()-t_frame:.1f}s")

        df_lens = pd.DataFrame(tabla_lensing)
        df_lens.to_csv(os.path.join(LENSING_PATH, "lensing_animation.csv"), index=False)
        print(f"lensing_animation.csv saved  ({n_frames} frames)")

        if MCMC_HABILITADO and tabla_mcmc:
            df_mcmc = pd.DataFrame(tabla_mcmc)

            cols_base = ['frame', 'fuente_x', 'fuente_y', 'categoria']
            cols_fit  = [c for c in df_mcmc.columns if c.startswith('fit_')]
            cols_med  = [c for c in df_mcmc.columns if c.startswith('mcmc_med_')]
            cols_sig  = [c for c in df_mcmc.columns if c.startswith('mcmc_sigma_')]
            cols_lo   = [c for c in df_mcmc.columns if c.startswith('mcmc_lo16_')]
            cols_hi   = [c for c in df_mcmc.columns if c.startswith('mcmc_hi84_')]
            ordered   = cols_base + cols_fit + cols_med + cols_sig + cols_lo + cols_hi
            df_mcmc   = df_mcmc.reindex(
                columns=ordered + [c for c in df_mcmc.columns if c not in ordered]
            )
            df_mcmc.to_csv(os.path.join(MCMC_PATH, "mcmc_summary.csv"), index=False)
            print(f"mcmc_summary.csv saved  ({len(tabla_mcmc)} frames)")


print("  COMPUTATION FINISHED")
print(f"  {len(_combos_main)} folder(s) generated in: {_SAVE_PATH_BASE}")
for _rs, _rho in _combos_main:
    print(f"    Rs{_rs}_rho0en_Rs{_rho:.3f}/")
