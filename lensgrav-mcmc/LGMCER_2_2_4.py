import time
import numpy as np
import pandas as pd
from pathlib import Path
from astropy.io import fits

from lenstronomy.Util import util
from lenstronomy.Data.imaging_data import ImageData
from lenstronomy.Data.psf import PSF
from lenstronomy.LightModel.light_model import LightModel
from lenstronomy.LensModel.lens_model import LensModel
from lenstronomy.LensModel.lens_model_extensions import LensModelExtensions
from lenstronomy.ImSim.image_model import ImageModel
from lenstronomy.Workflow.fitting_sequence import FittingSequence


FITS_DIR   = Path("fits")

N_SISTEMAS   = None
BANDS_TO_RUN = ["g", "r", "i", "z", "y"]
ALL_BANDS    = ["g", "r", "i", "z", "y"]
SAVE_ROOT    = Path("Resultados_lentes_real_1.0")
LENS_CONFIG  = "EPL"

DETECTAR_ANILLO = True
MCMC_HABILITADO = True

CFG_MCMC = {
    'pso_particles'   : 100,
    'pso_iterations'  : 100,
    'mcmc_walkers'    : 64,
    'mcmc_burn'       : 50,
    'mcmc_run'        : 200,
    'sigma_scale_pso' : 1.0,
    'sigma_scale_mcmc': 0.05,
}

SUPERSAMPLING = 3


if not FITS_DIR.exists():
    raise FileNotFoundError(f"No se encontró: {FITS_DIR}")

fits_files = sorted(FITS_DIR.glob("*.fits"))
if not fits_files:
    raise FileNotFoundError(f"No hay .fits en {FITS_DIR}")
if N_SISTEMAS is not None:
    fits_files = fits_files[:N_SISTEMAS]

print("  SLSIM_MCMC_B  (ciego + comparación completa)")
print(f"  Sistemas : {len(fits_files)}")
print(f"  Bandas   : {BANDS_TO_RUN}")
print(f"  MCMC     : {'Sí' if MCMC_HABILITADO else 'No'}")
print(f"  Super    : {SUPERSAMPLING}x")

SAVE_ROOT.mkdir(exist_ok=True)


def _get_band_image(cube, band):
    img = cube[ALL_BANDS.index(band)].astype(np.float64)
    return np.nan_to_num(img, nan=0.0, posinf=0.0, neginf=0.0)


def _estimate_background(image, numPix):
    margin = max(int(0.08 * numPix), 3)
    borde  = np.concatenate([
        image[:margin,:].ravel(), image[-margin:,:].ravel(),
        image[:,:margin].ravel(), image[:,-margin:].ravel()])
    raw = float(np.std(borde))
    return max(raw, image.max() * 5e-4, 1e-6)


def _taubin_circle_fit(x, y, w=None):
    x=np.asarray(x,dtype=float); y=np.asarray(y,dtype=float); n=len(x)
    if n<3: return float('nan'),float('nan'),float('nan'),float('nan')
    if w is None: w=np.ones(n)
    w=np.asarray(w,dtype=float)/np.sum(w)
    mx=float(np.sum(w*x)); my=float(np.sum(w*y)); u=x-mx; v=y-my
    Suu=float(np.sum(w*u**2)); Svv=float(np.sum(w*v**2)); Suv=float(np.sum(w*u*v))
    Suuu=float(np.sum(w*u**3)); Svvv=float(np.sum(w*v**3))
    Suvv=float(np.sum(w*u*v**2)); Svuu=float(np.sum(w*v*u**2))
    A=np.array([[Suu,Suv],[Suv,Svv]]); b=np.array([0.5*(Suuu+Suvv),0.5*(Svvv+Svuu)])
    try: uc,vc=np.linalg.solve(A,b)
    except: return float('nan'),float('nan'),float('nan'),float('nan')
    cx=uc+mx; cy=vc+my; r=float(np.sqrt(uc**2+vc**2+Suu+Svv))
    resid=float(np.sqrt(np.mean(w*(np.sqrt((x-cx)**2+(y-cy)**2)-r)**2)))
    return cx,cy,r,resid


def _fitzgibbon_ellipse_fit(x, y, w=None):
    x=np.asarray(x,dtype=float); y=np.asarray(y,dtype=float); n=len(x)
    if n<5: return None
    if w is None: w=np.ones(n)
    W=np.diag(np.asarray(w,dtype=float)/np.sum(w)*n)
    D=np.column_stack([x**2,x*y,y**2,x,y,np.ones(n)]); S=D.T@W@D
    C=np.zeros((6,6)); C[0,2]=2.0; C[2,0]=2.0; C[1,1]=-1.0
    try: eigvals,eigvecs=np.linalg.eig(np.linalg.inv(S)@C)
    except: return None
    eigvals=np.real(eigvals); eigvecs=np.real(eigvecs); mask=eigvals>1e-10
    if not mask.any(): return None
    a_vec=eigvecs[:,np.where(mask)[0][np.argmin(eigvals[mask])]]
    a,b,c,d,e,f=a_vec; denom=b**2-4*a*c
    if abs(denom)<1e-14 or denom>=0: return None
    cx_e=(2*c*d-b*e)/denom; cy_e=(2*a*e-b*d)/denom
    num=2*(a*e**2+c*d**2-b*d*e+denom*f); fac1=np.sqrt((a-c)**2+b**2)
    ap=-np.sqrt(num*(a+c+fac1))/denom; bp_=-np.sqrt(num*(a+c-fac1))/denom
    if np.isnan(ap) or np.isnan(bp_) or ap<=0 or bp_<=0: return None
    sma=max(ap,bp_); smb=min(ap,bp_)
    theta_e=0.0 if abs(b)<1e-14 and a<c else(np.pi/2 if abs(b)<1e-14 else 0.5*np.arctan2(b,a-c))
    ecc=float(np.sqrt(max(1.0-(smb/sma)**2,0.0)))
    r_ell=np.sqrt(((x-cx_e)*np.cos(theta_e)+(y-cy_e)*np.sin(theta_e))**2/sma**2
                 +(-(x-cx_e)*np.sin(theta_e)+(y-cy_e)*np.cos(theta_e))**2/smb**2)
    return {"cx":float(cx_e),"cy":float(cy_e),"sma":float(sma),"smb":float(smb),
            "theta":float(theta_e),"ecc":ecc,"resid":float(np.sqrt(np.mean((r_ell-1.0)**2))*sma)}


def detect_einstein_ring(image, pixel_scale, fwhm, threshold_sigma=3.0):
    ny,nx=image.shape; _nan=float("nan")
    cx0,cy0=nx/2.0,ny/2.0
    x_arr=(np.arange(nx)-cx0)*pixel_scale; y_arr=(np.arange(ny)-cy0)*pixel_scale
    xx,yy=np.meshgrid(x_arr,y_arr); rr=np.sqrt(xx**2+yy**2); phi=np.arctan2(yy,xx)
    margin=max(int(0.08*min(ny,nx)),3)
    borde=np.concatenate([image[:margin,:].ravel(),image[-margin:,:].ravel(),
                           image[:,:margin].ravel(),image[:,-margin:].ravel()])
    rms_borde=max(float(np.std(borde)),1e-12)
    npix_brill=int((image>threshold_sigma*rms_borde).sum())
    r_excluir=max(3.0*pixel_scale, 2.0*fwhm)
    r_max_img=(min(nx,ny)/2.0*0.82)*pixel_scale
    img_pos=np.clip(image,0.0,None)
    _false={"es_anillo":False,"theta_E_obs":_nan,"shape_fit":"none",
            "sma_fit":_nan,"smb_fit":_nan,"theta_fit":0.0,"excentricidad":0.0,
            "residuo_fit":_nan,"n_blobs":0,"anillo_cx_est":0.0,"anillo_cy_est":0.0,
            "snr_anillo":0.0,"contraste_anillo":0.0,"circularidad":0.0,
            "anchura_pico":_nan,"npix_brillantes":npix_brill,"ridge_coverage":0.0,
            "ridge_x":np.array([]),"ridge_y":np.array([])}
    n_rbins=120; r_edges=np.linspace(0.0,r_max_img,n_rbins+1)
    r_cents=0.5*(r_edges[:-1]+r_edges[1:]); profile_I=np.zeros(n_rbins)
    for k in range(n_rbins):
        mk=(rr>=r_edges[k])&(rr<r_edges[k+1])
        if mk.sum()>0: profile_I[k]=float(np.mean(img_pos[mk]))
    snr_I=profile_I/rms_borde; i_exc=int(np.searchsorted(r_cents,r_excluir))
    i_max=int(0.85*n_rbins)
    if i_exc>=i_max: return _false
    snr_an=snr_I[i_exc:i_max]; r_an=r_cents[i_exc:i_max]
    if len(snr_an)<3: return _false
    _soft=max(1.5,threshold_sigma*0.5)
    if snr_an.max()<_soft: return _false
    picos=[]
    for k in range(1,len(snr_an)-1):
        if snr_an[k]>snr_an[k-1] and snr_an[k]>snr_an[k+1] and snr_an[k]>=_soft:
            picos.append((k,float(snr_an[k]),float(r_an[k])))
    if not picos:
        k_max=int(np.argmax(snr_an))
        if snr_an[k_max]>=_soft: picos=[(k_max,float(snr_an[k_max]),float(r_an[k_max]))]
        else: return _false
    picos.sort(key=lambda t:-t[1])
    k_pk,snr_ring,theta_E_obs=picos[0]; i_pk=i_exc+k_pk; peak_I=float(profile_I[i_pk])
    centro_I=float(np.mean(img_pos[rr<=r_excluir])) if (rr<=r_excluir).any() else rms_borde
    contraste=peak_I/max(centro_I,rms_borde,1e-12)
    half_I=0.5*peak_I; l_I,r_I=i_pk,i_pk
    for j in range(i_pk,max(i_exc-1,0),-1):
        if profile_I[j]<half_I: l_I=j; break
    for j in range(i_pk,min(i_max+1,n_rbins)):
        if profile_I[j]<half_I: r_I=j; break
    anchura=float(r_cents[r_I]-r_cents[l_I])
    n_sec=72; sec_w=2.0*np.pi/n_sec; umbral=_soft*rms_borde
    region=(rr>r_excluir)&(rr<r_max_img)
    ridge_x=[]; ridge_y=[]; ridge_w=[]
    for k in range(n_sec):
        phi0=-np.pi+k*sec_w; phi1=phi0+sec_w
        sm=region&(phi>=phi0)&(phi<phi1)
        if not sm.any(): continue
        fl=img_pos[sm]; im=int(np.argmax(fl)); fm=float(fl[im])
        if fm<umbral: continue
        xc=float(xx[sm][im]); yc=float(yy[sm][im])
        rc=float(np.sqrt(xc**2+yc**2))
        if rc<r_excluir or rc>r_max_img: continue
        ridge_x.append(xc); ridge_y.append(yc); ridge_w.append(fm)
    n_ridge=len(ridge_x); ridge_cov=n_ridge/n_sec
    cx_fit=0.0; cy_fit=0.0; sma_fit=float(theta_E_obs); smb_fit=float(theta_E_obs)
    theta_fit=0.0; ecc_fit=0.0; resid_fit=_nan; shape_fit="circle"
    if n_ridge>=3:
        rx=np.array(ridge_x); ry=np.array(ridge_y); rw=np.array(ridge_w)
        cx_c,cy_c,r_c,resid_c=_taubin_circle_fit(rx,ry,w=rw)
        if not np.isnan(r_c) and r_excluir<r_c<r_max_img*1.1:
            cx_fit=float(cx_c); cy_fit=float(cy_c); sma_fit=float(r_c)
            smb_fit=float(r_c); resid_fit=float(resid_c); theta_E_obs=float(r_c)
        if n_ridge>=5:
            ell=_fitzgibbon_ellipse_fit(rx,ry,w=rw)
            if(ell is not None and ell["sma"]>r_excluir and ell["sma"]<r_max_img*1.2
               and ell["ecc"]<0.95 and ell["smb"]>r_excluir*0.3):
                if ell["resid"]<0.99*(resid_c if not np.isnan(resid_c) else 999.0):
                    cx_fit=float(ell["cx"]); cy_fit=float(ell["cy"])
                    sma_fit=float(ell["sma"]); smb_fit=float(ell["smb"])
                    theta_fit=float(ell["theta"]); ecc_fit=float(ell["ecc"])
                    resid_fit=float(ell["resid"]); shape_fit="ellipse"
                    theta_E_obs=float(np.sqrt(max(sma_fit*smb_fit,0.0)))
    anillo_cx=float(np.mean(ridge_x)) if ridge_x else 0.0
    anillo_cy=float(np.mean(ridge_y)) if ridge_y else 0.0
    es_anillo=(snr_ring>=threshold_sigma and theta_E_obs>max(r_excluir,3.0*fwhm) and ridge_cov>=0.15)
    return {"es_anillo":es_anillo,"theta_E_obs":float(theta_E_obs),
            "shape_fit":shape_fit,"sma_fit":float(sma_fit),"smb_fit":float(smb_fit),
            "theta_fit":float(theta_fit),"excentricidad":float(ecc_fit),
            "residuo_fit":resid_fit,"n_blobs":n_ridge,
            "anillo_cx_est":anillo_cx,"anillo_cy_est":anillo_cy,
            "snr_anillo":float(snr_ring),"contraste_anillo":float(contraste),
            "circularidad":float(ridge_cov),"anchura_pico":float(anchura),
            "npix_brillantes":npix_brill,"ridge_coverage":float(ridge_cov),
            "ridge_x":np.array(ridge_x),"ridge_y":np.array(ridge_y)}


def _build_fit_params(cfg_list):
    inits,sigmas,fixeds,lowers,uppers=[],[],[],[],[]
    for c in cfg_list:
        inits.append(c['init']); sigmas.append(c['sigma'])
        fixeds.append(c.get('fixed',{})); lowers.append(c['lower']); uppers.append(c['upper'])
    return [inits,sigmas,fixeds,lowers,uppers]


def _extract_sigma(scalars, param_name):
    for key in [f'sigma_{param_name}', f'mcmc_sigma_{param_name}']:
        if key in scalars and not np.isnan(scalars[key]):
            return scalars[key]
    for key, val in scalars.items():
        if 'sigma' in key and param_name in key and not np.isnan(float(val)):
            return float(val)
    return float('nan')


def _estimate_gamma_from_image(image, pixel_scale):
    ny, nx = image.shape
    cx0, cy0 = nx/2.0, ny/2.0
    x_arr = (np.arange(nx)-cx0)*pixel_scale
    y_arr = (np.arange(ny)-cy0)*pixel_scale
    xx, yy = np.meshgrid(x_arr, y_arr)
    rr = np.sqrt(xx**2+yy**2)
    img_pos = np.clip(image, 0.0, None)

    n_rbins = 60
    r_max = (min(nx,ny)/2.0*0.7)*pixel_scale
    r_edges = np.linspace(pixel_scale*2, r_max, n_rbins+1)
    r_cents = 0.5*(r_edges[:-1]+r_edges[1:])
    profile = np.zeros(n_rbins)
    for k in range(n_rbins):
        mk = (rr>=r_edges[k])&(rr<r_edges[k+1])
        if mk.sum()>0: profile[k] = float(np.mean(img_pos[mk]))

    mask = profile > 0
    if mask.sum() < 5:
        return 2.0
    try:
        log_r = np.log(r_cents[mask])
        log_I = np.log(profile[mask])
        coeffs = np.polyfit(log_r, log_I, 1)
        gamma_est = -float(coeffs[0])
        return float(np.clip(gamma_est, 1.5, 2.5))
    except Exception:
        return 2.0


def _is_solution_physical(kr):
    try:
        kl = kr.get('kwargs_lens', [{}])
        e1  = abs(float(kl[0].get('e1',  0.0)))
        e2  = abs(float(kl[0].get('e2',  0.0)))
        gam = float(kl[0].get('gamma', 2.0))
        tE  = float(kl[0].get('theta_E', 1.0))
        if e1 > 0.4 or e2 > 0.4:   return False
        if gam < 1.3 or gam > 2.7:  return False
        if tE <= 0.05:               return False
        return True
    except Exception:
        return False


def run_mcmc(image_obs, bg_rms, theta_E_init, src_amp,
             numPix, pixel_scale, fwhm, ra_at_xy_0, dec_at_xy_0, Mpix2coord):
    _nan=float('nan'); exp_time=1.0; source_R=0.1
    N_RETRY    = 3
    N_STARTS   = 3

    gamma_est = _estimate_gamma_from_image(image_obs, pixel_scale)
    print(f"    γ estimado desde imagen: {gamma_est:.3f}")

    _tE_lo = max(theta_E_init*0.5, 0.1)
    _tE_hi = min(theta_E_init*2.0, 5.0)

    kw_data = {'background_rms':bg_rms,'exposure_time':exp_time,
               'ra_at_xy_0':ra_at_xy_0,'dec_at_xy_0':dec_at_xy_0,
               'transform_pix2angle':Mpix2coord,'image_data':image_obs}
    kw_psf  = {'psf_type':'GAUSSIAN','fwhm':fwhm,'pixel_size':pixel_scale}
    kw_num  = {'supersampling_factor':SUPERSAMPLING,'supersampling_convolution':False}
    kw_model= {'lens_model_list':['EPL','SHEAR'],
               'source_light_model_list':['SERSIC_ELLIPSE'],
               'lens_light_model_list':[],'point_source_model_list':[]}
    kw_joint= {'multi_band_list':[[kw_data,kw_psf,kw_num]],'multi_band_type':'single-band'}
    _empty  = [[],[],[],[],[]]

    rng = np.random.default_rng(seed=42)

    best_kr    = None
    best_logL  = -np.inf
    best_physical = False

    for attempt in range(N_RETRY):
        for start_i in range(N_STARTS):
            _e1_init  = float(rng.uniform(-0.15, 0.15))
            _e2_init  = float(rng.uniform(-0.15, 0.15))
            _g1_init  = float(rng.uniform(-0.05, 0.05))
            _g2_init  = float(rng.uniform(-0.05, 0.05))
            _gam_init = float(np.clip(gamma_est + rng.uniform(-0.2, 0.2), 1.5, 2.5))

            _LENS_CFG = [
                {'init' :{'theta_E':theta_E_init,'gamma':_gam_init,
                          'e1':_e1_init,'e2':_e2_init,'center_x':0.0,'center_y':0.0},
                 'sigma':{'theta_E':0.4,'gamma':0.3,'e1':0.15,'e2':0.15,
                          'center_x':0.1,'center_y':0.1},
                 'lower':{'theta_E':_tE_lo,'gamma':1.2,'e1':-0.5,'e2':-0.5,
                          'center_x':-0.5,'center_y':-0.5},
                 'upper':{'theta_E':_tE_hi,'gamma':2.8,'e1':0.5,'e2':0.5,
                          'center_x':0.5,'center_y':0.5},
                 'fixed':{}},
                {'init' :{'gamma1':_g1_init,'gamma2':_g2_init},
                 'sigma':{'gamma1':0.05,'gamma2':0.05},
                 'lower':{'gamma1':-0.3,'gamma2':-0.3},
                 'upper':{'gamma1':0.3,'gamma2':0.3},
                 'fixed':{'ra_0':0,'dec_0':0}},
            ]
            _SRC_CFG = [{'init':{'amp':src_amp,'R_sersic':source_R,'n_sersic':3,
                                 'e1':0.0,'e2':0.0,'center_x':0.0,'center_y':0.0},
                         'sigma':{'amp':src_amp*0.5,'R_sersic':source_R*3,'n_sersic':1.5,
                                  'e1':0.15,'e2':0.15,'center_x':0.5,'center_y':0.5},
                         'lower':{'amp':1e-5,'R_sersic':0.001,'n_sersic':0.5,
                                  'e1':-0.5,'e2':-0.5,'center_x':-2.0,'center_y':-2.0},
                         'upper':{'amp':src_amp*20,'R_sersic':max(source_R*30,1.0),
                                  'n_sersic':8.0,'e1':0.5,'e2':0.5,
                                  'center_x':2.0,'center_y':2.0},
                         'fixed':{}}]

            kw_params = {'lens_model'        :_build_fit_params(_LENS_CFG),
                         'source_model'      :_build_fit_params(_SRC_CFG),
                         'lens_light_model'  :_empty,
                         'point_source_model':_empty}
            try:
                fseq = FittingSequence(kw_joint, kw_model,
                                       {'linear_solver':True},
                                       {'source_marg':False}, kw_params)
                _ = fseq.fit_sequence([
                    ['PSO', {'sigma_scale' : CFG_MCMC['sigma_scale_pso'],
                             'n_particles' : CFG_MCMC['pso_particles'],
                             'n_iterations': CFG_MCMC['pso_iterations']}],
                ])
                kr_candidate = fseq.best_fit()
                logL = float(fseq.fit_sequence([['PSO',{'sigma_scale':0.01,
                    'n_particles':2,'n_iterations':1}]])[0][0])
            except Exception as _e:
                print(f"    PSO start {start_i+1} falló: {_e}")
                continue

            is_phys = _is_solution_physical(kr_candidate)
            print(f"    PSO start {start_i+1}/attempt {attempt+1}: "
                  f"θE={kr_candidate['kwargs_lens'][0].get('theta_E',0):.3f} "
                  f"γ={kr_candidate['kwargs_lens'][0].get('gamma',0):.3f} "
                  f"e1={kr_candidate['kwargs_lens'][0].get('e1',0):.3f} "
                  f"físico={is_phys}")

            if is_phys and logL > best_logL:
                best_kr    = kr_candidate
                best_logL  = logL
                best_physical = True
            elif best_kr is None:
                best_kr = kr_candidate

        if best_physical:
            break
        print(f"    Intento {attempt+1}: ninguna solución física, reintentando...")

    if best_kr is None:
        print("    [ERROR] PSO no convergió en ningún intento")
        return {}, None, [], {}, np.zeros_like(image_obs), {}, None

    kr = best_kr
    print(f"    Mejor PSO: θE={kr['kwargs_lens'][0].get('theta_E',0):.4f} "
          f"γ={kr['kwargs_lens'][0].get('gamma',0):.4f} físico={best_physical}")

    _kl_best = kr['kwargs_lens']
    _ks_best = kr['kwargs_source']

    _LENS_CFG_MCMC = [
        {'init' :{'theta_E':_kl_best[0].get('theta_E',theta_E_init),
                  'gamma'  :_kl_best[0].get('gamma',  gamma_est),
                  'e1'     :_kl_best[0].get('e1',     0.0),
                  'e2'     :_kl_best[0].get('e2',     0.0),
                  'center_x':_kl_best[0].get('center_x',0.0),
                  'center_y':_kl_best[0].get('center_y',0.0)},
         'sigma':{'theta_E':0.1,'gamma':0.15,'e1':0.05,'e2':0.05,
                  'center_x':0.05,'center_y':0.05},
         'lower':{'theta_E':_tE_lo,'gamma':1.2,'e1':-0.5,'e2':-0.5,
                  'center_x':-0.5,'center_y':-0.5},
         'upper':{'theta_E':_tE_hi,'gamma':2.8,'e1':0.5,'e2':0.5,
                  'center_x':0.5,'center_y':0.5},
         'fixed':{}},
        {'init' :{'gamma1':_kl_best[1].get('gamma1',0.0),
                  'gamma2':_kl_best[1].get('gamma2',0.0)},
         'sigma':{'gamma1':0.03,'gamma2':0.03},
         'lower':{'gamma1':-0.3,'gamma2':-0.3},
         'upper':{'gamma1':0.3,'gamma2':0.3},
         'fixed':{'ra_0':0,'dec_0':0}},
    ]
    _SRC_CFG_MCMC = [{'init':{
                          'amp'     :_ks_best[0].get('amp',      src_amp),
                          'R_sersic':_ks_best[0].get('R_sersic', source_R),
                          'n_sersic':_ks_best[0].get('n_sersic', 3.0),
                          'e1'      :_ks_best[0].get('e1',       0.0),
                          'e2'      :_ks_best[0].get('e2',       0.0),
                          'center_x':_ks_best[0].get('center_x', 0.0),
                          'center_y':_ks_best[0].get('center_y', 0.0)},
                      'sigma':{'amp':src_amp*0.3,'R_sersic':source_R*2,'n_sersic':1.0,
                               'e1':0.08,'e2':0.08,'center_x':0.3,'center_y':0.3},
                      'lower':{'amp':1e-5,'R_sersic':0.001,'n_sersic':0.5,
                               'e1':-0.5,'e2':-0.5,'center_x':-2.0,'center_y':-2.0},
                      'upper':{'amp':src_amp*20,'R_sersic':max(source_R*30,1.0),
                               'n_sersic':8.0,'e1':0.5,'e2':0.5,
                               'center_x':2.0,'center_y':2.0},
                      'fixed':{}}]

    kw_params_mcmc = {'lens_model'        :_build_fit_params(_LENS_CFG_MCMC),
                      'source_model'      :_build_fit_params(_SRC_CFG_MCMC),
                      'lens_light_model'  :_empty,
                      'point_source_model':_empty}
    try:
        fseq_mc = FittingSequence(kw_joint, kw_model,
                                  {'linear_solver':True},
                                  {'source_marg':False}, kw_params_mcmc)
        chain_list = fseq_mc.fit_sequence([
            ['MCMC', {'n_burn'    : CFG_MCMC['mcmc_burn'],
                      'n_run'     : CFG_MCMC['mcmc_run'],
                      'n_walkers' : CFG_MCMC['mcmc_walkers'],
                      'sigma_scale': CFG_MCMC['sigma_scale_mcmc']}],
        ])
        kr = fseq_mc.best_fit()
    except Exception as e:
        print(f"    [MCMC] falló: {e}. Usando mejor PSO.")
        chain_list = []

    scalars={}; cs=None; pn=[]
    for entry in reversed(chain_list):
        try:
            _cs=entry[1]; _pn=list(entry[2])
            if _cs is not None and hasattr(_cs,'shape') and _cs.shape[0]>0:
                cs=_cs; pn=_pn; break
        except Exception: continue

    if cs is not None and len(cs)>0:
        try:
            med=np.median(cs,axis=0); lo=np.percentile(cs,16,axis=0)
            hi=np.percentile(cs,84,axis=0)
            for name,m,l,h in zip(pn,med,lo,hi):
                scalars[f'med_{name}']=float(m); scalars[f'lo_{name}']=float(l)
                scalars[f'hi_{name}']=float(h); scalars[f'sigma_{name}']=float((h-l)/2.0)
            print(f"    Cadenas: {len(cs)} pasos, {len(pn)} params")
        except Exception as e: print(f"    cadenas: {e}")

    for j,p in enumerate(kr.get('kwargs_lens',[])):
        for k,v in p.items(): scalars[f'lens{j}_{k}']=float(v)
    for j,p in enumerate(kr.get('kwargs_source',[])):
        for k,v in p.items(): scalars[f'src{j}_{k}']=float(v)

    try:
        im_fit=ImageModel(ImageData(**kw_data),
                          PSF(psf_type='GAUSSIAN',fwhm=fwhm,pixel_size=pixel_scale),
                          lens_model_class=LensModel(['EPL','SHEAR']),
                          source_model_class=LightModel(['SERSIC_ELLIPSE']),
                          kwargs_numerics=kw_num
                          ).image(kr['kwargs_lens'],kr['kwargs_source'])
    except Exception as e:
        print(f"    im_fit falló: {e}"); im_fit=np.zeros_like(image_obs)

    cc_data=None
    try:
        lm_fit=LensModel(['EPL','SHEAR']); lm_ext=LensModelExtensions(lm_fit)
        tx,ty=lm_ext.critical_curve_tiling(kr['kwargs_lens'],
                                            compute_window=numPix*pixel_scale,
                                            start_scale=pixel_scale)
        bx,by=lm_fit.ray_shooting(tx,ty,kr['kwargs_lens'])
        cc_data={'theta_x':tx,'theta_y':ty,'beta_x':bx,'beta_y':by}
    except Exception as e: print(f"    critical_curve falló: {e}")

    return scalars, cs, pn, im_fit, kr, cc_data


def _delta(fitted, true_val):
    try:
        f=float(fitted); t=float(true_val)
        if np.isnan(f) or np.isnan(t): return float('nan'), float('nan')
        d=abs(f-t); r=d/abs(t) if abs(t)>1e-10 else float('nan')
        return d, r
    except: return float('nan'), float('nan')


all_rows=[]; _nan=float('nan')

for sys_idx, fits_path in enumerate(fits_files):
    sys_id=fits_path.stem
    print(f"  Sistema {sys_idx+1}/{len(fits_files)}: {sys_id}")

    with fits.open(fits_path, memmap=False) as hdul:
        cube   = np.asarray(hdul['FULL_OBS'].data, dtype=np.float32)
        header = hdul[0].header.copy()

    numPix=int(cube.shape[1]); pixel_scale=0.1; fwhm=pixel_scale*0.5
    _,_,ra0,dec0,_,_,M2c,_=util.make_grid_with_coordtransform(
        numPix=numPix,deltapix=pixel_scale,center_ra=0,center_dec=0)

    sys_dir  = SAVE_ROOT/f"sistema_{sys_idx:03d}_{sys_id}"
    tab_dir  = sys_dir/"tablas"; img_dir=sys_dir/"imagenes"
    chain_dir= sys_dir/"cadenas_mcmc"
    for d in [tab_dir,img_dir,chain_dir]: d.mkdir(parents=True,exist_ok=True)

    band_rows=[]

    for band in BANDS_TO_RUN:
        print(f"\n  Banda {band.upper()}")
        t_band=time.time()

        img=_get_band_image(cube,band)
        bg =_estimate_background(img,numPix)
        amp=max(float(np.percentile(img[img>0],99))*0.3,1e-4)

        np.save(img_dir/f"imagen_banda_{band}.npy",img)

        ring=detect_einstein_ring(img,pixel_scale,fwhm) if DETECTAR_ANILLO else {}
        tE_obs=ring.get('theta_E_obs',_nan); es_anillo=ring.get('es_anillo',False)
        theta_E_init=tE_obs if(not np.isnan(tE_obs) and 0.2<tE_obs<5.0) else 1.0
        print(f"    theta_E_obs={tE_obs:.4f}  es_anillo={es_anillo}")

        scalars={}; cs=None; pn=[]; im_fit=None; kr={}; cc_data=None
        tE_fit=e1_fit=e2_fit=gamma_fit=g1_fit=g2_fit=sx_fit=sy_fit=_nan
        sig_tE=sig_e1=sig_e2=sig_g=_nan

        if MCMC_HABILITADO:
            print(f"    Corriendo PSO + MCMC ({CFG_MCMC['pso_particles']} part, "
                  f"{CFG_MCMC['mcmc_walkers']} walkers, {CFG_MCMC['mcmc_run']} pasos)...")
            t0=time.time()
            scalars,cs,pn,im_fit,kr,cc_data=run_mcmc(
                img,bg,theta_E_init,amp,numPix,pixel_scale,fwhm,ra0,dec0,M2c)
            print(f"    Completado en {time.time()-t0:.1f}s")

            tE_fit  =scalars.get('lens0_theta_E',_nan)
            e1_fit  =scalars.get('lens0_e1',     _nan)
            e2_fit  =scalars.get('lens0_e2',     _nan)
            gamma_fit=scalars.get('lens0_gamma', _nan)
            g1_fit  =scalars.get('lens1_gamma1', _nan)
            g2_fit  =scalars.get('lens1_gamma2', _nan)
            sx_fit  =scalars.get('src0_center_x',_nan)
            sy_fit  =scalars.get('src0_center_y',_nan)

            sig_tE=_extract_sigma(scalars,'theta_E')
            sig_e1=_extract_sigma(scalars,'e1')
            sig_e2=_extract_sigma(scalars,'e2')
            sig_g =_extract_sigma(scalars,'gamma')

            print(f"    theta_E_fit={tE_fit:.4f} ± {sig_tE:.4f}")
            print(f"    e1={e1_fit:.4f} ± {sig_e1:.4f}  e2={e2_fit:.4f} ± {sig_e2:.4f}")
            print(f"    gamma={gamma_fit:.4f} ± {sig_g:.4f}")

            if cs is not None and len(cs)>0:
                np.save(chain_dir/f"chains_banda_{band}.npy",cs)
                np.save(chain_dir/f"chains_banda_{band}_paramnames.npy",np.array(pn,dtype=object))
                print(f"    Cadenas guardadas: {cs.shape}")

            if im_fit is not None:
                np.save(img_dir/f"imagen_ajustada_banda_{band}.npy",im_fit)

            if cc_data is not None:
                np.savez_compressed(img_dir/f"critical_curves_banda_{band}.npz",**cc_data)

            try:
                import json as _json
                def _to_serializable(obj):
                    if isinstance(obj, np.ndarray): return obj.tolist()
                    if isinstance(obj, (np.floating, np.integer)): return float(obj)
                    if isinstance(obj, dict): return {k:_to_serializable(v) for k,v in obj.items()}
                    if isinstance(obj, list): return [_to_serializable(i) for i in obj]
                    return obj
                kwargs_fit_json = {
                    'kwargs_lens'       : _to_serializable(kr.get('kwargs_lens', [])),
                    'kwargs_source'     : _to_serializable(kr.get('kwargs_source', [])),
                    'lens_model_list'   : ['EPL', 'SHEAR'],
                    'source_model_list' : ['SERSIC_ELLIPSE'],
                    'background_rms'    : float(bg),
                    'pixel_scale'       : float(pixel_scale),
                    'fwhm'              : float(fwhm),
                    'numPix'            : int(numPix),
                    'ra_at_xy_0'        : float(ra0),
                    'dec_at_xy_0'       : float(dec0),
                    'Mpix2coord'        : M2c.tolist(),
                    'supersampling'     : int(SUPERSAMPLING),
                }
                with open(img_dir/f"kwargs_fit_banda_{band}.json",'w') as _jf:
                    _json.dump(kwargs_fit_json, _jf, indent=2)
                print(f"    kwargs_fit_banda_{band}.json guardado")
            except Exception as _je:
                print(f"    [kwargs_fit] no se pudo guardar: {_je}")

        print(f"  Banda {band.upper()} lista en {time.time()-t_band:.1f}s")

        band_rows.append({
            'banda':band,'theta_E_obs':tE_obs,'es_anillo':es_anillo,
            'snr_anillo':ring.get('snr_anillo',_nan),
            'circularidad':ring.get('circularidad',_nan),
            'ridge_coverage':ring.get('ridge_coverage',_nan),
            'shape_fit':ring.get('shape_fit','N/A'),
            'excentricidad':ring.get('excentricidad',_nan),
            'contraste':ring.get('contraste_anillo',_nan),
            'theta_E_fit':tE_fit,'theta_E_sigma':sig_tE,
            'e1_fit':e1_fit,'e1_sigma':sig_e1,
            'e2_fit':e2_fit,'e2_sigma':sig_e2,
            'gamma_fit':gamma_fit,'gamma_sigma':sig_g,
            'gamma1_ext':g1_fit,'gamma2_ext':g2_fit,
            'src_x_fit':sx_fit,'src_y_fit':sy_fit,
        })

    print("\n  Leyendo valores verdaderos del FITS...")
    theta_E_true=float(header.get('REIN',   _nan))
    zlens_true  =float(header.get('ZLENS',  _nan))
    zsrc_true   =float(header.get('ZSRC',   _nan))
    src_x_true  =float(header.get('SRCX',  0.0))
    src_y_true  =float(header.get('SRCY',  0.0))
    veldisp_true=float(header.get('VELDISP',_nan))

    print(f"\n  {'Banda':<5} {'θE_true':>8} {'θE_obs':>8} {'Δobs':>7} "
          f"{'θE_fit':>8} {'σ':>6} {'Δfit':>7} {'e1_fit':>8}")

    for r in band_rows:
        d_obs_abs,d_obs_rel=_delta(r['theta_E_obs'],theta_E_true)
        d_fit_abs,d_fit_rel=_delta(r['theta_E_fit'],theta_E_true)
        d_e1,_=_delta(r['e1_fit'],_nan)
        d_e2,_=_delta(r['e2_fit'],_nan)
        d_g1,_=_delta(r['gamma1_ext'],_nan)
        d_g2,_=_delta(r['gamma2_ext'],_nan)
        d_sx,_=_delta(r['src_x_fit'],src_x_true)
        d_sy,_=_delta(r['src_y_fit'],src_y_true)

        def _fv(v):
            try: return f"{float(v):.4f}" if not np.isnan(float(v)) else "  NaN"
            except: return "  N/A"
        print(f"  {r['banda']:<5} {_fv(theta_E_true):>8} {_fv(r['theta_E_obs']):>8} "
              f"{_fv(d_obs_abs):>7} {_fv(r['theta_E_fit']):>8} "
              f"{_fv(r['theta_E_sigma']):>6} {_fv(d_fit_abs):>7} "
              f"{_fv(r['e1_fit']):>8}")

        full_row={
            'sistema':sys_id,'banda':r['banda'],
            'theta_E_true':theta_E_true,'zlens_true':zlens_true,'zsrc_true':zsrc_true,
            'src_x_true':src_x_true,'src_y_true':src_y_true,'veldisp_true':veldisp_true,
            'theta_E_obs':r['theta_E_obs'],'err_obs_arcsec':d_obs_abs,'err_obs_rel':d_obs_rel,
            'es_anillo':r['es_anillo'],'snr_anillo':r['snr_anillo'],
            'circularidad':r['circularidad'],'ridge_coverage':r['ridge_coverage'],
            'shape_fit':r['shape_fit'],'excentricidad':r['excentricidad'],'contraste':r['contraste'],
            'theta_E_fit':r['theta_E_fit'],'theta_E_sigma':r['theta_E_sigma'],
            'err_fit_arcsec':d_fit_abs,'err_fit_rel':d_fit_rel,
            'e1_fit':r['e1_fit'],'e1_sigma':r['e1_sigma'],'err_e1':d_e1,
            'e2_fit':r['e2_fit'],'e2_sigma':r['e2_sigma'],'err_e2':d_e2,
            'gamma_fit':r['gamma_fit'],'gamma_sigma':r['gamma_sigma'],
            'gamma1_ext_fit':r['gamma1_ext'],'err_gamma1':d_g1,
            'gamma2_ext_fit':r['gamma2_ext'],'err_gamma2':d_g2,
            'src_x_fit':r['src_x_fit'],'err_src_x':d_sx,
            'src_y_fit':r['src_y_fit'],'err_src_y':d_sy,
        }
        all_rows.append(full_row)

    df_sys=pd.DataFrame(all_rows[-len(band_rows):])
    df_sys.to_csv(tab_dir/"comparacion_todas_bandas.csv",index=False)
    print("\n  comparacion_todas_bandas.csv guardado")

df_global=pd.DataFrame(all_rows)
df_global.to_csv(SAVE_ROOT/"GLOBAL_comparacion.csv",index=False)

print(f"  COMPLETADO — {len(fits_files)} sistemas × {len(BANDS_TO_RUN)} bandas")
print(f"  GLOBAL_comparacion.csv: {len(all_rows)} filas")
