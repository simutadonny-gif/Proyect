import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from pathlib import Path


RESULTS_ROOT = Path("/home/dsimuta/lensgrav/7/Resultados_lentes_mioos")

ALL_BANDS    = ["g", "r", "i", "z", "y"]
BAND_COLORS  = {"g":"#4FC3F7","r":"#81C784","i":"#FFD54F","z":"#FF8A65","y":"#CE93D8"}


RECALCULAR_RIDGE_LOCAL = False
UMBRAL_RIDGE_LOCAL     = 1.0
N_SECTORES_LOCAL       = 180
R_EXCLUIR_FACTOR_LOCAL = 6.0
R_MAX_FACTOR_LOCAL     = 0.82
SIGMA_SUAVIZADO        = 1.5

BG_COLOR     = '#000000'
TEXT_COLOR   = '#E8EEF4'
CMAP_LENSING = 'inferno'
COLOR_RIDGE  = 'black'
COLOR_FIT    = 'yellow'
DPI          = 150

MOSTRAR_PERFIL_RADIAL   = True
MOSTRAR_PERFIL_AZIMUTAL = True
MOSTRAR_INFOBOX         = True
INFOBOX_DENTRO          = False

GENERAR_GRAFICAS_POR_SISTEMA = False

plt.rcParams.update({
    'figure.facecolor': BG_COLOR, 'axes.facecolor': BG_COLOR,
    'axes.edgecolor': TEXT_COLOR, 'axes.labelcolor': TEXT_COLOR,
    'xtick.color': TEXT_COLOR, 'ytick.color': TEXT_COLOR,
    'text.color': TEXT_COLOR, 'legend.facecolor': '#111111',
    'legend.edgecolor': '#333333', 'legend.labelcolor': TEXT_COLOR,
    'savefig.facecolor': BG_COLOR, 'grid.color': '#333333',
})

PIXEL_SCALE = 0.1
FWHM        = 0.05


def _fv(v, d=4):
    try: vv=float(v); return f"{vv:.{d}f}" if not np.isnan(vv) else "N/A"
    except: return "N/A"


def _smooth_gaussian(a, sig=1.5, wrap=True):
    k = max(3, int(4*sig)|1); h = k//2
    kern = np.exp(-0.5*(np.arange(-h,h+1)/sig)**2); kern /= kern.sum()
    if wrap: ext = np.concatenate([a[-h:], a, a[:h]])
    else:    ext = np.concatenate([a[:h][::-1], a, a[-h:][::-1]])
    return np.convolve(ext, kern, mode='valid')


def _dibujar_puntos_y_linea(ax, rx, ry, rp, n_sec_ref):
    if len(rx) < 3: return
    _ord = np.argsort(rp)
    _rx = np.array(rx)[_ord]; _ry = np.array(ry)[_ord]; _rp = np.array(rp)[_ord]
    _cob = len(_rx) / n_sec_ref

    ax.scatter(_rx, _ry, c=COLOR_RIDGE, s=10, alpha=0.85,
               zorder=8, label=f'Ring detected ({_cob*100:.0f}%)')

    if _cob > 0.55:
        _xs = _smooth_gaussian(_rx, sig=SIGMA_SUAVIZADO, wrap=True)
        _ys = _smooth_gaussian(_ry, sig=SIGMA_SUAVIZADO, wrap=True)
        _xp = np.append(_xs, _xs[0]); _yp = np.append(_ys, _ys[0])
    else:
        _t0 = np.linspace(0,1,len(_rx)); _t1 = np.linspace(0,1,len(_rx)*12)
        _xd = np.interp(_t1,_t0,_rx); _yd = np.interp(_t1,_t0,_ry)
        _xp = _smooth_gaussian(_xd, sig=1.0, wrap=False)[:len(_xd)]
        _yp = _smooth_gaussian(_yd, sig=1.0, wrap=False)[:len(_yd)]

    ax.plot(_xp, _yp, color=COLOR_FIT, lw=2.2, alpha=0.92,
            zorder=9, label=f'Ring shape ({_cob*100:.0f}%)')


def _recalcular_ridge(image, pixel_scale=0.1, fwhm=0.05,
                      umbral=1.0, n_sec=180,
                      r_exc_factor=6.0, r_max_factor=0.82):
    ny, nx = image.shape
    cx0, cy0 = nx/2.0, ny/2.0
    x_arr = (np.arange(nx)-cx0)*pixel_scale
    y_arr = (np.arange(ny)-cy0)*pixel_scale
    xx, yy = np.meshgrid(x_arr, y_arr)
    rr  = np.sqrt(xx**2+yy**2); phi = np.arctan2(yy, xx)
    r_exc = max(r_exc_factor*pixel_scale, 3.0*fwhm)
    r_max = (min(nx,ny)/2.0*r_max_factor)*pixel_scale
    margin = max(int(0.08*min(ny,nx)),3)
    borde = np.concatenate([image[:margin,:].ravel(),image[-margin:,:].ravel(),
                             image[:,:margin].ravel(),image[:,-margin:].ravel()])
    rms = max(float(np.std(borde)),1e-12)
    umbral_abs = umbral*rms
    img_pos = np.clip(image,0.0,None)
    region  = (rr>r_exc)&(rr<r_max)
    n_rb=80; r_edges_p=np.linspace(0.0,r_max,n_rb+1)
    r_cents_p=0.5*(r_edges_p[:-1]+r_edges_p[1:]); prof_p=np.zeros(n_rb)
    for _k in range(n_rb):
        _mk=(rr>=r_edges_p[_k])&(rr<r_edges_p[_k+1])
        if _mk.sum()>0: prof_p[_k]=float(np.mean(img_pos[_mk]))
    i_exc_p=int(np.searchsorted(r_cents_p,r_exc)); i_max_p=int(0.85*n_rb)
    if i_exc_p<i_max_p:
        _snr_p=prof_p[i_exc_p:i_max_p]/max(rms,1e-12)
        _k_pk=int(np.argmax(_snr_p)); tE_local=float(r_cents_p[i_exc_p+_k_pk])
        _pk_I=float(prof_p[i_exc_p+_k_pk]); _half=0.5*_pk_I
        _l,_r=i_exc_p+_k_pk,i_exc_p+_k_pk
        for _j in range(i_exc_p+_k_pk,max(i_exc_p-1,0),-1):
            if prof_p[_j]<_half: _l=_j; break
        for _j in range(i_exc_p+_k_pk,i_max_p):
            if prof_p[_j]<_half: _r=_j; break
        _anchura=float(r_cents_p[_r]-r_cents_p[_l])
    else:
        tE_local=r_max*0.5; _anchura=3.0*pixel_scale
    _hw=max(_anchura*0.6, 3.0*pixel_scale)
    r_inner=max(tE_local-_hw, r_exc); r_outer=min(tE_local+_hw, r_max)
    region=(rr>=r_inner)&(rr<=r_outer)

    sec_w   = 2.0*np.pi/n_sec
    rx=[]; ry=[]; rp=[]
    for k in range(n_sec):
        phi0=-np.pi+k*sec_w; phi1=phi0+sec_w
        sm=region&(phi>=phi0)&(phi<phi1)
        if not sm.any(): continue
        fl=img_pos[sm]; idx=int(np.argmax(fl)); fmax=float(fl[idx])
        if fmax<umbral_abs: continue
        xc=float(xx[sm][idx]); yc=float(yy[sm][idx])
        rc=float(np.sqrt(xc**2+yc**2))
        if rc<r_exc or rc>r_max: continue
        rx.append(xc); ry.append(yc); rp.append(float(phi[sm][idx]))
    return np.array(rx), np.array(ry), np.array(rp)


def plot_banda(image, ridge_npz, row, band, sys_id, save_path):
    n_panels = 1
    if MOSTRAR_PERFIL_RADIAL:   n_panels += 1
    if MOSTRAR_PERFIL_AZIMUTAL: n_panels += 1

    if n_panels == 3:
        fig = plt.figure(figsize=(17, 5.5), constrained_layout=True)
        gs  = gridspec.GridSpec(1, 3, figure=fig, width_ratios=[2,1.4,1.1])
        ax_img = fig.add_subplot(gs[0])
        ax_rad = fig.add_subplot(gs[1])
        ax_az  = fig.add_subplot(gs[2], projection='polar')
    elif n_panels == 2:
        fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), constrained_layout=True)
        ax_img = axes[0]; ax_rad = axes[1]; ax_az = None
    else:
        fig, ax_img = plt.subplots(1, 1, figsize=(7, 6), constrained_layout=True)
        ax_rad = None; ax_az = None

    ny_img, nx_img = image.shape
    LIM_IMG = (min(ny_img, nx_img) / 2.0) * PIXEL_SCALE
    ext = [-LIM_IMG, LIM_IMG, -LIM_IMG, LIM_IMG]

    img_log = np.log10(np.clip(image, 1e-10, None))
    im = ax_img.imshow(img_log, origin='lower', cmap=CMAP_LENSING, extent=ext)
    plt.colorbar(im, ax=ax_img, label='log₁₀(flux)', fraction=0.046)

    tE_true   = float(row.get('theta_E_true', float('nan')))
    tE_obs    = float(row.get('theta_E_obs',  float('nan')))
    es_anillo = str(row.get('es_anillo', 'False')).strip().lower() == 'true'
    shape     = str(row.get('shape_fit', 'N/A'))
    sma       = float(row.get('sma_fit', float('nan')))
    smb       = float(row.get('smb_fit', float('nan')))
    cx_f      = float(row.get('cx_fit',  0.0))
    cy_f      = float(row.get('cy_fit',  0.0))
    theta_f   = float(row.get('theta_fit', 0.0))
    snr       = float(row.get('snr_anillo', float('nan')))
    cov       = float(row.get('ridge_coverage', float('nan')))
    err       = float(row.get('err_abs_arcsec', float('nan')))
    exc       = float(row.get('excentricidad', float('nan')))
    n_pts     = int(row.get('n_puntos_ridge', 0))
    n_sec     = int(row.get('n_sectores', N_SECTORES_LOCAL))
    fuente    = str(row.get('fuente_imagen', 'FULL_OBS'))

    if not np.isnan(tE_true):
        th = np.linspace(0,2*np.pi,400)
        ax_img.plot(tE_true*np.cos(th), tE_true*np.sin(th),
                    color='red', lw=1.2, ls=':', alpha=0.75,
                    label=f'θ_E_true={tE_true:.3f}"')

    rx=np.array([]); ry=np.array([]); rp=np.array([])

    if RECALCULAR_RIDGE_LOCAL:
        rx, ry, rp = _recalcular_ridge(
            image, PIXEL_SCALE, FWHM, UMBRAL_RIDGE_LOCAL,
            N_SECTORES_LOCAL, R_EXCLUIR_FACTOR_LOCAL, R_MAX_FACTOR_LOCAL)
        n_sec_ref = N_SECTORES_LOCAL
    elif ridge_npz is not None:
        rx = np.asarray(ridge_npz.get('x', np.array([])))
        ry = np.asarray(ridge_npz.get('y', np.array([])))
        rp = np.asarray(ridge_npz.get('phi', np.array([])))
        n_sec_ref = n_sec
    else:
        n_sec_ref = N_SECTORES_LOCAL

    if es_anillo and len(rx)>=3:
        _dibujar_puntos_y_linea(ax_img, rx, ry, rp, n_sec_ref)

    if not np.isnan(tE_obs) and tE_obs>0:
        th = np.linspace(0,2*np.pi,400)
        if shape=='ellipse' and not np.isnan(sma) and not np.isnan(smb):
            x_ell=sma*np.cos(th); y_ell=smb*np.sin(th)
            x_rot=cx_f+x_ell*np.cos(theta_f)-y_ell*np.sin(theta_f)
            y_rot=cy_f+x_ell*np.sin(theta_f)+y_ell*np.cos(theta_f)
            ax_img.plot(x_rot,y_rot,color='cyan',lw=1.5,ls='--',
                        alpha=0.7,label=f'Ellipse fit θ_E={tE_obs:.3f}"')
        else:
            ax_img.plot(tE_obs*np.cos(th),tE_obs*np.sin(th),
                        color='cyan',lw=1.5,ls='--',
                        alpha=0.7,label=f'Circle fit θ_E={tE_obs:.3f}"')

    if MOSTRAR_INFOBOX:
        txt = (f"es_anillo   : {es_anillo}\n"
               f"θ_E_obs     : {_fv(tE_obs)} arcsec\n"
               f"θ_E_true    : {_fv(tE_true)} arcsec\n"
               f"Δ           : {_fv(err)} arcsec\n"
               f"SNR         : {_fv(snr,1)}\n"
               f"coverage    : {_fv(cov,2)}\n"
               f"shape       : {shape}\n"
               f"eccentr.    : {_fv(exc,4)}\n"
               f"n_points    : {n_pts}/{n_sec}")
        _bbox = dict(boxstyle='round,pad=0.4', facecolor='#050510',
                     edgecolor='#4a90d9', alpha=0.88)
        if INFOBOX_DENTRO:
            ax_img.text(0.98, 0.02, txt, transform=ax_img.transAxes,
                        fontsize=7, va='bottom', ha='right',
                        bbox=_bbox, color='#e0e8ff', family='monospace')
        else:
            fig.text(0.24, -0.01, txt, fontsize=7, va='top', ha='center',
                     bbox=_bbox, color='#e0e8ff', family='monospace')

    ax_img.set_xlim([-LIM_IMG, LIM_IMG]); ax_img.set_ylim([-LIM_IMG, LIM_IMG])
    ax_img.set_xlabel("arcsec"); ax_img.set_ylabel("arcsec")
    ax_img.set_title(
        f"Image plane — Band {band.upper()} ({fuente})\n"
        f"black=ridge · yellow=fit · red:=θ_E_true · cyan:=geometric fit",
        fontsize=8)
    ax_img.legend(loc='upper left', fontsize=6.5, markerscale=3)

    if ax_rad is not None:
        ny, nx = image.shape
        cx0,cy0 = nx/2.0,ny/2.0
        x_a=(np.arange(nx)-cx0)*PIXEL_SCALE; y_a=(np.arange(ny)-cy0)*PIXEL_SCALE
        xm,ym=np.meshgrid(x_a,y_a); rr=np.sqrt(xm**2+ym**2)
        margin=max(int(0.08*min(ny,nx)),3)
        borde=np.concatenate([image[:margin,:].ravel(),image[-margin:,:].ravel(),
                               image[:,:margin].ravel(),image[:,-margin:].ravel()])
        rms_b=max(float(np.std(borde)),1e-12)
        r_max_p=(min(nx,ny)/2.0*R_MAX_FACTOR_LOCAL)*PIXEL_SCALE
        n_rb=120; r_edges=np.linspace(0.0,r_max_p,n_rb+1)
        r_cents=0.5*(r_edges[:-1]+r_edges[1:])
        profile=np.zeros(n_rb); img_pos=np.clip(image,0.0,None)
        for k in range(n_rb):
            mk=(rr>=r_edges[k])&(rr<r_edges[k+1])
            if mk.sum()>0: profile[k]=float(np.mean(img_pos[mk]))
        snr_I=profile/rms_b
        r_exc=max(R_EXCLUIR_FACTOR_LOCAL*PIXEL_SCALE,3.0*FWHM)
        ax_rad.plot(r_cents,snr_I,color='white',lw=1.2,label='SNR(r)')
        ax_rad.axvline(r_exc,color='gray',lw=0.8,ls=':',label=f'r_exclude={r_exc:.2f}"')
        if not np.isnan(tE_obs):
            ax_rad.axvline(tE_obs,color='yellow',lw=1.5,ls='--',
                           label=f'θ_E_obs={tE_obs:.3f}"')
            _hw_vis=max(0.3*PIXEL_SCALE*3,3.0*PIXEL_SCALE)
            ax_rad.axvspan(max(tE_obs-_hw_vis,0),tE_obs+_hw_vis,
                          alpha=0.12,color='yellow',label='Ridge annulus')
        if not np.isnan(tE_true):
            ax_rad.axvline(tE_true,color='red',lw=1.2,ls=':',
                           label=f'θ_E_true={tE_true:.3f}"')
        ax_rad.set_xlabel("r [arcsec]"); ax_rad.set_ylabel("SNR(r)")
        ax_rad.set_title("Radial profile I(r)",fontsize=8)
        ax_rad.legend(fontsize=6); ax_rad.grid(True,lw=0.3,alpha=0.5)
        ax_rad.set_xlim([0,r_max_p])

    if ax_az is not None and len(rx)>=3:
        phi_ridge = rp if len(rp)==len(rx) else np.arctan2(ry,rx)
        phi_norm  = (phi_ridge+np.pi)%(2*np.pi)
        n_az=72; az_edges=np.linspace(0,2*np.pi,n_az+1)
        az_counts=np.histogram(phi_norm,bins=az_edges)[0].astype(float)
        az_cents=0.5*(az_edges[:-1]+az_edges[1:])
        ax_az.bar(az_cents,az_counts/max(az_counts.max(),1),
                  width=2*np.pi/n_az,
                  color=BAND_COLORS.get(band,'white'),alpha=0.8)
        ax_az.set_title(f"Angular coverage\n{_fv(cov,2)} ({n_pts} pts)",fontsize=8)
        ax_az.set_yticklabels([])
    elif ax_az is not None:
        ax_az.set_title("No points detected",fontsize=8)

    plt.suptitle(f"{sys_id}  |  Band {band.upper()}  |  Einstein ring detection",
                 fontsize=10, y=1.02)
    plt.savefig(save_path, dpi=DPI, bbox_inches='tight')
    plt.close(fig)


def plot_comparacion_sistema(df_sys, sys_id, save_path):
    bands   = list(df_sys['banda'])
    cols    = [BAND_COLORS.get(b,'white') for b in bands]
    x       = np.arange(len(bands))

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    ax = axes[0]
    tE_obs  = pd.to_numeric(df_sys['theta_E_obs'],   errors='coerce')
    tE_true = pd.to_numeric(df_sys['theta_E_true'],  errors='coerce')
    ax.scatter(x, tE_obs, c=cols, s=100, marker='o', zorder=4,
               label='θ_E_obs (detection)')
    if not tE_true.isna().all():
        tE_t = float(tE_true.dropna().iloc[0])
        ax.axhline(tE_t, color='red', lw=2.0, ls='--',
                   label=f'θ_E_true = {tE_t:.4f}"')
    ax.set_xticks(x); ax.set_xticklabels([b.upper() for b in bands])
    ax.set_xlabel("Band"); ax.set_ylabel("θ_E [arcsec]")
    ax.set_title("Einstein radius per band"); ax.legend(fontsize=8)
    ax.grid(True, lw=0.4, alpha=0.5)

    ax = axes[1]
    err = pd.to_numeric(df_sys['err_abs_arcsec'], errors='coerce')
    ax.bar(x, err, color=cols, alpha=0.85)
    ax.set_xticks(x); ax.set_xticklabels([b.upper() for b in bands])
    ax.set_xlabel("Band"); ax.set_ylabel("|Δθ_E| [arcsec]")
    ax.set_title("Absolute detection error")
    ax.grid(True, lw=0.4, alpha=0.5)
    for xi, ei in zip(x, err):
        if not np.isnan(ei):
            ax.text(xi, ei+0.001, f'{ei:.4f}"', ha='center',
                    fontsize=7, color=TEXT_COLOR)

    ax = axes[2]
    cov = pd.to_numeric(df_sys['ridge_coverage'], errors='coerce')
    snr = pd.to_numeric(df_sys['snr_anillo'],     errors='coerce')
    ax2 = ax.twinx()
    ax.bar(x-0.2, cov, width=0.35, color=cols, alpha=0.7, label='Coverage')
    ax2.bar(x+0.2, snr, width=0.35, color='white', alpha=0.4, label='SNR')
    ax.set_xticks(x); ax.set_xticklabels([b.upper() for b in bands])
    ax.set_xlabel("Band"); ax.set_ylabel("Coverage (0-1)")
    ax2.set_ylabel("Ring SNR")
    ax.set_title("Coverage and SNR per band")
    ax.set_ylim([0, 1.1])
    ax.legend(loc='upper left', fontsize=7)
    ax2.legend(loc='upper right', fontsize=7)
    ax.grid(True, lw=0.4, alpha=0.5)

    tE_t_label = ""
    if not tE_true.isna().all():
        z = float(df_sys['zlens_true'].dropna().iloc[0]) if 'zlens_true' in df_sys else float('nan')
        s = float(df_sys['zsrc_true'].dropna().iloc[0])  if 'zsrc_true'  in df_sys else float('nan')
        tE_t_label = f"z_lens={_fv(z,3)}  z_src={_fv(s,3)}"

    plt.suptitle(f"{sys_id}  —  Detection comparison per band\n{tE_t_label}",
                 fontsize=10, y=1.02)
    plt.savefig(save_path, dpi=DPI, bbox_inches='tight')
    plt.close(fig)


def plot_perfiles_bandas(df_sys, images_dict, sys_id, save_path):
    fig, ax = plt.subplots(figsize=(9, 5))

    for band in ALL_BANDS:
        if band not in images_dict: continue
        image = images_dict[band]
        ny,nx = image.shape
        cx0,cy0 = nx/2.0,ny/2.0
        x_a=(np.arange(nx)-cx0)*PIXEL_SCALE; y_a=(np.arange(ny)-cy0)*PIXEL_SCALE
        xm,ym=np.meshgrid(x_a,y_a); rr=np.sqrt(xm**2+ym**2)
        margin=max(int(0.08*min(ny,nx)),3)
        borde=np.concatenate([image[:margin,:].ravel(),image[-margin:,:].ravel(),
                               image[:,:margin].ravel(),image[:,-margin:].ravel()])
        rms_b=max(float(np.std(borde)),1e-12)
        r_max_p=(min(nx,ny)/2.0*R_MAX_FACTOR_LOCAL)*PIXEL_SCALE
        n_rb=120; r_edges=np.linspace(0.0,r_max_p,n_rb+1)
        r_cents=0.5*(r_edges[:-1]+r_edges[1:])
        profile=np.zeros(n_rb); img_pos=np.clip(image,0.0,None)
        for k in range(n_rb):
            mk=(rr>=r_edges[k])&(rr<r_edges[k+1])
            if mk.sum()>0: profile[k]=float(np.mean(img_pos[mk]))
        ax.plot(r_cents, profile/rms_b, color=BAND_COLORS.get(band,'white'),
                lw=1.5, label=f"Band {band.upper()}")

    tE_true = df_sys['theta_E_true'].dropna()
    if not tE_true.empty:
        ax.axvline(float(tE_true.iloc[0]), color='red', lw=1.5, ls='--',
                   label=f'θ_E_true={float(tE_true.iloc[0]):.3f}"')

    r_exc=max(R_EXCLUIR_FACTOR_LOCAL*PIXEL_SCALE, 3.0*FWHM)
    ax.axvline(r_exc, color='gray', lw=0.8, ls=':', label='r_exclude')
    ax.set_xlabel("r [arcsec]"); ax.set_ylabel("SNR(r)")
    ax.set_title(f"{sys_id} — SNR(r) radial profile per band", fontsize=9)
    ax.legend(fontsize=8); ax.grid(True, lw=0.4, alpha=0.5)
    plt.savefig(save_path, dpi=DPI, bbox_inches='tight')
    plt.close(fig)


if not RESULTS_ROOT.exists():
    raise FileNotFoundError(f"Not found: {RESULTS_ROOT}")

sys_dirs = sorted([d for d in RESULTS_ROOT.iterdir()
                   if d.is_dir() and d.name.startswith("sistema_")])
if not sys_dirs:
    raise FileNotFoundError(f"No 'sistema_*' folders in {RESULTS_ROOT}")

print("  PLOT_RING_DETECT.py")
print(f"  Systems found: {len(sys_dirs)}")
print(f"  Recalculate local ridge: {RECALCULAR_RIDGE_LOCAL}")
print(f"  Per-system plots:   {GENERAR_GRAFICAS_POR_SISTEMA}")

sys_dirs_a_plotear = sys_dirs if GENERAR_GRAFICAS_POR_SISTEMA else []
if not GENERAR_GRAFICAS_POR_SISTEMA:
    print("  [INFO] Skipping per-system plots "
          "(GENERAR_GRAFICAS_POR_SISTEMA=False). Global plots only.\n")

for sys_dir in sys_dirs_a_plotear:
    sys_id   = sys_dir.name
    tab_dir  = sys_dir / "tablas"
    img_dir  = sys_dir / "imagenes"
    graf_dir = sys_dir / "graficas"
    graf_dir.mkdir(exist_ok=True)

    csv_path = tab_dir / "deteccion_todas_bandas.csv"
    if not csv_path.exists():
        print(f"\n  [{sys_id}] CSV not found, skipping.")
        continue

    df_sys = pd.read_csv(csv_path)
    print(f"\n{sys_id}  ({len(df_sys)} bands)")

    images_dict = {}

    for band in ALL_BANDS:
        df_band = df_sys[df_sys['banda']==band]
        if df_band.empty: continue
        row = df_band.iloc[0].to_dict()

        img_path = img_dir / f"imagen_banda_{band}.npy"
        if not img_path.exists():
            print(f"    [band {band}] image not found, skipping.")
            continue
        image = np.load(img_path)
        images_dict[band] = image

        ridge_path = img_dir / f"ridge_banda_{band}.npz"
        ridge_npz  = None
        if ridge_path.exists():
            _r = np.load(ridge_path, allow_pickle=True)
            ridge_npz = {k: _r[k] for k in _r.files}

        save_png = graf_dir / f"deteccion_banda_{band}.png"
        plot_banda(image, ridge_npz, row, band, sys_id, save_png)
        print(f"    deteccion_banda_{band}.png saved")

    if len(df_sys)>0:
        plot_comparacion_sistema(df_sys, sys_id,
                                 graf_dir / "comparacion_bandas.png")
        print("    comparacion_bandas.png saved")

    if images_dict:
        plot_perfiles_bandas(df_sys, images_dict, sys_id,
                             graf_dir / "perfil_radial_bandas.png")
        print("    perfil_radial_bandas.png saved")


global_csv = RESULTS_ROOT / "GLOBAL_deteccion.csv"
if not global_csv.exists():
    print("\n[NOTICE] GLOBAL_deteccion.csv not found.")
else:
    df_all = pd.read_csv(global_csv)
    graf_global = RESULTS_ROOT / "graficas_globales"
    graf_global.mkdir(exist_ok=True)
    print(f"\nGlobal plots ({len(df_all)} rows)")

    if 'theta_E_true' in df_all.columns and 'theta_E_obs' in df_all.columns:
        fig, ax = plt.subplots(figsize=(8,7))
        for band in ALL_BANDS:
            sub = df_all[df_all['banda']==band]
            if sub.empty: continue
            tEt = pd.to_numeric(sub['theta_E_true'], errors='coerce')
            tEo = pd.to_numeric(sub['theta_E_obs'],  errors='coerce')
            ax.scatter(tEt, tEo, color=BAND_COLORS.get(band,'white'),
                       s=40, alpha=0.8, label=band.upper())
        mn=df_all['theta_E_true'].min(); mx=df_all['theta_E_true'].max()
        ax.plot([mn,mx],[mn,mx],'r--',lw=1.5,label='Perfect detection')
        ax.set_xlabel("True θ_E [arcsec]")
        ax.set_ylabel("Detected θ_E [arcsec]")
        ax.set_title("θ_E recovery — all systems and bands")
        ax.legend(fontsize=9); ax.grid(True,lw=0.4,alpha=0.5); ax.set_aspect('equal')
        plt.savefig(graf_global/"theta_E_recuperado.png", dpi=DPI, bbox_inches='tight')
        plt.close(); print("  theta_E_recuperado.png saved")

    if 'err_rel_pct' in df_all.columns or 'err_abs_arcsec' in df_all.columns:
        fig, axes = plt.subplots(1, 2, figsize=(13,5), constrained_layout=True)
        bands_p=[b for b in ALL_BANDS if b in df_all['banda'].values]
        cols=[BAND_COLORS.get(b,'white') for b in bands_p]

        errs={}
        means=[]; stds=[]; medians=[]; p16=[]; p84=[]
        for band in bands_p:
            sub=df_all[df_all['banda']==band]
            if 'err_rel_pct' in df_all.columns:
                e=pd.to_numeric(sub['err_rel_pct'],errors='coerce').dropna()
            else:
                e_abs=pd.to_numeric(sub['err_abs_arcsec'],errors='coerce')
                t=pd.to_numeric(sub['theta_E_true'],errors='coerce')
                e=(e_abs/t*100).dropna()
            errs[band]=e.values
            means.append(float(e.mean())); stds.append(float(e.std()))
            medians.append(float(np.median(e)) if len(e)>0 else np.nan)
            p16.append(float(np.percentile(e,16)) if len(e)>0 else np.nan)
            p84.append(float(np.percentile(e,84)) if len(e)>0 else np.nan)

        xb=np.arange(len(bands_p))

        axes[0].bar(xb, means, color=cols, alpha=0.85, yerr=stds, capsize=5)
        axes[0].set_xticks(xb); axes[0].set_xticklabels([b.upper() for b in bands_p])
        axes[0].set_xlabel('Band'); axes[0].set_ylabel('|Δθ_E / θ_E| [%]')
        axes[0].set_title('Mean relative detection error per band')
        axes[0].grid(True, lw=0.4, alpha=0.5)
        for xi,m,s in zip(xb, means, stds):
            if not np.isnan(m):
                axes[0].text(xi, m+s+0.5, f'{m:.1f}%', ha='center',
                             va='bottom', fontsize=8, color=TEXT_COLOR)

        ax=axes[1]
        ax.fill_between(xb, p16, p84, alpha=0.15, color='white',
                        label='16-84 percentile')
        ax.plot(xb, medians, color='white', lw=2.0, ls='-', zorder=4)
        for xi,med,color in zip(xb, medians, cols):
            ax.scatter(xi, med, color=color, s=90, zorder=5,
                      edgecolors='white', linewidths=0.8)
            ax.text(xi, med+0.4, f'{med:.2f}%', ha='center', va='bottom',
                   fontsize=8, color=color, fontweight='bold')
        ax.set_xticks(xb); ax.set_xticklabels([b.upper() for b in bands_p])
        ax.set_xlabel('Band'); ax.set_ylabel('|Δθ_E / θ_E| [%]')
        ax.set_title('Relative error distribution per band\n(median · shading=16-84 percentile)')
        ax.legend(fontsize=8); ax.grid(True, lw=0.4, alpha=0.5)

        plt.suptitle('Relative error in θ_E detection [%]', fontsize=10)
        plt.savefig(graf_global/'error_por_banda.png', dpi=DPI, bbox_inches='tight')
        plt.close(); print('  error_por_banda.png saved')

    if 'es_anillo' in df_all.columns:
        fig, axes = plt.subplots(1,2,figsize=(13,5))
        bands_p=[b for b in ALL_BANDS if b in df_all['banda'].values]
        cols=[BAND_COLORS.get(b,'white') for b in bands_p]
        tasa=[float((df_all[df_all['banda']==b]['es_anillo'].astype(str)
                     .str.lower()=='true').sum())/max(len(df_all[df_all['banda']==b]),1)
              for b in bands_p]
        axes[0].bar(bands_p,tasa,color=cols,alpha=0.85)
        axes[0].set_ylim([0,1.1]); axes[0].set_xlabel("Band")
        axes[0].set_ylabel("Fraction detected")
        axes[0].set_title("Ring detection rate per band")
        axes[0].grid(True,lw=0.4,alpha=0.5)
        if 'snr_anillo' in df_all.columns:
            data_snr=[pd.to_numeric(df_all[df_all['banda']==b]['snr_anillo'],
                                    errors='coerce').dropna().values for b in bands_p]
            bp=axes[1].boxplot(data_snr,patch_artist=True,labels=[b.upper() for b in bands_p])
            for patch,color in zip(bp['boxes'],cols):
                patch.set_facecolor(color); patch.set_alpha(0.7)
            axes[1].set_xlabel("Band"); axes[1].set_ylabel("Ring SNR")
            axes[1].set_title("SNR distribution per band")
            axes[1].grid(True,lw=0.4,alpha=0.5)
        plt.suptitle("Ring detection — all systems",fontsize=10)
        plt.savefig(graf_global/"tasa_deteccion.png",dpi=DPI,bbox_inches='tight')
        plt.close(); print("  tasa_deteccion.png saved")

    if 'ridge_coverage' in df_all.columns and 'snr_anillo' in df_all.columns:
        fig, ax = plt.subplots(figsize=(8,6))
        for band in ALL_BANDS:
            sub=df_all[df_all['banda']==band]
            if sub.empty: continue
            cov=pd.to_numeric(sub['ridge_coverage'],errors='coerce')
            snr=pd.to_numeric(sub['snr_anillo'],    errors='coerce')
            ax.scatter(snr,cov,color=BAND_COLORS.get(band,'white'),
                       s=40,alpha=0.8,label=band.upper())
        ax.axhline(0.15,color='gray',lw=0.8,ls=':',label='Coverage threshold=0.15')
        ax.set_xlabel("Ring SNR"); ax.set_ylabel("Coverage (0-1)")
        ax.set_title("Ring coverage vs SNR"); ax.legend(fontsize=8)
        ax.grid(True,lw=0.4,alpha=0.5); ax.set_ylim([0,1.1])
        plt.savefig(graf_global/"cobertura_vs_snr.png",dpi=DPI,bbox_inches='tight')
        plt.close(); print("  cobertura_vs_snr.png saved")


print("\nPLOTTING COMPLETE")
