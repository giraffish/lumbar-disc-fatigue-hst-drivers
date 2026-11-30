# -*- coding: utf-8 -*-
import sys, io, os
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize, minimize_scalar
import warnings; warnings.filterwarnings('ignore')

import logging, matplotlib.font_manager as _fm
logging.getLogger('matplotlib.font_manager').setLevel(logging.ERROR)
_avail = {f.name for f in _fm.fontManager.ttflist}
for _cand in ['Times New Roman', 'TeX Gyre Termes', 'Nimbus Roman', 'Liberation Serif',
              'FreeSerif', 'DejaVu Serif']:
    if _cand in _avail:
        plt.rcParams['font.family'] = _cand; break
plt.rcParams['mathtext.fontset'] = 'stix'
plt.rcParams['axes.unicode_minus'] = False
BASE = os.path.dirname(os.path.abspath(__file__))
def outdir(name):
    p = os.path.join(BASE, name); os.makedirs(p, exist_ok=True); return p
def savefig(fig, path, dpi=300):
    fig.savefig(path, format='tiff', dpi=dpi, bbox_inches='tight',
                facecolor='white', pil_kwargs={'compression': 'tiff_lzw'})
    fig.savefig(path.replace('.tiff', '.png'), dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig); print(f'  -> {os.path.basename(path)} (+png)')

SN_DATA = np.array([[5,4.934582],[14,2.558485],[15,3.00741],[27,3.125087],
                    [195,1.584141],[215,1.390374],[371,1.260166],
                    [960,1.363826],[2720,1.390374332],[4245,1.260166]])
SIGMA_U = 6.25
GAIT_SERIES, GAIT_DURATION_S, STEPS_PER_GAIT = [0.53,0.65,0.57,0.62,0.53], 4.0, 2
AGE_MID    = np.array([17.5,25,35,45,55,65,75])
STEPS_MALE = np.array([5648.56,6073.78,5723.53,5507.21,5296.65,4921.71,4154.72])
STEPS_FEM  = np.array([4551.34,4802.86,4341.73,4172.47,3984.66,3606.07,2990.12])
STEPS_BOTH = (STEPS_MALE + STEPS_FEM)/2
CHILD_RAMP_END = 15.0
POP_KIN = [(24.5,1.44),(34.5,1.76),(44.5,2.36),(54.5,2.79),(65.0,3.42)]
POP_MAC = [(25.5,0.165),(35.0,0.292),(44.7,0.414),(54.0,0.556),(64.6,0.649),(73.3,0.715)]
UPPER_BODY_FRACTION, AREA_L4L5, GRAVITY = 0.5, 1300.0, 9.81
FREQ_DRIVE, DUTY_DAYS, AGE_START, TRANSMISSIBILITY = 5.0, 240, 20, 1.0
WEIGHTS, ACCELERATIONS, HOURS = [60,70,80,90], [0.2,0.4,0.6], [2,3,4,5]
R_RECOVERY, D_FAIL, MAX_AGE = 0.5, 0.8, 140

def nf_sn(s, M0, a, beta): return (SIGMA_U-s)/(a*s)*(s/M0)**(-beta)
def fit_sn():
    N, S = SN_DATA[:,0], SN_DATA[:,1]
    r = minimize(lambda p: np.sum((np.log10(nf_sn(S,*p))-np.log10(N))**2),
                 [46.,59.,2.7], bounds=[(1,300),(1,300),(0.1,10)], method='L-BFGS-B')
    M0,a,beta = r.x
    lp, lo = np.log10(nf_sn(S,M0,a,beta)), np.log10(N)
    return M0, a, beta, 1-np.sum((lo-lp)**2)/np.sum((lo-lo.mean())**2), np.sqrt(np.mean((lo-lp)**2))
M0_SN, A_PAR, BETA, R2_SN, RMSE_SN = fit_sn()
SN_COMB = M0_SN**BETA / A_PAR
def m0_from_a(a_):
    return (SN_COMB*a_)**(1./BETA)

def rainflow(series):
    tp=[series[0]]
    for i in range(1,len(series)-1):
        if (series[i]-series[i-1])*(series[i+1]-series[i])<0: tp.append(series[i])
    tp.append(series[-1])
    stack,out=[],[]
    for p in tp:
        stack.append(p)
        while len(stack)>=4:
            s1,s2,s3,s4=stack[-4:]
            d1,d2,d3=abs(s2-s1),abs(s3-s2),abs(s4-s3)
            if d2<=d1 and d2<=d3:
                out.append((d2,(s2+s3)/2,1.0)); del stack[-3:-1]
            else: break
    for i in range(len(stack)-1):
        out.append((abs(stack[i+1]-stack[i]),(stack[i]+stack[i+1])/2,0.5))
    return out
CYC = rainflow(GAIT_SERIES)
WALK_SPEC = [(c, m+r/2, m) for r,m,c in CYC]

def steps_of(age):
    if age < CHILD_RAMP_END: return STEPS_BOTH[0]*age/CHILD_RAMP_END
    return float(np.interp(min(age,80), AGE_MID, STEPS_BOTH))
def alpha_of(smax, sm):
    if smax >= SIGMA_U: return 0.999999
    return float(np.clip(1-A_PAR*max(0.,(smax-sm)/(SIGMA_U-smax)), 0., 0.999999))
def nf_of(smax, sm, b, M0=None):
    M0 = M0_SN if M0 is None else M0
    al = alpha_of(smax, sm)
    return (1./(1.-al))/(((smax-sm)/(M0*(1-b*sm)))**BETA), al
def drive_stress(weight, az, k=None):
    k = TRANSMISSIBILITY if k is None else k
    mu = UPPER_BODY_FRACTION*weight
    return mu*(GRAVITY+k*az)/AREA_L4L5, mu*GRAVITY/AREA_L4L5
def simulate(b, hours=0., weight=70., az=0.4, r=R_RECOVERY, duty=None, k=None,
             freq=None, spec=None, max_age=MAX_AGE, curve=False):
    duty = DUTY_DAYS if duty is None else duty
    freq = FREQ_DRIVE if freq is None else freq
    spec = WALK_SPEC if spec is None else spec
    blocks = [(c,)+nf_of(sx,sm,b) for c,sx,sm in spec]
    sx_d, sm_d = drive_stress(weight, az, k); Nf_d, al_d = nf_of(sx_d, sm_d, b)
    n_d = hours*3600.*freq
    ne = Dr = 0.; al_p, Nf_p = blocks[0][2], blocks[0][1]
    fail = None; prev = 0.; ages=[0.]; dam=[0.]
    for day in range(int(max_age*365)):
        age = day/365.
        base = steps_of(age)/STEPS_PER_GAIT
        blk = [(c*base, Nf, al) for c, Nf, al in blocks]
        if hours>0 and age>=AGE_START and (day%365)<duty: blk.append((n_d, Nf_d, al_d))
        for n_i, Nf, al in blk:
            if n_i<=0: continue
            ratio = min(max(ne/Nf_p,0.),1.) if Nf_p>0 else 0.
            ne = n_i+Nf*ratio**((1-al)/(1-al_p)); al_p, Nf_p = al, Nf
        D = min((ne/Nf_p)**(1./(1.-al_p)),1.) if ne>0 else 0.
        Dr += (1-r)*(D-Dr)
        if Dr>0: Nf_p = max(1e-12, ne/(Dr**(1-al_p)))
        if fail is None and Dr>=D_FAIL:
            fail = age-1/365+(D_FAIL-prev)/(Dr-prev)/365 if Dr>prev else age
            if not curve: return fail
        prev = Dr
        if day%365==0: ages.append(age); dam.append(Dr)
    return (np.array(ages), np.array(dam), fail) if curve else fail
POP_PTS = sorted([(a,(g-1)/4) for a,g in POP_KIN] + POP_MAC)
AGE_D = np.array([p[0] for p in POP_PTS]); DAM_D = np.array([p[1] for p in POP_PTS])
VAR_D = np.mean((DAM_D-DAM_D.mean())**2)
A_UPPER = min((SIGMA_U-sx)/(sx-sm) for c,sx,sm in WALK_SPEC)
def _mse(b, spec=None, r=R_RECOVERY):
    return np.mean((np.interp(AGE_D, *simulate(b,r=r,spec=spec,curve=True,max_age=85)[:2])-DAM_D)**2)
def calibrate_b(spec=None, r=R_RECOVERY):
    res = minimize_scalar(lambda b: _mse(b,spec,r), bounds=(1e-8,1.6),
                          method='bounded', options={'xatol':1e-8})
    return res.x, 1-res.fun/VAR_D, np.sqrt(res.fun)
def calibrate_ab(spec=None, r=R_RECOVERY, a_lo=20., a_hi=None):
    a_hi = A_UPPER if a_hi is None else min(a_hi, A_UPPER)
    def f(a_):
        globals()['A_PAR'], globals()['M0_SN'] = a_, m0_from_a(a_)
        return minimize_scalar(lambda b: _mse(b,spec,r), bounds=(1e-8,1.6),
                               method='bounded', options={'xatol':1e-7}).fun
    res = minimize_scalar(f, bounds=(a_lo, a_hi*0.999), method='bounded',
                          options={'xatol':1e-4})
    a_opt = res.x
    globals()['A_PAR'], globals()['M0_SN'] = a_opt, m0_from_a(a_opt)
    b_opt, r2, rmse = calibrate_b(spec, r)
    return a_opt, m0_from_a(a_opt), b_opt, r2, rmse

A_CAL, M0_CAL, B_CAL, R2_CAL, _ = calibrate_ab()

from matplotlib import cm, colors
from mpl_toolkits.mplot3d import Axes3D
from scipy.interpolate import griddata
import csv
OUT = outdir('6_recovery_3d_surface')
R_LIST = [0.40, 0.45, 0.50, 0.55, 0.60]
AZ = 0.4
print('='*70)
print(f'3D surface: threshold age = f(driving hours, recovery factor),  a_z = {AZ} m/s^2')
print(f'  Calibrated: a = {A_CAL:.4f},  M0 = {M0_CAL:.4f} MPa,  b = {B_CAL:.5f},  R2 = {R2_CAL:.4f}')
print(f'  (S-N identifies only beta = {BETA:.4f} and M0^beta/a = {SN_COMB:.3f}; a and M0 from population data)')
print('='*70)

Z_ALL = {}; rows = []
for W in WEIGHTS:
    Z = np.zeros((len(R_LIST), len(HOURS)))
    for i, r in enumerate(R_LIST):
        for j, h in enumerate(HOURS):
            v = simulate(B_CAL, hours=h, weight=W, az=AZ, r=r)
            Z[i,j] = v if v else np.nan
            rows.append([W, r, h, f'{Z[i,j]:.2f}'])
    Z_ALL[W] = Z
    print(f'\n  Body mass {W} kg')
    print(f'  {"r":>6}' + ''.join(f'{h:>10}h' for h in HOURS))
    for i, r in enumerate(R_LIST):
        print(f'  {r:6.2f}' + ''.join(f'{Z[i,j]:>11.2f}' for j in range(len(HOURS))))
with open(os.path.join(OUT,'Table_recovery_3d.csv'),'w',newline='',encoding='utf-8-sig') as fp:
    w = csv.writer(fp); w.writerow(['weight (kg)','r','hours/day','threshold age (years)']); w.writerows(rows)

FS_TICK, FS_LABEL, FS_TITLE, FS_PANEL = 15, 17, 18, 20
_zall = np.concatenate([Z_ALL[W].ravel() for W in WEIGHTS])
ZMIN = float(np.floor(np.nanmin(_zall)/5)*5)
ZMAX = float(np.ceil(np.nanmax(_zall)/5)*5)
print(f'  Range {np.nanmin(_zall):.2f} - {np.nanmax(_zall):.2f} y')
NORM = colors.Normalize(vmin=ZMIN, vmax=ZMAX)
CMAP = cm.jet_r
print(f'\n  Common z axis and colour scale: {ZMIN:.0f} - {ZMAX:.0f} y')

GRID_STYLE = dict(color=(0.80,0.80,0.80,1.0), linestyle=(0,(6,4)), linewidth=1.0)
def ticks_inward(ax):
    for a in (ax.xaxis, ax.yaxis, ax.zaxis):
        a._axinfo['tick']['inward_factor']  = 0.5
        a._axinfo['tick']['outward_factor'] = 0.0
    for a in (ax.xaxis, ax.yaxis, ax.zaxis):
        a._axinfo['tick']['inward_factor']  = 0.0
        a._axinfo['tick']['outward_factor'] = 0.5
    for a in (ax.xaxis, ax.yaxis, ax.zaxis):
        a._axinfo['tick']['color'] = (0,0,0,1)
        a._axinfo['grid'].update(GRID_STYLE)
        a._axinfo['axisline'].update({'color': (0.15,0.15,0.15,1), 'linewidth': 1.6})
        a._axinfo['tick'].update({'linewidth': {True: 1.4, False: 1.0}})
        a.line.set_linestyle('-'); a.line.set_linewidth(1.6); a.line.set_color((0.15,0.15,0.15))
        a.pane.fill = False
        a.pane.set_edgecolor(GRID_STYLE['color'])
        a.pane.set_linestyle(GRID_STYLE['linestyle']); a.pane.set_linewidth(GRID_STYLE['linewidth'])

def draw_panel(ax, W, tag):
    Z = Z_ALL[W]
    X, Y = np.meshgrid(R_LIST, HOURS, indexing='ij')
    rf = np.linspace(min(R_LIST), max(R_LIST), 60)
    hf = np.linspace(min(HOURS), max(HOURS), 60)
    Xf, Yf = np.meshgrid(rf, hf, indexing='ij')
    Zf = griddata(np.c_[X.ravel(), Y.ravel()], Z.ravel(), (Xf, Yf), method='cubic')
    ax.plot_surface(Xf, Yf, Zf, cmap=CMAP, norm=NORM, linewidth=0,
                    antialiased=False, rstride=1, cstride=1, alpha=1.0, shade=False, zorder=1)
    for i in range(len(R_LIST)):
        ax.plot([R_LIST[i]]*len(HOURS), HOURS, Z[i,:], 'k--', lw=1.4, dashes=(4,3), zorder=10)
    for j in range(len(HOURS)):
        ax.plot(R_LIST, [HOURS[j]]*len(R_LIST), Z[:,j], 'k--', lw=1.4, dashes=(4,3), zorder=10)
    ax.scatter(X, Y, Z, c='white', s=34, edgecolors='black', linewidths=0.9,
               depthshade=False, zorder=20)
    ax.set_xlim(min(R_LIST), max(R_LIST)); ax.set_ylim(min(HOURS), max(HOURS))
    ax.set_zlim(ZMIN, ZMAX)
    ax.set_xticks(R_LIST); ax.set_xticklabels([f'{r:g}' for r in R_LIST])
    ax.set_yticks(HOURS);  ax.set_zticks(np.arange(np.ceil((ZMIN+5)/10)*10, ZMAX+1, 10))
    ax.tick_params(axis='x', labelsize=FS_TICK, pad=-1)
    ax.tick_params(axis='y', labelsize=FS_TICK, pad=6)
    ax.tick_params(axis='z', labelsize=FS_TICK, pad=4)
    ax.set_xlabel('Recovery factor $r$',    fontsize=FS_LABEL, labelpad=3)
    ax.set_ylabel('Driving duration (h)',   fontsize=FS_LABEL, labelpad=10)
    ax.set_zlabel('Time (years)',           fontsize=FS_LABEL, labelpad=6)
    ax.view_init(elev=24, azim=135)
    ax.set_box_aspect([1, 1, 0.95], zoom=0.88)
    ticks_inward(ax)
    ax.zaxis.set_ticks_position('upper'); ax.zaxis.set_label_position('upper')
    ax.set_title(f'Weight: {W} kg', fontsize=FS_TITLE, pad=0, y=1.0)
    if tag: ax.text2D(0.06, 0.88, tag, transform=ax.transAxes, fontsize=FS_PANEL)

from matplotlib.transforms import ScaledTranslation
def shift_ylabels(ax, dx=0.07, dy=0.06):
    off = ScaledTranslation(dx, dy, ax.figure.dpi_scale_trans)
    orig = ax.yaxis.get_major_ticks
    def patched(numticks=None):
        ticks = orig(numticks)
        for t in ticks: t.label1.set_transform(ax.transData + off)
        return ticks
    ax.yaxis.get_major_ticks = patched

fig = plt.figure(figsize=(12.5, 11.5))
L, B0, PW, PH, GX, GY = -0.02, 0.0, 0.47, 0.50, -0.03, 0.0
pos = [(L, B0+PH+GY), (L+PW+GX, B0+PH+GY), (L, B0), (L+PW+GX, B0)]
AXES = []
for k, W in enumerate(WEIGHTS):
    ax = fig.add_axes([*pos[k], PW, PH], projection='3d', computed_zorder=False)
    ax.set_proj_type('ortho')
    draw_panel(ax, W, f'({"abcd"[k]})')
    AXES.append(ax)
cax = fig.add_axes([0.905, 0.25, 0.022, 0.46])
cb = fig.colorbar(cm.ScalarMappable(norm=NORM, cmap=CMAP), cax=cax)
cb.set_label('Time (years)', fontsize=FS_LABEL)
cb.ax.tick_params(labelsize=FS_TICK, direction='in')
for ax in AXES: shift_ylabels(ax)
savefig(fig, os.path.join(OUT, 'Fig_recovery3d_all.tiff'))

for W in WEIGHTS:
    fig = plt.figure(figsize=(7.2, 6.4))
    ax = fig.add_axes([-0.04, 0.0, 0.86, 1.0], projection='3d', computed_zorder=False)
    ax.set_proj_type('ortho')
    draw_panel(ax, W, None)
    shift_ylabels(ax)
    cax = fig.add_axes([0.84, 0.24, 0.035, 0.52])
    cb = fig.colorbar(cm.ScalarMappable(norm=NORM, cmap=CMAP), cax=cax)
    cb.set_label('Time (years)', fontsize=FS_LABEL)
    cb.ax.tick_params(labelsize=FS_TICK, direction='in')
    savefig(fig, os.path.join(OUT, f'Fig_recovery3d_{W}kg.tiff'))
