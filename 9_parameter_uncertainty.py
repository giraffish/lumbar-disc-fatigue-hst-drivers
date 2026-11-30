# -*- coding: utf-8 -*-
import sys, io, os
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize, minimize_scalar
from matplotlib.ticker import MultipleLocator
import warnings; warnings.filterwarnings('ignore')

import logging, matplotlib.font_manager as _fm
logging.getLogger('matplotlib.font_manager').setLevel(logging.ERROR)
_avail = {f.name for f in _fm.fontManager.ttflist}
for _cand in ['Times New Roman', 'Liberation Serif', 'Nimbus Roman',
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
    fig.savefig(path.replace('.tiff', '.png'), dpi=150, bbox_inches='tight', facecolor='white')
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
    g0 = (M0_SN, A_PAR)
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

FS_LAB, FS_TICK, FS_LEG, FS_ANN = 26, 22, 18, 20
def style(ax, xminor=None, yminor=None, lw=2.0, pad=12, fs_tick=FS_TICK):
    if xminor: ax.xaxis.set_minor_locator(MultipleLocator(xminor))
    if yminor: ax.yaxis.set_minor_locator(MultipleLocator(yminor))
    ax.tick_params(axis='both', which='major', labelsize=fs_tick, width=lw,
                   length=9, direction='in', pad=pad)
    ax.tick_params(axis='both', which='minor', width=lw, length=6, direction='in')
    for sp in ax.spines.values(): sp.set_linewidth(lw)

import csv
OUT = outdir('9_parameter_uncertainty')
R_SET = [0.40, 0.45, 0.50, 0.55, 0.60]
R_BASE = 0.50

print('='*72); print('STEP 7  r-b compensation line: equivalent parameter sets and prediction bands'); print('='*72)
print('  For each r, a, M0, b are recalibrated along the M0^beta/a contour; S-N fit unchanged')
print(f'  Calibration set: two L4-L5 datasets, {len(POP_PTS)} points\n')
print(f'  {"r":>6}{"a":>11}{"M0":>11}{"b":>11}{"R2":>12}{"RMSE":>11}{"walk":>10}')
FIT = {}
for r in R_SET:
    M0_0, A_0 = fit_sn()[0], fit_sn()[1]
    globals()['M0_SN'], globals()['A_PAR'] = M0_0, A_0
    a, M0, b, r2, rmse = calibrate_ab(r=r)
    globals()['A_PAR'], globals()['M0_SN'] = a, M0
    fw = simulate(b, r=r)
    grid = {(w, az, h): simulate(b, hours=h, weight=w, az=az, r=r)
            for w in WEIGHTS for az in ACCELERATIONS for h in HOURS}
    FIT[r] = dict(a=a, M0=M0, b=b, r2=r2, rmse=rmse, walk=fw, grid=grid)
    print(f'  {r:6.2f}{a:11.4f}{M0:11.4f}{b:11.5f}{r2:12.6f}{rmse:11.6f}{fw:10.2f}')

KEYS = [(w, az, h) for w in WEIGHTS for az in ACCELERATIONS for h in HOURS]
LO = {k: min(FIT[r]['grid'][k] for r in R_SET) for k in KEYS}
HI = {k: max(FIT[r]['grid'][k] for r in R_SET) for k in KEYS}
WID = [HI[k]-LO[k] for k in KEYS]
print(f'\n  Band width of threshold age, 48 scenarios: {min(WID):.2f} ~ {max(WID):.2f} y (mean {np.mean(WID):.2f})')

def eff(k_hi, k_lo):
    v = [FIT[r]['grid'][k_hi]-FIT[r]['grid'][k_lo] for r in R_SET]
    return min(v), max(v), FIT[R_BASE]['grid'][k_hi]-FIT[R_BASE]['grid'][k_lo]
print('\n  Main effects (years earlier):')
for nm, kh, kl in [('Vibration 0.2->0.6 (80 kg, 2 h)', (80,0.2,2), (80,0.6,2)),
                   ('Body mass 60->90  (0.4, 3 h)',    (60,0.4,3), (90,0.4,3)),
                   ('Duration 2->5 h  (70 kg, 0.4)',  (70,0.4,2), (70,0.4,5))]:
    lo, hi, b0 = eff(kh, kl)
    print(f'    {nm:<32} base {b0:5.2f}   [{lo:5.2f}, {hi:5.2f}]')

def rank(x):
    s = sorted(range(len(x)), key=lambda i: x[i]); rk = [0]*len(x)
    for p, i in enumerate(s): rk[i] = p
    return rk
rb = rank([FIT[R_BASE]['grid'][k] for k in KEYS]); n = len(KEYS)
print('\n  Spearman rho of the 48-scenario ranking vs r = 0.50:')
for r in R_SET:
    rv = rank([FIT[r]['grid'][k] for k in KEYS])
    d = sum((x-y)**2 for x, y in zip(rb, rv))
    print(f'    r = {r:.2f}: rho = {1-6*d/(n*(n*n-1)):.4f}')

print('\n  Loss of population fit when r varies at fixed b (as in Table 3):')
a0, M00, b0c = FIT[R_BASE]['a'], FIT[R_BASE]['M0'], FIT[R_BASE]['b']
globals()['A_PAR'], globals()['M0_SN'] = a0, M00
for r in R_SET:
    Ag, Dm, _ = simulate(b0c, r=r, curve=True, max_age=85)
    mse = np.mean((np.interp(AGE_D, Ag, Dm)-DAM_D)**2)
    print(f'    r = {r:.2f}: R2 = {1-mse/VAR_D:+.4f}   threshold age = {simulate(b0c,hours=3.,weight=70.,az=0.4,r=r):.2f}')

print('\n  Intervention (b fixed at its calibrated value, r + 0.1; 70 kg, 0.4 m/s^2, 3 h/day):')
print(f'    {"r0":>8}{"b":>10}{"age(r0)":>11}{"age(r0+0.1)":>14}{"delay":>9}')
INTERV = []
for r0 in [r for r in R_SET if r + 0.1 <= max(R_SET) + 1e-9]:
    globals()['A_PAR'], globals()['M0_SN'] = FIT[r0]['a'], FIT[r0]['M0']
    b0 = FIT[r0]['b']
    f0 = simulate(b0, hours=3., weight=70., az=0.4, r=r0)
    f1 = simulate(b0, hours=3., weight=70., az=0.4, r=r0+0.1)
    INTERV.append((r0, b0, f0, f1))
    print(f'    {r0:8.2f}{b0:10.5f}{f0:11.2f}{f1:14.2f}{f1-f0:+9.2f}')
d = [x[3]-x[2] for x in INTERV]
print(f'    -> delay {min(d):.2f} ~ {max(d):.2f} y, independent of the position on the compensation line')

with open(os.path.join(OUT,'Table_uncertainty.csv'),'w',newline='',encoding='utf-8-sig') as fp:
    cw = csv.writer(fp)
    cw.writerow(['weight (kg)','az (m/s2)','hours/day','threshold age at r = 0.50 (years)',
                 'minimum over r (years)','maximum over r (years)','width (years)'])
    for k in KEYS:
        cw.writerow([k[0],k[1],k[2],f'{FIT[R_BASE]["grid"][k]:.2f}',
                     f'{LO[k]:.2f}',f'{HI[k]:.2f}',f'{HI[k]-LO[k]:.2f}'])
print(f'  -> Table_uncertainty.csv')

COL = {2:'#1f77b4', 3:'#2ca02c', 4:'#ff7f0e', 5:'#d62728'}
MK  = {2:'o', 3:'^', 4:'s', 5:'D'}
fig, axes = plt.subplots(1, 3, figsize=(24, 6.6), sharey=True)
for ax, az in zip(axes, ACCELERATIONS):
    for h in HOURS:
        lo = [LO[(w,az,h)] for w in WEIGHTS]; hi = [HI[(w,az,h)] for w in WEIGHTS]
        bs = [FIT[R_BASE]['grid'][(w,az,h)] for w in WEIGHTS]
        ax.fill_between(WEIGHTS, lo, hi, color=COL[h], alpha=0.25, lw=0)
        ax.plot(WEIGHTS, bs, '-', color=COL[h], lw=2.6, marker=MK[h], ms=11,
                mfc=COL[h], mec=COL[h], label=f'{h} h/day')
    ax.set_xlabel('Body mass (kg)', fontsize=FS_LAB, labelpad=12)
    ax.set_title(f'{az} m/s$^2$', fontsize=FS_LAB, pad=12)
    ax.set_xlim(55, 95); ax.set_xticks(WEIGHTS)
    ax.set_ylim(48, 82); ax.set_yticks([50, 60, 70, 80])
    style(ax, xminor=5, yminor=5)
axes[0].set_ylabel('Predicted threshold age (years)', fontsize=FS_LAB, labelpad=12)
axes[0].legend(fontsize=FS_LEG, loc='lower left', frameon=False)
plt.tight_layout(pad=1.2)
savefig(fig, os.path.join(OUT,'Fig_uncertainty_band.tiff'))
