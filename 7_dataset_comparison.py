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

FS_LAB, FS_TICK, FS_LEG, FS_ANN = 26, 22, 18, 14
def style(ax, xminor=None, yminor=None, lw=2.0, pad=12, fs_tick=FS_TICK):
    if xminor: ax.xaxis.set_minor_locator(MultipleLocator(xminor))
    if yminor: ax.yaxis.set_minor_locator(MultipleLocator(yminor))
    ax.tick_params(axis='both', which='major', labelsize=fs_tick, width=lw,
                   length=9, direction='in', pad=pad)
    ax.tick_params(axis='both', which='minor', width=lw, length=6, direction='in')
    for sp in ax.spines.values(): sp.set_linewidth(lw)

def wgt(counts, nlevels):
    w = np.linspace(0, 1, nlevels); c = np.array(counts, float)
    return float((c*w).sum()/c.sum())
POP_LAW = [(40, wgt([215,62,103,14,2],5)), (50, wgt([168,72,175,54,3],5)),
           (60, wgt([86,33,161,45,11],5)), (65, wgt([52,22,149,78,17],5))]
POP_ANT = [(1,0.),(3.5,0.),(10,0.),(20,wgt([10,8,2,0],4)),(32.5,wgt([2,12,6,0],4)),
           (50,wgt([0,7,6,4],4)),(70,wgt([0,0,13,6],4))]
POP_MIL = [(5,0.),(15,wgt([36,7,0,0],4)),(25,wgt([43,19,5,0],4)),(35,wgt([22,51,14,4],4)),
           (45,wgt([5,84,50,12],4)),(55,wgt([7,40,42,11],4)),(65,wgt([1,7,22,35],4)),
           (70,wgt([1,5,35,30],4))]
POP_SOO = [(24.5,wgt([0,29,11,5,5],5)),(34.5,wgt([9,93,71,25,2],5)),(44.5,wgt([1,16,61,35,12],5)),
           (54.5,wgt([0,14,82,51,18],5)),(64.5,wgt([0,7,63,122,73],5)),(75,wgt([0,3,20,49,33],5))]

import csv
OUT = outdir('7_dataset_comparison')
SETS = [('L4-L5 level-specific, general population',
         [(a,(g-1)/4) for a,g in POP_KIN] + POP_MAC, 'o', 'black', 'black'),
        ('All lumbar levels, general population',
         POP_LAW + POP_ANT + POP_MIL,                 '^', 'none',  '#404040'),
        ('All lumbar levels, patients with low back pain',
         POP_SOO,                                     's', 'none',  '#808080')]
print('='*72); print('Calibration on different datasets (robustness)'); print('='*72)
_A, _D, _V = AGE_D.copy(), DAM_D.copy(), VAR_D
R = {}
for nm, pts, *_ in SETS:
    p = sorted(pts)
    globals()['AGE_D'] = np.array([q[0] for q in p])
    globals()['DAM_D'] = np.array([q[1] for q in p])
    globals()['VAR_D'] = np.mean((DAM_D-DAM_D.mean())**2)
    aa, mm, bb, r2c, rm = calibrate_ab()
    Ag, Dm, fw = simulate(bb, curve=True)
    R[nm] = dict(a=aa, M0=mm, b=bb, r2=r2c, rmse=rm, fw=fw, pts=p, Ag=Ag.copy(), Dm=Dm.copy())
globals()['AGE_D'], globals()['DAM_D'], globals()['VAR_D'] = _A, _D, _V
print(f'  {"dataset":<48}{"n":>6}{"a":>9}{"M0":>9}{"b":>9}{"R2":>9}{"RMSE":>9}{"walk":>9}')
rows=[]
for nm, *_ in SETS:
    d = R[nm]
    print(f'  {nm:<48}{len(d["pts"]):>6}{d["a"]:9.2f}{d["M0"]:9.2f}{d["b"]:9.4f}'
          f'{d["r2"]:9.4f}{d["rmse"]:9.4f}{d["fw"]:9.2f}')
    rows.append([nm, len(d['pts']), f'{d["a"]:.3f}', f'{d["M0"]:.3f}', f'{d["b"]:.5f}',
                 f'{d["r2"]:.4f}', f'{d["rmse"]:.4f}', f'{d["fw"]:.2f}'])
print(f'\n  Threshold age, reference case (70 kg, {ACCELERATIONS[1]} m/s^2):')
print(f'  {"dataset":<48}' + ''.join(f'{h:>9d}h' for h in HOURS))
for idx,(nm, *_) in enumerate(SETS):
    d = R[nm]
    globals()['A_PAR'], globals()['M0_SN'] = d['a'], d['M0']
    out = [simulate(d['b'], hours=h, weight=70, az=ACCELERATIONS[1]) for h in HOURS]
    print(f'  {nm:<48}' + ''.join(f'{o:10.2f}' for o in out))
    rows[idx] += [f'{o:.2f}' for o in out]
with open(os.path.join(OUT,'Table_dataset_compare.csv'),'w',newline='',encoding='utf-8-sig') as fp:
    cw=csv.writer(fp); cw.writerow(['calibration set','n points','a','M0 (MPa)','b','R2','RMSE',
                                    'walking-only age']+[f'{h} h/day' for h in HOURS]); cw.writerows(rows)

fig, axes = plt.subplots(1, 3, figsize=(21,6.6), sharey=True)
for j,(nm, pts, mk, fc, ec) in enumerate(SETS):
    ax = axes[j]; d = R[nm]
    ax.scatter([p[0] for p in d['pts']], [p[1] for p in d['pts']], marker=mk, s=120,
               facecolors=fc, edgecolors=ec, lw=1.9, zorder=6)
    m = d['Ag']<=85
    ax.plot(d['Ag'][m], d['Dm'][m], 'r-', lw=3.0, zorder=4)
    ax.set_xlabel('Age (years)', fontsize=24, labelpad=12)
    if j==0: ax.set_ylabel('Damage', fontsize=24, labelpad=12)
    ax.set_title(f'({chr(97+j)}) {nm}\n$R^2$ = {d["r2"]:.3f},  $a$ = {d["a"]:.1f},  $b$ = {d["b"]:.3f}',
                 fontsize=16, pad=12)
    ax.set_xlim(0,85); ax.set_ylim(0,1.0)
    ax.set_xticks(np.arange(0,90,20)); ax.set_yticks(np.arange(0,1.01,0.2))
    style(ax, xminor=10, yminor=0.1, fs_tick=20)
plt.tight_layout(); savefig(fig, os.path.join(OUT,'Fig_dataset_compare.tiff'))
