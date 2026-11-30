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

import csv
OUT = outdir('8_retirement_damage')
RET_AGES  = [55, 60, 63]
RET_MAIN  = 60
COL = {0.2:'#1f77b4', 0.4:'#2ca02c', 0.6:'#d62728'}
MK  = {0.2:'o', 0.4:'^', 0.6:'s'}

def simulate_ret(b, hours=0., weight=70., az=0.4, r=R_RECOVERY, duty=None, k=None,
                 freq=None, spec=None, max_age=MAX_AGE, retire=None, curve=False):
    duty = DUTY_DAYS if duty is None else duty
    freq = FREQ_DRIVE if freq is None else freq
    spec = WALK_SPEC if spec is None else spec
    retire = 1e9 if retire is None else retire
    blocks = [(c,)+nf_of(sx,sm,b) for c,sx,sm in spec]
    sx_d, sm_d = drive_stress(weight, az, k); Nf_d, al_d = nf_of(sx_d, sm_d, b)
    n_d = hours*3600.*freq
    ne = Dr = 0.; al_p, Nf_p = blocks[0][2], blocks[0][1]
    fail = None; prev = 0.; ages=[0.]; dam=[0.]
    for day in range(int(max_age*365)):
        age = day/365.
        base = steps_of(age)/STEPS_PER_GAIT
        blk = [(c*base, Nf, al) for c, Nf, al in blocks]
        if hours>0 and AGE_START <= age < retire and (day%365)<duty:
            blk.append((n_d, Nf_d, al_d))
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

A_CAL, M0_CAL, B_CAL, R2_CAL, _ = calibrate_ab()
print('='*72); print('STEP 6  Retirement: cumulative damage over the career'); print('='*72)
print(f'  Calibrated: a = {A_CAL:.4f},  M0 = {M0_CAL:.4f} MPa,  b = {B_CAL:.5f},  R2 = {R2_CAL:.4f}')
print(f'  Driving from age {AGE_START}, {DUTY_DAYS} duty days/y, walking only after retirement at {RET_MAIN}')
print(f'  Model and calibration unchanged; retirement only changes loading after age {RET_MAIN}\n')

def curve_of(**kw): return simulate_ret(B_CAL, curve=True, max_age=100, **kw)
def D_at(ages, **kw):
    Ag, Dm, fail = curve_of(**kw)
    return [float(np.interp(a, Ag, Dm)) for a in ages], fail

BASE_D, BASE_FAIL = D_at(RET_AGES, hours=0)
print('  General population (walking only):  ' + '  '.join(f'D({a}) = {d:.3f}' for a,d in zip(RET_AGES,BASE_D))
      + f'   threshold age {BASE_FAIL:.2f} y\n')

TAB = {}; rows = []
print(f'  48 scenarios: cumulative damage D at retirement ({RET_MAIN} y)')
print(f'  {"scenario":<11}' + ''.join(f'{az:>10.1f}' for az in ACCELERATIONS) + '   (m/s^2)')
for W in WEIGHTS:
    for h in HOURS:
        line = f'  {W}kg {h}h    '
        for az in ACCELERATIONS:
            ds, fail_cont = D_at(RET_AGES, hours=h, weight=W, az=az)
            fail_ret = simulate_ret(B_CAL, hours=h, weight=W, az=az, retire=RET_MAIN, max_age=140)
            TAB[(W,h,az)] = (ds, fail_cont, fail_ret)
            line += f'{ds[RET_AGES.index(RET_MAIN)]:10.3f}'
            rows.append([W, h, az] + [f'{d:.4f}' for d in ds]
                        + [f'{ds[i]-BASE_D[i]:.4f}' for i in range(len(RET_AGES))]
                        + [f'{fail_cont:.2f}', f'{fail_ret:.2f}' if fail_ret else '>140'])
        print(line)
with open(os.path.join(OUT,'Table_retirement_damage.csv'),'w',newline='',encoding='utf-8-sig') as fp:
    cw = csv.writer(fp)
    cw.writerow(['weight (kg)','hours/day','az (m/s2)'] + [f'D at {a}' for a in RET_AGES]
                + [f'excess D at {a}' for a in RET_AGES]
                + ['threshold age, driving continued (years)', f'threshold age, retiring at {RET_MAIN} (years)'])
    cw.writerows(rows)

i60 = RET_AGES.index(RET_MAIN)
inc = {k: v[0][i60]-BASE_D[i60] for k,v in TAB.items()}
before = sorted([(k,v[1]) for k,v in TAB.items() if v[1] <= RET_MAIN], key=lambda x:x[1])
print(f'\n  Occupational increment dD({RET_MAIN} y): {min(inc.values()):.3f} ~ {max(inc.values()):.3f}')
print(f'  Threshold crossed before retirement: {len(before)}/48 (all at 0.6 m/s^2)')
for k,f in before: print(f'     {k[0]}kg {k[1]}h {k[2]} m/s^2 -> {f:.2f} y')
gain = [(k, v[2]-v[1]) for k,v in TAB.items() if v[1] > RET_MAIN and v[2]]
print(f'  Retirement delays threshold age by {min(g for _,g in gain):.2f} ~ {max(g for _,g in gain):.2f} y')

fig, axes = plt.subplots(1, len(HOURS), figsize=(6*len(HOURS), 5.6), sharey=True)
for j, h in enumerate(HOURS):
    ax = axes[j]
    for az in ACCELERATIONS:
        ax.plot(WEIGHTS, [TAB[(W,h,az)][0][i60] for W in WEIGHTS],
                marker=MK[az], color=COL[az], lw=2, ms=9, label=f'{az} m/s$^2$')
    ax.axhline(BASE_D[i60], color='black', ls='--', lw=1.6, zorder=1)
    ax.axhline(D_FAIL, color='gray', ls=':', lw=1.6, zorder=1)
    if j == 0:
        ax.text(61, BASE_D[i60]-0.035, 'Walking only', fontsize=13)
        ax.text(61, D_FAIL+0.015, '$D$ = 0.8', fontsize=13, color='gray')
    ax.set_xlabel('Body mass (kg)', fontsize=19)
    ax.set_title(f'{h} h/day', fontsize=19)
    ax.set_xticks(WEIGHTS); ax.set_xlim(55,95); ax.set_ylim(0.5,1.03)
    ax.tick_params(labelsize=16, direction='in', width=1.5, length=7)
    for sp in ax.spines.values(): sp.set_linewidth(1.5)
axes[0].set_ylabel(f'Damage at age {RET_MAIN}', fontsize=19)
axes[0].legend(fontsize=15, frameon=False, loc='upper left')
plt.tight_layout(); savefig(fig, os.path.join(OUT,'Fig_damage_at_retirement.tiff'))

FS_LAB, FS_TICK, FS_LEG, FS_ANN = 26, 22, 18, 20
def style(ax, xminor=None, yminor=None, lw=2.0, pad=12, fs_tick=FS_TICK):
    if xminor: ax.xaxis.set_minor_locator(MultipleLocator(xminor))
    if yminor: ax.yaxis.set_minor_locator(MultipleLocator(yminor))
    ax.tick_params(axis='both', which='major', labelsize=fs_tick, width=lw,
                   length=9, direction='in', pad=pad)
    ax.tick_params(axis='both', which='minor', width=lw, length=6, direction='in')
    for sp in ax.spines.values(): sp.set_linewidth(lw)

CASES = [(60, 2, 0.2, '(a) 60 kg, 0.2 m/s$^2$, 2 h/day'),
         (80, 5, 0.4, '(b) 80 kg, 0.4 m/s$^2$, 5 h/day'),
         (90, 5, 0.6, '(c) 90 kg, 0.6 m/s$^2$, 5 h/day')]
fig, axes = plt.subplots(1, 3, figsize=(24, 6.6))
for ax, (W, h, az, ttl) in zip(axes, CASES):
    AgW, DmW, _  = curve_of(hours=0)
    AgC, DmC, fc = curve_of(hours=h, weight=W, az=az)
    AgR, DmR, fr = curve_of(hours=h, weight=W, az=az, retire=RET_MAIN)
    def clip08(A, Dm, a_min=None):
        m = (A <= 85) & (Dm <= D_FAIL)
        if a_min is not None: m = m & (A >= a_min)
        a, d = A[m], Dm[m]
        if np.any(Dm > D_FAIL):
            k = int(np.argmax(Dm > D_FAIL))
            if k > 0 and (a_min is None or A[k] >= a_min):
                a0, a1, d0, d1 = A[k-1], A[k], Dm[k-1], Dm[k]
                a = np.append(a, a0 + (D_FAIL-d0)*(a1-a0)/(d1-d0))
                d = np.append(d, D_FAIL)
        return a, d
    ax.plot(*clip08(AgW, DmW), color='black', lw=3.0, label='Walking only')
    ax.plot(*clip08(AgC, DmC, a_min=RET_MAIN), color='red', lw=3.0, ls='--',
            label='Driving continued')
    ax.plot(*clip08(AgR, DmR), color='red', lw=3.0, label=f'Retiring at {RET_MAIN}')
    ax.axvline(RET_MAIN, color='gray', ls='--', lw=1.8)

    if fc > RET_MAIN:
        for xa in (fc, fr):
            ax.plot([xa], [D_FAIL], 'o', ms=13, mfc='white', mec='red', mew=2.6,
                    zorder=7, clip_on=False)
        ax.text(83, 0.07, f'+{fr-fc:.1f} years', ha='right',
                fontsize=FS_ANN, color='red')
    else:
        ax.plot([fc], [D_FAIL], 'o', ms=13, mfc='white', mec='red', mew=2.6,
                zorder=7, clip_on=False)
        ax.text(83, 0.07, f'{fc:.1f} years', ha='right',
                fontsize=FS_ANN, color='red')
    ax.text(RET_MAIN+1.8, 0.02, 'Retirement', fontsize=FS_ANN, color='gray', rotation=90)
    ax.set_xlabel('Age (years)', fontsize=FS_LAB, labelpad=12)
    ax.set_title(ttl, fontsize=FS_LAB, pad=12)
    ax.set_xlim(0, 85); ax.set_ylim(0, 0.8)
    ax.set_xticks(np.arange(0, 90, 20)); ax.set_yticks(np.arange(0, 0.81, 0.2))
    style(ax, xminor=10, yminor=0.1)
    print(f'  {W} kg, {az} m/s2, {h} h/day: threshold {fc:.2f} -> {fr:.2f} ({fr-fc:+.2f})')
axes[0].set_ylabel('Damage', fontsize=FS_LAB, labelpad=12)
axes[0].legend(fontsize=FS_LEG, loc='upper left', frameon=False)
plt.tight_layout(pad=1.2)
savefig(fig, os.path.join(OUT,'Fig_retirement_trajectories.tiff'))
