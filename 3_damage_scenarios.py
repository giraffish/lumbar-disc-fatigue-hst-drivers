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
OUT = outdir('3_damage_scenarios')
COLORS = {0:'black', 2:'#1f77b4', 3:'#2ca02c', 4:'#ff7f0e', 5:'#d62728'}
A_CAL, M0_CAL, B_CAL, R2_CAL, _ = calibrate_ab()
print('='*72); print('STEP 4  Driving stress'); print('='*72)
print(f'  Calibrated: a = {A_CAL:.4f},  M0 = {M0_CAL:.4f} MPa,  b = {B_CAL:.5f},  R2 = {R2_CAL:.4f}')
print(f'  Upper-body mass = {UPPER_BODY_FRACTION}W;  sigma_max = m(g + k*a_z)/A,  sigma_m = m*g/A,  k = {TRANSMISSIBILITY}')
print(f'  A = {AREA_L4L5} mm^2;  cycles/day = t x 3600 x {FREQ_DRIVE:.0f} Hz')
print(f'  Duty days {DUTY_DAYS}/y (walking 365/y), driving from age {AGE_START}, D_fail = {D_FAIL}')
print(f'\n  {"W(kg)":>6}{"az":>6}{"sm(MPa)":>10}{"sa(MPa)":>10}{"smax(MPa)":>11}{"alpha":>9}{"Nf":>13}')
rows_s = []
for W in WEIGHTS:
    for az in ACCELERATIONS:
        sx, sm = drive_stress(W, az); Nf, al = nf_of(sx, sm, B_CAL)
        print(f'  {W:6d}{az:6.1f}{sm:10.4f}{sx-sm:10.5f}{sx:11.4f}{al:9.4f}{Nf:13.3e}')
        rows_s.append([W, az, f'{sm:.4f}', f'{sx-sm:.5f}', f'{sx:.4f}', f'{al:.4f}', f'{Nf:.4e}'])
with open(os.path.join(OUT,'Table_driving_stress.csv'),'w',newline='',encoding='utf-8-sig') as fp:
    cw = csv.writer(fp); cw.writerow(['weight (kg)','az (m/s2)','sigma_m','sigma_a','sigma_max','alpha','Nf']); cw.writerows(rows_s)

print('\n'+'='*72); print('STEP 5  Threshold age for 48 scenarios (y)'); print('='*72)
FAIL_WALK = simulate(B_CAL)
TAB = {}; rows = []
print(f'  {"scenario":<11}' + ''.join(f'{a:>10.1f}' for a in ACCELERATIONS) + '   (m/s^2)')
for W in WEIGHTS:
    for h in HOURS:
        line = f'  {W}kg {h}h    '
        for az in ACCELERATIONS:
            v = simulate(B_CAL, hours=h, weight=W, az=az); TAB[(W,h,az)] = v
            line += f'{v:10.2f}'; rows.append([W, h, az, f'{v:.2f}'])
        print(line)
with open(os.path.join(OUT,'Table_failure_age.csv'),'w',newline='',encoding='utf-8-sig') as fp:
    cw = csv.writer(fp); cw.writerow(['weight (kg)','hours/day','az (m/s2)','threshold age (years)']); cw.writerows(rows)
az0, az1, azm = ACCELERATIONS[0], ACCELERATIONS[-1], ACCELERATIONS[1]
h0, h1 = HOURS[0], HOURS[-1]
print(f'\n  Walking only = {FAIL_WALK:.2f} y')
print(f'  Vibration {az0}->{az1} (70kg,3h): {TAB[(70,3,az0)]:.2f} -> {TAB[(70,3,az1)]:.2f}  ({TAB[(70,3,az1)]-TAB[(70,3,az0)]:+.2f} y)')
print(f'  Duration {h0}->{h1}h (70kg,{azm}): {TAB[(70,h0,azm)]:.2f} -> {TAB[(70,h1,azm)]:.2f}  ({TAB[(70,h1,azm)]-TAB[(70,h0,azm)]:+.2f} y)')
print(f'  Body mass 60->90 ({azm},3h): {TAB[(60,3,azm)]:.2f} -> {TAB[(90,3,azm)]:.2f}  ({TAB[(90,3,azm)]-TAB[(60,3,azm)]:+.2f} y)')
print(f'  Best -> worst: {TAB[(60,h0,az0)]:.2f} -> {TAB[(90,h1,az1)]:.2f}  (span {TAB[(60,h0,az0)]-TAB[(90,h1,az1)]:.2f} y)')
d1 = [TAB[(W,h,az0)]-TAB[(W,h,azm)] for W in WEIGHTS for h in HOURS]
d2 = [TAB[(W,h,azm)]-TAB[(W,h,az1)] for W in WEIGHTS for h in HOURS]
print(f'  {az0}->{azm} mean drop {np.mean(d1):.2f} y ({min(d1):.2f}-{max(d1):.2f});  '
      f'{azm}->{az1} mean drop {np.mean(d2):.2f} y ({min(d2):.2f}-{max(d2):.2f})')

print('\n  Damage curves:')
W_TITLE = WEIGHTS[0]
for W in WEIGHTS:
    fig, axes = plt.subplots(1, len(ACCELERATIONS), figsize=(8*len(ACCELERATIONS),7))
    for j, az in enumerate(ACCELERATIONS):
        ax = axes[j]
        for h in [0]+HOURS:
            Ag, Dm, _ = simulate(B_CAL, hours=h, weight=W, az=az, curve=True)
            keep = Dm<=D_FAIL
            if (~keep).any(): keep[np.argmax(~keep)] = True
            ax.plot(Ag[keep], Dm[keep], color=COLORS[h], lw=2.6,
                    label='Walking only' if h==0 else f'{h} h/day driving')
        ax.set_xlabel('Age (years)', fontsize=28); ax.set_ylabel('Damage', fontsize=28)
        if W == W_TITLE:
            ax.set_title(f'$a_z$ = {az} m/s$^2$', fontsize=34, fontweight='bold', pad=14)
            if j==0: ax.legend(loc='upper left', fontsize=24, frameon=False,
                               labelspacing=0.3, handlelength=1.6, handletextpad=0.6)
        ax.set_xlim(0,90); ax.set_ylim(0,0.8)
        ax.set_xticks(np.arange(0,91,10)); ax.set_yticks(np.arange(0,0.81,0.2))
        ax.tick_params(labelsize=24, width=1.6, length=8, direction='in')
        for sp in ax.spines.values(): sp.set_linewidth(1.6)
    plt.tight_layout(); savefig(fig, os.path.join(OUT,f'Fig_damage_{W}kg.tiff'))
fig, axes = plt.subplots(1, len(HOURS), figsize=(6*len(HOURS),5.6), sharey=True)
for j, h in enumerate(HOURS):
    for az, mk in zip(ACCELERATIONS, ['o','^','s']):
        axes[j].plot(WEIGHTS, [TAB[(W,h,az)] for W in WEIGHTS], marker=mk, lw=2, ms=9,
                     label=f'{az} m/s$^2$')
    axes[j].set_xlabel('Body mass (kg)', fontsize=19)
    axes[j].set_title(f'{h} h/day', fontsize=19)
    axes[j].tick_params(labelsize=16, direction='in', width=1.5, length=7)
    for sp in axes[j].spines.values(): sp.set_linewidth(1.5)
axes[0].set_ylabel('Threshold age (years)', fontsize=19)
axes[0].legend(fontsize=15, frameon=False)
plt.tight_layout(); savefig(fig, os.path.join(OUT,'Fig_failure_age_summary.tiff'))
