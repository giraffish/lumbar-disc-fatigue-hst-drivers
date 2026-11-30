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
OUT = outdir('4_parameters_sensitivity')
A_CAL, M0_CAL, B_CAL, R2_CAL, RMSE_CAL = calibrate_ab()
FAIL_WALK = simulate(B_CAL)
print('='*72); print('(a) Model parameters'); print('='*72)
PAR = [('sigma_u','MPa',f'{SIGMA_U:.2f}','Assumed, after Motiwale et al.'),
       ('beta','-',f'{BETA:.4f}','Fitted to corrected S-N data'),
       ('M0^beta/a','-',f'{SN_COMB:.3f}','Identified combination from S-N data'),
       ('a','-',f'{A_CAL:.4f}','Jointly calibrated on L4-L5 population data'),
       ('M0','MPa',f'{M0_CAL:.4f}','= (M0^beta/a * a)^(1/beta)'),
       ('b','-',f'{B_CAL:.5f}','Jointly calibrated on L4-L5 population data'),
       ('r','-',f'{R_RECOVERY:.2f}','Assumed, after Motiwale et al.'),
       ('D_fail','-',f'{D_FAIL:.2f}','Model-defined endpoint'),
       ('A','mm^2',f'{AREA_L4L5:.0f}','Assumed cross-sectional area'),
       ('f','Hz',f'{FREQ_DRIVE:.0f}','Representative simulation frequency'),
       ('k','-',f'{TRANSMISSIBILITY:.2f}','Assumed seat-to-spine transmissibility'),
       ('duty days','d/a',f'{DUTY_DAYS:.0f}','Assumed working days per year')]
print(f'  {"parameter":<12}{"unit":<8}{"value":>12}   source')
for n,u,v,s in PAR: print(f'  {n:<12}{u:<8}{v:>12}   {s}')
with open(os.path.join(OUT,'Table_parameters.csv'),'w',newline='',encoding='utf-8-sig') as fp:
    cw=csv.writer(fp); cw.writerow(['parameter','unit','value','source']); cw.writerows(PAR)
print(f'\n  S-N R2(log) = {R2_SN:.4f};  population R2 = {R2_CAL:.4f}, RMSE = {RMSE_CAL:.4f}')
print(f'  Walking-only threshold age = {FAIL_WALK:.2f} y')

BW, BAZ, BH = 70, ACCELERATIONS[1], 3
base = simulate(B_CAL, hours=BH, weight=BW, az=BAZ)
print('\n'+'='*72); print(f'(b) +-20% sensitivity  baseline {BW} kg / {BAZ} m/s2 / {BH} h  -> {base:.2f} y'); print('='*72)
print('  SI = |(dL/L0) / (dP/P0)|')
CASES = [('Vibration acceleration', dict(az=BAZ*0.8),        dict(az=BAZ*1.2),        BAZ),
         ('Driving duration',       dict(hours=BH*0.8),      dict(hours=BH*1.2),      BH),
         ('Body mass',              dict(weight=BW*0.8),     dict(weight=BW*1.2),     BW),
         ('Recovery factor',        dict(r=R_RECOVERY*0.8),  dict(r=R_RECOVERY*1.2),  R_RECOVERY)]
rows=[]
for nm, klo, khi, p0 in CASES:
    kw = dict(hours=BH, weight=BW, az=BAZ)
    L1 = simulate(B_CAL, **{**kw, **klo}); L2 = simulate(B_CAL, **{**kw, **khi})
    si = abs((L2-L1)/base)/0.4
    print(f'  {nm:<24}{L1:8.2f} -> {L2:8.2f}    SI = {si:.3f}')
    rows.append([nm, f'{p0:g}', f'{p0*0.8:g}-{p0*1.2:g}', f'{L1:.2f}', f'{L2:.2f}', f'{L2-L1:.2f}', f'{si:.3f}'])
with open(os.path.join(OUT,'Table_sensitivity.csv'),'w',newline='',encoding='utf-8-sig') as fp:
    cw=csv.writer(fp); cw.writerow(['parameter','baseline','range','L- (years)','L+ (years)','difference','SI']); cw.writerows(rows)

print('\n'+'='*72); print('(c) Load assumption sensitivity'); print('='*72)
rows=[]
for lbl, key, vals in [('Duty days per year','duty',[365,300,250,240,200]),
                       ('Transmissibility k','k',[1.0,1.55,2.0]),
                       ('Frequency (Hz)','freq',[4,5,6.3,8])]:
    for v in vals:
        out = [simulate(B_CAL, hours=h, weight=BW, az=BAZ, **{key:v}) for h in HOURS]
        print(f'  {lbl} = {v:<6}: ' + '  '.join(f'{h}h={x:.2f}' for h,x in zip(HOURS,out)))
        rows.append([lbl, v] + [f'{x:.2f}' for x in out])
with open(os.path.join(OUT,'Table_load_assumptions.csv'),'w',newline='',encoding='utf-8-sig') as fp:
    cw=csv.writer(fp); cw.writerow(['assumption','value']+[f'{h} h/day' for h in HOURS]); cw.writerows(rows)

print('\n'+'='*72); print('(d) Identifiability of a and M0: scan along the M0^beta/a contour'); print('='*72)
print(f'  S-N identifies only M0^beta/a = {SN_COMB:.3f}; the S-N fit is unchanged along the contour')
print(f'  alpha >= 0 (walking) gives a <= {A_UPPER:.3f}')
print(f'\n  {"c":>7}{"M0":>10}{"a":>10}{"S-N R2":>10}{"alpha":>9}{"b*":>9}{"pop R2":>10}{"walk":>9}')
rows=[]
for c in [0.80,0.85,0.90,0.95,1.00,1.05,1.10,1.15,1.20]:
    ac = c*A_CAL
    if ac >= A_UPPER:
        print(f'  {c:7.2f}{"":>10}{ac:10.3f}   outside alpha>=0'); continue
    globals()['A_PAR'], globals()['M0_SN'] = ac, m0_from_a(ac)
    lp,lo = np.log10(nf_sn(SN_DATA[:,1],M0_SN,ac,BETA)), np.log10(SN_DATA[:,0])
    r2sn = 1-np.sum((lo-lp)**2)/np.sum((lo-lo.mean())**2)
    al = 1-ac*0.06/(SIGMA_U-0.65)
    b_, r2c, _ = calibrate_b(); fw = simulate(b_)
    print(f'  {c:7.2f}{M0_SN:10.3f}{ac:10.3f}{r2sn:10.5f}{al:9.4f}{b_:9.4f}{r2c:10.4f}{fw:9.2f}')
    rows.append([f'{c:.2f}',f'{M0_SN:.3f}',f'{ac:.3f}',f'{r2sn:.5f}',f'{al:.4f}',f'{b_:.4f}',f'{r2c:.4f}',f'{fw:.2f}'])
globals()['A_PAR'], globals()['M0_SN'] = A_CAL, M0_CAL
print(f'\n  >> S-N R2 is {R2_SN:.5f} along the whole contour, while population R2 varies with a and has a single maximum;')
print(f'     a and M0 are identified by population data, not by S-N data.')
with open(os.path.join(OUT,'Table_identifiability_a.csv'),'w',newline='',encoding='utf-8-sig') as fp:
    cw=csv.writer(fp); cw.writerow(['c (a / a_calibrated)','M0 (MPa)','a','S-N R2','alpha (walking)',
                                    'b*','population R2','walking-only age']); cw.writerows(rows)

print('\n'+'='*72); print('(e) Identifiability of b vs daily cycles (recalibrated for each step assumption)'); print('='*72)
print(f'  {"steps x":>10}{"a*":>10}{"b*":>10}{"pop R2":>10}{"walk":>9}{"3h":>10}')
rows=[]
for sc in [0.50,0.75,1.00,1.25,1.50]:
    sp = [(c*sc, sx, sm) for c,sx,sm in WALK_SPEC]
    aa, mm, bb, r2c, _ = calibrate_ab(spec=sp)
    fw = simulate(bb, spec=sp); f3 = simulate(bb, hours=BH, weight=BW, az=BAZ, spec=sp)
    print(f'  x{sc:<9.2f}{aa:10.3f}{bb:10.4f}{r2c:10.4f}{fw:9.2f}{f3:10.2f}')
    rows.append([f'x{sc:.2f}',f'{aa:.3f}',f'{bb:.4f}',f'{r2c:.4f}',f'{fw:.2f}',f'{f3:.2f}'])
globals()['A_PAR'], globals()['M0_SN'] = A_CAL, M0_CAL
print('\n  >> a* barely changes with the step assumption, while b* changes a lot at the same fit;')
print('     a is robustly identified, b depends on the assumed daily cycles.')
with open(os.path.join(OUT,'Table_identifiability_b.csv'),'w',newline='',encoding='utf-8-sig') as fp:
    cw=csv.writer(fp); cw.writerow(['step-count scaling','a*','b*','population R2',
                                    'walking-only age','3 h/day age']); cw.writerows(rows)
