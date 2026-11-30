# Lumbar disc fatigue damage in high-speed train drivers

Code, figures and tables for the study **"Lumbar disc fatigue damage in high-speed train drivers: a modelling study of vibration, driving duration and body mass"**.

The model estimates cumulative fatigue damage of the L4/L5 intervertebral disc over a lifetime. It combines everyday walking (gait loading) with whole-body vertical vibration during train driving. It then reports the age at which damage reaches the failure threshold (`D_fail = 0.8`) for different body masses (60–90 kg), vertical accelerations (0.2–0.6 m/s²) and daily driving durations (2–5 h).

## Method in brief

1. **S-N fit**: fit a fatigue life curve to disc S-N data (ultimate stress 6.25 MPa).
2. **Gait loading and calibration**:
   - Rainflow-count a gait stress series.
   - Scale it by age-dependent daily step counts.
   - Jointly calibrate `a`, `M0` and `b` against population disc-degeneration data (Pfirrmann grades and an MRI-based index).
3. **Driving scenarios**:
   - Driving stress is `σ_max = m(g + k·a_z)/A`, where `m` is upper-body mass (0.5 × body mass) and `A` = 1300 mm².
   - Loading is 5 Hz for the driving hours, 240 duty days per year, starting at age 20.
   - Damage accumulates nonlinearly with a daily recovery factor `r`.
4. **Robustness checks**:
   - Parameter sensitivity (±20%) and identifiability.
   - The effect of the recovery factor.
   - Alternative calibration datasets.
   - Damage at retirement.
   - Prediction bands along the r-b compensation line.

## Files

Each script is self-contained. It embeds the shared model core and writes its results to a folder with the same name.

| Script | Output folder | Content |
|---|---|---|
| `1_sn_curve_fit.py` | `1_sn_curve/` | S-N curve fit |
| `2_gait_calibration.py` | `2_gait_calibration/` | Gait rainflow spectrum and joint calibration of a / M0 / b |
| `3_damage_scenarios.py` | `3_damage_scenarios/` | Driving stress, damage evolution for 48 scenarios, threshold ages |
| `4_parameters_sensitivity.py` | `4_parameters_sensitivity/` | Parameter table, ±20% sensitivity, load assumptions, identifiability of a/M0 and b |
| `5_recovery_factor.py` | `5_recovery_factor/` | Effect of the recovery factor r on threshold age |
| `6_recovery_3d_surface.py` | `6_recovery_3d_surface/` | Threshold age vs. recovery factor and driving duration (3D surfaces) |
| `7_dataset_comparison.py` | `7_dataset_comparison/` | Comparison of calibration datasets |
| `8_retirement_damage.py` | `8_retirement_damage/` | Cumulative damage at retirement |
| `9_parameter_uncertainty.py` | `9_parameter_uncertainty/` | Equivalent parameter sets on the r-b line and prediction bands |
| `figures_overview.tif` | | All figures on one sheet |

Figures are saved as TIFF (300 dpi, LZW) with a PNG preview. Tables are saved as CSV.

## Running

Requirements: Python 3.8+ with `numpy`, `scipy` and `matplotlib`.

```bash
pip install numpy scipy matplotlib
python 1_sn_curve_fit.py
python 2_gait_calibration.py
# ... and so on up to 9; each script can also be run on its own
```

The scripts print intermediate results to the console. These printouts and the code comments are in Chinese.
