# claude-code-project

Feasibility simulations for a dual-output phase-shifted full-bridge (PSFB) charger fed by a partially shaded PV array.

**All results here are simulated.** Converter losses were read by eye from published efficiency curves; battery, cloud and parasitic values are assumptions. No hardware measurements are included.

## Contents (`feasibility/`)

| File | Purpose |
|---|---|
| `check_gain.py` | PV panel model, converter-loss fit, reconfiguration by battery power or PV power |
| `alt_two_modules.py` | One 3 kW converter compared with two 1.5 kW modules |
| `few_switches.py`, `switch_placement.py` | Reconfiguration with a limited number of switches |
| `grid_ramp.py` | Battery size needed for a grid ramp limit |
| `two_ev_cv.py` | Daily energy with one or two charging ports, including CV taper |
| `port_size.py` | Port current rating sweep with per-port loss |
| `dual_psfb/dual_psfb.c`, `run.py` | Switching-level model of the 2 x 40 A converter |
| `dual_psfb/dual_psfb_mppt.c`, `mppt.h`, `run_mppt.py` | The same converter with SGO, PSO and P&O tracking |
| `dual_psfb/results/` | Saved waveforms and summaries |

## Running

Needs Python 3 with NumPy and SciPy, and GCC.

```bash
cd feasibility/dual_psfb
gcc -O3 -march=native -o dual dual_psfb.c -lm
gcc -O3 -march=native -o dual_mppt dual_psfb_mppt.c -lm
mkdir -p out
OUT=out python3 run.py            # converter cases
python3 run_mppt.py out 20 250    # MPPT: output folder, seeds, steps per half period
```

The daily-energy scripts run from `feasibility/`, for example `python3 port_size.py`.

## Known limits

- Dead time, ringing, core loss and switching loss are not modelled, so no efficiency is claimed.
- Port current overshoots to about 47-48 A (40 A rating) during the MPPT search.
- The converter cannot reach a global peak below about 200 V.
