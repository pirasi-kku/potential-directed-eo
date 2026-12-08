# Potential-directed equilibrium optimizer (PEO)

Code and results for the paper

> P. Singsathid, "Equilibrium optimizer with potential-directed search for continuous optimization," *International Journal of Mathematical, Engineering and Management Sciences* (submitted).

PEO hands three per-particle random decisions of the Equilibrium Optimizer (EO) of Faramarzi et al. (2020) to a potential selector: the generation-rate gate, the sign of the exponential term (one sign shared by all dimensions) and the choice of equilibrium candidate. This repository contains every script used to select that design and to compare it with EO, with the eight algorithms of the original EO study and with two later EO variants (self-EO, AEO), together with the per-run results behind the tables and figures of the paper.

## Terms used in the code

The code was written before the paper settled its terminology, so a few names differ.

| Paper | Code |
|---|---|
| potential selector (probability matching, Section 3.1) | `Bandit` in `pgm_core.py`, `Guidance` (one selector per guided point) |
| guidance point | `GuidancePoint`, the `active` tuple |
| EO | config `baseline` |
| PEO | config `gate+sign+pool` |
| shared sign without learning, SS in Table 5 (Section 6.1) | config `sign~frozen` |
| discounted Thompson sampling (not reported in the paper) | `DTSBandit` in `pgm_bandit2.py`, used by `pgm_eo2.py` |
| benchmark cell | one function at one dimension (29 cells, chosen by `run_stage1.py`) |

Comments and docstrings are partly in Thai; console messages are in English.

## Requirements

Python 3 with NumPy, SciPy and Matplotlib. The CEC 2017 runs also need the Python port of the official CEC 2017 code by D. Tilley, pinned to the commit used in the paper:

```
pip install -r requirements.txt
```

## Files

| File | Purpose |
|---|---|
| `pgm_core.py` | benchmark functions F01 to F20, run profiles, paired seeds, the potential selector |
| `pgm_eo.py` | EO and PEO; `active` chooses the guided points |
| `pgm_bandit2.py`, `pgm_eo2.py` | a discounted Thompson sampling variant (not reported in the paper) |
| `pgm_comparators.py` | GA, PSO, GWO, GSA, SSA, CMA-ES, SHADE and LSHADE-SPACMA with the settings of the EO paper |
| `pgm_eofamily.py` | self-EO (Houssein et al., 2022) and AEO (Wang et al., 2025), implemented from their papers |
| `pgm_engineering.py` | the four constrained design problems and their static penalty |
| `pgm_algos.py`, `pgm_woa.py` | algorithm registry used by the stage scripts (`pgm_woa.py` is imported by the registry) |
| `run_shift.py` | a check of PEO with the optimum moved away from the origin (not reported in the paper); other scripts import its helpers (seed hash, Holm correction, W/T/L counts) |
| `run_stage1.py` to `run_stage3.py`, `run_all.py` | choice of the benchmark cells (Section 4.1) and of the guided decision points (Table 3) |
| `run_stage4.py` | statistics (paired Wilcoxon with Holm, Friedman with Nemenyi) and plotting functions used by the later scripts |
| `run_peo.py` | PEO against EO: ablation, path, arm choices, engineering problems |
| `run_peo2.py` | PEO with discounted Thompson sampling |
| `run_compare.py` | the eight comparison algorithms on the same cells and seeds |
| `run_eofamily.py` | self-EO and AEO on the benchmark cells, CEC 2017 and the engineering problems |
| `check_eofamily.py` | reproduction check of self-EO and AEO against the numbers in their papers |
| `run_cec17.py` | CEC 2017 at D = 10, 30 and 50 (PEO, EO and the eight comparison algorithms) |
| `run_peo_sens.py` | full factorial parameter sensitivity (75 settings) |
| `make_paper_v2.py`, `make_figs_v2b.py` | tables and figures from the stored results (no new runs) |
| `make_peo_extra.py` | CEC 2017 and engineering tables, Figure 1 and the files in `results/_derived/` (no new runs) |

## Where each result comes from

Table and figure numbers refer to the submitted manuscript.

| Paper | Script | Results |
|---|---|---|
| Section 4.1 and Table 3, benchmark cells and decision points | `run_stage1.py` to `run_stage3.py` | `results/stage1/` to `results/stage3/` |
| Tables 4 and 5, ablation | `run_peo.py` | `results/peo/` |
| Tables 6 and 7, ten algorithms | `run_compare.py` | `results/compare/`, `results/cells/` |
| Table 8, EO variants | `run_eofamily.py` | `results/eofamily/centered/` |
| Figure 1, shared sign | `make_peo_extra.py` | none (drawn from the update equation) |
| Table 9, CEC 2017 | `run_cec17.py`, `run_eofamily.py`, then `make_peo_extra.py` | `results/cec17/`, `results/eofamily/cec17/`, `results/_derived/cec17_runs.json` |
| Table 10, engineering problems | `run_peo.py`, `run_compare.py`, `run_eofamily.py`, then `make_peo_extra.py` | `results/cells/ENG__*`, `results/compare/eng_cells/`, `results/eofamily/eng/`, `results/_derived/eng_raw.json` |
| Table 11 and Figure 3, parameter sensitivity | `run_peo_sens.py` | `results/peo_sens/`, `results/_derived/sens_nfe.json` |
| Table 12, arm choices | `run_peo.py` | `results/peo/` |
| Figure 4 (path) and Figure 7 (payoff) | `make_figs_v2b.py` | reads `results/peo/`, `results/peo2/` |
| Figure 2 (critical-difference diagram), Figures 5 and 6 (convergence, diversity) | `make_paper_v2.py` | reads `results/peo/`, `results/compare/` |
| Tables B1 and B2 (Appendix B), NFE and final error on each cell | `make_paper_v2.py` | reads `results/peo/`, `results/compare/` |
| discounted Thompson sampling (not reported in the paper) | `run_peo2.py` | `results/peo2/` |

The `make_*` scripts write LaTeX tables and figures to `paper_v2/tables/` and `paper_v2/figures/`. `paper_v2/check_values.json` and `paper_v2/check_values_eofam.json` collect numbers quoted in the text; `make_figs_v2b.py` reads the first of them.

In the tables of the paper the column self-EO is the run labelled `self-EO-u` in the results, which draws λ in [0, 1] in Eq. (14) of Houssein et al. (2022); the runs labelled `self-EO` use the integer reading of that equation and are kept for reference (see `pgm_eofamily.py`).

## Reproducing the runs

Run the scripts from this folder, in this order. Every script keeps a cache of finished cells in `results/`, so it skips work that is already stored and can be stopped and restarted; `--fresh` forces new runs. `--dry-run` prints the plan and an estimate of the time without running anything.

```
python run_all.py --to 3
python run_peo.py
python run_peo2.py
python run_compare.py --workers 8
python run_eofamily.py --workers 8
python run_cec17.py --workers 8
python run_peo_sens.py --workers 8
python make_paper_v2.py
python make_figs_v2b.py
python make_peo_extra.py
```

`run_all.py --to 3` runs stages 1 to 3 with the paper settings (150,000 function evaluations). When the stage scripts are run one by one, pass `--profile paper` to `run_stage2.py` and `run_stage3.py`, whose default is a shorter screening profile. `run_cec17.py` and the `cec` part of `run_eofamily.py` need the CEC 2017 package in `requirements.txt`; `run_cec17.py --check` confirms that every function returns zero error at its optimum, and `run_cec17.py --analyse-only` rebuilds its summary files from stored runs. `--workers` sets the number of processes; the default is 1.


## License

MIT, see `LICENSE`.
