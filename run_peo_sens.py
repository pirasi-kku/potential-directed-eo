# -*- coding: utf-8 -*-
"""
run_peo_sens.py
===============
Parameter sensitivity ของ PEO (gate + sign + pool): full factorial ของ

    alpha    0.1, 0.2, 0.3, 0.5, 0.7     อัตราการอัปเดต potential
    eps0     0.1, 0.2, 0.4, 0.6, 0.8     exploration rate ตอนเริ่มรัน
    epsmin   0.001, 0.01, 0.05           exploration rate ตอนจบรัน

รวม 75 ชุด บน 29 cell เดิม, seed ชุดเดิมของ results/peo/cells (ใช้ R รันแรก)
ค่าในเปเปอร์คือ (0.3, 0.4, 0.01) อ่านจากผล 50 รันเดิมแล้วตัดเหลือ R รันแรก ไม่รันซ้ำ
EO ก็อ่านจากผลเดิม ที่เหลือ 74 ชุดรันใหม่

ก่อนเริ่มรัน สคริปต์จะรันค่าในเปเปอร์ซ้ำบน cell แรก 5 seed แล้วเทียบ nfe_list กับผลเดิม
ถ้าไม่ตรงทุกตัว จะหยุดทันที

ตัววัด: penalized NFE เหมือนเปเปอร์
    W/T/L เทียบ EO และเทียบค่าในเปเปอร์ (paired Wilcoxon, Holm ข้าม cell)
    geo-mean speedup เทียบ EO บน cell ที่ทั้งคู่ถึง VTR

ไฟล์ใหม่ ไม่แก้ไฟล์เดิม ผลอยู่ใน results/peo_sens/
และสร้าง paper_v2/tables/sens_main.tex กับ paper_v2/figures/sens.pdf ให้เปเปอร์

การรัน (Anaconda Prompt)
-----------------------
    python run_peo_sens.py --dry-run
    python -u run_peo_sens.py --workers 12

หยุดกลางทางได้ สั่งใหม่แล้วข้ามงานที่เสร็จแล้ว
กด Run ใน Spyder ก็ได้ (workers = 1) แต่จะช้ามาก

VERSION: 1.0
"""

import os
import csv
import glob
import time
import argparse
import itertools
import concurrent.futures as cf

import numpy as np
from scipy.stats import wilcoxon

from pgm_core import (BENCH, bench_fingerprint, Tee, ensure_dir, save_json, load_json, stamp,
                      make_seeds, run_trial, aggregate, cell_key, geo_mean, DEF_VTR, DEF_NS)
from pgm_eo import eo, VERSION as EO_VERSION

VERSION = "1.0"
OUT = os.path.join('results', 'peo_sens')
PEO_DIR = os.path.join('results', 'peo', 'cells')
STAGE1_LATEST = os.path.join('results', 'stage1', 'stage1_latest.json')
TABLE_OUT = os.path.join('paper_v2', 'tables', 'sens_main.tex')
FIG_OUT = os.path.join('paper_v2', 'figures', 'sens.pdf')

ACTIVE = ('gate', 'sign', 'pool')
N_POP = 50
MAX_FES = 150_000
FULL_RUNS = 50
ALPHAS = (0.1, 0.2, 0.3, 0.5, 0.7)
EPS0S = (0.1, 0.2, 0.4, 0.6, 0.8)
EPSMINS = (0.001, 0.01, 0.05)
BASE = (0.3, 0.4, 0.01)
SIG = 0.05


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', type=int, default=25)
    ap.add_argument('--workers', type=int, default=1)
    ap.add_argument('--cells', type=str, default=None, help='e.g. "F01_Ackley1|D50,F07_Rastrigin|D50"')
    ap.add_argument('--grid', type=str, default=None, help='small test grid: "0.1,0.3;0.4;0.01"')
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--fresh', action='store_true')
    ap.add_argument('--no-paper-files', action='store_true')
    args, _ = ap.parse_known_args()
    if not 1 <= args.runs <= FULL_RUNS:
        raise SystemExit(f"--runs must be between 1 and {FULL_RUNS}")
    return args


def parse_cell(key):
    f, d = key.split('|')
    return f, int(d[1:])


def label_of(cfg):
    return f"a{cfg[0]:g}_e{cfg[1]:g}_m{cfg[2]:g}"


def load_old(fname, D, tag):
    """อ่านผล 50 รันเดิมของ EO (baseline) หรือ PEO (gate+sign+pool)"""
    pat = os.path.join(PEO_DIR, f"EO__{fname}__D{D}__{glob.escape(tag)}__N{N_POP}__FE{MAX_FES}__*.json")
    hits = glob.glob(pat)
    if len(hits) != 1:
        raise SystemExit(f"Expected one stored result for {fname} D{D} {tag}, found {len(hits)}")
    return load_json(hits[0])


def trim(st, R):
    """ตัดเหลือ R รันแรก คืน penalized NFE และสถิติที่ใช้"""
    nfe = st['nfe_list'][:R]
    pen = np.array([MAX_FES if v is None else v for v in nfe], float)
    ok = [v for v in nfe if v is not None]
    return dict(pen=pen, success=len(ok) / R, median=(float(np.median(ok)) if ok else None))


def job(task):
    """รัน 1 config บน 1 cell (top-level เพื่อให้ multiprocessing ใช้ได้)"""
    cfg, fname, D, seeds, path = task
    trials = [run_trial(eo, fname, D, N=N_POP, max_FEs=MAX_FES, VTR=DEF_VTR, seed=int(s),
                        active=ACTIVE, ns=DEF_NS, alpha=cfg[0], eps_init=cfg[1], eps_min=cfg[2])
              for s in seeds]
    st = aggregate(trials, MAX_FES)
    st.update(alpha=cfg[0], eps_init=cfg[1], eps_min=cfg[2], function=fname, D=D,
              nfe_list=[t['nfe_to_vtr'] for t in trials],
              final_list=[t['best_fitness'] for t in trials],
              seeds=[int(s) for s in seeds], eo_version=EO_VERSION)
    save_json(st, path, quiet=True)
    return path


def check_reproduction(cell, seeds):
    """ค่าในเปเปอร์ต้องให้ nfe เท่าผลเดิมทุกตัว ไม่เช่นนั้นผลชุดนี้เทียบกับเปเปอร์ไม่ได้"""
    fname, D = parse_cell(cell)
    old = load_old(fname, D, 'gate+sign+pool')
    if [int(s) for s in old['seeds'][:5]] != [int(s) for s in seeds[:5]]:
        raise SystemExit("Seed table does not match the stored PEO results")
    new = [run_trial(eo, fname, D, N=N_POP, max_FEs=MAX_FES, VTR=DEF_VTR, seed=int(s), active=ACTIVE,
                     ns=DEF_NS, alpha=BASE[0], eps_init=BASE[1], eps_min=BASE[2])['nfe_to_vtr']
           for s in seeds[:5]]
    if new != old['nfe_list'][:5]:
        raise SystemExit(f"Reproduction check FAILED on {cell}: {new} vs {old['nfe_list'][:5]}")
    print(f"  Reproduction check passed on {cell}: {new}")


def paired(a, b):
    """Wilcoxon สองทาง จับคู่ตาม seed แบบเดียวกับ run_stage4 คืน (symbol มองจากฝั่ง a, p)"""
    if np.allclose(a - b, 0.0):
        return '=', 1.0
    p = float(wilcoxon(a, b, alternative='two-sided', zero_method='wilcox').pvalue)
    return ('+' if np.median(a - b) < 0 or (np.median(a - b) == 0 and np.mean(a - b) < 0) else '-'), p


def holm(p):
    p = np.asarray(p, float)
    adj = np.empty(len(p))
    run = 0.0
    for j, i in enumerate(np.argsort(p)):
        run = max(run, min(1.0, (len(p) - j) * p[i]))
        adj[i] = run
    return adj


def wtl_of(pairs):
    adj = holm([p for _, p in pairs])
    syms = [(s if q < SIG else '=') for (s, _), q in zip(pairs, adj)]
    return syms.count('+'), syms.count('='), syms.count('-')


def analyse(args, grid, cells, res, base, ref_eo):
    rows = []
    for cfg in grid:
        sp = []
        for c in cells:
            e, v = ref_eo[c], res[cfg][c]
            if e['median'] and v['median']:
                sp.append(e['median'] / v['median'])
        f14 = [c for c in cells if c.startswith('F14')]
        rows.append(dict(cfg=cfg, speed=geo_mean(sp), n=len(sp),
                         success=float(np.mean([res[cfg][c]['success'] for c in cells])),
                         low=min(res[cfg][c]['success'] for c in cells),
                         f14=(ref_eo[f14[0]]['median'] / res[cfg][f14[0]]['median']
                              if f14 and res[cfg][f14[0]]['median'] else None),
                         vsE=wtl_of([paired(res[cfg][c]['pen'], ref_eo[c]['pen']) for c in cells]),
                         vsB=(None if cfg == BASE else
                              wtl_of([paired(res[cfg][c]['pen'], base[c]['pen']) for c in cells]))))
    with open(os.path.join(OUT, 'table_sens.csv'), 'w', newline='', encoding='utf-8-sig') as fh:
        w = csv.writer(fh)
        w.writerow(['alpha', 'eps0', 'epsmin', 'GeoSpeedupVsEO', 'nCells', 'MeanSuccessPct', 'LowestSuccessPct',
                    'SpeedupF14', 'WTL_vsEO', 'WTL_vsPaperValues'])
        for r in rows:
            w.writerow([*r['cfg'], f"{r['speed']:.4f}", r['n'], f"{100*r['success']:.2f}", f"{100*r['low']:.1f}",
                        '' if r['f14'] is None else f"{r['f14']:.4f}", '/'.join(map(str, r['vsE'])),
                        '' if r['vsB'] is None else '/'.join(map(str, r['vsB']))])
    by = {r['cfg']: r for r in rows}
    sp = np.array([r['speed'] for r in rows])
    lines = [f"PEO sensitivity  ({len(grid)} settings, {len(cells)} cells, {args.runs} runs)",
             f"Geo-mean speedup over all settings: min {sp.min():.3f}, max {sp.max():.3f}",
             f"Paper values {BASE}: {by[BASE]['speed']:.3f}" if BASE in by else "Paper values not in grid",
             f"Lowest success over all settings: {100*min(r['low'] for r in rows):.1f}%", ""]
    for name, i, vals in (('alpha', 0, ALPHAS), ('eps0', 1, EPS0S), ('epsmin', 2, EPSMINS)):
        for v in vals:
            sel = [r for r in rows if r['cfg'][i] == v]
            if sel:
                lines.append(f"  {name}={v:<6g} mean speedup {np.mean([r['speed'] for r in sel]):.3f}, "
                             f"range {min(r['speed'] for r in sel):.3f} to {max(r['speed'] for r in sel):.3f}")
    txt = '\n'.join(lines)
    print('\n' + txt)
    with open(os.path.join(OUT, 'sens_summary.txt'), 'w', encoding='utf-8') as fh:
        fh.write(txt + '\n')
    if not args.no_paper_files:
        write_table(args, rows, by)
        write_figure(rows)
    return rows


def write_table(args, rows, by):
    """ตารางแบบเปลี่ยนทีละพารามิเตอร์ ส่วนผลครบ 75 ชุดอยู่ในรูป"""
    out = [r'\begin{table}[!htbp]', r'\centering', r'\small',
           r'\caption{Sensitivity of PEO to one parameter at a time, the other two at the values used in this paper '
           rf'($\alpha = {BASE[0]:g}$, $\varepsilon_0 = {BASE[1]:g}$, $\varepsilon_{{min}} = {BASE[2]:g}$; '
           rf'29 cells, {args.runs} seed-paired runs per cell). W/T/L counts cells where the setting is significantly '
           r'faster, not different, or slower after Holm correction.}',
           r'\label{tab:sens}', r'\begin{tabular}{llcccc}', r'\hline',
           r'Parameter & Value & Geo-mean speedup & Lowest success & W/T/L vs EO & W/T/L vs paper values \\', r'\hline']
    for tex, i, vals in ((r'$\alpha$', 0, ALPHAS), (r'$\varepsilon_0$', 1, EPS0S), (r'$\varepsilon_{min}$', 2, EPSMINS)):
        for v in vals:
            cfg = list(BASE)
            cfg[i] = v
            r = by.get(tuple(cfg))
            if r is None:
                continue
            vb = '--' if r['vsB'] is None else '/'.join(map(str, r['vsB']))
            out.append(f"{tex} & {v:g} & {r['speed']:.3f} & {100*r['low']:.0f}\\% & "
                       f"{'/'.join(map(str, r['vsE']))} & {vb} \\\\")
    out += [r'\hline', r'\end{tabular}', r'\end{table}', '']
    ensure_dir(os.path.dirname(TABLE_OUT))
    with open(TABLE_OUT, 'w', encoding='utf-8', newline='\n') as fh:
        fh.write('\n'.join(out))
    print(f"  Wrote {TABLE_OUT}")


def write_figure(rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['pdf.fonttype'] = 42
    by = {r['cfg']: r['speed'] for r in rows}
    vals = [v for v in by.values() if v]
    fig, axes = plt.subplots(1, len(EPSMINS), figsize=(9.2, 2.9), sharey=True, constrained_layout=True)
    im = None
    for ax, m in zip(np.atleast_1d(axes), EPSMINS):
        Z = np.array([[by.get((a, e, m), np.nan) for e in EPS0S] for a in ALPHAS], float)
        im = ax.imshow(Z, origin='lower', aspect='auto', cmap='viridis', vmin=min(vals), vmax=max(vals))
        ax.set_xticks(range(len(EPS0S)), [f'{e:g}' for e in EPS0S], fontsize=8)
        ax.set_yticks(range(len(ALPHAS)), [f'{a:g}' for a in ALPHAS], fontsize=8)
        ax.set_xlabel(r'$\varepsilon_0$', fontsize=9)
        ax.set_title(rf'$\varepsilon_{{min}} = {m:g}$', fontsize=9)
        mid = 0.5 * (min(vals) + max(vals))
        for i in range(len(ALPHAS)):
            for j in range(len(EPS0S)):
                if np.isfinite(Z[i, j]):
                    ax.text(j, i, f'{Z[i, j]:.2f}', ha='center', va='center', fontsize=7,
                            color='white' if Z[i, j] < mid else 'black')
    np.atleast_1d(axes)[0].set_ylabel(r'$\alpha$', fontsize=9)
    fig.colorbar(im, ax=axes, label='Geo-mean speedup over EO', shrink=0.9)
    ensure_dir(os.path.dirname(FIG_OUT))
    fig.savefig(FIG_OUT)
    plt.close(fig)
    print(f"  Wrote {FIG_OUT}")


def main():
    args = parse_args()
    ensure_dir(OUT)
    cells_dir = ensure_dir(os.path.join(OUT, 'cells'))
    s1 = load_json(STAGE1_LATEST)
    if s1 is None:
        raise SystemExit(f"Missing {STAGE1_LATEST}")
    usable = list(s1['usable']['EO'])
    tab = make_seeds(1, len(usable), FULL_RUNS)[0]
    seed_of = {c: tab[i] for i, c in enumerate(usable)}
    cells = usable if not args.cells else [c.strip() for c in args.cells.split(',')]
    if args.grid:
        a, e, m = [[float(v) for v in part.split(',')] for part in args.grid.split(';')]
        grid = list(itertools.product(a, e, m))
    else:
        grid = list(itertools.product(ALPHAS, EPS0S, EPSMINS))
    R = args.runs

    with Tee(os.path.join(OUT, f'sens_{stamp()}.log')):
        print(f"PEO parameter sensitivity   run_peo_sens {VERSION}, pgm_eo {EO_VERSION}")
        print(f"  settings={len(grid)}  cells={len(cells)}  runs={R}  MaxFEs={MAX_FES:,}  workers={args.workers}")
        check_reproduction(cells[0], seed_of[cells[0]])

        ref_eo, base = {}, {}
        for c in cells:
            f, D = parse_cell(c)
            ref_eo[c] = trim(load_old(f, D, 'baseline'), R)
            base[c] = trim(load_old(f, D, 'gate+sign+pool'), R)
        print("  Stored EO and PEO results loaded")

        jobs, path = [], {}
        for cfg in grid:
            if cfg == BASE:
                continue
            for c in cells:
                f, D = parse_cell(c)
                p = os.path.join(cells_dir, cell_key('SENS', f, f'D{D}', label_of(cfg), f'R{R}',
                                                     f'fp{bench_fingerprint(f)}', f'v{EO_VERSION}') + '.json')
                path[(cfg, c)] = p
                if args.fresh or not os.path.exists(p):
                    jobs.append((cfg, f, D, seed_of[c][:R], p))
        print(f"  Jobs to run: {len(jobs)} (setting x cell, {R} runs each)")

        if args.dry_run:
            # เวลาจริงแปรตาม NFE จึงประมาณจาก total_seconds ของผลเดิม
            sec = 0.0
            for c in cells:
                f, D = parse_cell(c)
                sec += load_old(f, D, 'gate+sign+pool')['total_seconds'] / FULL_RUNS * R
            per = sec * max(0, len(grid) - (BASE in grid))
            print(f"  Estimate from stored PEO timings: {per/3600:.1f} CPU hours "
                  f"(about {per/3600/12:.1f} hours with --workers 12)")
            print("  Settings that fail on a cell run to the full 150,000 evaluations and take longer")
            print("  --dry-run: nothing was run")
            return 0

        t0 = time.perf_counter()
        if args.workers > 1:
            with cf.ProcessPoolExecutor(max_workers=args.workers) as ex:
                futs = [ex.submit(job, j) for j in jobs]
                for i, fu in enumerate(cf.as_completed(futs), 1):
                    fu.result()
                    if i % 50 == 0 or i == len(jobs):
                        print(f"  {i}/{len(jobs)} done, {(time.perf_counter()-t0)/60:.1f} min", flush=True)
        else:
            for i, j in enumerate(jobs, 1):
                job(j)
                if i % 10 == 0 or i == len(jobs):
                    print(f"  {i}/{len(jobs)} done, {(time.perf_counter()-t0)/60:.1f} min", flush=True)

        res = {}
        for cfg in grid:
            if cfg == BASE:
                res[cfg] = base
            else:
                res[cfg] = {c: trim(load_json(path[(cfg, c)]), R) for c in cells}
        analyse(args, grid, cells, res, base, ref_eo)
        print("\n  All done")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
