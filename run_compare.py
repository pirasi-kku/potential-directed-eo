# -*- coding: utf-8 -*-
"""
run_compare.py
==============
เปรียบเทียบ PEO กับแปดอัลกอริทึมของเปเปอร์ EO ต้นฉบับ (Section 9 และ 10 ของ manuscript)

    GA, PSO, GWO, GSA, SSA, CMA-ES, SHADE, LSHADE-SPACMA   (pgm_comparators.py)

โปรโตคอลเดียวกับ run_peo.py ทุกอย่าง
  - 29 cell จาก stage1 ลำดับเดียวกัน seed table เดียวกัน รัน i ของทุกอัลกอริทึม
    ใช้ seed เดียวกัน จึงเทียบแบบจับคู่ได้
  - 50 runs, maximum number of function evaluations 150,000, VTR 1e-8 บนค่าผิดพลาด
  - ขนาดประชากร 50 ยกเว้น CMA-ES (ค่าเริ่มต้นของ Hansen) และ LSHADE-SPACMA (18D)
EO และ PEO อ่านจาก results/peo/cells (ผลรอบแรก) ไม่รันซ้ำ

ปัญหาวิศวกรรมสี่ข้อ: 30 runs, 20,000 FEs, ประชากร 50, penalty เดียวกับ pgm_engineering
EO และ PEO อ่านจาก cache เดิมใน results/cells

การรัน (Anaconda Prompt)
-----------------------
    python run_compare.py --dry-run               ดูแผน + เวลาโดยประมาณ (วัดจริงสั้น ๆ)
    python -u run_compare.py --workers 6          รันจริง ใช้ 6 core
    python -u run_compare.py --algos GA,PSO       ทีละกลุ่มก็ได้
    python -u run_compare.py --no-eng             ข้ามปัญหาวิศวกรรม

--workers คือจำนวน process ที่รันพร้อมกัน ใส่ได้ถึงจำนวน core ลบหนึ่ง
หยุดกลางทางได้ สั่งใหม่แล้วข้ามงานที่เสร็จ (cache ต่อ อัลกอริทึม x cell)
ไม่แนะนำรันใน Spyder เมื่อ --workers > 1 (multiprocessing บน Windows กับ Spyder
มักมีปัญหา) ใช้ Anaconda Prompt

Output (results/compare/)
-------------------------
    table_cells.csv         ทุกอัลกอริทึม ราย cell: median NFE, success, speedup,
                            median final error, Wilcoxon PEO เทียบอัลกอริทึมนั้น
    table_summary.csv       ต่ออัลกอริทึม: cell ที่ถึง VTR, success รวม,
                            geo-mean speedup, W/T/L PEO เทียบ (Holm), mean rank
    table_ranks.csv         Friedman, Iman-Davenport, Nemenyi CD (10 อัลกอริทึม)
    table_engineering.csv   ปัญหาวิศวกรรม
    figures/                CD diagram, success heatmap
    compare_summary.txt     ตัวเลขสำคัญ
    compare_<ts>.json, compare_<ts>.log

VERSION: 1.0
"""

import os
import sys
import time
import json
import hashlib
import argparse
import concurrent.futures as cf

import numpy as np

from pgm_core import (
    BENCH, bench_fingerprint, Tee, ensure_dir, save_json, load_json, stamp,
    geo_mean, make_seeds, run_trial, aggregate, cell_key, PROFILES, DEF_VTR,
    DEF_NS, SHARED_CELLS,
)
from pgm_eo import eo
from pgm_comparators import COMPARATORS, VERSION as CMP_VERSION

VERSION = "1.0"

STAGE1_LATEST = os.path.join('results', 'stage1', 'stage1_latest.json')
N_POP = 50
PEO_ACTIVE = ('gate', 'sign', 'pool')
ALG_ORDER = ['PEO', 'EO'] + list(COMPARATORS.keys())


# ==============================================================================
#  CLI
# ==============================================================================
def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument('--profile', default='paper', choices=sorted(PROFILES))
    ap.add_argument('--runs', type=int, default=None)
    ap.add_argument('--max-fes', type=int, default=None)
    ap.add_argument('--algos', type=str, default=None,
                    help='คั่นด้วยคอมมา เช่น GA,PSO (ค่าเริ่มต้น = ทั้งแปด)')
    ap.add_argument('--funcs', type=str, default=None)
    ap.add_argument('--workers', type=int, default=1)
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--fresh', action='store_true')
    ap.add_argument('--no-eng', action='store_true')
    ap.add_argument('--eng-runs', type=int, default=30)
    ap.add_argument('--eng-max-fes', type=int, default=20000)
    ap.add_argument('--alpha', type=float, default=0.05)
    args, _ = ap.parse_known_args()
    prof = PROFILES[args.profile]
    args.runs = args.runs or prof['runs']
    args.max_fes = args.max_fes or prof['max_fes']
    args.vtr = DEF_VTR
    args.ns = DEF_NS
    if args.profile == 'smoke':
        args.eng_runs = min(args.eng_runs, 3)
        args.eng_max_fes = min(args.eng_max_fes, 2000)
    args.out = (os.path.join('results', 'compare') if args.profile == 'paper'
                else os.path.join('results', f'compare_{args.profile}'))
    args.peo_dir = (os.path.join('results', 'peo') if args.profile == 'paper'
                    else os.path.join('results', f'peo_{args.profile}'))
    if args.algos:
        want = [a.strip() for a in args.algos.split(',') if a.strip()]
        bad = [a for a in want if a not in COMPARATORS]
        if bad:
            raise SystemExit(f"ไม่รู้จักอัลกอริทึม: {bad}  (มี {list(COMPARATORS)})")
        args.alg_list = want
    else:
        args.alg_list = list(COMPARATORS)
    return args


def parse_cell(key):
    f, d = key.split('|')
    return f, int(d[1:])


def seed_hash(seeds):
    return hashlib.md5(','.join(str(int(s)) for s in seeds).encode()).hexdigest()[:8]


# ==============================================================================
#  CACHE KEYS
# ==============================================================================
def cmp_key(alg, fname, D, args, seeds):
    return cell_key('CMP', alg, fname, f'D{D}', f'N{N_POP}', f'FE{args.max_fes}',
                    f'V{args.vtr:g}', f'R{len(seeds)}', f'S{seed_hash(seeds)}',
                    f'fp{bench_fingerprint(fname)}', f'v{CMP_VERSION}')


def peo_key(label, fname, D, args, seeds):
    """key เดียวกับ run_peo.py ทุกตัวอักษร"""
    return cell_key('EO', fname, f'D{D}', label, f'N{N_POP}', f'FE{args.max_fes}',
                    f'V{args.vtr:g}', f'ns{args.ns}', f'R{len(seeds)}',
                    f'S{seed_hash(seeds)}', f'fp{bench_fingerprint(fname)}')


# ==============================================================================
#  JOBS (ต้องอยู่ระดับ module เพื่อให้ multiprocessing บน Windows เรียกได้)
# ==============================================================================
def job_bench(alg, fname, D, seeds, max_fes, vtr, path):
    fn = COMPARATORS[alg]['fn']
    t0 = time.perf_counter()
    trials = [run_trial(fn, fname, D, N=N_POP, max_FEs=max_fes, VTR=vtr,
                        seed=int(s)) for s in seeds]
    st = aggregate(trials, max_FEs=max_fes)
    st.update(algo=alg, function=fname, D=D, N=N_POP, max_FEs=max_fes, VTR=vtr,
              nfe_list=[t['nfe_to_vtr'] for t in trials],
              final_list=[t['best_fitness'] for t in trials],
              seeds=[int(s) for s in seeds], seed_hash=seed_hash(seeds),
              cmp_version=CMP_VERSION)
    save_json(st, path, quiet=True)
    return alg, f"{fname}|D{D}", time.perf_counter() - t0


def job_eng(alg, pname, seeds, max_fes, ns, path):
    import pgm_engineering as ENG
    P = ENG.PROBLEMS[pname]
    F = ENG.penalized(pname)
    D = len(P['lb'])
    fn = COMPARATORS[alg]['fn']
    objs, feas, best_x, secs = [], [], None, 0.0
    best_feasible = np.inf
    for s in seeds:
        t0 = time.perf_counter()
        _, _, extra = fn(F, P['lb'], P['ub'], D, N=N_POP, max_FEs=max_fes,
                         VTR=-np.inf, seed=int(s))
        secs += time.perf_counter() - t0
        x = extra.get('best_x')
        if x is None:
            objs.append(float('nan'))
            feas.append(False)
            continue
        x = np.asarray(x, dtype=float)
        f = P['obj'](x)
        ok = ENG.max_violation(pname, x) <= ENG.FEAS_TOL
        objs.append(float(f))
        feas.append(bool(ok))
        if ok and f < best_feasible:
            best_feasible = f
            best_x = x.tolist()
    objs = np.asarray(objs, dtype=float)
    feas = np.asarray(feas, dtype=bool)
    fv = objs[feas]
    out = dict(
        algo=alg, problem=pname, label=alg, n_runs=len(seeds),
        n_feasible=int(feas.sum()), feasible_rate=float(feas.mean()),
        best=(float(np.min(fv)) if fv.size else None),
        mean=(float(np.mean(fv)) if fv.size else None),
        worst=(float(np.max(fv)) if fv.size else None),
        std=(float(np.std(fv)) if fv.size else None),
        median=(float(np.median(fv)) if fv.size else None),
        obj_list=[None if np.isnan(v) else float(v) for v in objs],
        feas_list=[bool(v) for v in feas], best_x=best_x, total_seconds=secs,
        cmp_version=CMP_VERSION)
    save_json(out, path, quiet=True)
    return alg, pname, secs


def run_jobs(jobs, workers, label):
    """jobs = list of (callable, args)  รันแบบขนานหรือทีละตัว แล้วพิมพ์ความคืบหน้า"""
    if not jobs:
        return
    n = len(jobs)
    t0 = time.perf_counter()
    done = 0
    if workers <= 1:
        for fn, a in jobs:
            r = fn(*a)
            done += 1
            print(f"    [{done}/{n}] {r[0]:<14s} {r[1]:<26s} {r[2]:7.1f}s   "
                  f"รวม {(time.perf_counter()-t0)/60:6.1f} นาที", flush=True)
        return
    with cf.ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(fn, *a) for fn, a in jobs]
        for fu in cf.as_completed(futs):
            r = fu.result()
            done += 1
            print(f"    [{done}/{n}] {r[0]:<14s} {r[1]:<26s} {r[2]:7.1f}s   "
                  f"รวม {(time.perf_counter()-t0)/60:6.1f} นาที", flush=True)


# ==============================================================================
#  STATISTICS (ใช้ของ run_stage4 เพื่อให้ตรงกับตารางอื่นของเปเปอร์)
# ==============================================================================
def pen(st, max_fes):
    return np.array([(v if v is not None else max_fes) for v in st['nfe_list']], float)


def holm(p):
    p = np.asarray(p, float)
    adj = np.full(len(p), np.nan)
    ok = np.where(np.isfinite(p))[0]
    order = ok[np.argsort(p[ok])]
    run = 0.0
    for j, i in enumerate(order):
        run = max(run, min(1.0, (len(order) - j) * p[i]))
        adj[i] = run
    return adj


def wtl(syms):
    return f"{syms.count('+')}/{syms.count('=')}/{syms.count('-')}"


def fmt(v, spec='.6g'):
    if v is None:
        return ''
    if isinstance(v, float) and not np.isfinite(v):
        return ''
    return format(v, spec) if isinstance(v, (int, float, np.floating)) else str(v)


# ==============================================================================
#  MAIN
# ==============================================================================
def main():
    args = parse_args()
    out = ensure_dir(args.out)
    cells_dir = ensure_dir(os.path.join(out, 'cells'))
    eng_dir = ensure_dir(os.path.join(out, 'eng_cells'))
    fig_dir = ensure_dir(os.path.join(out, 'figures'))
    ts = stamp()

    s1 = load_json(STAGE1_LATEST)
    if s1 is None:
        raise SystemExit(f"ไม่พบ {STAGE1_LATEST}")
    all_cells = list(s1['usable'].get('EO', []))
    seeds_tab = make_seeds(1, len(all_cells), args.runs)[0]
    seed_of = {c: seeds_tab[i] for i, c in enumerate(all_cells)}
    cells = all_cells
    if args.funcs:
        want = {s.strip() for s in args.funcs.split(',') if s.strip()}
        cells = [c for c in all_cells if parse_cell(c)[0] in want]

    with Tee(os.path.join(out, f'compare_{ts}.log')):
        print(f"PEO vs EO-paper comparators   ({ts})   run_compare {VERSION}, "
              f"pgm_comparators {CMP_VERSION}")
        print(f"  profile={args.profile}  runs={args.runs}  MaxFEs={args.max_fes:,}  "
              f"VTR={args.vtr:g}  pop={N_POP}  cells={len(cells)}  workers={args.workers}")
        print(f"  อัลกอริทึม: {', '.join(args.alg_list)}")
        for a in args.alg_list:
            print(f"    {a:<14s} pop={COMPARATORS[a]['pop']:<16s} {COMPARATORS[a]['note']}")
        print(f"  EO / PEO อ่านจาก {args.peo_dir}")
        print("=" * 78)

        # ---- แผน ----
        jobs = []
        for c in cells:
            f, D = parse_cell(c)
            seeds = seed_of[c]
            for a in args.alg_list:
                p = os.path.join(cells_dir, cmp_key(a, f, D, args, seeds) + '.json')
                if args.fresh or not os.path.exists(p):
                    jobs.append((job_bench, (a, f, D, seeds, args.max_fes, args.vtr, p)))
        eng_jobs = []
        if not args.no_eng:
            import pgm_engineering as ENG
            probs = list(ENG.PROBLEMS.keys())
            eseeds = make_seeds(1, len(probs), args.eng_runs)[0]
            for pi, pname in enumerate(probs):
                for a in args.alg_list:
                    k = cell_key('ENGCMP', a, pname, f'N{N_POP}', f'FE{args.eng_max_fes}',
                                 f'R{args.eng_runs}', f'C{ENG.PENALTY:g}',
                                 f'S{seed_hash(eseeds[pi])}', f'v{CMP_VERSION}')
                    p = os.path.join(eng_dir, k + '.json')
                    if args.fresh or not os.path.exists(p):
                        eng_jobs.append((job_eng, (a, pname, eseeds[pi],
                                                   args.eng_max_fes, args.ns, p)))

        missing_peo = []
        for c in cells:
            f, D = parse_cell(c)
            for lab in ('baseline', 'gate+sign+pool'):
                if not os.path.exists(os.path.join(args.peo_dir, 'cells',
                                                   peo_key(lab, f, D, args, seed_of[c]) + '.json')):
                    missing_peo.append((lab, c))

        print(f"\n  งาน benchmark ที่ต้องรัน   {len(jobs)} (อัลกอริทึม x cell, ละ {args.runs} รัน)")
        print(f"  งานวิศวกรรมที่ต้องรัน     {len(eng_jobs)}")
        if missing_peo:
            print(f"  EO/PEO ที่ไม่พบใน {args.peo_dir}: {len(missing_peo)} ชุด "
                  f"(จะรันให้ด้วย pgm_eo)")

        if args.dry_run:
            # วัดความเร็วจริงสั้น ๆ: แต่ละอัลกอริทึม 3,000 FEs บน F07 D=50
            print("\n  วัดความเร็ว (3,000 FEs ต่ออัลกอริทึม บน F07_Rastrigin D=50) ...")
            from pgm_core import objective
            g = objective('F07_Rastrigin', 50)
            info = BENCH['F07_Rastrigin']
            per_fe = {}
            for a in args.alg_list:
                t0 = time.perf_counter()
                COMPARATORS[a]['fn'](g, info['lb'], info['ub'], 50, N=N_POP,
                                     max_FEs=3000, VTR=-np.inf, seed=1)
                per_fe[a] = (time.perf_counter() - t0) / 3000
                print(f"    {a:<14s} {per_fe[a]*1e6:7.1f} us/FE")
            worst = sum(per_fe[a] * args.max_fes * args.runs * len(cells)
                        for a in args.alg_list)
            print(f"\n  กรณีแย่สุด (ทุกรันไม่ถึง VTR ใช้ครบ {args.max_fes:,} FEs): "
                  f"~{worst/3600:.1f} ชั่วโมง CPU รวม")
            print(f"  หารด้วย --workers คร่าว ๆ เพื่อได้เวลาจริง "
                  f"(เช่น --workers 6 -> ~{worst/3600/6:.1f} ชั่วโมง)")
            print("  อัลกอริทึมที่ถึง VTR เร็วจะใช้เวลาน้อยกว่านี้มาก")
            print("\n  --dry-run จึงยังไม่รันอะไร")
            return 0

        # ---- รัน ----
        t_all = time.perf_counter()
        if missing_peo:
            print("\n  รัน EO/PEO ที่ขาด")
            for lab, c in missing_peo:
                f, D = parse_cell(c)
                seeds = seed_of[c]
                act = () if lab == 'baseline' else PEO_ACTIVE
                trials = [run_trial(eo, f, D, N=N_POP, max_FEs=args.max_fes,
                                    VTR=args.vtr, seed=int(s), active=act, ns=args.ns)
                          for s in seeds]
                st = aggregate(trials, max_FEs=args.max_fes)
                st.update(nfe_list=[t['nfe_to_vtr'] for t in trials],
                          final_list=[t['best_fitness'] for t in trials],
                          label=lab, function=f, D=D)
                save_json(st, os.path.join(ensure_dir(os.path.join(args.peo_dir, 'cells')),
                                           peo_key(lab, f, D, args, seeds) + '.json'),
                          quiet=True)
        print(f"\n  benchmark: {len(jobs)} งาน")
        run_jobs(jobs, args.workers, 'bench')
        if eng_jobs:
            print(f"\n  วิศวกรรม: {len(eng_jobs)} งาน")
            run_jobs(eng_jobs, args.workers, 'eng')
        print(f"\n  รันเสร็จใน {(time.perf_counter()-t_all)/60:.1f} นาที")

        # ---- โหลดผลทั้งหมด ----
        R = {}
        for c in cells:
            f, D = parse_cell(c)
            seeds = seed_of[c]
            R[c] = {}
            R[c]['EO'] = load_json(os.path.join(args.peo_dir, 'cells',
                                                peo_key('baseline', f, D, args, seeds) + '.json'))
            R[c]['PEO'] = load_json(os.path.join(args.peo_dir, 'cells',
                                                 peo_key('gate+sign+pool', f, D, args, seeds) + '.json'))
            for a in args.alg_list:
                R[c][a] = load_json(os.path.join(cells_dir, cmp_key(a, f, D, args, seeds) + '.json'))
        algs = ['PEO', 'EO'] + args.alg_list
        analyse(args, out, fig_dir, ts, cells, R, algs)
        if not args.no_eng:
            engineering_table(args, out, eng_dir)
        print("\n  เสร็จทั้งหมด")
    return 0


# ==============================================================================
#  ANALYSIS
# ==============================================================================
def analyse(args, out, fig_dir, ts, cells, R, algs):
    import run_stage4 as S4
    mf = args.max_fes
    print(f"\n{'='*78}\n  วิเคราะห์\n{'='*78}")

    # Wilcoxon: PEO เทียบอัลกอริทึมอื่น ราย cell (ฝั่ง PEO), Holm ข้าม 29 cell
    vs = {}
    for a in algs:
        if a == 'PEO':
            continue
        rows = []
        for c in cells:
            sym, p = S4.paired_wilcoxon(pen(R[c]['PEO'], mf), pen(R[c][a], mf), args.alpha)
            rows.append([c, sym, p])
        adj = holm([r[2] for r in rows])
        for r, pa in zip(rows, adj):
            r.append(pa)
            r.append(r[1] if (np.isfinite(pa) and pa < args.alpha) else
                     ('=' if r[1] in '+-=' else r[1]))
        vs[a] = {r[0]: r for r in rows}

    # Friedman / Nemenyi บน median ของ penalized NFE
    M = np.array([[np.median(pen(R[c][a], mf)) for a in algs] for c in cells])
    stats = S4.friedman_nemenyi(M, algs, args.alpha) if len(cells) >= 2 else None

    summ = {}
    for a in algs:
        reached = sum(1 for c in cells if R[c][a]['n_reached'] > 0)
        succ = sum(R[c][a]['n_reached'] for c in cells) / sum(R[c][a]['n_runs'] for c in cells)
        sps = [R[c]['EO']['median_nfe'] / R[c][a]['median_nfe'] for c in cells
               if R[c]['EO'].get('median_nfe') and R[c][a].get('median_nfe')]
        rank = (dict(zip(stats['labels'], stats['mean_ranks']))[a] if stats else None)
        summ[a] = dict(cells_reached=reached, success=succ, geo=geo_mean(sps),
                       n_geo=len(sps), rank=rank,
                       wtl=(wtl([vs[a][c][1] for c in cells]) if a != 'PEO' else ''),
                       wtl_h=(wtl([vs[a][c][4] for c in cells]) if a != 'PEO' else ''))

    print(f"\n  {'อัลกอริทึม':<16s}{'cell ถึง VTR':>13s}{'success':>9s}"
          f"{'geo speedup':>13s}{'PEO W/T/L':>11s}{'Holm':>10s}{'rank':>7s}")
    for a in sorted(algs, key=lambda a: summ[a]['rank'] if summ[a]['rank'] else 99):
        s = summ[a]
        g = f"{s['geo']:.3f}x ({s['n_geo']})" if s['geo'] else '-'
        rk = f"{s['rank']:.2f}" if s['rank'] else '-'
        print(f"  {a:<16s}{s['cells_reached']:>8d}/{len(cells):<4d}{s['success']*100:8.1f}%"
              f"{g:>13s}{s['wtl']:>11s}{s['wtl_h']:>10s}{rk:>7s}")
    if stats:
        print(f"\n  Friedman chi2={stats.get('friedman_chi2', float('nan')):.2f}  "
              f"p={stats.get('friedman_p', float('nan')):.2e}  "
              f"Iman-Davenport F={stats.get('iman_davenport_F', float('nan')):.2f}  "
              f"CD={stats.get('CD', float('nan')):.3f}  (N={len(cells)}, k={len(algs)})")
    print("  W/T/L มองจากฝั่ง PEO: + คือ PEO ใช้ FEs น้อยกว่าอย่างมีนัยสำคัญ")
    print("  geo speedup = median NFE ของ EO / ของอัลกอริทึม บน cell ที่ทั้งคู่ถึง VTR (จำนวนในวงเล็บ)")

    # ---- CSV ----
    import csv

    def wcsv(name, header, rows):
        p = os.path.join(out, name)
        with open(p, 'w', encoding='utf-8-sig', newline='') as fh:
            w = csv.writer(fh)
            w.writerow(header)
            w.writerows(rows)
        print(f"  [csv] {p}  ({len(rows)} แถว)")

    rows = []
    for c in cells:
        f, D = parse_cell(c)
        for a in algs:
            st = R[c][a]
            sp = (R[c]['EO']['median_nfe'] / st['median_nfe']
                  if R[c]['EO'].get('median_nfe') and st.get('median_nfe') else None)
            v = vs.get(a, {}).get(c)
            rows.append([f, BENCH[f]['type'], D, a, fmt(st.get('median_nfe'), '.0f'),
                         fmt(st.get('mean_nfe'), '.1f'), fmt(st.get('std_nfe'), '.1f'),
                         fmt(st['success_rate'] * 100, '.1f'), st['n_reached'], st['n_runs'],
                         fmt(sp, '.4f'), fmt(st.get('median_final'), '.3e'),
                         fmt(st.get('best_final'), '.3e'),
                         v[1] if v else '', fmt(v[2], '.3e') if v else '',
                         v[4] if v else '', fmt(v[3], '.3e') if v else ''])
    wcsv('table_cells.csv',
         ['Function', 'Type', 'D', 'Algorithm', 'MedianNFE', 'MeanNFE', 'StdNFE',
          'SuccessPct', 'nReached', 'nRuns', 'SpeedupVsEO', 'MedianFinalError',
          'BestFinalError', 'Wilcoxon(PEO side)', 'p', 'Wilcoxon_Holm', 'p_Holm'], rows)
    wcsv('table_summary.csv',
         ['Algorithm', 'CellsReachedVTR', 'nCells', 'OverallSuccessPct',
          'GeoMeanSpeedupVsEO', 'nCellsInGeoMean', 'W/T/L(PEO side)',
          'W/T/L_Holm', 'MeanRank'],
         [[a, summ[a]['cells_reached'], len(cells), fmt(summ[a]['success'] * 100, '.1f'),
           fmt(summ[a]['geo'], '.4f'), summ[a]['n_geo'], summ[a]['wtl'], summ[a]['wtl_h'],
           fmt(summ[a]['rank'], '.4f')] for a in algs])
    if stats:
        wcsv('table_ranks.csv',
             ['Algorithm', 'MeanRank', 'CD', 'nBlocks', 'nTreatments', 'FriedmanChi2',
              'FriedmanP', 'ImanDavenportF', 'ImanDavenportDF'],
             [[l, fmt(r, '.4f'), fmt(stats.get('CD'), '.4f'), stats['n_blocks'],
               stats['n_treatments'], fmt(stats.get('friedman_chi2'), '.4f'),
               fmt(stats.get('friedman_p'), '.3e'), fmt(stats.get('iman_davenport_F'), '.4f'),
               str(stats.get('iman_davenport_df', ''))]
              for l, r in sorted(zip(stats['labels'], stats['mean_ranks']), key=lambda t: t[1])])

    # ---- รูป: CD + success heatmap (ใช้ฟังก์ชันเดียวกับ stage4) ----
    blob = dict(stats=stats, locked_label='PEO', config_order=algs,
                cells={c: dict(configs={a: dict(
                    speedup=(R[c]['EO']['median_nfe'] / R[c][a]['median_nfe']
                             if R[c]['EO'].get('median_nfe') and R[c][a].get('median_nfe')
                             else None),
                    success_rate=R[c][a]['success_rate']) for a in algs}) for c in cells})
    try:
        S4.make_figures(fig_dir, {'compare': blob}, args.alpha)
    except Exception as e:
        print(f"  [ข้ามรูป] {e}")

    # ---- summary ----
    L = ['=' * 78, '  PEO เทียบอัลกอริทึมของเปเปอร์ EO  (ทุกตัวเลขมาจากตารางใน folder นี้)',
         '=' * 78,
         f"  {len(cells)} cells, {args.runs} runs, MaxFEs {args.max_fes:,}, VTR {args.vtr:g}, "
         f"seed-paired; EO และ PEO จาก {args.peo_dir}", '']
    for a in sorted(algs, key=lambda a: summ[a]['rank'] if summ[a]['rank'] else 99):
        s = summ[a]
        L.append(f"  {a:<14s} rank {fmt(s['rank'], '.2f'):>5s}  ถึง VTR {s['cells_reached']:>2d}/"
                 f"{len(cells)} cell  success {s['success']*100:5.1f}%  "
                 f"geo speedup vs EO {fmt(s['geo'], '.3f') or '-':>6s} ({s['n_geo']} cell)  "
                 f"PEO W/T/L {s['wtl'] or '-':>8s} (Holm {s['wtl_h'] or '-'})")
    if stats:
        L += ['', f"  Friedman chi2={stats.get('friedman_chi2', float('nan')):.2f} "
                  f"p={stats.get('friedman_p', float('nan')):.2e}  Iman-Davenport "
                  f"F={stats.get('iman_davenport_F', float('nan')):.2f}  "
                  f"CD={stats.get('CD', float('nan')):.3f}"]
    L += ['', '  หมายเหตุ: อัลกอริทึมที่ไม่ถึง VTR ได้ penalized NFE = MaxFEs ซึ่งเสมอกันใน',
          '  การจัดอันดับ ดู MedianFinalError ใน table_cells.csv เพื่อแยกตัวที่ไม่ถึง VTR']
    with open(os.path.join(out, 'compare_summary.txt'), 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(L) + '\n')
    print('\n'.join(L))
    save_json(dict(version=VERSION, cmp_version=CMP_VERSION, timestamp=ts,
                   config=dict(profile=args.profile, runs=args.runs, max_FEs=args.max_fes,
                               VTR=args.vtr, pop=N_POP, algos=algs),
                   summary=summ, stats=stats, cells=cells),
              os.path.join(out, f'compare_{ts}.json'))


def engineering_table(args, out, eng_dir):
    import csv
    import pgm_engineering as ENG
    print(f"\n{'='*78}\n  ปัญหาวิศวกรรม\n{'='*78}")
    probs = list(ENG.PROBLEMS.keys())
    eseeds = make_seeds(1, len(probs), args.eng_runs)[0]
    shared = ensure_dir(SHARED_CELLS)
    rows = []
    for pi, pname in enumerate(probs):
        peo = ENG.run_one('EO', pname, PEO_ACTIVE, eseeds[pi], N=N_POP,
                          max_FEs=args.eng_max_fes, ns=args.ns, cache_dir=shared, fresh=False)
        res = {'PEO': peo,
               'EO': ENG.run_one('EO', pname, (), eseeds[pi], N=N_POP,
                                 max_FEs=args.eng_max_fes, ns=args.ns,
                                 cache_dir=shared, fresh=False)}
        for a in args.alg_list:
            k = cell_key('ENGCMP', a, pname, f'N{N_POP}', f'FE{args.eng_max_fes}',
                         f'R{args.eng_runs}', f'C{ENG.PENALTY:g}',
                         f'S{seed_hash(eseeds[pi])}', f'v{CMP_VERSION}')
            res[a] = load_json(os.path.join(eng_dir, k + '.json'))
        print(f"\n    {pname}  (f* ที่รู้กัน {ENG.PROBLEMS[pname]['known_f']:.6g})")
        for a, r in res.items():
            if r is None:
                continue
            sym, p, npair = ('', float('nan'), 0) if a == 'PEO' else ENG.paired_wilcoxon(peo, r)
            print(f"      {a:<14s} best={fmt(r['best'], '.6g'):>12s} mean={fmt(r['mean'], '.6g'):>12s}"
                  f"  std={fmt(r['std'], '.3g'):>9s}  feasible={r['feasible_rate']*100:5.1f}%"
                  f"  {('PEO ' + sym) if sym else ''}")
            rows.append([pname, a, fmt(r['best'], '.10g'), fmt(r['mean'], '.10g'),
                         fmt(r['worst'], '.10g'), fmt(r['std'], '.6g'), fmt(r['median'], '.10g'),
                         r['n_feasible'], r['n_runs'], fmt(r['feasible_rate'] * 100, '.1f'),
                         sym, fmt(p, '.3e'), npair,
                         fmt(ENG.PROBLEMS[pname]['known_f'], '.10g')])
    p = os.path.join(out, 'table_engineering.csv')
    with open(p, 'w', encoding='utf-8-sig', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['Problem', 'Algorithm', 'Best', 'Mean', 'Worst', 'Std', 'Median',
                    'nFeasible', 'nRuns', 'FeasiblePct', 'Wilcoxon(PEO side)', 'p',
                    'nPaired', 'KnownBest'])
        w.writerows(rows)
    print(f"\n  [csv] {p}  ({len(rows)} แถว)")
    print("  Wilcoxon มองจากฝั่ง PEO บนรันที่ feasible ทั้งคู่: + คือ PEO ได้ค่าต่ำกว่า")


if __name__ == '__main__':
    sys.exit(main())
