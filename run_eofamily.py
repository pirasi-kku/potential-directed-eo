# -*- coding: utf-8 -*-
"""
run_eofamily.py
===============
รันคู่เทียบตระกูล EO (self-EO, AEO จาก pgm_eofamily) ด้วยโปรโตคอลเดียวกับผลอื่นของเปเปอร์

    ส่วน        โปรโตคอล (เหมือนผลเดิมทุกตัวอักษร)
    centered    29 cell ของ stage1, 50 รัน, 150,000 FEs, VTR 1e-8,
                ประชากร 50, seed = make_seeds(1, 29, 50) เหมือน run_compare
    cec         CEC 2017 F1, F3-F30, D = 10/30/50, 51 รัน (3 chunk),
                10000 D FEs, seed ของ run_cec17.seed_table, checkpoint 14 จุด
    eng         4 ปัญหา, 30 รัน, 20,000 FEs, ประชากร 50,
                static penalty ของ pgm_engineering, seed = make_seeds(1, 4, 30)

ผลอยู่ใน results/eofamily/<ส่วน>/cells  รูปแบบ JSON เหมือนผลเดิมของแต่ละส่วน
(run_compare.job_bench, run_cec17.job, run_compare.job_eng)
หยุดกลางทางได้ สั่งใหม่จะข้ามงานที่เสร็จแล้ว  ตาราง CEC และวิศวกรรมทำด้วย make_peo_extra.py

ส่วน cec ต้องมี cec2017-py (ดู requirements.txt)

การรัน (Anaconda Prompt)
-----------------------
    python check_eofamily.py                  ตรวจกับตัวเลขในเปเปอร์ต้นฉบับก่อน
    python run_eofamily.py --dry-run          ดูจำนวนงานและเวลาโดยประมาณ
    python run_eofamily.py --workers 12       รันทุกส่วน (งานยาวสุดเริ่มก่อน)
    python run_eofamily.py --parts centered,eng --workers 12    เฉพาะบางส่วน

VERSION: 1.0
"""

import os
import time
import argparse
import concurrent.futures as cf

import numpy as np

from pgm_core import (BENCH, Tee, ensure_dir, save_json, load_json, stamp, make_seeds,
                      cell_key, bench_fingerprint, run_trial, aggregate, objective, DEF_VTR)
from pgm_eofamily import EOFAMILY, VERSION as EOF_VERSION
from run_shift import seed_hash, parse_cell, STAGE1_LATEST
import run_cec17 as CEC

VERSION = "1.0"
OUT = os.path.join('results', 'eofamily')
PARTS = ('centered', 'cec', 'eng')
ALGS = list(EOFAMILY)
N_POP = 50
RUNS = 50
MAX_FES = 150_000
VTR = DEF_VTR
ENG_RUNS = 30
ENG_FES = 20_000


def part_dir(part):
    return os.path.join(OUT, {'cec': 'cec17'}.get(part, part), 'cells')


# ==============================================================================
#  KEYS
# ==============================================================================
def key_centered(alg, f, D, seeds):
    return cell_key('EOFC', alg, f, f'D{D}', f'N{N_POP}', f'FE{MAX_FES}', f'V{VTR:g}',
                    f'R{len(seeds)}', f'S{seed_hash(seeds)}', f'fp{bench_fingerprint(f)}',
                    f'v{EOF_VERSION}')


def key_cec(alg, D, fid, seeds, chunk):
    return cell_key('EOF17', alg, f'F{fid}', f'D{D}', f'N{N_POP}', f'FE{10000 * D}', f'V{CEC.VTR:g}',
                    f'R{CEC.RUNS}', f'c{chunk}of{CEC.CHUNKS}', f'S{seed_hash(seeds)}',
                    f'cec{CEC.CEC_COMMIT}', f'v{EOF_VERSION}')


def key_eng(alg, pname, seeds):
    import pgm_engineering as ENG
    return cell_key('EOFENG', alg, pname, f'N{N_POP}', f'FE{ENG_FES}', f'R{len(seeds)}',
                    f'C{ENG.PENALTY:g}', f'S{seed_hash(seeds)}', f'v{EOF_VERSION}')


# ==============================================================================
#  JOBS (ระดับ module เพื่อให้ multiprocessing บน Windows เรียกได้)
# ==============================================================================
def job_centered(alg, f, D, seeds, path):
    fn = EOFAMILY[alg]['fn']
    t0 = time.perf_counter()
    trials = [run_trial(fn, f, D, N=N_POP, max_FEs=MAX_FES, VTR=VTR, seed=int(s)) for s in seeds]
    st = aggregate(trials, max_FEs=MAX_FES)
    st.update(algo=alg, function=f, D=D, N=N_POP, max_FEs=MAX_FES, VTR=VTR,
              nfe_list=[t['nfe_to_vtr'] for t in trials],
              final_list=[t['best_fitness'] for t in trials],
              seconds_list=[t['seconds'] for t in trials],
              seeds=[int(s) for s in seeds], seed_hash=seed_hash(seeds), eof_version=EOF_VERSION)
    save_json(st, path, quiet=True)
    return alg, f"centered {f}|D{D}", time.perf_counter() - t0


def job_cec(alg, D, fid, seeds, chunk, path):
    fn = EOFAMILY[alg]['fn']
    max_fes = 10000 * D
    t0 = time.perf_counter()
    err, nfe, curves, secs = [], [], [], []
    for s in seeds[CEC.chunk_slice(chunk)]:
        t1 = time.perf_counter()
        rec = CEC.Recorder(CEC.CEC17(fid, D), max_fes)
        n, _, _ = fn(rec, CEC.LB, CEC.UB, D, N=N_POP, max_FEs=max_fes, VTR=CEC.VTR, seed=int(s))
        err.append(float(rec.best))
        nfe.append(None if n is None else int(n))
        curves.append(rec.finish())
        secs.append(time.perf_counter() - t1)
    save_json(dict(alg=alg, D=D, fid=fid, chunk=chunk, n_chunks=CEC.CHUNKS, max_fes=max_fes,
                   seeds=[int(s) for s in seeds[CEC.chunk_slice(chunk)]], err=err, nfe=nfe,
                   curves=curves, checkpoints=list(CEC.CHECKPOINTS), seconds=secs,
                   version=EOF_VERSION, cec_commit=CEC.CEC_COMMIT),
              path, quiet=True)
    return alg, f"CEC F{fid} D{D} chunk {chunk + 1}/{CEC.CHUNKS}", time.perf_counter() - t0


def job_eng(alg, pname, seeds, path):
    import pgm_engineering as ENG
    P = ENG.PROBLEMS[pname]
    F = ENG.penalized(pname)
    D = len(P['lb'])
    fn = EOFAMILY[alg]['fn']
    objs, feas, best_x, secs = [], [], None, 0.0
    best_feasible = np.inf
    for s in seeds:
        t0 = time.perf_counter()
        _, _, extra = fn(F, P['lb'], P['ub'], D, N=N_POP, max_FEs=ENG_FES, VTR=-np.inf, seed=int(s))
        secs += time.perf_counter() - t0
        x = extra.get('best_x')
        if x is None:
            objs.append(float('nan'))
            feas.append(False)
            continue
        x = np.asarray(x, dtype=float)
        fx = P['obj'](x)
        ok = ENG.max_violation(pname, x) <= ENG.FEAS_TOL
        objs.append(float(fx))
        feas.append(bool(ok))
        if ok and fx < best_feasible:
            best_feasible = fx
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
        seeds=[int(s) for s in seeds], seed_hash=seed_hash(seeds), eof_version=EOF_VERSION)
    save_json(out, path, quiet=True)
    return alg, f"eng {pname}", secs


# ==============================================================================
#  PLAN
# ==============================================================================
def suite_cells():
    s1 = load_json(STAGE1_LATEST)
    if s1 is None:
        raise SystemExit(f"not found: {STAGE1_LATEST}")
    usable = list(s1['usable']['EO'])
    tab = make_seeds(1, len(usable), RUNS)[0]
    return [(parse_cell(c), tab[i]) for i, c in enumerate(usable)]


def eng_plan():
    import pgm_engineering as ENG
    probs = list(ENG.PROBLEMS)
    tab = make_seeds(1, len(probs), ENG_RUNS)[0]
    return [(p, tab[i]) for i, p in enumerate(probs)]


def plan(args):
    """คืน list ของ (cost, callable, args, path) ทุกงาน และจำนวนที่เสร็จแล้ว"""
    jobs, done = [], 0
    for part in args.parts:
        cdir = ensure_dir(part_dir(part))
        if part == 'centered':
            for (f, D), seeds in suite_cells():
                for a in args.algs:
                    p = os.path.join(cdir, key_centered(a, f, D, seeds) + '.json')
                    item = (job_centered, (a, f, D, seeds, p))
                    if args.fresh or not os.path.exists(p):
                        jobs.append((part, MAX_FES * RUNS, D) + item)
                    else:
                        done += 1
        elif part == 'cec':
            tab = CEC.seed_table()
            for D in args.dims:
                for fid in CEC.FUNCS:
                    seeds = CEC.seeds_of(tab, D, fid)
                    for a in args.algs:
                        for k in range(CEC.CHUNKS):
                            p = os.path.join(cdir, key_cec(a, D, fid, seeds, k) + '.json')
                            n = len(range(CEC.RUNS)[CEC.chunk_slice(k)])
                            if args.fresh or not os.path.exists(p):
                                jobs.append(('cec', 10000 * D * n, D, job_cec, (a, D, fid, seeds, k, p)))
                            else:
                                done += 1
        elif part == 'eng':
            for pname, seeds in eng_plan():
                for a in args.algs:
                    p = os.path.join(cdir, key_eng(a, pname, seeds) + '.json')
                    if args.fresh or not os.path.exists(p):
                        jobs.append(('eng', ENG_FES * ENG_RUNS, 0, job_eng, (a, pname, seeds, p)))
                    else:
                        done += 1
    # งานยาวสุดก่อน เพื่อให้ core ไม่ว่างตอนท้าย
    jobs.sort(key=lambda j: -j[1])
    return jobs, done


def run_jobs(jobs, workers):
    n, k, t0 = len(jobs), 0, time.perf_counter()

    def show(r):
        print(f"    [{k}/{n}] {r[0]:<8s} {r[1]:<34s} {r[2]:8.1f}s   "
              f"total {(time.perf_counter() - t0) / 3600:6.2f} h", flush=True)

    if workers <= 1:
        for j in jobs:
            r = j[3](*j[4])
            k += 1
            show(r)
        return
    with cf.ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(j[3], *j[4]) for j in jobs]
        for fu in cf.as_completed(futs):
            r = fu.result()
            k += 1
            show(r)


def dry_run(args, jobs):
    print("\n  timing (3,000 FEs per algorithm)")
    per = {}
    g = objective('F07_Rastrigin', 50)
    info = BENCH['F07_Rastrigin']
    for a in args.algs:
        t0 = time.perf_counter()
        EOFAMILY[a]['fn'](g, info['lb'], info['ub'], 50, N=N_POP, max_FEs=3000, VTR=-np.inf, seed=1)
        per[(a, 'bench')] = (time.perf_counter() - t0) / 3000
        print(f"    {a:<8s} F07 D=50           {per[(a, 'bench')] * 1e6:7.1f} us/FE")
    have_cec = True
    if 'cec' in args.parts:
        try:
            for a in args.algs:
                t0 = time.perf_counter()
                EOFAMILY[a]['fn'](CEC.CEC17(10, 30), CEC.LB, CEC.UB, 30, N=N_POP, max_FEs=3000,
                                  VTR=-np.inf, seed=1)
                per[(a, 'cec')] = (time.perf_counter() - t0) / 3000
                print(f"    {a:<8s} CEC 2017 F10 D=30  {per[(a, 'cec')] * 1e6:7.1f} us/FE")
        except Exception as e:                   # noqa: BLE001
            have_cec = False
            print(f"    cannot load cec2017 ({type(e).__name__}: {e}); the cec part cannot run")
    tot = {}
    for part, fes, _, _, a in jobs:
        if part == 'cec' and not have_cec:
            continue
        alg = a[0]
        rate = per.get((alg, 'cec' if part == 'cec' else 'bench'), per[(alg, 'bench')])
        tot[part] = tot.get(part, 0.0) + fes * rate
    print("\n  worst-case CPU time (every run uses all FEs; most centered runs stop at the VTR much earlier)")
    for part in PARTS:
        if part in tot:
            print(f"    {part:<9s} ~{tot[part] / 3600:7.1f} CPU hours")
    allh = sum(tot.values()) / 3600
    print(f"    total     ~{allh:7.1f} CPU hours  ->  --workers {args.workers} "
          f"~{allh / max(1, args.workers):.1f} hours")
    if not have_cec and 'cec' in args.parts:
        print("    (cec part not included because cec2017 could not be loaded)")
    print("\n  --dry-run: nothing was run")


# ==============================================================================
#  MAIN
# ==============================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--parts', type=str, default=','.join(PARTS))
    ap.add_argument('--algos', type=str, default=','.join(ALGS))
    ap.add_argument('--dims', type=str, default='10,30,50', help='for the cec part')
    ap.add_argument('--workers', type=int, default=1)
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--fresh', action='store_true')
    args, _ = ap.parse_known_args()
    args.parts = [p.strip() for p in args.parts.split(',') if p.strip()]
    args.algs = [a.strip() for a in args.algos.split(',') if a.strip()]
    args.dims = [int(d) for d in args.dims.split(',') if d.strip()]
    if any(p not in PARTS for p in args.parts):
        raise SystemExit(f"--parts must be from {PARTS}")
    if any(a not in EOFAMILY for a in args.algs):
        raise SystemExit(f"--algos must be from {list(EOFAMILY)}")
    if any(d not in CEC.DIMS for d in args.dims):
        raise SystemExit(f"--dims must be from {CEC.DIMS}")

    ensure_dir(OUT)
    ts = stamp()
    with Tee(os.path.join(OUT, f'eofamily_{ts}.log')):
        print(f"EO-family comparators   ({ts})   run_eofamily {VERSION}, pgm_eofamily {EOF_VERSION}")
        for a in args.algs:
            print(f"    {a:<8s} pop={EOFAMILY[a]['pop']:<16s} {EOFAMILY[a]['note']}")
        print(f"  parts={','.join(args.parts)}  CEC dims={args.dims}  workers={args.workers}")
        print("=" * 78)
        jobs, done = plan(args)
        by = {}
        for j in jobs:
            by[j[0]] = by.get(j[0], 0) + 1
        print(f"\n  jobs done {done}   jobs to run {len(jobs)}  "
              + '  '.join(f"{p}:{by[p]}" for p in PARTS if p in by))
        if args.dry_run:
            dry_run(args, jobs)
            return 0
        t0 = time.perf_counter()
        run_jobs(jobs, args.workers)
        print(f"\n  finished in {(time.perf_counter() - t0) / 3600:.2f} hours")
        print("  next: python make_peo_extra.py")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
