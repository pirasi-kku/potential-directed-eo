# -*- coding: utf-8 -*-
"""
run_shift.py
============
Shifted check: ย้ายจุดต่ำสุดของทุกฟังก์ชันไปที่จุดสุ่มภายในโดเมน แล้ววัดว่า
ความเร็วของ PEO เหนือ EO ยังอยู่หรือไม่

ทำไม
----
EO ถูกจัดว่ามี center bias (Kudela 2022, 2023) และ 28 จาก 29 cell ของชุดทดสอบ
มีจุดต่ำสุดที่จุดกำเนิด cell เดียวที่จุดต่ำสุดไม่อยู่ที่จุดกำเนิด (F14 D=50)
คือ cell เดียวที่ PEO แพ้ EO ถ้าความเร็วมาจากตำแหน่งของจุดต่ำสุด ผลจะหายไป
เมื่อเลื่อนจุดต่ำสุดออกไป

การเลื่อน
---------
    g(x) = f(x - o + x0) - f*
x0 = จุดต่ำสุดเดิมของฟังก์ชัน (ส่วนใหญ่คือ 0; F14 คือ x_i = i; F15 คือ 1; F18 คือ 0.9)
o  = จุดต่ำสุดใหม่ สุ่มสม่ำเสมอใน [lb + 0.1(ub-lb), ub - 0.1(ub-lb)] ต่อมิติ
     (เท่ากับ [0.8 lb, 0.8 ub] สำหรับโดเมนสมมาตร แบบเดียวกับ CEC)
     สุ่มครั้งเดียวต่อ (ฟังก์ชัน, D) ด้วย seed คงที่ ทุก config ใช้ o เดียวกัน
     ค่า o ทั้งหมดบันทึกไว้ใน results/shift/offsets.json เพื่อให้ทำซ้ำได้
โดเมนค้นหาเหมือนเดิม g(o) = 0 ทุก cell (ตรวจทุกครั้งก่อนรัน)

สิ่งที่รัน
---------
    EO            baseline
    sign~frozen   sign เดียวกันทุกมิติ สุ่ม 50/50 ไม่เรียนรู้
    PEO           gate + sign + pool, bandit เดิม (รุ่นที่ใช้ในเปเปอร์)
  และถ้าระบุ --comparators เช่น CMA-ES,SHADE,LSHADE-SPACMA ก็รันตัวเหล่านั้นด้วย
โปรโตคอลเหมือนเดิม: 50 runs, 150,000 FEs, VTR 1e-8, ประชากร 50, seed เดียวกับรอบแรก

การรัน (Anaconda Prompt)
-----------------------
    python run_shift.py --dry-run
    python -u run_shift.py --workers 6
    python -u run_shift.py --workers 6 --comparators CMA-ES,SHADE,LSHADE-SPACMA
    python -u run_shift.py --workers 6 --all-cells     ทั้ง 40 cell รวม 11 cell ที่ stage1 ตัดออก

หยุดได้ด้วย Ctrl+C แล้วสั่งใหม่ งานที่เสร็จแล้วไม่ต้องรันซ้ำ

Output (results/shift/)
-----------------------
    offsets.json            จุดต่ำสุดใหม่ของแต่ละ cell
    table_cells.csv         ราย cell: median NFE, success, speedup เทียบ EO (shifted),
                            median final error, Wilcoxon
    table_summary.csv       ต่อ config: geo-mean speedup, W/T/L เทียบ EO (Holm), success
    table_vs_centered.csv   speedup ราย cell ก่อนและหลังเลื่อน (อ่านผลเดิมจาก results/peo)
    table_ranks.csv         Friedman / Nemenyi (เมื่อมี comparators)
    shift_summary.txt       คำตอบหลักในไฟล์เดียว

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
    BENCH, bench_opt, bench_fingerprint, Tee, ensure_dir, save_json, load_json,
    stamp, geo_mean, make_seeds, aggregate, cell_key, PROFILES, DEF_VTR, DEF_NS,
    get_dims,
)
from pgm_eo import eo, VERSION as EO_VERSION
from pgm_comparators import COMPARATORS, VERSION as CMP_VERSION

VERSION = "1.0"

STAGE1_LATEST = os.path.join('results', 'stage1', 'stage1_latest.json')
N_POP = 50
SHIFT_MASTER = 20261016
MARGIN = 0.1                     # จุดต่ำสุดใหม่อยู่ห่างขอบอย่างน้อย 10% ของช่วง

EO_CONFIGS = {
    'EO':          dict(active=(), kw={}),
    'sign~frozen': dict(active=('sign',), kw=dict(eps_init=1.0, eps_min=1.0)),
    'PEO':         dict(active=('gate', 'sign', 'pool'), kw={}),
}
ROUND1_LABEL = {'EO': 'baseline', 'sign~frozen': 'sign~frozen', 'PEO': 'gate+sign+pool'}


# ==============================================================================
#  SHIFTED OBJECTIVE
# ==============================================================================
def x0_of(fname, D):
    """ตำแหน่งจุดต่ำสุดเดิมของฟังก์ชัน"""
    if fname == 'F14_Schwefel24':
        return np.arange(1, D + 1, dtype=float)
    if fname == 'F15_Schwefel225':
        return np.ones(D)
    if fname == 'F18_Trigonometric2':
        return np.full(D, 0.9)
    return np.zeros(D)


def offset_of(fname, D):
    info = BENCH[fname]
    lb, ub = float(info['lb']), float(info['ub'])
    fidx = list(BENCH).index(fname)
    rng = np.random.default_rng(np.random.SeedSequence([SHIFT_MASTER, fidx, D]))
    span = ub - lb
    return lb + MARGIN * span + (1 - 2 * MARGIN) * span * rng.random(D)


class Shifted:
    """g(x) = f(x - o + x0) - f*   (picklable สำหรับ multiprocessing)"""

    def __init__(self, fname, D):
        self.fname = fname
        self.D = D
        self.o = offset_of(fname, D)
        self.x0 = x0_of(fname, D)
        self.fstar = bench_opt(fname, D)

    def __call__(self, x):
        return BENCH[self.fname]['func'](np.asarray(x) - self.o + self.x0) - self.fstar


def offset_hash(fname, D):
    o = offset_of(fname, D)
    return hashlib.md5(np.round(o, 12).tobytes()).hexdigest()[:8]


def seed_hash(seeds):
    return hashlib.md5(','.join(str(int(s)) for s in seeds).encode()).hexdigest()[:8]


# ==============================================================================
#  CLI
# ==============================================================================
def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument('--profile', default='paper', choices=sorted(PROFILES))
    ap.add_argument('--runs', type=int, default=None)
    ap.add_argument('--max-fes', type=int, default=None)
    ap.add_argument('--funcs', type=str, default=None)
    ap.add_argument('--all-cells', action='store_true',
                    help='ทั้ง 40 cell (20 ฟังก์ชัน x 2 มิติ) แทน 29 cell ของ stage1')
    ap.add_argument('--comparators', type=str, default='',
                    help='เช่น CMA-ES,SHADE,LSHADE-SPACMA (ค่าเริ่มต้น = ไม่รัน)')
    ap.add_argument('--workers', type=int, default=1)
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--fresh', action='store_true')
    ap.add_argument('--alpha', type=float, default=0.05)
    args, _ = ap.parse_known_args()
    prof = PROFILES[args.profile]
    args.runs = args.runs or prof['runs']
    args.max_fes = args.max_fes or prof['max_fes']
    args.vtr = DEF_VTR
    args.ns = DEF_NS
    args.cmp = [a.strip() for a in args.comparators.split(',') if a.strip()]
    bad = [a for a in args.cmp if a not in COMPARATORS]
    if bad:
        raise SystemExit(f"ไม่รู้จัก: {bad}  (มี {list(COMPARATORS)})")
    args.out = (os.path.join('results', 'shift') if args.profile == 'paper'
                else os.path.join('results', f'shift_{args.profile}'))
    args.peo_dir = (os.path.join('results', 'peo') if args.profile == 'paper'
                    else os.path.join('results', f'peo_{args.profile}'))
    return args


def parse_cell(key):
    f, d = key.split('|')
    return f, int(d[1:])


def key_of(alg, fname, D, args, seeds):
    ver = EO_VERSION if alg in EO_CONFIGS else CMP_VERSION
    return cell_key('SHIFT', alg, fname, f'D{D}', f'O{offset_hash(fname, D)}',
                    f'N{N_POP}', f'FE{args.max_fes}', f'V{args.vtr:g}',
                    f'R{len(seeds)}', f'S{seed_hash(seeds)}',
                    f'fp{bench_fingerprint(fname)}', f'v{ver}')


# ==============================================================================
#  JOB (ระดับ module เพื่อให้ multiprocessing บน Windows เรียกได้)
# ==============================================================================
def job(alg, fname, D, seeds, max_fes, vtr, ns, path):
    g = Shifted(fname, D)
    info = BENCH[fname]
    t0 = time.perf_counter()
    trials = []
    for s in seeds:
        t1 = time.perf_counter()
        if alg in EO_CONFIGS:
            c = EO_CONFIGS[alg]
            nfe, fb, _ = eo(g, info['lb'], info['ub'], D, N=N_POP, max_FEs=max_fes,
                            VTR=vtr, seed=int(s), active=c['active'], ns=ns, **c['kw'])
        else:
            nfe, fb, _ = COMPARATORS[alg]['fn'](g, info['lb'], info['ub'], D, N=N_POP,
                                                max_FEs=max_fes, VTR=vtr, seed=int(s))
        trials.append(dict(nfe_to_vtr=nfe, reached=nfe is not None, best_fitness=float(fb),
                           seconds=time.perf_counter() - t1))
    st = aggregate(trials, max_FEs=max_fes)
    st.update(algo=alg, function=fname, D=D, shifted=True,
              offset_hash=offset_hash(fname, D),
              nfe_list=[t['nfe_to_vtr'] for t in trials],
              final_list=[t['best_fitness'] for t in trials],
              seeds=[int(s) for s in seeds], seed_hash=seed_hash(seeds))
    save_json(st, path, quiet=True)
    return alg, f"{fname}|D{D}", time.perf_counter() - t0


def run_jobs(jobs, workers):
    if not jobs:
        return
    n, done, t0 = len(jobs), 0, time.perf_counter()

    def show(r):
        print(f"    [{done}/{n}] {r[0]:<14s} {r[1]:<26s} {r[2]:7.1f}s   "
              f"รวม {(time.perf_counter()-t0)/60:6.1f} นาที", flush=True)

    if workers <= 1:
        for a in jobs:
            r = job(*a)
            done += 1
            show(r)
        return
    with cf.ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(job, *a) for a in jobs]
        for fu in cf.as_completed(futs):
            r = fu.result()
            done += 1
            show(r)


# ==============================================================================
#  STATS HELPERS
# ==============================================================================
def pen(st, mf):
    return np.array([(v if v is not None else mf) for v in st['nfe_list']], float)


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


def ratio(a, b):
    """median ของ a หารด้วย median ของ b  (>1 = b เร็วกว่า)"""
    if not a or not b or not a.get('median_nfe') or not b.get('median_nfe'):
        return None
    return a['median_nfe'] / b['median_nfe']


# ==============================================================================
#  MAIN
# ==============================================================================
def main():
    args = parse_args()
    out = ensure_dir(args.out)
    cells_dir = ensure_dir(os.path.join(out, 'cells'))
    ts = stamp()

    s1 = load_json(STAGE1_LATEST)
    if s1 is None:
        raise SystemExit(f"ไม่พบ {STAGE1_LATEST}")
    usable = list(s1['usable'].get('EO', []))
    if args.all_cells:
        all_cells = [f"{f}|D{d}" for f in BENCH
                     for d in ((52, 100) if f == 'F12_PowellSingular2' else (50, 100))]
        # seed: cell ของ stage1 ใช้ seed เดิม cell ที่เพิ่มมาใช้ seed ต่อท้ายตาราง
        tab = make_seeds(1, len(usable) + len(all_cells), args.runs)[0]
        seed_of = {c: tab[i] for i, c in enumerate(usable)}
        extra = [c for c in all_cells if c not in seed_of]
        for j, c in enumerate(extra):
            seed_of[c] = tab[len(usable) + j]
        cells = all_cells
    else:
        tab = make_seeds(1, len(usable), args.runs)[0]
        seed_of = {c: tab[i] for i, c in enumerate(usable)}
        cells = usable
    if args.funcs:
        want = {s.strip() for s in args.funcs.split(',') if s.strip()}
        cells = [c for c in cells if parse_cell(c)[0] in want]
    algs = list(EO_CONFIGS) + args.cmp

    with Tee(os.path.join(out, f'shift_{ts}.log')):
        print(f"Shifted check   ({ts})   run_shift {VERSION}, pgm_eo {EO_VERSION}")
        print(f"  profile={args.profile}  runs={args.runs}  MaxFEs={args.max_fes:,}  "
              f"VTR={args.vtr:g}  pop={N_POP}  cells={len(cells)}  workers={args.workers}")
        print(f"  algorithms: {', '.join(algs)}")
        print(f"  g(x) = f(x - o + x0) - f*,  o ~ U[lb + {MARGIN}(ub-lb), ub - {MARGIN}(ub-lb)]")
        print("=" * 78)

        # ---- ตรวจการเลื่อน: g(o) ต้องเท่ากับ 0 ----
        offsets, bad = {}, []
        for c in cells:
            f, D = parse_cell(c)
            g = Shifted(f, D)
            v = g(g.o)
            offsets[c] = dict(offset=g.o.tolist(), x0_kind=('i' if f == 'F14_Schwefel24'
                              else '1' if f == 'F15_Schwefel225' else
                              '0.9' if f == 'F18_Trigonometric2' else '0'),
                              hash=offset_hash(f, D), g_at_optimum=float(v))
            if abs(v) > 1e-10:
                bad.append((c, v))
        print(f"\n  ตรวจ g(o) = 0: {'ผ่านทุก cell' if not bad else 'ไม่ผ่าน'}")
        for c, v in bad:
            print(f"    [ไม่ผ่าน] {c}: g(o) = {v:.3e}")
        if bad:
            raise SystemExit("หยุด: การเลื่อนไม่ถูกต้อง")
        save_json(dict(master_seed=SHIFT_MASTER, margin=MARGIN, offsets=offsets),
                  os.path.join(out, 'offsets.json'), quiet=True)

        jobs = []
        for c in cells:
            f, D = parse_cell(c)
            seeds = seed_of[c]
            for a in algs:
                p = os.path.join(cells_dir, key_of(a, f, D, args, seeds) + '.json')
                if args.fresh or not os.path.exists(p):
                    jobs.append((a, f, D, seeds, args.max_fes, args.vtr, args.ns, p))
        print(f"\n  งานที่ต้องรัน {len(jobs)} (config x cell, ละ {args.runs} รัน)")

        if args.dry_run:
            print("\n  วัดความเร็ว (3,000 FEs ต่อ config บน F07 D=50 แบบเลื่อน) ...")
            g = Shifted('F07_Rastrigin', 50)
            info = BENCH['F07_Rastrigin']
            per = {}
            for a in algs:
                t0 = time.perf_counter()
                if a in EO_CONFIGS:
                    eo(g, info['lb'], info['ub'], 50, N=N_POP, max_FEs=3000, VTR=-np.inf,
                       seed=1, active=EO_CONFIGS[a]['active'], ns=args.ns, **EO_CONFIGS[a]['kw'])
                else:
                    COMPARATORS[a]['fn'](g, info['lb'], info['ub'], 50, N=N_POP,
                                         max_FEs=3000, VTR=-np.inf, seed=1)
                per[a] = (time.perf_counter() - t0) / 3000
                print(f"    {a:<14s} {per[a]*1e6:7.1f} us/FE")
            worst = sum(per[a] * args.max_fes * args.runs * len(cells) for a in algs)
            print(f"\n  กรณีแย่สุด (ทุกรันใช้ครบ {args.max_fes:,} FEs): ~{worst/3600:.1f} ชั่วโมง CPU")
            print(f"  ด้วย --workers 6 ประมาณ ~{worst/3600/6:.1f} ชั่วโมง")
            print("\n  --dry-run จึงยังไม่รันอะไร")
            return 0

        t0 = time.perf_counter()
        run_jobs(jobs, args.workers)
        print(f"\n  รันเสร็จใน {(time.perf_counter()-t0)/60:.1f} นาที")

        # ---- โหลดผล ----
        R, C = {}, {}
        for c in cells:
            f, D = parse_cell(c)
            seeds = seed_of[c]
            R[c] = {a: load_json(os.path.join(cells_dir, key_of(a, f, D, args, seeds) + '.json'))
                    for a in algs}
            # ผลแบบไม่เลื่อน (รอบแรก) เฉพาะ EO configs
            C[c] = {}
            for a in EO_CONFIGS:
                k = cell_key('EO', f, f'D{D}', ROUND1_LABEL[a], f'N{N_POP}',
                             f'FE{args.max_fes}', f'V{args.vtr:g}', f'ns{args.ns}',
                             f'R{len(seeds)}', f'S{seed_hash(seeds)}',
                             f'fp{bench_fingerprint(f)}')
                C[c][a] = load_json(os.path.join(args.peo_dir, 'cells', k + '.json'))
        analyse(args, out, ts, cells, R, C, algs)
        print("\n  เสร็จทั้งหมด")
    return 0


def analyse(args, out, ts, cells, R, C, algs):
    import csv
    import run_stage4 as S4
    mf = args.max_fes
    print(f"\n{'='*78}\n  วิเคราะห์ (shifted)\n{'='*78}")

    def compare(A, B):
        """A เทียบ B ราย cell (ฝั่ง A) -> {cell: (sym, p, p_holm, sym_holm)}"""
        rows = []
        for c in cells:
            sym, p = S4.paired_wilcoxon(pen(R[c][A], mf), pen(R[c][B], mf), args.alpha)
            rows.append([c, sym, p])
        adj = holm([r[2] for r in rows])
        res = {}
        for r, pa in zip(rows, adj):
            sh = r[1] if (np.isfinite(pa) and pa < args.alpha) else ('=' if r[1] in '+-=' else r[1])
            res[r[0]] = (r[1], r[2], pa, sh)
        return res

    vs_eo = {a: compare(a, 'EO') for a in algs if a != 'EO'}
    peo_vs_frozen = compare('PEO', 'sign~frozen')

    summ = {}
    for a in algs:
        sps = [ratio(R[c]['EO'], R[c][a]) for c in cells]
        sps = [s for s in sps if s]
        reached = sum(1 for c in cells if R[c][a]['n_reached'] > 0)
        succ = sum(R[c][a]['n_reached'] for c in cells) / sum(R[c][a]['n_runs'] for c in cells)
        summ[a] = dict(geo=geo_mean(sps), n=len(sps), reached=reached, success=succ,
                       wtl=(wtl([vs_eo[a][c][0] for c in cells]) if a != 'EO' else ''),
                       wtl_h=(wtl([vs_eo[a][c][3] for c in cells]) if a != 'EO' else ''))
    # ค่าเดิมแบบไม่เลื่อน บน cell ชุดเดียวกัน
    cen = {}
    for a in EO_CONFIGS:
        if a == 'EO':
            continue
        sps = [ratio(C[c]['EO'], C[c][a]) for c in cells if C[c]['EO'] and C[c][a]]
        sps = [s for s in sps if s]
        cen[a] = dict(geo=geo_mean(sps), n=len(sps))

    print(f"\n  {'config':<16s}{'cell ถึง VTR':>13s}{'success':>9s}{'geo vs EO':>16s}"
          f"{'W/T/L vs EO':>13s}{'Holm':>10s}{'ไม่เลื่อน':>14s}")
    for a in algs:
        s = summ[a]
        g = f"{s['geo']:.3f}x ({s['n']})" if s['geo'] else '-'
        c0 = cen.get(a)
        g0 = f"{c0['geo']:.3f}x ({c0['n']})" if c0 and c0['geo'] else '-'
        print(f"  {a:<16s}{s['reached']:>8d}/{len(cells):<4d}{s['success']*100:8.1f}%"
              f"{g:>16s}{s['wtl']:>13s}{s['wtl_h']:>10s}{g0:>14s}")
    print(f"\n  PEO เทียบ sign~frozen (shifted): W/T/L {wtl([peo_vs_frozen[c][0] for c in cells])}"
          f"  Holm {wtl([peo_vs_frozen[c][3] for c in cells])}")

    # ส่วนแบ่งของ shared sign ใน log-speedup (cell ที่ทั้งสามถึง VTR)
    common = [c for c in cells if all(R[c][a].get('median_nfe') for a in EO_CONFIGS)]
    share = None
    if common:
        lt = np.mean([np.log(R[c]['EO']['median_nfe'] / R[c]['PEO']['median_nfe']) for c in common])
        ls = np.mean([np.log(R[c]['EO']['median_nfe'] / R[c]['sign~frozen']['median_nfe'])
                      for c in common])
        share = ls / lt if lt else float('nan')
        print(f"  ส่วนแบ่งของ shared sign ใน log-speedup ของ PEO (shifted, {len(common)} cell): "
              f"{share*100:.1f}%  (ไม่เลื่อน: 95.5%)")

    stats = None
    if len(algs) >= 3 and len(cells) >= 2:
        M = np.array([[np.median(pen(R[c][a], mf)) for a in algs] for c in cells])
        stats = S4.friedman_nemenyi(M, algs, args.alpha)
        mr = sorted(zip(stats['labels'], stats['mean_ranks']), key=lambda t: t[1])
        print(f"\n  Friedman chi2={stats.get('friedman_chi2', float('nan')):.2f} "
              f"p={stats.get('friedman_p', float('nan')):.2e}  CD={stats.get('CD', float('nan')):.3f}")
        print('  mean rank: ' + ', '.join(f"{l} {r:.2f}" for l, r in mr))

    # ---- CSV ----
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
            v = vs_eo.get(a, {}).get(c)
            rows.append([f, D, a, fmt(st.get('median_nfe'), '.0f'),
                         fmt(st['success_rate'] * 100, '.1f'), st['n_reached'], st['n_runs'],
                         fmt(ratio(R[c]['EO'], st), '.4f'), fmt(st.get('median_final'), '.3e'),
                         v[0] if v else '', fmt(v[1], '.3e') if v else '',
                         v[3] if v else '', fmt(v[2], '.3e') if v else ''])
    wcsv('table_cells.csv', ['Function', 'D', 'Config', 'MedianNFE', 'SuccessPct', 'nReached',
                             'nRuns', 'SpeedupVsEO', 'MedianFinalError', 'Wilcoxon(vs EO)',
                             'p', 'Wilcoxon_Holm', 'p_Holm'], rows)
    wcsv('table_summary.csv', ['Config', 'CellsReachedVTR', 'nCells', 'SuccessPct',
                               'GeoSpeedupVsEO', 'nCellsGeo', 'W/T/L vs EO', 'W/T/L_Holm',
                               'GeoSpeedupVsEO_centered', 'nCellsGeo_centered'],
         [[a, summ[a]['reached'], len(cells), fmt(summ[a]['success'] * 100, '.1f'),
           fmt(summ[a]['geo'], '.4f'), summ[a]['n'], summ[a]['wtl'], summ[a]['wtl_h'],
           fmt(cen.get(a, {}).get('geo'), '.4f'), cen.get(a, {}).get('n', '')] for a in algs])
    vrows = []
    for c in cells:
        f, D = parse_cell(c)
        r = [f, D]
        for a in ('sign~frozen', 'PEO'):
            r += [fmt(ratio(C[c]['EO'], C[c][a]) if C[c]['EO'] and C[c][a] else None, '.4f'),
                  fmt(ratio(R[c]['EO'], R[c][a]), '.4f')]
        r += [fmt(C[c]['EO']['success_rate'] * 100, '.1f') if C[c]['EO'] else '',
              fmt(R[c]['EO']['success_rate'] * 100, '.1f'),
              fmt(R[c]['PEO']['success_rate'] * 100, '.1f')]
        vrows.append(r)
    wcsv('table_vs_centered.csv', ['Function', 'D', 'Frozen_speedup_centered',
                                   'Frozen_speedup_shifted', 'PEO_speedup_centered',
                                   'PEO_speedup_shifted', 'EO_success_centered',
                                   'EO_success_shifted', 'PEO_success_shifted'], vrows)
    if stats:
        wcsv('table_ranks.csv', ['Config', 'MeanRank', 'CD', 'FriedmanChi2', 'FriedmanP'],
             [[l, fmt(r, '.4f'), fmt(stats.get('CD'), '.4f'), fmt(stats.get('friedman_chi2'), '.4f'),
               fmt(stats.get('friedman_p'), '.3e')]
              for l, r in sorted(zip(stats['labels'], stats['mean_ranks']), key=lambda t: t[1])])

    # ---- summary ----
    p = summ['PEO']
    L = ['=' * 78, '  Shifted check  (ทุกตัวเลขมาจากตารางใน folder นี้)', '=' * 78,
         f"  {len(cells)} cells, {args.runs} runs, MaxFEs {args.max_fes:,}, VTR {args.vtr:g}; "
         f"จุดต่ำสุดสุ่มใน [lb+{MARGIN}(ub-lb), ub-{MARGIN}(ub-lb)] (offsets.json)", '',
         '  คำตอบหลัก: ความเร็วของ PEO เหนือ EO หลังเลื่อนจุดต่ำสุด']
    c0 = cen.get('PEO', {})
    L.append(f"    PEO geo speedup: ไม่เลื่อน {fmt(c0.get('geo'), '.3f')}x ({c0.get('n', 0)} cell)  ->  "
             f"เลื่อน {fmt(p['geo'], '.3f') or '-'}x ({p['n']} cell)")
    L.append(f"    PEO เทียบ EO (shifted): W/T/L {p['wtl']}  Holm {p['wtl_h']}")
    f0 = cen.get('sign~frozen', {})
    L.append(f"    sign~frozen geo speedup: ไม่เลื่อน {fmt(f0.get('geo'), '.3f')}x  ->  "
             f"เลื่อน {fmt(summ['sign~frozen']['geo'], '.3f') or '-'}x")
    if share is not None:
        L.append(f"    ส่วนแบ่งของ shared sign: ไม่เลื่อน 95.5%  ->  เลื่อน {share*100:.1f}% "
                 f"({len(common)} cell)")
    L.append(f"    success: EO {summ['EO']['success']*100:.1f}%  sign~frozen "
             f"{summ['sign~frozen']['success']*100:.1f}%  PEO {p['success']*100:.1f}%")
    never = {a: [c for c in cells if R[c][a]['n_reached'] == 0] for a in EO_CONFIGS}
    for a, cs in never.items():
        if cs:
            L.append(f"    {a} ไม่ถึง VTR เลยใน: {', '.join(cs)}")
    if stats:
        mr = sorted(zip(stats['labels'], stats['mean_ranks']), key=lambda t: t[1])
        L += ['', '  Friedman (shifted): ' + ', '.join(f"{l} {r:.2f}" for l, r in mr)]
    L += ['', '  speedup คำนวณเฉพาะ cell ที่ทั้งสองฝั่งถึง VTR; สถิติใช้ penalized NFE']
    with open(os.path.join(out, 'shift_summary.txt'), 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(L) + '\n')
    print('\n'.join(L))
    save_json(dict(version=VERSION, timestamp=ts, summary=summ, centered=cen, share=share,
                   stats=stats, cells=cells), os.path.join(out, f'shift_{ts}.json'))


if __name__ == '__main__':
    sys.exit(main())
