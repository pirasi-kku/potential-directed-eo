# -*- coding: utf-8 -*-
"""
pgm_engineering.py
==================
ปัญหาวิศวกรรมที่มีข้อจำกัด สำหรับสาย PEO / PWOA

ทำไมชุดปัญหาไม่ตรงกับเปเปอร์ EVO เป๊ะ
-------------------------------------
เปเปอร์ EVO ใช้สี่ปัญหาจากชุด CEC 2020 real-world constrained optimization
คือ RC15 Speed Reducer, RC25 Hydro-Static Thrust Bearing, RC27 Ten-Bar Truss
และ RC28 Rolling Element Bearing แต่ไม่ได้พิมพ์สูตรไว้ ระบุเพียงว่าหาได้จาก
เอกสารอ้างอิง

implementation เดิมใน pevo_engineering.py ตรวจแล้วใช้ได้ข้อเดียว

  Speed Reducer          ถูกต้อง ให้ 2994.47 ที่จุด optimum ที่รู้กันทั่วไป
                         ตรงกับ 2994.42 ที่เปเปอร์ EVO รายงาน
  Hydro-Static Bearing   เป็นไปไม่ได้ตั้งแต่ต้น ข้อจำกัด g5 = 1e-4 - mu <= 0
                         บังคับให้ mu >= 1e-4 แต่ขอบเขตบนของ mu คือ 1.6e-5
                         ไม่มีจุดใดในพื้นที่ค้นหาที่สอดคล้องได้
  Ten-Bar Truss          แรงในชิ้นส่วนถูกตรึงเป็นค่าคงที่ ไม่ขึ้นกับพื้นที่หน้าตัด
                         ซึ่งขัดกับความเป็น statically indeterminate ของโครงสร้างนี้
  Rolling Element Bearing มีบั๊กลำดับการดำเนินการ (1+gamma)**1/3 ซึ่ง Python อ่าน
                         เป็น ((1+gamma)**1)/3 ไม่ใช่รากที่สาม และมีการแปลงหน่วย
                         องศา-เรเดียนกลับไปกลับมาจนไม่มีผล

ไฟล์นี้จึงใช้ Speed Reducer ที่ตรวจสอบแล้ว บวกอีกสามปัญหาที่เป็นมาตรฐานใน
วรรณกรรมสาขานี้และมีค่า optimum ที่ยืนยันได้ ทุกข้อถูกตรวจกับค่าที่รู้กันตอน
เริ่มรัน ถ้าตัวเลขไม่ตรงจะเตือนทันที

ถ้าต้องการให้ตรงกับ EVO เป๊ะ ต้องใช้สูตร RC25 RC27 RC28 จากเอกสารนิยามของ
CEC 2020 (Kumar et al. 2020) โครงของไฟล์นี้รองรับการเพิ่มได้ทันที ดู PROBLEMS

ตัวชี้วัดต่างจากชุด benchmark
---------------------------
ชุด benchmark ใช้ NFE-to-VTR เพราะรู้ค่าต่ำสุดล่วงหน้า ปัญหาวิศวกรรมไม่รู้
จึงใช้ค่า objective ที่ดีที่สุดภายใต้จำนวน FEs ที่กำหนด ตามที่เปเปอร์ EVO ทำ
และต้องรายงานอัตราความเป็นไปได้ (feasibility) ควบคู่เสมอ คำตอบที่ f ต่ำกว่า
แต่ละเมิดข้อจำกัดไม่ใช่คำตอบที่ดีกว่า

การจัดการข้อจำกัด ใช้ static penalty ตามเปเปอร์ EVO
    F(x) = f(x) + C * sum(max(0, g_i(x))^2)

การรัน
------
    %runfile pgm_engineering.py --args "--dry-run"
    %runfile pgm_engineering.py
    %runfile pgm_engineering.py --args "--runs 30 --max-fes 20000"

อ่านดีไซน์ที่ล็อกจาก results/stage3/stage3_latest.json โดยอัตโนมัติ

VERSION: 1.0
"""

import os
import csv
import time
import argparse
import numpy as np

from pgm_core import (
    Tee, ensure_dir, save_json, load_json, stamp, cell_key,
    make_seeds, DEF_NS, SHARED_CELLS,
)
from pgm_algos import ALGOS, config_label

VERSION = "1.0"

OUT_BASE = os.path.join('results', 'engineering')
STAGE3_LATEST = os.path.join('results', 'stage3', 'stage3_latest.json')

# ค่า penalty ต้องแรงพอเทียบกับสเกลของ objective มิฉะนั้นตัวหาคำตอบจะ "โกง"
# ด้วยการละเมิดข้อจำกัดเล็กน้อยเพื่อแลกกับ f ที่ต่ำลง
# วัดจริงที่ C=1e6 บน Speed Reducer ได้ f=2992.80 ซึ่งต่ำกว่า optimum จริง
# 2994.42 เพราะละเมิดอยู่ราว 7e-4 ค่า penalty ที่ 1e6*(7e-4)^2 = 0.5 ซึ่งน้อย
# จนไม่มีความหมายเทียบกับ f ประมาณ 3000
# ตรวจที่ 1e10 และ 1e12 แล้วได้ feasible 100% ทั้งสี่ปัญหา และไม่มีข้อใด
# รายงานค่าต่ำกว่า optimum ที่รู้กัน
PENALTY = 1e12
FEAS_TOL = 1e-6
ALPHA = 0.05

try:
    from scipy.stats import wilcoxon as _wilcoxon
    SCIPY = True
except ImportError:
    SCIPY = False


# ==============================================================================
#  P1  Speed Reducer   (ตรงกับ RC15 ของ CEC 2020 ที่เปเปอร์ EVO ใช้)
# ==============================================================================
# x = [b, m, z, l1, l2, d1, d2]
def sr_obj(x):
    b, m, z, l1, l2, d1, d2 = x
    return float(0.7854 * b * m**2 * (3.3333 * z**2 + 14.9334 * z - 43.0934)
                 - 1.508 * b * (d1**2 + d2**2)
                 + 7.4777 * (d1**3 + d2**3)
                 + 0.7854 * (l1 * d1**2 + l2 * d2**2))


def sr_con(x):
    b, m, z, l1, l2, d1, d2 = x
    g = np.empty(11)
    g[0] = 27.0 / (b * m**2 * z) - 1.0
    g[1] = 397.5 / (b * m**2 * z**2) - 1.0
    g[2] = 1.93 * l1**3 / (m * z * d1**4) - 1.0
    g[3] = 1.93 * l2**3 / (m * z * d2**4) - 1.0
    g[4] = np.sqrt((745.0 * l1 / (m * z))**2 + 16.9e6) / (110.0 * d1**3) - 1.0
    g[5] = np.sqrt((745.0 * l2 / (m * z))**2 + 157.5e6) / (85.0 * d2**3) - 1.0
    g[6] = m * z / 40.0 - 1.0
    g[7] = 5.0 * m / b - 1.0
    g[8] = b / (12.0 * m) - 1.0
    g[9] = (1.5 * d1 + 1.9) / l1 - 1.0
    g[10] = (1.1 * d2 + 1.9) / l2 - 1.0
    return g


# ==============================================================================
#  P2  Pressure Vessel
# ==============================================================================
# x = [Ts, Th, R, L]
def pv_obj(x):
    Ts, Th, R, L = x
    return float(0.6224 * Ts * R * L + 1.7781 * Th * R**2
                 + 3.1661 * Ts**2 * L + 19.84 * Ts**2 * R)


def pv_con(x):
    Ts, Th, R, L = x
    g = np.empty(4)
    g[0] = -Ts + 0.0193 * R
    g[1] = -Th + 0.00954 * R
    g[2] = -np.pi * R**2 * L - (4.0 / 3.0) * np.pi * R**3 + 1296000.0
    g[3] = L - 240.0
    return g


# ==============================================================================
#  P3  Welded Beam
# ==============================================================================
# x = [h, l, t, b]
def wb_obj(x):
    h, l, t, b = x
    return float(1.10471 * h**2 * l + 0.04811 * t * b * (14.0 + l))


def wb_con(x):
    h, l, t, b = x
    P, L, E, G = 6000.0, 14.0, 30e6, 12e6
    t_max, s_max, d_max = 13600.0, 30000.0, 0.25

    tau1 = P / (np.sqrt(2.0) * h * l)
    M = P * (L + l / 2.0)
    R = np.sqrt(l**2 / 4.0 + ((h + t) / 2.0)**2)
    J = 2.0 * (np.sqrt(2.0) * h * l * (l**2 / 12.0 + ((h + t) / 2.0)**2))
    tau2 = M * R / J
    tau = np.sqrt(tau1**2 + 2.0 * tau1 * tau2 * (l / (2.0 * R)) + tau2**2)

    sigma = 6.0 * P * L / (b * t**2)
    delta = 4.0 * P * L**3 / (E * b * t**3)
    Pc = ((4.013 * E * np.sqrt(t**2 * b**6 / 36.0) / L**2)
          * (1.0 - (t / (2.0 * L)) * np.sqrt(E / (4.0 * G))))

    g = np.empty(7)
    g[0] = tau - t_max
    g[1] = sigma - s_max
    g[2] = h - b
    g[3] = 0.10471 * h**2 + 0.04811 * t * b * (14.0 + l) - 5.0
    g[4] = 0.125 - h
    g[5] = delta - d_max
    g[6] = P - Pc
    return g


# ==============================================================================
#  P4  Tension / Compression Spring
# ==============================================================================
# x = [d, D, N]
def sp_obj(x):
    d, D, N = x
    return float((N + 2.0) * D * d**2)


def sp_con(x):
    d, D, N = x
    g = np.empty(4)
    g[0] = 1.0 - D**3 * N / (71785.0 * d**4)
    g[1] = (4.0 * D**2 - d * D) / (12566.0 * (D * d**3 - d**4)) \
        + 1.0 / (5108.0 * d**2) - 1.0
    g[2] = 1.0 - 140.45 * d / (D**2 * N)
    g[3] = (D + d) / 1.5 - 1.0
    return g


PROBLEMS = {
    'P1_SpeedReducer': dict(
        obj=sr_obj, con=sr_con,
        lb=np.array([2.6, 0.7, 17.0, 7.3, 7.3, 2.9, 5.0]),
        ub=np.array([3.6, 0.8, 28.0, 8.3, 8.3, 3.9, 5.5]),
        known_x=np.array([3.5, 0.7, 17.0, 7.3, 7.71531991,
                          3.35021467, 5.28665446]),
        known_f=2994.4245,
        note='ตรงกับ RC15 ที่เปเปอร์ EVO ใช้ ซึ่งรายงาน 2994.42'),
    'P2_PressureVessel': dict(
        obj=pv_obj, con=pv_con,
        lb=np.array([0.0625, 0.0625, 10.0, 10.0]),
        ub=np.array([99.0, 99.0, 200.0, 200.0]),
        known_x=np.array([0.778168, 0.384649, 40.319619, 199.999998]),
        known_f=5885.3328,
        note='รุ่นตัวแปรต่อเนื่อง'),
    'P3_WeldedBeam': dict(
        obj=wb_obj, con=wb_con,
        lb=np.array([0.1, 0.1, 0.1, 0.1]),
        ub=np.array([2.0, 10.0, 10.0, 2.0]),
        known_x=np.array([0.205730, 3.470489, 9.036624, 0.205730]),
        known_f=1.724852,
        note=''),
    'P4_TensionSpring': dict(
        obj=sp_obj, con=sp_con,
        lb=np.array([0.05, 0.25, 2.0]),
        ub=np.array([2.0, 1.3, 15.0]),
        known_x=np.array([0.051689, 0.356718, 11.288965]),
        known_f=0.012665,
        note=''),
}


# ==============================================================================
#  PENALTY WRAPPER
# ==============================================================================
def _set_penalty(c):
    """เปลี่ยนค่า penalty ที่ใช้ทั้งโมดูล เรียกจาก CLI ก่อนเริ่มรัน"""
    global PENALTY
    PENALTY = float(c)


def max_violation(pname, x):
    g = PROBLEMS[pname]['con'](np.asarray(x, dtype=float))
    return float(np.max(np.maximum(0.0, g)))


def penalized(pname, C=None):
    # อ่านค่า PENALTY ตอนเรียก ไม่ใช่ตอนนิยามฟังก์ชัน มิฉะนั้น --penalty
    # จะไม่มีผลเพราะค่า default ถูกผูกไว้ตั้งแต่ตอน import
    C = PENALTY if C is None else float(C)
    P = PROBLEMS[pname]
    obj, con = P['obj'], P['con']

    def F(x):
        x = np.asarray(x, dtype=float)
        try:
            f = obj(x)
            g = con(x)
        except (FloatingPointError, ZeroDivisionError, ValueError):
            return 1e30
        if not np.isfinite(f) or not np.all(np.isfinite(g)):
            return 1e30
        return f + C * float(np.sum(np.maximum(0.0, g) ** 2))
    return F


def verify():
    """ตรวจทุกปัญหาที่จุด optimum ที่รู้กัน ก่อนรันจริง"""
    print("  ตรวจนิยามปัญหาที่จุด optimum ที่รู้กัน")
    print(f"    {'problem':<20s}{'f ที่คำนวณได้':>16s}{'f ที่ควรได้':>14s}"
          f"{'ละเมิดสูงสุด':>14s}  สถานะ")
    ok_all = True
    for name, P in PROBLEMS.items():
        x = P['known_x']
        f = P['obj'](x)
        mv = max_violation(name, x)
        rel = abs(f - P['known_f']) / max(1e-12, abs(P['known_f']))
        ok = rel < 5e-4 and mv < 1e-4
        ok_all &= ok
        print(f"    {name:<20s}{f:>16.5f}{P['known_f']:>14.5f}"
              f"{mv:>14.3e}  {'ผ่าน' if ok else 'ไม่ผ่าน'}")
    if not ok_all:
        print("    [เตือน] มีปัญหาที่ค่าไม่ตรง อย่าเพิ่งใช้ผลไปเขียนเปเปอร์")
    return ok_all


# ==============================================================================
#  RUNNER
# ==============================================================================
def run_one(algo, pname, active, seeds, *, N, max_FEs, ns, cache_dir, fresh):
    """รันหนึ่ง (algo, problem, config) ครบทุก seed พร้อม cache"""
    P = PROBLEMS[pname]
    label = config_label(tuple(active))
    key = cell_key('ENG', algo, pname, label, f'N{N}', f'FE{max_FEs}',
                   f'ns{ns}', f'R{len(seeds)}', f'C{PENALTY:g}')
    path = os.path.join(cache_dir, key + '.json')
    if not fresh:
        hit = load_json(path)
        if hit is not None:
            hit['_cached'] = True
            return hit

    fn = ALGOS[algo]['fn']
    F = penalized(pname)
    D = len(P['lb'])
    objs, feas, best_x, secs = [], [], None, 0.0
    best_feasible = np.inf

    for s in seeds:
        t0 = time.perf_counter()
        # VTR ตั้งต่ำมากเพื่อให้รันจนครบ max_FEs เสมอ
        _, _, extra = fn(F, P['lb'], P['ub'], D, N=N, max_FEs=max_FEs,
                         VTR=-np.inf, seed=int(s), active=tuple(active), ns=ns)
        secs += time.perf_counter() - t0
        x = extra.get('best_x')
        if x is None:
            objs.append(float('nan'))
            feas.append(False)
            continue
        x = np.asarray(x, dtype=float)
        f = P['obj'](x)
        mv = max_violation(pname, x)
        is_feas = mv <= FEAS_TOL
        objs.append(float(f))
        feas.append(bool(is_feas))
        if is_feas and f < best_feasible:
            best_feasible = f
            best_x = x.tolist()

    objs = np.asarray(objs, dtype=float)
    feas = np.asarray(feas, dtype=bool)
    fv = objs[feas]
    out = dict(
        algo=algo, problem=pname, label=label, active=list(active),
        n_runs=len(seeds), n_feasible=int(feas.sum()),
        feasible_rate=float(feas.mean()),
        best=(float(np.min(fv)) if fv.size else None),
        mean=(float(np.mean(fv)) if fv.size else None),
        worst=(float(np.max(fv)) if fv.size else None),
        std=(float(np.std(fv)) if fv.size else None),
        median=(float(np.median(fv)) if fv.size else None),
        obj_list=[None if np.isnan(v) else float(v) for v in objs],
        feas_list=[bool(v) for v in feas],
        best_x=best_x, total_seconds=secs, _cached=False,
    )
    ensure_dir(cache_dir)
    save_json(out, path, quiet=True)
    return out


def paired_wilcoxon(a, b, alpha=ALPHA):
    """เทียบ objective แบบจับคู่ตาม seed โดยนับเฉพาะ seed ที่ feasible ทั้งคู่"""
    if not SCIPY:
        return ('?', float('nan'), 0)
    pa = np.asarray([v for v in a['obj_list']], dtype=float)
    pb = np.asarray([v for v in b['obj_list']], dtype=float)
    m = np.asarray(a['feas_list'], bool) & np.asarray(b['feas_list'], bool)
    m &= np.isfinite(pa) & np.isfinite(pb)
    if m.sum() < 3:
        return ('?', float('nan'), int(m.sum()))
    da, db = pa[m], pb[m]
    if np.allclose(da - db, 0.0):
        return ('=', 1.0, int(m.sum()))
    try:
        _, p = _wilcoxon(da, db, alternative='two-sided')
    except Exception:
        return ('?', float('nan'), int(m.sum()))
    if p < alpha:
        return ('+' if np.median(da) < np.median(db) else '-',
                float(p), int(m.sum()))
    return ('=', float(p), int(m.sum()))


def fmt(v, spec='.6g'):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return ''
    return format(v, spec) if isinstance(v, (int, float)) else str(v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--runs', type=int, default=30)
    ap.add_argument('--max-fes', type=int, default=20000)
    ap.add_argument('--ns', type=int, default=DEF_NS)
    ap.add_argument('--algos', type=str, default=None)
    ap.add_argument('--problems', type=str, default=None)
    ap.add_argument('--penalty', type=float, default=PENALTY)
    ap.add_argument('--fresh', action='store_true')
    args, _ = ap.parse_known_args()
    _set_penalty(args.penalty)

    algos = ([a.strip().upper() for a in args.algos.split(',')]
             if args.algos else list(ALGOS.keys()))
    probs = ([p.strip() for p in args.problems.split(',')]
             if args.problems else list(PROBLEMS.keys()))
    bad = [p for p in probs if p not in PROBLEMS]
    if bad:
        raise SystemExit(f"ไม่รู้จักปัญหา: {bad}")

    s3 = load_json(STAGE3_LATEST)
    if s3 is None:
        raise SystemExit(f"ไม่พบ {STAGE3_LATEST} — ต้องรัน run_stage3.py ก่อน")

    ts = stamp()
    cache = ensure_dir(SHARED_CELLS)
    ensure_dir(OUT_BASE)

    with Tee(os.path.join(OUT_BASE, f'engineering_{ts}.log')):
        print(f"ปัญหาวิศวกรรมที่มีข้อจำกัด   ({ts})")
        print(f"  runs={args.runs}  MaxFEs={args.max_fes}  "
              f"penalty C={PENALTY:g}  feas_tol={FEAS_TOL:g}  ns={args.ns}")
        print(f"  stage3: {s3['timestamp']}")
        print("=" * 76)
        verify()

        plan = {}
        total = 0
        print("\n  แผน")
        for algo in algos:
            lk = s3['locked'].get(algo)
            act = tuple(lk['active']) if isinstance(lk, dict) else ()
            cfgs = [('baseline', ())]
            if act:
                cfgs.append((config_label(act), act))
            plan[algo] = cfgs
            n = len(probs) * len(cfgs) * args.runs
            total += n
            print(f"    {algo:<5s} pop={ALGOS[algo]['pop']}  "
                  f"configs={[c[0] for c in cfgs]}  = {n:,} รัน")
        print(f"  รวม {total:,} รัน")

        if args.dry_run:
            print("\n  --dry-run จึงยังไม่รันอะไร")
            return 0

        results, rows = {}, []
        for algo in algos:
            cfgs = plan[algo]
            N = ALGOS[algo]['pop']
            seeds_tab = make_seeds(1, len(probs), args.runs)
            results[algo] = {}
            print("\n" + "=" * 76)
            print(f"  {algo}")
            print("=" * 76)
            for pi, pname in enumerate(probs):
                seeds = seeds_tab[0][pi]
                row = {}
                for lab, act in cfgs:
                    row[lab] = run_one(algo, pname, act, seeds, N=N,
                                       max_FEs=args.max_fes, ns=args.ns,
                                       cache_dir=cache, fresh=args.fresh)
                base = row['baseline']
                print(f"\n    {pname}   (f* ที่รู้กัน = "
                      f"{PROBLEMS[pname]['known_f']:.6g})")
                print(f"      {'config':<16s}{'best':>14s}{'mean':>14s}"
                      f"{'worst':>14s}{'std':>12s}{'feasible':>10s}{'W':>4s}")
                for lab, _ in cfgs:
                    r = row[lab]
                    if lab == 'baseline':
                        sym, pv, npair = '', float('nan'), 0
                    else:
                        sym, pv, npair = paired_wilcoxon(r, base)
                    r['wil_sym'], r['wil_p'], r['n_paired'] = sym, pv, npair
                    print(f"      {lab:<16s}{fmt(r['best'], '.6g'):>14s}"
                          f"{fmt(r['mean'], '.6g'):>14s}"
                          f"{fmt(r['worst'], '.6g'):>14s}"
                          f"{fmt(r['std'], '.4g'):>12s}"
                          f"{r['feasible_rate']*100:9.1f}%{sym:>4s}")
                    rows.append([algo, pname, lab,
                                 fmt(r['best'], '.10g'), fmt(r['mean'], '.10g'),
                                 fmt(r['worst'], '.10g'), fmt(r['std'], '.6g'),
                                 fmt(r['median'], '.10g'),
                                 r['n_feasible'], r['n_runs'],
                                 fmt(r['feasible_rate'] * 100, '.1f'),
                                 sym, fmt(pv, '.3e'), npair,
                                 fmt(PROBLEMS[pname]['known_f'], '.10g')])
                results[algo][pname] = row

        path = os.path.join(OUT_BASE, 'table_engineering.csv')
        with open(path, 'w', encoding='utf-8-sig', newline='') as fh:
            w = csv.writer(fh)
            w.writerow(['Algorithm', 'Problem', 'Config', 'Best', 'Mean',
                        'Worst', 'Std', 'Median', 'nFeasible', 'nRuns',
                        'FeasiblePct', 'Wilcoxon', 'Wilcoxon_p', 'nPaired',
                        'KnownBest'])
            w.writerows(rows)
        print(f"\n  [csv] {path}  ({len(rows)} แถว)")

        payload = dict(version=VERSION, timestamp=ts,
                       stage3_timestamp=s3['timestamp'],
                       config=dict(runs=args.runs, max_FEs=args.max_fes,
                                   penalty=PENALTY, ns=args.ns),
                       results=results)
        save_json(payload, os.path.join(OUT_BASE, f'engineering_{ts}.json'))
        save_json(payload, os.path.join(OUT_BASE, 'engineering_latest.json'))
        print("\n  อ่านค่า best/mean/worst คู่กับอัตรา feasible เสมอ")
        print("  คำตอบที่ f ต่ำกว่าแต่ละเมิดข้อจำกัดไม่ใช่คำตอบที่ดีกว่า")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
