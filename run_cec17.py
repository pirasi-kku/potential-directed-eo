# -*- coding: utf-8 -*-
"""
run_cec17.py
============
CEC 2017 (single objective, bound constrained; Awad et al. 2016)
10 อัลกอริทึม: PEO, EO และคู่เทียบ 8 ตัวของเปเปอร์ EO
(self-EO และ AEO รันด้วย run_eofamily.py ส่วน cec)

ฟังก์ชัน
--------
ใช้ cec2017-py ของ Duncan Tilley (MIT) ซึ่งแปลงจากโค้ด C ทางการของ Awad และใช้ข้อมูล
shift / rotation / shuffle ชุดทางการ  ต้องติดตั้งก่อน (ครั้งเดียว):
    pip install https://github.com/tilleyd/cec2017-py/archive/424a9fa2757914c3e4cfdd8f59a268b1aeb3197f.zip
(ไม่ต้องมี git; ตรึงไว้ที่ commit 424a9fa เพื่อให้ทำซ้ำได้)
ไม่ใช้ opfunu เพราะ opfunu 1.0.4 ตัด F2 แล้วเลื่อนเลขฟังก์ชัน แต่ยังโหลดไฟล์ข้อมูลตามเลขเดิม
(Zakharov ของ opfunu ใช้ shift_data_2 / M_2_D ซึ่งเป็นของ F2 ทางการ) ผลจึงเทียบกับงานอื่นไม่ได้

โปรโตคอล (ตามเอกสาร CEC 2017)
    F1, F3-F30 (F2 ถูกถอนจากชุดทางการ)  รวม 29 ฟังก์ชัน
    D = 10, 30, 50   ขอบเขต [-100, 100]^D   MaxFEs = 10,000 * D   51 รัน
    error = f(x) - F*   error <= 1e-8 นับเป็น 0  และหยุดรันเมื่อ error <= 1e-8
    บันทึก error ที่ 0.01, 0.02, 0.03, 0.05, 0.1, 0.2, ..., 1.0 ของ MaxFEs (14 จุด)
ประชากร 50 ทุกตัว ยกเว้น CMA-ES (4 + floor(3 ln D)) และ LSHADE-SPACMA (เริ่ม 18D)
LSHADE-SPACMA จึงได้ horizon ตามที่ผู้เขียนออกแบบไว้พอดี (10,000 D)
seed: make_seeds(3, 30, 51, master=20171017) แถวละ D คอลัมน์ละฟังก์ชัน ทุกอัลกอริทึมใช้ seed เดียวกัน

แต่ละงาน = (อัลกอริทึม, D, ฟังก์ชัน, ช่วงรัน) แบ่ง 51 รันเป็น 3 ช่วงละ 17 รันเพื่อกระจายงาน
หยุดได้ด้วย Ctrl+C แล้วสั่งใหม่ งานที่เสร็จแล้วไม่ต้องรันซ้ำ
--dims 10 ทำทีละมิติได้ (แนะนำ 10 ก่อน แล้ว 30 แล้ว 50)

สถิติ (ทำเมื่อทุกงานของมิตินั้นครบ)
    ต่อฟังก์ชัน: mean, std, median, best, worst ของ error
    Wilcoxon signed-rank (จับคู่ seed) ของแต่ละอัลกอริทึมเทียบ PEO (+/=/-, alpha 0.05)
    Friedman mean rank บน mean error ต่อมิติ และ Holm โดยใช้ PEO เป็น control
    (ตารางของเปเปอร์ซึ่งรวม self-EO และ AEO ทำด้วย make_peo_extra.py)

ผลอยู่ใน results/cec17/

การรัน
------
    python run_cec17.py --check            ตรวจว่า error ที่จุดต่ำสุดเป็น 0 ทุกฟังก์ชันและทุกมิติ
    python run_cec17.py --dry-run          วัดเวลาต่อ FE แล้วประมาณเวลารวม
    python run_cec17.py --dims 10 --workers 12
    python run_cec17.py --dims 30 --workers 12
    python run_cec17.py --dims 50 --workers 12
    python run_cec17.py --analyse-only     ทำตารางจากผลที่มีอยู่

VERSION: 1.0
"""

import os
import csv
import time
import argparse
import concurrent.futures as cf

import numpy as np

from pgm_core import Tee, ensure_dir, save_json, load_json, stamp, make_seeds, cell_key
from pgm_eo import eo, VERSION as EO_VERSION
from pgm_comparators import COMPARATORS, VERSION as CMP_VERSION
from run_shift import seed_hash, holm, wtl

VERSION = "1.0"
OUT = os.path.join('results', 'cec17')
N_POP = 50
RUNS = 51
CHUNKS = 3
DIMS = (10, 30, 50)
FUNCS = [1] + list(range(3, 31))
LB, UB = -100.0, 100.0
VTR = 1e-8
CHECKPOINTS = (0.01, 0.02, 0.03, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
SEED_MASTER = 20171017
CONTROL = 'PEO'
ALGS = [CONTROL, 'EO', 'GWO', 'CMA-ES', 'SHADE', 'GSA', 'LSHADE-SPACMA', 'PSO', 'SSA', 'GA']
CEC_COMMIT = '424a9fa'


# EO was run through a module whose version string was "4.0"; with active=() that module
# is bit-identical to pgm_eo.eo, so the version tag in the file names of EO is kept as "4.0"
EO_FILE_VERSION = "4.0"


def alg_version(a):
    return EO_FILE_VERSION if a == 'EO' else (EO_VERSION if a == 'PEO' else CMP_VERSION)


# ==============================================================================
#  OBJECTIVE
# ==============================================================================
class CEC17:
    """error = f_i(x) - 100 i  (picklable; โหลด cec2017 ใน process ที่ใช้งาน)"""

    def __init__(self, fid, D):
        self.fid, self.D = int(fid), int(D)
        self._f = None

    def __getstate__(self):
        return dict(fid=self.fid, D=self.D)

    def __setstate__(self, s):
        self.fid, self.D, self._f = s['fid'], s['D'], None

    def __call__(self, x):
        if self._f is None:
            import cec2017.functions as CF
            self._f = getattr(CF, f'f{self.fid}')
        v = float(self._f(np.asarray(x, dtype=float).reshape(1, -1))[0]) - 100.0 * self.fid
        # composition functions ให้ nan เฉพาะเมื่อ x ตรงกับ shift ของ component เป๊ะ
        # (น้ำหนัก inf/inf ทั้งในโค้ด C ทางการและ cec2017-py) จึงคืน inf แทน nan
        return v if np.isfinite(v) else float('inf')


class Recorder:
    """นับ FEs และเก็บ error ที่ดีที่สุด ณ checkpoint ของ CEC"""

    def __init__(self, func, max_fes):
        self.func = func
        self.marks = [int(round(c * max_fes)) for c in CHECKPOINTS]
        self.vals = [None] * len(self.marks)
        self.fes = 0
        self.best = np.inf
        self.j = 0

    def __call__(self, x):
        v = self.func(x)
        self.fes += 1
        if v < self.best:
            self.best = v
        while self.j < len(self.marks) and self.fes >= self.marks[self.j]:
            self.vals[self.j] = self.best
            self.j += 1
        return v

    def finish(self):
        for k in range(len(self.vals)):
            if self.vals[k] is None:
                self.vals[k] = self.best
        return [float(v) for v in self.vals]


def run_alg(alg, func, D, max_fes, seed):
    if alg == 'EO':
        return eo(func, LB, UB, D, N=N_POP, max_FEs=max_fes, VTR=VTR, seed=seed, active=())
    if alg == 'PEO':
        return eo(func, LB, UB, D, N=N_POP, max_FEs=max_fes, VTR=VTR, seed=seed,
                  active=('gate', 'sign', 'pool'))
    return COMPARATORS[alg]['fn'](func, LB, UB, D, N=N_POP, max_FEs=max_fes, VTR=VTR, seed=seed)


def key_of(alg, D, fid, seeds, chunk):
    return cell_key('CEC17', alg, f'F{fid}', f'D{D}', f'N{N_POP}', f'FE{10000 * D}', f'V{VTR:g}',
                    f'R{RUNS}', f'c{chunk}of{CHUNKS}', f'S{seed_hash(seeds)}',
                    f'cec{CEC_COMMIT}', f'v{alg_version(alg)}')


def seed_table():
    return make_seeds(len(DIMS), 30, RUNS, master=SEED_MASTER)


def seeds_of(tab, D, fid):
    return tab[DIMS.index(D)][fid - 1]


def chunk_slice(k):
    size = -(-RUNS // CHUNKS)
    return slice(k * size, min(RUNS, (k + 1) * size))


# ==============================================================================
#  JOB
# ==============================================================================
def job(alg, D, fid, seeds, chunk, path):
    max_fes = 10000 * D
    t0 = time.perf_counter()
    err, nfe, curves, secs = [], [], [], []
    for s in seeds[chunk_slice(chunk)]:
        t1 = time.perf_counter()
        rec = Recorder(CEC17(fid, D), max_fes)
        n, _, _ = run_alg(alg, rec, D, max_fes, int(s))
        err.append(float(rec.best))
        nfe.append(None if n is None else int(n))
        curves.append(rec.finish())
        secs.append(time.perf_counter() - t1)
    save_json(dict(alg=alg, D=D, fid=fid, chunk=chunk, n_chunks=CHUNKS, max_fes=max_fes,
                   seeds=[int(s) for s in seeds[chunk_slice(chunk)]], err=err, nfe=nfe,
                   curves=curves, checkpoints=list(CHECKPOINTS), seconds=secs,
                   version=alg_version(alg), cec_commit=CEC_COMMIT),
              path, quiet=True)
    return alg, D, fid, chunk, time.perf_counter() - t0


def load_cell(alg, D, fid, seeds, cells_dir):
    parts = []
    for k in range(CHUNKS):
        st = load_json(os.path.join(cells_dir, key_of(alg, D, fid, seeds, k) + '.json'))
        if st is None:
            return None
        parts.append(st)
    err = np.concatenate([np.asarray(p['err'], float) for p in parts])
    err = np.where(err <= VTR, 0.0, err)
    curves = np.concatenate([np.asarray(p['curves'], float) for p in parts])
    return dict(err=err, curves=np.where(curves <= VTR, 0.0, curves),
                seconds=float(sum(sum(p['seconds']) for p in parts)))


# ==============================================================================
#  MAIN
# ==============================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dims', type=str, default='10,30,50')
    ap.add_argument('--algs', type=str, default=','.join(ALGS))
    ap.add_argument('--funcs', type=str, default=None, help='เช่น 1,3,5')
    ap.add_argument('--workers', type=int, default=1)
    ap.add_argument('--check', action='store_true')
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--analyse-only', action='store_true')
    ap.add_argument('--fresh', action='store_true')
    ap.add_argument('--alpha', type=float, default=0.05)
    args, _ = ap.parse_known_args()
    dims = [int(d) for d in args.dims.split(',') if d.strip()]
    algs = [a.strip() for a in args.algs.split(',') if a.strip()]
    funcs = [int(f) for f in args.funcs.split(',')] if args.funcs else list(FUNCS)
    bad = [a for a in algs if a not in ALGS]
    if bad or any(d not in DIMS for d in dims) or any(f not in FUNCS for f in funcs):
        raise SystemExit(f"ตัวเลือกไม่ถูกต้อง: algs {ALGS}, dims {DIMS}, funcs {FUNCS}")

    try:
        import cec2017.functions  # noqa: F401
    except ImportError:
        raise SystemExit("ยังไม่ได้ติดตั้ง cec2017-py\n  pip install https://github.com/tilleyd/"
                         "cec2017-py/archive/424a9fa2757914c3e4cfdd8f59a268b1aeb3197f.zip")

    out = ensure_dir(OUT)
    cells_dir = ensure_dir(os.path.join(out, 'cells'))
    ts = stamp()
    tab = seed_table()

    if args.check:
        # จุดตรวจของแต่ละฟังก์ชัน (เทียบกับโค้ด C ทางการ cec17_test_func.cpp แล้ว)
        #   ทั่วไป        x = o (shift ทางการ)
        #   F9 (Levy)     โค้ด C ใช้ w = 1 + (z - 1)/4 จุดต่ำสุดจึงอยู่ที่ z = M(x - o) = 1
        #                 x = o + M^-1 1  (ใช้ solve ไม่สมมติว่า M ตั้งฉาก)
        #   F21-F30       ที่ o1 เป๊ะ น้ำหนักเป็น inf/inf = nan (โค้ด C ทางการก็เป็นแบบนี้)
        #                 จึงประเมินที่ o1 + eps สองค่า (1e-9, 1e-11) ค่าที่ eps เล็กต้องผ่านเกณฑ์
        #                 หรือลดลงอย่างน้อย 5 เท่า (component อื่นที่ค่าใหญ่มาก เช่น Bent Cigar
        #                 ยังมีน้ำหนักเล็ก ๆ ที่หายไปเมื่อ eps -> 0)
        # F10 และ hybrid ที่มี Schwefel (F12, F16, F17, F20) มี error ค้างที่จุดต่ำสุด
        # เพราะค่าคงที่ 418.9829 ในนิยามทางการ (ประมาณ 1.27e-5 ต่อมิติที่เป็น Schwefel)
        from cec2017 import transforms as T
        bad = 0
        for D in dims:
            for fid in funcs:
                tol = 2e-5 * D if fid in (10, 12, 16, 17, 20) or fid >= 21 else 1e-8
                if fid <= 20:
                    o = np.array(T.shifts[fid - 1][:D], dtype=float)
                    if fid == 9:
                        o = o + np.linalg.solve(np.asarray(T.rotations[D][8], dtype=float), np.ones(D))
                    e = CEC17(fid, D)(o)
                    ok = np.isfinite(e) and abs(e) <= tol
                    txt = f"{e: .3e}"
                else:
                    o = np.array(T.shifts_cf[fid - 21][0][:D], dtype=float)
                    e1 = CEC17(fid, D)(o + 1e-9)
                    e = CEC17(fid, D)(o + 1e-11)
                    ok = np.isfinite(e) and (abs(e) <= tol or abs(e) <= abs(e1) / 5.0)
                    txt = f"{e: .3e}  (eps 1e-9: {e1:.3e})"
                bad += not ok
                note = '' if ok else '   <-- เกินเกณฑ์'
                print(f"  D={D:<3d} F{fid:<3d} error ที่จุดต่ำสุด = {txt}   (เกณฑ์ {tol:.1e}){note}")
        print(f"\n  ไม่ผ่านเกณฑ์ {bad} รายการ")
        return 0

    with Tee(os.path.join(out, f'cec17_{ts}.log')):
        print(f"CEC 2017   ({ts})   run_cec17 {VERSION}  cec2017-py {CEC_COMMIT}")
        print(f"  algs={','.join(algs)}")
        print(f"  dims={dims}  funcs={len(funcs)}  runs={RUNS} ({CHUNKS} ช่วง)  N={N_POP}  "
              f"MaxFEs=10000*D  VTR={VTR:g}  workers={args.workers}")
        print("=" * 78)

        jobs = []
        for D in dims:
            for fid in funcs:
                seeds = seeds_of(tab, D, fid)
                for a in algs:
                    for k in range(CHUNKS):
                        p = os.path.join(cells_dir, key_of(a, D, fid, seeds, k) + '.json')
                        if args.fresh or not os.path.exists(p):
                            jobs.append((a, D, fid, seeds, k, p))
        print(f"  งานที่ต้องรัน {len(jobs)} (อัลกอริทึม x D x ฟังก์ชัน x ช่วง, ละ {RUNS // CHUNKS} รัน)")

        if args.dry_run:
            print("\n  วัดเวลา (2,000 FEs ต่ออัลกอริทึม บน F5, F11 และ F22 ที่ D=30) ...")
            per = {}
            for a in algs:
                t0 = time.perf_counter()
                for fid in (5, 11, 22):
                    run_alg(a, Recorder(CEC17(fid, 30), 2000), 30, 2000, 1)
                per[a] = (time.perf_counter() - t0) / 6000
                print(f"    {a:<14s} {per[a]*1e6:7.1f} us/FE")
            tot = sum(per[j[0]] * 10000 * j[1] * (RUNS / CHUNKS) for j in jobs)
            print(f"\n  กรณีแย่สุด (ทุกรันใช้ครบ MaxFEs): ~{tot/3600:.0f} ชั่วโมง CPU"
                  f"  (--workers 12 -> ~{tot/3600/12:.0f} ชั่วโมง)")
            print("  ฟังก์ชันที่ถึง 1e-8 ก่อน (เช่น F1, F3 ที่ D ต่ำ) จะใช้เวลาน้อยกว่านี้")
            print("\n  --dry-run จึงยังไม่รันอะไร")
            return 0

        if not args.analyse_only and jobs:
            t0 = time.perf_counter()
            n, done = len(jobs), 0
            jobs.sort(key=lambda j: (j[1], j[2]))
            with cf.ProcessPoolExecutor(max_workers=max(1, args.workers)) as ex:
                futs = [ex.submit(job, *j) for j in jobs]
                for fu in cf.as_completed(futs):
                    a, D, fid, k, sec = fu.result()
                    done += 1
                    print(f"    [{done}/{n}] {a:<14s} D={D:<3d} F{fid:<3d} ช่วง {k + 1}/{CHUNKS} "
                          f"{sec:8.1f}s   รวม {(time.perf_counter()-t0)/3600:6.2f} ชม.", flush=True)

        for D in dims:
            analyse(args, out, cells_dir, tab, D, algs, funcs)
        print("\n  เสร็จทั้งหมด")
    return 0


# ==============================================================================
#  ANALYSIS
# ==============================================================================
def analyse(args, out, cells_dir, tab, D, algs, funcs):
    from scipy.stats import rankdata, wilcoxon, norm
    R = {}
    for fid in funcs:
        for a in algs:
            c = load_cell(a, D, fid, seeds_of(tab, D, fid), cells_dir)
            if c is None:
                print(f"\n  D={D}: ยังไม่ครบ ({a} F{fid}) ข้ามการวิเคราะห์มิตินี้")
                return
            R[(fid, a)] = c

    with open(os.path.join(out, f'table_D{D}.csv'), 'w', newline='', encoding='utf-8-sig') as fh:
        w = csv.writer(fh)
        w.writerow(['Function', 'Algorithm', 'Mean', 'Std', 'Median', 'Best', 'Worst',
                    'Wilcoxon vs ' + CONTROL, 'p'])
        sym = {}
        for fid in funcs:
            base = R[(fid, CONTROL)]['err'] if CONTROL in algs else None
            for a in algs:
                e = R[(fid, a)]['err']
                s, p = '', ''
                if base is not None and a != CONTROL:
                    d = e - base
                    if np.allclose(d, 0):
                        s, p = '=', 1.0
                    else:
                        p = float(wilcoxon(base, e, zero_method='zsplit').pvalue)
                        s = ('=' if p >= args.alpha else ('+' if np.median(d) > 0 or
                             (np.median(d) == 0 and np.mean(d) > 0) else '-'))
                    sym[(fid, a)] = s
                w.writerow([f'F{fid}', a, f"{np.mean(e):.6e}", f"{np.std(e):.6e}", f"{np.median(e):.6e}",
                            f"{np.min(e):.6e}", f"{np.max(e):.6e}", s, '' if p == '' else f"{p:.3e}"])

    M = np.array([[np.mean(R[(fid, a)]['err']) for a in algs] for fid in funcs])
    ranks = np.array([rankdata(r) for r in M])
    mr = ranks.mean(axis=0)
    n, k = ranks.shape
    x2 = 12 * n / (k * (k + 1)) * np.sum((mr - (k + 1) / 2) ** 2)
    from scipy.stats import chi2
    fp = float(chi2.sf(x2, k - 1))
    lines = [f"{'='*78}", f"  CEC 2017, D = {D}  ({len(funcs)} functions, {RUNS} runs, MaxFEs {10000 * D:,})",
             f"{'='*78}", f"  Friedman (mean error) chi2={x2:.2f} p={fp:.3g}", ""]
    holm_rows = []
    if CONTROL in algs:
        ci = algs.index(CONTROL)
        se = np.sqrt(k * (k + 1) / (6.0 * n))
        others = [a for a in algs if a != CONTROL]
        z = [(mr[algs.index(a)] - mr[ci]) / se for a in others]
        p = [2 * norm.sf(abs(v)) for v in z]
        adj = holm(p)
        holm_rows = list(zip(others, z, p, adj))
    lines.append(f"  {'algorithm':<15s}{'mean rank':>10s}{'+/=/- vs ' + CONTROL:>24s}{'Holm adj p':>13s}")
    order = np.argsort(mr)
    hp = {a: q for a, _, _, q in holm_rows}
    for i in order:
        a = algs[i]
        cnt = '' if a == CONTROL else wtl([sym[(fid, a)] for fid in funcs])
        lines.append(f"  {a:<15s}{mr[i]:10.2f}{cnt:>24s}{'' if a not in hp else format(hp[a], '.3g'):>13s}")
    lines += ["", f"  +/=/- : จำนวนฟังก์ชันที่ {CONTROL} ดีกว่า / ไม่ต่าง / แย่กว่า อัลกอริทึมนั้น",
              "          (Wilcoxon signed-rank จับคู่ seed, alpha 0.05, error <= 1e-8 นับเป็น 0)"]
    txt = '\n'.join(lines)
    print('\n' + txt)
    with open(os.path.join(out, f'summary_D{D}.txt'), 'w', encoding='utf-8') as fh:
        fh.write(txt + '\n')
    with open(os.path.join(out, f'ranks_D{D}.csv'), 'w', newline='', encoding='utf-8-sig') as fh:
        w = csv.writer(fh)
        w.writerow(['Algorithm', 'MeanRank', 'z', 'p', 'HolmAdjP'])
        for i in order:
            a = algs[i]
            row = next((r for r in holm_rows if r[0] == a), None)
            w.writerow([a, f"{mr[i]:.4f}"] + ([''] * 3 if row is None else
                                              [f"{row[1]:.4f}", f"{row[2]:.3e}", f"{row[3]:.3e}"]))


if __name__ == '__main__':
    raise SystemExit(main())
