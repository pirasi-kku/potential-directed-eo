# -*- coding: utf-8 -*-
"""
check_eofamily.py
=================
ตรวจว่า pgm_eofamily (self-EO, AEO) ทำงานใกล้กับตัวเลขที่เปเปอร์ต้นฉบับรายงาน
ใช้โปรโตคอลของเปเปอร์นั้น ๆ ไม่ใช่โปรโตคอลของเรา  ผลไม่ใช้ในเปเปอร์ของเรา
นอกจากรายงานว่าการทำซ้ำได้หรือไม่ได้

  1. AEO   Table 3 ของ Wang et al. (2025): D = 100, ประชากร 30, 500 รอบ, 30 รัน
           f1 Sphere, f4 max|x_i|, f12 Rastrigin, f13 Ackley, f14 Griewank
           AEO ใช้ 2N FEs ต่อรอบ (โหมด greedy2) จึงได้ 30,000 FEs; EO ได้ 15,000
           รันโหมด literal ด้วยเพื่อแสดงว่าทำไมไม่ใช้
  2. self-EO  Houssein et al. (2022): ประชากร 30, 45,000 FEs, 30 รัน
           (a) tension/compression spring เทียบ Table 5
           (b) CEC 2017 F1 (shifted and rotated Bent Cigar) D = 10 แทน CEC 2020 F1
               ซึ่งเป็นฟังก์ชันเดียวกันแต่คนละชุด shift/rotation  ต้องมี cec2017-py
               ถ้าไม่มีจะข้าม
           รันตัวเลือก lam14='unit' (λ ใน [0, 1] ทั้งหมด) ด้วย
  3. seed เดิมให้ผลเดิมทุกบิต

ตัวเลขอ้างอิงคัดจาก PDF; บางตัวเครื่องหมายเลขชี้กำลังหายตอนแปลงข้อความ
(ทำเครื่องหมาย * ไว้) อ่านเป็นลบเพราะเข้ากับค่ารอบข้างและค่า std

การรัน
------
    python check_eofamily.py              ครบ 30 รัน (ราว 10-20 นาที)
    python check_eofamily.py --runs 5     เร็ว

VERSION: 1.0
"""

import os
import time
import argparse

import numpy as np

from pgm_core import Tee, ensure_dir, stamp
from pgm_eo import eo
from pgm_eofamily import self_eo, aeo, VERSION as EOF_VERSION
import pgm_engineering as ENG

VERSION = "1.0"
OUT = os.path.join('results', 'eofamily')

CLASSIC = {
    'f1 Sphere':    (lambda x: float(np.sum(x * x)), 100.0),
    'f4 max|x|':    (lambda x: float(np.max(np.abs(x))), 100.0),
    'f12 Rastrigin': (lambda x: float(np.sum(x * x - 10.0 * np.cos(2 * np.pi * x)) + 10.0 * len(x)), 5.12),
    'f13 Ackley':   (lambda x: float(-20.0 * np.exp(-0.2 * np.sqrt(np.mean(x * x)))
                                     - np.exp(np.mean(np.cos(2 * np.pi * x))) + 20.0 + np.e), 32.0),
    'f14 Griewank': (lambda x: float(np.sum(x * x) / 4000.0
                                     - np.prod(np.cos(x / np.sqrt(np.arange(1, len(x) + 1)))) + 1.0), 600.0),
}
# Wang et al. (2025) Table 3, D = 100: (EO mean, AEO mean)
AEO_REPORTED = {
    'f1 Sphere':     ('7.24e-26', '0'),
    'f4 max|x|':     ('1.92e-02*', '5.62e-286'),
    'f12 Rastrigin': ('0', '0'),
    'f13 Ackley':    ('5.03e-11*', '8.88e-16'),
    'f14 Griewank':  ('0', '0'),
}
# Houssein et al. (2022) Table 5 (spring) และ Table 3 (CEC 2020 F1 ลบ bias 100)
SEO_SPRING = dict(best=0.0126659, mean=0.0126894, worst=0.0127235, std=0.0000237)
EO_SPRING = dict(best=0.0126766, mean=0.0138572, worst=0.0177731, std=0.0019985)
SEO_F1_ERR = 'about 0 (mean 1.00E+02 minus bias 100, std 3.35E-03)'
EO_F1_ERR = 'about 1.5e3 (mean 1.60E+03 minus bias 100)'


def part_aeo(R):
    D, N, IT = 100, 30, 500
    print(f"\n[1] AEO  Wang et al. (2025) Table 3: D={D}, N={N}, {IT} iterations, {R} runs (mean)")
    print(f"    {'function':<15s}{'EO ours':>11s}{'EO paper':>12s}{'AEO ours':>11s}"
          f"{'AEO paper':>12s}{'AEO literal':>13s}")
    for name, (f, b) in CLASSIC.items():
        e = np.mean([eo(f, -b, b, D, N=N, max_FEs=N * IT, VTR=-np.inf, seed=s)[1] for s in range(R)])
        a = np.mean([aeo(f, -b, b, D, N=N, max_FEs=2 * N * IT, VTR=-np.inf, seed=s)[1] for s in range(R)])
        l = np.mean([aeo(f, -b, b, D, N=N, max_FEs=N * IT, VTR=-np.inf, seed=s, mode='literal')[1]
                     for s in range(R)])
        pe, pa = AEO_REPORTED[name]
        print(f"    {name:<15s}{e:11.2e}{pe:>12s}{a:11.2e}{pa:>12s}{l:13.2e}", flush=True)
    print("    * exponent sign lost in the PDF text; read as negative")


def part_seo_spring(R):
    P = ENG.PROBLEMS['P4_TensionSpring']
    F = ENG.penalized('P4_TensionSpring')
    print(f"\n[2a] self-EO  Houssein et al. (2022) Table 5, spring: N=30, 45,000 FEs, {R} runs "
          f"(our static penalty; the paper does not state its constraint handling)")
    print(f"    {'':<26s}{'best':>11s}{'mean':>11s}{'worst':>11s}{'std':>10s}")
    for lab, fn, kw in (('EO ours', eo, {}), ('self-EO ours', self_eo, {}),
                        ("self-EO ours lam14='unit'", self_eo, dict(lam14='unit'))):
        v = []
        for s in range(R):
            _, fb, ex = fn(F, P['lb'], P['ub'], 3, N=30, max_FEs=45000, VTR=-np.inf, seed=s, **kw)
            x = ex.get('best_x')
            ok = x is not None and ENG.max_violation('P4_TensionSpring', np.asarray(x)) <= ENG.FEAS_TOL
            v.append(fb if ok else np.nan)
        v = np.array(v)
        nf = int(np.isnan(v).sum())
        v = v[~np.isnan(v)]
        print(f"    {lab:<26s}{v.min():11.7f}{v.mean():11.7f}{v.max():11.7f}{v.std():10.2e}"
              + (f"   infeasible {nf}" if nf else ''), flush=True)
    for lab, d in (('EO paper', EO_SPRING), ('self-EO paper', SEO_SPRING)):
        print(f"    {lab:<26s}{d['best']:11.7f}{d['mean']:11.7f}{d['worst']:11.7f}{d['std']:10.2e}")


def part_seo_cec(R):
    print(f"\n[2b] self-EO  CEC 2017 F1 D=10 in place of CEC 2020 F1: N=30, 45,000 FEs, {R} runs")
    try:
        from run_cec17 import CEC17
        CEC17(1, 10)(np.zeros(10))
    except Exception as e:                       # noqa: BLE001
        print(f"    skipped: cannot load cec2017 ({type(e).__name__}: {e})")
        return
    g = CEC17(1, 10)
    for lab, fn, kw in (('EO ours', eo, {}), ('self-EO ours', self_eo, {}),
                        ("self-EO ours lam14='unit'", self_eo, dict(lam14='unit'))):
        v = np.array([fn(g, -100.0, 100.0, 10, N=30, max_FEs=45000, VTR=-np.inf, seed=s, **kw)[1]
                      for s in range(R)])
        print(f"    {lab:<26s} mean error {v.mean():10.3e}  median {np.median(v):10.3e}  "
              f"std {v.std():10.3e}", flush=True)
    print(f"    EO paper (CEC 2020 F1)      {EO_F1_ERR}")
    print(f"    self-EO paper (CEC 2020 F1) {SEO_F1_ERR}")


def part_repro():
    print("\n[3] same seed gives the same result")
    f = CLASSIC['f12 Rastrigin'][0]
    for name, fn in (('self-EO', self_eo), ('AEO', aeo)):
        a = fn(f, -5.12, 5.12, 30, N=50, max_FEs=20000, VTR=1e-8, seed=11)
        b = fn(f, -5.12, 5.12, 30, N=50, max_FEs=20000, VTR=1e-8, seed=11)
        same = a[0] == b[0] and a[1] == b[1] and a[2]['best_x'] == b[2]['best_x']
        print(f"    {name:<8s} {'bit-identical' if same else 'MISMATCH'}  (NFE={a[0]}, best={a[1]:.3e})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', type=int, default=30)
    ap.add_argument('--skip', type=str, default='', help='e.g. aeo,spring,cec')
    args, _ = ap.parse_known_args()
    skip = {s.strip() for s in args.skip.split(',') if s.strip()}
    out = ensure_dir(OUT)
    ts = stamp()
    with Tee(os.path.join(out, f'check_eofamily_{ts}.log')):
        print(f"check_eofamily {VERSION}, pgm_eofamily {EOF_VERSION}   ({ts})")
        t0 = time.perf_counter()
        if 'aeo' not in skip:
            part_aeo(args.runs)
        if 'spring' not in skip:
            part_seo_spring(args.runs)
        if 'cec' not in skip:
            part_seo_cec(args.runs)
        part_repro()
        print(f"\n  finished in {(time.perf_counter() - t0) / 60:.1f} min")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
