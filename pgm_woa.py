# -*- coding: utf-8 -*-
"""
pgm_woa.py
==========
Whale Optimization Algorithm (Mirjalili & Lewis, 2016,
Advances in Engineering Software 95:51-67) พร้อมจุด guidance ครบทุกจุด

สมการอ้างอิง
------------
  a  = 2 - Iter*(2/MaxIter)              ลดเชิงเส้น 2 -> 0
  a2 = -1 + Iter*(-1/MaxIter)            ลดเชิงเส้น -1 -> -2
  A  = 2*a*r1 - a   =  a*(2*r1 - 1)
  C  = 2*r2
  l  = (a2 - 1)*u + 1

  ถ้า p < 0.5:
      |A| >= 1 : X = X_rand - A*|C*X_rand - X|        (search / exploration)
      |A| <  1 : X = X*     - A*|C*X*     - X|        (encircling)
  ถ้า p >= 0.5:
      X = |X* - X| * exp(b*l) * cos(2*pi*l) + X*      (spiral)

ค่าคงที่ตามต้นฉบับ: b = 1

จุดที่ guide ได้ (7 จุด)
-----------------------
  p      binary               สวิตช์ spiral เทียบกับ encircling/search
  xrand  categorical 3 arms   เลือก X_rand จากแถบอันดับ บน/กลาง/ล่าง
  cc     coefficient          C = 2*r2 ถ่วงเป้าหมายก่อนวัดระยะ
  r1     coefficient          r1 ใน A = a*(2*r1 - 1) คุมขนาดก้าว
  l      coefficient          u ใน l = (a2-1)*u + 1 คุมรูปเกลียว
  asw    binary  EXTENSION    สวิตช์ |A| < 1 โดยตรง
  b      coefficient EXTENSION ปลดค่าคงที่ b = 1

งานเดิม (PWOA) ทดสอบจุดเดียวจากเจ็ดจุด คือ p ส่วน asw เคยระบุว่าน่าทำแต่ไม่ได้ทำ
อีกสี่จุดไม่เคยพิจารณา

ทำไม asw ถึงเป็น extension ไม่ใช่ reparametrization
--------------------------------------------------
|A| = a*|2*r1 - 1| และ a ลดจาก 2 ไป 0 ตามรอบ ความน่าจะเป็นที่ |A| < 1 จึง
เปลี่ยนไปตลอดการรัน (ช่วงต้นราว 0.5 ช่วงท้ายเกือบ 1) bandit ที่มี prior คงที่
จึงไม่สามารถคืนตารางเวลาเดิมของ baseline ได้ไม่ว่าจะตั้งค่าอย่างไร
ต้องใช้ binary_or เพื่อให้ "ปิด = baseline เป๊ะ" และต้องรายงานแยกจากจุด
ชนิด reparametrization ในเปเปอร์

หมายเหตุ: ถ้าเปิด r1 พร้อม asw จะมีความซ้ำซ้อน เพราะ r1 กำหนด |A| ซึ่งกำหนด
สวิตช์อยู่แล้ว forward selection ควรเห็นเรื่องนี้เอง แต่ควรเฝ้าดูด้วย

ข้อควรรู้เรื่องความเที่ยงตรง
--------------------------
1) โครงลูปถูกจัดใหม่แบบเดียวกับ pgm_eo: ตรึง X*, a, a2 ไว้ทั้งรอบ แล้ว
   อัปเดตและประเมินทีละตัว เลื่อนการอัปเดต X* ไปท้ายรอบ ผลทางคณิตศาสตร์
   เท่าเดิมแต่ได้ reward ทันทีต่อตัว

2) WOA ไม่มี greedy acceptance ตำแหน่งใหม่แทนที่ของเดิมเสมอ ไฟล์นี้คงไว้
   ตามนั้น สัญญาณ reward มาจากการ "สังเกต" ว่า fitness ดีขึ้นหรือไม่เท่านั้น
   ไม่ได้เปลี่ยนกลไกการยอมรับ ซึ่งต่างจากอัลกอริทึมที่มี memory saving อยู่แล้ว

3) โค้ด MATLAB ต้นฉบับสุ่ม rand_leader_index ใหม่ทุกมิติภายในลูป j ซึ่งขัดกับ
   สมการ (2.8) ในเปเปอร์เองที่เขียน X_rand เป็นเวกเตอร์ตำแหน่งเดียว ไฟล์นี้
   ยึดตามสมการในเปเปอร์ คือสุ่ม X_rand หนึ่งตัวต่อหนึ่ง individual
   ความต่างข้อนี้ต้องเขียนไว้ในเปเปอร์

4) แถบอันดับของ xrand แบ่งประชากรเป็นสามส่วนเท่า ๆ กัน เมื่อ N หารสามไม่ลงตัว
   (เช่น N = 50 ได้ 16/17/17) การเลือกแบบสม่ำเสมอจะไม่เท่ากับ uniform บน N
   เป๊ะ ความคลาดเคลื่อนราว 1 ใน 50 ของความน่าจะเป็นต่อตัว

VERSION: 1.0
"""

import numpy as np

from pgm_core import (
    GuidancePoint, Guidance, BENCH,
    DEF_N_POP, DEF_MAX_FES, DEF_VTR,
    DEF_NS, DEF_ALPHA, DEF_EPS_INIT, DEF_EPS_MIN,
)

VERSION = "1.0"

B_DEFAULT = 1.0        # ค่าคงที่รูปเกลียวตามต้นฉบับ
N_BANDS = 3            # จำนวนแถบอันดับสำหรับ xrand


# ==============================================================================
#  GUIDANCE POINTS
# ==============================================================================
WOA_POINTS = [
    GuidancePoint('p', 'binary',
                  note='สวิตช์ spiral (p>=0.5) เทียบกับ encircling/search (p<0.5)'),
    GuidancePoint('xrand', 'categorical', n_arms=N_BANDS,
                  note='เลือก X_rand จากแถบอันดับ บน/กลาง/ล่าง'),
    GuidancePoint('cc', 'coefficient', lo=0.0, hi=2.0,
                  note='C = 2*r2 ถ่วงเป้าหมายก่อนวัดระยะ'),
    GuidancePoint('r1', 'coefficient', lo=0.0, hi=1.0,
                  note='r1 ใน A = a*(2*r1 - 1) คุมขนาดก้าว'),
    GuidancePoint('l', 'coefficient', lo=0.0, hi=1.0,
                  note='u ใน l = (a2-1)*u + 1 คุมรูปเกลียว'),
    GuidancePoint('asw', 'binary', extension=True, default=0,
                  note='EXTENSION สวิตช์ |A| < 1 โดยตรง (baseline ขึ้นกับรอบ)'),
    GuidancePoint('b', 'coefficient', lo=0.5, hi=2.0,
                  extension=True, default=B_DEFAULT,
                  note='EXTENSION ปลดค่าคงที่ b = 1'),
]

WOA_POINT_NAMES = tuple(p.name for p in WOA_POINTS)
WOA_REPARAM = tuple(p.name for p in WOA_POINTS if not p.extension)    # 5 จุด
WOA_EXTENSION = tuple(p.name for p in WOA_POINTS if p.extension)      # 2 จุด


def _rank_bands(order, n_bands=N_BANDS):
    """แบ่ง index ที่เรียงตาม fitness (ดีไปแย่) เป็น n_bands ส่วนเท่า ๆ กัน"""
    return np.array_split(order, n_bands)


# ==============================================================================
#  ALGORITHM
# ==============================================================================
def woa(func, lb, ub, D, *, N=DEF_N_POP, max_FEs=DEF_MAX_FES, VTR=DEF_VTR,
        seed=0, active=(), ns=DEF_NS, alpha=DEF_ALPHA,
        eps_init=DEF_EPS_INIT, eps_min=DEF_EPS_MIN,
        vector_mode='shared', snapshot_every=None):
    """
    active = () คือ baseline WOA เป๊ะ
    active = ('p',) คือ gate bandit ของ PWOA เดิม

    คืน (nfe_to_vtr | None, best_fitness, extra)
    """
    rng = np.random.default_rng(seed)
    g = Guidance(WOA_POINTS, active, rng, ns=ns, alpha=alpha,
                 eps_init=eps_init, eps_min=eps_min, vector_mode=vector_mode)

    span = ub - lb
    X = lb + span * rng.random((N, D))
    fit = np.empty(N)
    for i in range(N):
        fit[i] = func(X[i])
    FEs = N

    b_idx = int(np.argmin(fit))
    Xstar = X[b_idx].copy()
    fstar = float(fit[b_idx])

    if fstar <= VTR:
        return FEs, fstar, _extra(g, 0, [], Xstar)

    max_iter = max(1, max_FEs // N)
    snaps = []
    it = 0

    while FEs < max_FEs:
        it += 1
        prog_iter = min(1.0, it / max_iter)

        # ตรึงไว้ทั้งรอบ ตรงกับต้นฉบับที่คำนวณครั้งเดียวต่อรอบ
        a = 2.0 - 2.0 * prog_iter
        a2 = -1.0 - prog_iter
        Xs = Xstar
        order = np.argsort(fit)
        bands = _rank_bands(order)

        for i in range(N):
            progress = min(1.0, FEs / max_FEs)

            r1 = g.coeff('r1', 1, progress)
            r2 = g.coeff('cc', 1, progress)
            A = a * (2.0 * r1 - 1.0)
            C = r2                       # จุด cc ประกาศช่วง [0,2] จึงคือ C โดยตรง

            use_spiral = (g.binary('p', progress) == 1)

            if use_spiral:
                u = g.coeff('l', 1, progress)
                l = (a2 - 1.0) * u + 1.0
                bb = g.coeff('b', 1, progress)
                Dp = np.abs(Xs - X[i])
                x = Dp * np.exp(bb * l) * np.cos(2.0 * np.pi * l) + Xs
            else:
                near = g.binary_or('asw', 1 if abs(A) < 1.0 else 0, progress)
                if near:
                    Dv = np.abs(C * Xs - X[i])
                    x = Xs - A * Dv
                else:
                    band = bands[g.cat('xrand', progress)]
                    Xr = X[int(band[rng.integers(len(band))])]
                    Dv = np.abs(C * Xr - X[i])
                    x = Xr - A * Dv

            bad = ~np.isfinite(x)
            if bad.any():
                x = np.where(bad, Xs, x)
            np.clip(x, lb, ub, out=x)

            fx = float(func(x))
            FEs += 1

            # WOA ไม่มี greedy acceptance แทนที่เสมอ
            # reward เป็นการสังเกตว่าดีขึ้นหรือไม่ ไม่ได้เปลี่ยนกลไกการยอมรับ
            g.reward(1.0 if fx < fit[i] else 0.0)
            X[i] = x
            fit[i] = fx

            if fx < fstar:
                fstar = fx
                Xstar = x.copy()
            if fstar <= VTR:
                return FEs, fstar, _extra(g, it, snaps, Xstar)
            if FEs >= max_FEs:
                break

        if snapshot_every and (it % snapshot_every == 0) and g.bandits:
            snaps.append(dict(iter=it, FEs=FEs, P=g.snapshot()))

    return None, float(fstar), _extra(g, it, snaps, Xstar)


def _extra(g, iters, snaps, best_x=None):
    return dict(
        iters=iters,
        best_x=(None if best_x is None else np.asarray(best_x, float).tolist()),
        bandits=(g.snapshot() if g.bandits else None),
        snapshots=(snaps if snaps else None),
    )


# ==============================================================================
#  VARIANT SETS
# ==============================================================================
WOA_SINGLES = {name: (name,) for name in WOA_POINT_NAMES}

# งานเดิมรายงาน gate-on-p ที่ 1.29-1.57x ใช้เป็น sanity check
WOA_LEGACY = {
    'Gate':  ('p',),
    'GateA': ('p', 'asw'),
}


# ==============================================================================
#  SMOKE TEST
# ==============================================================================
if __name__ == '__main__':
    import time

    print(f"pgm_woa {VERSION}  —  smoke test (ไม่ใช่ผลการทดลอง)")
    print(f"  guidance points   : {', '.join(WOA_POINT_NAMES)}")
    print(f"  reparametrization : {', '.join(WOA_REPARAM)}")
    print(f"  extension         : {', '.join(WOA_EXTENSION)}")

    fname, D, budget, runs = 'F16_Sphere', 30, 20_000, 5
    info = BENCH[fname]
    print(f"\n  {fname}  D={D}  MaxFEs={budget}  VTR=1e-8  runs={runs}")

    for label, act in [('baseline', ()), ('Gate (p)', ('p',)),
                       ('GateA', ('p', 'asw'))]:
        nfes, reached = [], 0
        t0 = time.perf_counter()
        for s in range(runs):
            nfe, fb, _ = woa(info['func'], info['lb'], info['ub'], D,
                             N=30, max_FEs=budget, VTR=1e-8,
                             seed=9000 + s, active=act)
            if nfe is not None:
                nfes.append(nfe); reached += 1
        el = time.perf_counter() - t0
        med = f"{np.median(nfes):.0f}" if nfes else "—"
        print(f"    {label:<12s} reached {reached}/{runs}  medNFE={med:>7s}  ({el:.1f}s)")

    a = woa(info['func'], info['lb'], info['ub'], 10, N=20, max_FEs=2000,
            VTR=1e-30, seed=123, active=())
    b = woa(info['func'], info['lb'], info['ub'], 10, N=20, max_FEs=2000,
            VTR=1e-30, seed=123, active=())
    print(f"\n  determinism (seed เดียวกัน): {'OK' if a[1] == b[1] else 'FAIL'}")
