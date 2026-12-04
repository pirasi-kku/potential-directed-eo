# -*- coding: utf-8 -*-
"""
pgm_eo2.py
==========
สำเนาของ pgm_eo.py 1.1 ที่เปลี่ยนเฉพาะ bandit (ดู pgm_bandit2.py)
สมการ EO, จุด guidance, การแบ่ง bin, trace เหมือนเดิมทุกบรรทัด
rule='v1' ให้ผลเท่ากับ pgm_eo.eo ทุกบิต (ตรวจไว้ใน smoke test ท้ายไฟล์)

Equilibrium Optimizer (Faramarzi, Heidarinejad, Stephens & Mirjalili, 2019,
Knowledge-Based Systems 191:105190) พร้อมจุด guidance ครบทุกจุดที่เป็น
per-individual stochastic

สมการอ้างอิง
------------
  t    = (1 - Iter/MaxIter)^(a2 * Iter/MaxIter)
  F    = a1 * sign(r - 0.5) * (exp(-λ*t) - 1)
  GCP  = 0.5 * r1 * 1(r2 >= GP)
  G0   = GCP * (Ceq - λ*C)
  G    = G0 * F
  C    = Ceq + (C - Ceq)*F + G/(λ*V) * (1 - F)

ค่าคงที่ตามต้นฉบับ: a1 = 2, a2 = 1, GP = 0.5, V = 1
Ceq_pool = {Ceq1, Ceq2, Ceq3, Ceq4, Ceq_ave} เลือก 1 ตัวแบบสุ่มเท่า ๆ กัน

จุดที่ guide ได้ (6 จุด)
-----------------------
  pool  categorical 5 arms   เลือกสมาชิกจาก Ceq_pool
  sign  sign                 sign(r - 0.5) ใน F
  gate  binary               1(r2 >= GP) ใน GCP
  lam   coefficient (vector) λ ปรากฏสองตำแหน่ง: ใน F และเป็นตัวหาร G/(λV)
  r1    coefficient (scalar) r1 ใน GCP
  a1    coefficient (scalar) EXTENSION ปลดค่าคงที่ a1 = 2
  a2    coefficient (scalar) EXTENSION ปลดค่าคงที่ a2 = 1 (ทำให้ t เป็นรายตัว)

งานเดิมของสายนี้ทดสอบแค่ pool / sign / gate ส่วน lam และ r1 ไม่เคยแตะ
ทั้งที่ lam อยู่ในสมการสองตำแหน่งและคุมทั้งอัตราสลายและขนาด step

ข้อควรรู้เรื่องความเที่ยงตรง
--------------------------
1) โครงลูปถูกจัดใหม่จากต้นฉบับ: ต้นฉบับอัปเดตตำแหน่งทุกตัวก่อน แล้วค่อย
   ประเมินที่หัวรอบถัดไป ไฟล์นี้ประเมินทันทีหลังอัปเดตแต่ละตัว โดยตรึง
   Ceq_pool และ t ไว้ทั้งรอบ และเลื่อนการอัปเดต Ceq ไปท้ายรอบ
   ผลลัพธ์ทางคณิตศาสตร์เท่าเดิมทุกประการ แต่ได้สัญญาณ reward ทันทีต่อตัว
   ซึ่งจำเป็นต่อ bandit (ต้นฉบับจะต้องเลื่อน reward ไปหนึ่งรอบ)

2) memory saving ของ EO (ย้อนกลับตำแหน่งเดิมเมื่อ fitness แย่ลง) คือ
   greedy acceptance โดยปริยาย ใช้เป็นสัญญาณ improved/not improved ตรง ๆ

3) การอัปเดต Ceq1..Ceq4 ใช้ cascade elif ตามต้นฉบับเป๊ะ ซึ่งไม่ใช่ sorted
   insert ที่ถูกต้อง (ไม่มีการเลื่อนลำดับ) ความไม่สมบูรณ์นี้เป็นส่วนหนึ่ง
   ของ EO ตามที่ตีพิมพ์ จึงคงไว้

4) G/(λV) หารด้วย λ ที่อาจเข้าใกล้ศูนย์ ใส่ตัวกันหารศูนย์ที่ 1e-12 ไว้
   มีผลเมื่อ λ < 1e-12 เท่านั้น (ความน่าจะเป็นราว 1e-12 ต่อมิติ)

5) trace=True (เพิ่มใน 1.1) เก็บพฤติกรรมรายรอบเพื่อวิเคราะห์กลไก ไม่ใช้ rng
   จึงไม่เปลี่ยนผลลัพธ์ cache เดิมของ 1.0 ใช้ต่อได้ทั้งหมด

VERSION: 2.0  (EO 1.1 + bandit รุ่น 2)
"""

import numpy as np

from pgm_bandit2 import Guidance2
from pgm_core import (
    GuidancePoint, BENCH, EPS_SAFE,
    DEF_N_POP, DEF_MAX_FES, DEF_VTR,
    DEF_NS, DEF_ALPHA, DEF_EPS_INIT, DEF_EPS_MIN,
)

VERSION = "2.0"

# ---- ค่าคงที่ตามต้นฉบับ -------------------------------------------------
A1_DEFAULT = 2.0
A2_DEFAULT = 1.0
GP         = 0.5
V_VOLUME   = 1.0


# ==============================================================================
#  GUIDANCE POINTS
# ==============================================================================
EO_POINTS = [
    GuidancePoint('pool', 'categorical', n_arms=5,
                  note='เลือกสมาชิกจาก Ceq_pool (Ceq1..Ceq4, Ceq_ave)'),
    GuidancePoint('sign', 'sign', vector=True,
                  note='sign(r-0.5) ใน F กำหนดทิศของการสำรวจ'),
    GuidancePoint('gate', 'binary',
                  note='1(r2 >= GP) เปิด/ปิด generation rate'),
    GuidancePoint('lam', 'coefficient', vector=True, lo=0.0, hi=1.0,
                  note='λ ใน F และเป็นตัวหารใน G/(λV)'),
    GuidancePoint('r1', 'coefficient', lo=0.0, hi=1.0,
                  note='r1 ใน GCP = 0.5*r1*gate'),
    GuidancePoint('a1', 'coefficient', lo=1.0, hi=3.0,
                  extension=True, default=A1_DEFAULT,
                  note='EXTENSION ปลดค่าคงที่ a1 = 2'),
    GuidancePoint('a2', 'coefficient', lo=0.5, hi=1.5,
                  extension=True, default=A2_DEFAULT,
                  note='EXTENSION ปลดค่าคงที่ a2 = 1 ทำให้ t เป็นรายตัว'),
]

EO_POINT_NAMES = tuple(p.name for p in EO_POINTS)
EO_REPARAM = tuple(p.name for p in EO_POINTS if not p.extension)   # 5 จุด
EO_EXTENSION = tuple(p.name for p in EO_POINTS if p.extension)     # 2 จุด


# ==============================================================================
#  EQUILIBRIUM CANDIDATE BOOKKEEPING
# ==============================================================================
class _EqPool:
    """Ceq1..Ceq4 ด้วย cascade elif ตามต้นฉบับ (ไม่ใช่ sorted insert)"""

    __slots__ = ('X', 'f')

    def __init__(self, D):
        self.X = [np.zeros(D) for _ in range(4)]
        self.f = [np.inf] * 4

    def offer(self, x, fx):
        if fx < self.f[0]:
            self.f[0] = fx; self.X[0] = x.copy()
        elif fx > self.f[0] and fx < self.f[1]:
            self.f[1] = fx; self.X[1] = x.copy()
        elif fx > self.f[0] and fx > self.f[1] and fx < self.f[2]:
            self.f[2] = fx; self.X[2] = x.copy()
        elif (fx > self.f[0] and fx > self.f[1]
              and fx > self.f[2] and fx < self.f[3]):
            self.f[3] = fx; self.X[3] = x.copy()

    def build(self):
        """คืน list 5 ตัว: Ceq1..Ceq4 แล้วตามด้วย Ceq_ave"""
        ave = (self.X[0] + self.X[1] + self.X[2] + self.X[3]) / 4.0
        return [self.X[0], self.X[1], self.X[2], self.X[3], ave]

    @property
    def best_f(self):
        return self.f[0]

    @property
    def best_x(self):
        return self.X[0]


# ==============================================================================
#  ALGORITHM
# ==============================================================================
class _Trace:
    """
    บันทึกพฤติกรรมภายในรายรอบ ใช้วิเคราะห์กลไกเท่านั้น

    กฎเหล็ก: ห้ามแตะ rng ใด ๆ ทั้งสิ้น เปิด trace แล้วผลลัพธ์ (NFE, fitness)
    ต้องเท่ากับปิด trace ทุกบิต ตรวจไว้ใน smoke test ท้ายไฟล์

    ต่อรอบเก็บ
      fes   FEs ณ ท้ายรอบ
      best  ค่าผิดพลาดที่ดีที่สุด (Ceq1)
      div   ความหลากหลาย = ค่าเฉลี่ยของ std รายมิติ หารด้วยความกว้างขอบเขต
      n     จำนวนตัวที่อัปเดตในรอบ
      imp   จำนวนตัวที่ดีขึ้นกว่าตำแหน่งที่จำไว้ (สัญญาณเดียวกับ reward)
      spos  ผลรวมสัดส่วนมิติที่ sign = +1 (F <= 0 คือสะท้อนข้าม Ceq)
      gon   จำนวนครั้งที่ gate เปิด
      pool  จำนวนครั้งที่เลือก Ceq แต่ละตัว (5 ช่อง)
    และนับ "ดีขึ้นหรือไม่" แยกตาม arm ที่ใช้จริง
      cs_n/cs_i  sign  นับเฉพาะเมื่อทุกมิติมีเครื่องหมายเดียวกัน (โหมด shared)
                 baseline สุ่มแยกมิติจึงแทบไม่เข้าเงื่อนไข เป็นเรื่องปกติ
      cg_n/cg_i  gate
      cp_n/cp_i  pool
    """

    __slots__ = ('rows', 'span', '_r')

    KEYS = ('fes', 'best', 'div', 'n', 'imp', 'spos', 'gon',
            'pool', 'cs_n', 'cs_i', 'cg_n', 'cg_i', 'cp_n', 'cp_i')

    def __init__(self, span):
        self.rows = {k: [] for k in self.KEYS}
        self.span = float(span) if np.isscalar(span) else np.asarray(span, float)
        self._new()

    def _new(self):
        self._r = dict(n=0, imp=0, spos=0.0, gon=0,
                       pool=np.zeros(5, np.int64),
                       cs_n=np.zeros(2, np.int64), cs_i=np.zeros(2, np.int64),
                       cg_n=np.zeros(2, np.int64), cg_i=np.zeros(2, np.int64),
                       cp_n=np.zeros(5, np.int64), cp_i=np.zeros(5, np.int64))

    def step(self, sgn, gate, k_pool, improved):
        r = self._r
        r['n'] += 1
        r['imp'] += int(improved)
        pos = np.asarray(sgn) > 0
        r['spos'] += float(np.mean(pos))
        r['gon'] += int(gate)
        r['pool'][k_pool] += 1
        if pos.all() or not pos.any():
            a = 1 if pos.all() else 0
            r['cs_n'][a] += 1
            r['cs_i'][a] += int(improved)
        r['cg_n'][int(gate)] += 1
        r['cg_i'][int(gate)] += int(improved)
        r['cp_n'][k_pool] += 1
        r['cp_i'][k_pool] += int(improved)

    def close(self, fes, best, C):
        if self._r['n'] == 0:
            return
        r = self._r
        div = float(np.mean(np.std(C, axis=0) / self.span))
        self.rows['fes'].append(int(fes))
        self.rows['best'].append(float(best))
        self.rows['div'].append(div)
        for k in ('n', 'imp', 'spos', 'gon'):
            self.rows[k].append(r[k])
        for k in ('pool', 'cs_n', 'cs_i', 'cg_n', 'cg_i', 'cp_n', 'cp_i'):
            self.rows[k].append(r[k].tolist())
        self._new()

    def out(self):
        return self.rows


def eo(func, lb, ub, D, *, N=DEF_N_POP, max_FEs=DEF_MAX_FES, VTR=DEF_VTR,
       seed=0, active=(), ns=DEF_NS, alpha=DEF_ALPHA,
       eps_init=DEF_EPS_INIT, eps_min=DEF_EPS_MIN,
       vector_mode='shared', snapshot_every=None, trace=False,
       rule='dts', memory=None):
    """
    active = () คือ baseline EO เป๊ะ
    active = ('gate','sign','pool') คือ PEO

    eps_init = eps_min = 1.0 ทำให้ bandit สุ่ม arm สม่ำเสมอตลอดรัน (ไม่เรียนรู้)
    ใช้เป็นตัวควบคุมแยก "ผลของโครงสร้าง" ออกจาก "ผลของการเรียนรู้"

    trace=True เก็บพฤติกรรมรายรอบไว้ใน extra['trace'] ไม่เปลี่ยนผลลัพธ์

    rule    'dts' (ค่าเริ่มต้น), 'v1' (bandit เดิม), 'uniform' (ไม่เรียนรู้)
    memory  หน่วยความจำของ dts นับเป็นจำนวนการตัดสินใจ ไม่ระบุ = N

    คืน (nfe_to_vtr | None, best_fitness, extra)
    """
    rng = np.random.default_rng(seed)
    g = Guidance2(EO_POINTS, active, rng, ns=ns, rule=rule,
                  memory=(memory if memory is not None else N),
                  alpha=alpha, eps_init=eps_init, eps_min=eps_min,
                  vector_mode=vector_mode)

    span = ub - lb
    tr = _Trace(span) if trace else None
    C = lb + span * rng.random((N, D))
    fit = np.empty(N)
    for i in range(N):
        fit[i] = func(C[i])
    FEs = N

    eqp = _EqPool(D)
    for i in range(N):
        eqp.offer(C[i], fit[i])

    if eqp.best_f <= VTR:
        return FEs, eqp.best_f, _extra(g, 0, [], eqp.best_x, tr)

    # memory saving state
    C_old = C.copy()
    fit_old = fit.copy()

    max_iter = max(1, max_FEs // N)
    snaps = []
    it = 0

    while FEs < max_FEs:
        it += 1
        prog_iter = min(1.0, it / max_iter)

        # ตรึง pool ไว้ทั้งรอบ (ตรงกับต้นฉบับที่ pool คงที่ตลอดลูปอัปเดต)
        pool = eqp.build()

        # t สำหรับทั้งรอบ ใช้เมื่อ a2 ไม่ได้ถูก guide
        t_shared = (1.0 - prog_iter) ** (A2_DEFAULT * prog_iter)

        fit_new = np.empty(N)
        C_new = np.empty((N, D))

        for i in range(N):
            progress = min(1.0, FEs / max_FEs)

            lam = g.coeff('lam', D, progress)
            lam_safe = np.maximum(lam, EPS_SAFE)
            sgn = g.sign('sign', D, progress)
            k_pool = g.cat('pool', progress)
            Ceq = pool[k_pool]

            if g.on('a2'):
                a2 = g.coeff('a2', 1, progress)
                t = (1.0 - prog_iter) ** (a2 * prog_iter)
            else:
                t = t_shared

            a1 = g.coeff('a1', 1, progress)

            F = a1 * sgn * (np.exp(-lam * t) - 1.0)

            r1 = g.coeff('r1', 1, progress)
            gate = g.binary('gate', progress)
            GCP = 0.5 * r1 * gate

            G0 = GCP * (Ceq - lam * C[i])
            G = G0 * F

            x = Ceq + (C[i] - Ceq) * F + (G / (lam_safe * V_VOLUME)) * (1.0 - F)

            # กัน inf/nan ก่อน clip (clip ไม่จัดการ nan)
            bad = ~np.isfinite(x)
            if bad.any():
                x = np.where(bad, Ceq, x)
            np.clip(x, lb, ub, out=x)

            fx = float(func(x))
            FEs += 1

            C_new[i] = x
            fit_new[i] = fx

            # reward: ดีกว่าตำแหน่งที่จำไว้หรือไม่ (ตรงกับ memory saving ของ EO)
            improved = fx < fit_old[i]
            g.reward(1.0 if improved else 0.0)
            if tr is not None:
                tr.step(sgn, gate, k_pool, improved)

            if fx <= VTR:
                eqp.offer(x, fx)
                if tr is not None:
                    tr.close(FEs, min(fx, eqp.best_f), C)
                return FEs, min(fx, eqp.best_f), _extra(g, it, snaps, eqp.best_x, tr)

            if FEs >= max_FEs:
                # เติมส่วนที่ยังไม่ได้อัปเดตด้วยค่าเดิมเพื่อให้ memory saving ครบ
                for j in range(i + 1, N):
                    C_new[j] = C_old[j]
                    fit_new[j] = fit_old[j]
                break

        # ---- memory saving: ย้อนกลับตัวที่แย่ลง ----
        worse = fit_new > fit_old
        C_new[worse] = C_old[worse]
        fit_new[worse] = fit_old[worse]

        C, fit = C_new, fit_new
        C_old, fit_old = C.copy(), fit.copy()

        # ---- อัปเดต Ceq หลังจบรอบ ----
        for i in range(N):
            eqp.offer(C[i], fit[i])

        if tr is not None:
            tr.close(FEs, eqp.best_f, C)

        if eqp.best_f <= VTR:
            return FEs, eqp.best_f, _extra(g, it, snaps, eqp.best_x, tr)

        if snapshot_every and (it % snapshot_every == 0) and g.bandits:
            snaps.append(dict(iter=it, FEs=FEs, P=g.snapshot()))

    return None, float(eqp.best_f), _extra(g, it, snaps, eqp.best_x, tr)


def _extra(g, iters, snaps, best_x=None, tr=None):
    return dict(
        iters=iters,
        best_x=(None if best_x is None else np.asarray(best_x, float).tolist()),
        bandits=(g.snapshot() if g.bandits else None),
        snapshots=(snaps if snaps else None),
        trace=(tr.out() if tr is not None else None),
    )


# ==============================================================================
#  VARIANT SETS (ใช้โดย run_stage2 / run_stage3)
# ==============================================================================
# ชั้น A: เปิดทีละจุด
EO_SINGLES = {name: (name,) for name in EO_POINT_NAMES}

# ชุดอ้างอิงจากงานเดิม ใช้เป็น sanity check ว่า implementation ใหม่ไม่เพี้ยน
# งานเดิมรายงาน GateSignCeq ที่ 1.72-2.23x และ Gate+Sign ที่ 1.53-2.06x
EO_LEGACY = {
    'GateSign':    ('gate', 'sign'),
    'GateSignCeq': ('gate', 'sign', 'pool'),
}


# ==============================================================================
#  SMOKE TEST (ไม่ใช่การทดลอง แค่ตรวจว่าโมดูลทำงาน)
# ==============================================================================
if __name__ == '__main__':
    import time

    print(f"pgm_eo2 {VERSION}  —  smoke test (ไม่ใช่ผลการทดลอง)")
    print(f"  guidance points: {', '.join(EO_POINT_NAMES)}")
    print(f"  reparametrization: {', '.join(EO_REPARAM)}")
    print(f"  extension        : {', '.join(EO_EXTENSION)}")

    fname, D, budget, runs = 'F16_Sphere', 30, 20_000, 5
    info = BENCH[fname]
    print(f"\n  {fname}  D={D}  MaxFEs={budget}  VTR=1e-8  runs={runs}")

    for label, act in [('baseline', ()),
                       ('gate', ('gate',)),
                       ('GateSignCeq', ('gate', 'sign', 'pool'))]:
        nfes, reached = [], 0
        t0 = time.perf_counter()
        for s in range(runs):
            nfe, fb, _ = eo(info['func'], info['lb'], info['ub'], D,
                            N=50, max_FEs=budget, VTR=1e-8,
                            seed=9000 + s, active=act)
            if nfe is not None:
                nfes.append(nfe); reached += 1
        el = time.perf_counter() - t0
        med = f"{np.median(nfes):.0f}" if nfes else "—"
        print(f"    {label:<14s} reached {reached}/{runs}  medNFE={med:>7s}  ({el:.1f}s)")

    # ตรวจ invariant: ปิด guidance ต้องให้ผลเท่ากับ baseline ทุกบิต
    a = eo(info['func'], info['lb'], info['ub'], 10, N=20, max_FEs=2000,
           VTR=1e-30, seed=123, active=())
    b = eo(info['func'], info['lb'], info['ub'], 10, N=20, max_FEs=2000,
           VTR=1e-30, seed=123, active=())
    print(f"\n  determinism (seed เดียวกัน): {'OK' if a[1] == b[1] else 'FAIL'}")

    # ตรวจ invariant: เปิด trace ต้องไม่เปลี่ยนผลแม้แต่บิตเดียว
    ok = True
    for act in [(), ('gate', 'sign', 'pool'), ('sign', 'lam', 'gate')]:
        for s in range(3):
            p = eo(info['func'], info['lb'], info['ub'], 20, N=20, max_FEs=4000,
                   VTR=1e-6, seed=500 + s, active=act)
            q = eo(info['func'], info['lb'], info['ub'], 20, N=20, max_FEs=4000,
                   VTR=1e-6, seed=500 + s, active=act, trace=True)
            ok &= (p[0] == q[0]) and (p[1] == q[1])
    print(f"  trace ไม่เปลี่ยนผลลัพธ์: {'OK' if ok else 'FAIL'}")

    # ตรวจ invariant: rule='v1' ต้องเท่ากับ pgm_eo.eo เดิมทุกบิต
    from pgm_eo import eo as eo_v1
    ok = True
    for act in [(), ('gate', 'sign', 'pool'), ('sign', 'lam', 'gate'), ('a1',)]:
        for s in range(3):
            p = eo_v1(info['func'], info['lb'], info['ub'], 20, N=20,
                      max_FEs=4000, VTR=1e-6, seed=700 + s, active=act)
            q = eo(info['func'], info['lb'], info['ub'], 20, N=20,
                   max_FEs=4000, VTR=1e-6, seed=700 + s, active=act, rule='v1')
            ok &= (p[0] == q[0]) and (p[1] == q[1])
    print(f"  rule='v1' เท่ากับ pgm_eo เดิม: {'OK' if ok else 'FAIL'}")
