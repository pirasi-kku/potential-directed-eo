# -*- coding: utf-8 -*-
"""
pgm_eofamily.py
===============
EO variants จากงานก่อนหน้า ใช้เป็นคู่เทียบตระกูล EO

    self-EO  Houssein, Celik, Mahdy, Ghoniem (2022)
             Self-adaptive Equilibrium Optimizer for solving global, combinatorial,
             engineering, and multi-objective problems.
             Expert Systems with Applications 195:116552
    AEO      Wang, Ala, Qin, Kong, Zhao, Simic, ..., Dhiman (2025)
             An adaptive equilibrium optimizer with information enhancement for
             global optimization.  Cluster Computing 28:673

ไม่รวม BEO (Tuna et al. 2024, Electronics 13:5061) เพราะเปเปอร์ไม่รายงานค่า
ratio1, ratio2, ratio3  ไม่รวม SSEO (2023) และ SCEO (2023) เพราะเป็นสายเดียวกับ AEO
(กลุ่มผู้เขียนเดียวกัน, ω×Ceq + spiral/SCA) และไม่รายงานค่าพารามิเตอร์ครบ
AEO เป็นตัวล่าสุดของสายนี้และรายงานครบ

interface เดียวกับ pgm_comparators ทุกอย่าง (ใช้ _Eval ตัวเดียวกัน จึงนับ NFE,
หยุดที่ VTR และหยุดที่ maximum number of function evaluations แบบเดียวกัน)

    fn(func, lb, ub, D, *, N, max_FEs, VTR, seed, **kw)
        -> (nfe_to_vtr | None, best_value, {'best_x': [...], 'fes': int})

ส่วนที่ EO ใช้ร่วม (pool Ceq1..Ceq4 + Ceq_ave แบบ cascade, F, G, GCP, clip
ที่ขอบ, memory saving) เหมือน pgm_eo.eo ทุกบรรทัด

การตีความที่ต้อง disclose ในเปเปอร์
---------------------------------
self-EO
  S1  ใต้ Eq. (14) เขียนว่า "λ takes a discrete number generated randomly in
      [1, D]" ซึ่งต่างจาก λ ใน [0, 1] ของ Eq. (3)-(9) และใช้ประโยคเดียวกับนิยาม
      j_rand ของ Eq. (11)  เราทำตามตัวอักษร (lam14='int'): λ ของพจน์ G/λ ใน
      Eq. (14) เป็นจำนวนเต็มสุ่มใน [1, D] ส่วน F และ G0 ใช้ λ ใน [0, 1] ตาม
      Eq. (4), (8)  ตัวเลือก lam14='unit' ใช้ λ ใน [0, 1] ทั้งหมด ไว้ตรวจความไว
  S2  Ceq(j) ใน Eq. (10) และ (14) คือ "the best solution" จึงใช้ Ceq1 (best-so-far)
  S3  Algorithm 1 ไม่เขียนบรรทัดแทนที่ C_i แต่ flowchart (Fig. 1) ตรวจ
      f(Vec) <= f(C_i) ก่อนปรับ CR  เราแทนที่ C_i เมื่อ f(Vec) <= f(C_i)
      แบบ DE (เทียบเท่า memory saving ของ EO)
  S4  CR, F1, F2 เป็นสเกลาร์ตัวเดียว ปรับหลังประเมินแต่ละ solution ตาม
      Algorithm 1 บรรทัด 18-22; ค่าเริ่มต้นสุ่มจาก Eq. (15), (17), (18)
  S5  a1, a2 เริ่มที่ 1 และ 2 (Algorithm 1 บรรทัด 3) แล้วปรับทุกรอบด้วย
      Eq. (19), (20); pb = t ของ Eq. (13) คำนวณต้นรอบจาก FE ปัจจุบัน
  S6  ลดประชากรด้วย Eq. (21) ต้นทุกรอบ ตัดตัวที่แย่สุดออก, NP_min = 12
  S7  Algorithm 1 บรรทัด 24 เขียน FE = FE + 1 ต่อรอบ แต่ Table 1 ระบุ
      45,000 FEs = 1,500 รอบ x 30 ตัว  เราใช้ FE = จำนวนการประเมินจริง
  S8  ตำแหน่งที่หลุดขอบหนีบที่ขอบเหมือน EO (เปเปอร์ไม่ระบุ)

AEO
  A1  Algorithm 1 อัปเดต C_i ด้วย Eq. (11) ทุกตัว แล้วอัปเดตซ้ำด้วย Eq. (13)
      ทุกตัวโดยไม่มีการประเมินคั่น  Eq. (13) เขียนทับ C_i ทั้งเวกเตอร์
      ตำแหน่งจาก Eq. (11) จึงมีผลผ่าน D_i = |C_r - C_i| เท่านั้น
      mode='greedy2' (ค่าเริ่มต้น) ประเมินหลังแต่ละเฟสแล้วเก็บตัวที่ดีกว่า
      (แบบ SSEO ของกลุ่มเดียวกัน Fig. 2 "select the better one") ใช้ 2N FEs
      ต่อรอบ  แบบนี้ทำซ้ำตัวเลขใน Table 3 ของเปเปอร์ได้ (check_eofamily.py:
      D = 100, N = 30, 500 รอบ ได้ f1 = 0, f12 = 0, f13 = 4.4e-16, f14 = 0)
      mode='literal' ทำตามตัวอักษร: ประเมินครั้งเดียวต่อตัวต่อรอบ แล้ว memory
      saving แบบ EO  ทำซ้ำตัวเลขในเปเปอร์ไม่ได้ (f1 ~1e-4) จึงไม่ใช้
  A2  C_r สุ่มจากประชากรหลังเฟส Eq. (11) ที่ไม่ใช่ตัวเอง; l เป็นสเกลาร์ต่อตัว;
      Ceq ของ Eq. (13) สุ่มจาก pool ใหม่ (Algorithm 1 บรรทัด 17)
  A3  ω ของ Eq. (12) = (ωmax - ωmin) exp(-(Iter/(μ MaxIter))^2) + ωmin,
      μ = 0.3, ωmax = 0.9, ωmin = 0.2, c = 1 (Section 5.1 ของเปเปอร์)
  A4  Iter/MaxIter คิดจาก FEs: MaxIter = max_FEs // (2N ต่อรอบในโหมด greedy2)
  A5  a1 = 2, a2 = 1, GP = 0.5, V = 1 ตาม EO (Table 2 ของเปเปอร์)

การตรวจกับตัวเลขในเปเปอร์ (check_eofamily.py)
-------------------------------------------
AEO      ทำซ้ำ Table 3 ได้: f1 = 0, f12 = 0, f13 = 4.4e-16, f14 = 0 (เปเปอร์ 0, 0,
         8.9e-16, 0); f4 = 1e-179 (เปเปอร์ 5.6e-286) ลำดับเดียวกัน
self-EO  ไม่มีโค้ดของผู้เขียนเผยแพร่  ผลที่ได้อ่อนกว่าที่รายงาน: spring mean
         ~0.0128-0.0130 (เปเปอร์ 0.01269); Bent Cigar ที่ shift และ rotate ใน
         D = 10 error ~1e3 (เปเปอร์รายงาน CEC 2020 F1 error ~0) ทั้งที่ Bent Cigar
         ไม่ rotate แก้ได้ถึง 1e-23  ต้องเขียนในเปเปอร์ว่าเป็นการ implement
         จากคำบรรยายและทำซ้ำตัวเลขของผู้เขียนไม่ได้

VERSION: 1.0
"""

import numpy as np

from pgm_comparators import _run, _Done  # noqa: F401  (_Done ใช้ผ่าน _run)

VERSION = "1.0"

A1_EO = 2.0
A2_EO = 1.0
GP_EO = 0.5
V_EO = 1.0
EPS_SAFE = 1e-12


# ==============================================================================
#  EO pool (เหมือน pgm_eo._EqPool ทุกบรรทัด)
# ==============================================================================
class _Pool:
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
        ave = (self.X[0] + self.X[1] + self.X[2] + self.X[3]) / 4.0
        return [self.X[0], self.X[1], self.X[2], self.X[3], ave]


def _safe_clip(x, fallback, lb, ub):
    bad = ~np.isfinite(x)
    if bad.any():
        x = np.where(bad, fallback, x)
    return np.clip(x, lb, ub)


# ==============================================================================
#  self-EO  (Houssein et al. 2022)
# ==============================================================================
def _self_eo_core(ev, rng, lb, ub, D, N, max_FEs, NP_min=12, RP=0.5, lam14='int'):
    NP_init = int(N)
    NP_min = int(min(NP_min, NP_init))
    span = ub - lb
    C = lb + span * rng.random((NP_init, D))
    fit = ev.many(C)
    order = np.argsort(fit, kind='stable')
    best_x, best_f = C[order[0]].copy(), float(fit[order[0]])

    CR = rng.random()                  # Eq. (15)
    F1 = rng.random()                  # Eq. (17)
    F2 = rng.random()                  # Eq. (18)
    a1, a2 = 1.0, 2.0                  # Algorithm 1, line 3

    while ev.fes < max_FEs:
        x_fe = min(1.0, ev.fes / max_FEs)

        # S6: population reduction, Eq. (21)
        NP_new = int(round((NP_min - NP_init) * x_fe + NP_init))
        NP_new = max(NP_min, min(len(C), NP_new))
        if NP_new < len(C):
            keep = np.argsort(fit, kind='stable')[:NP_new]
            C, fit = C[keep], fit[keep]
        NP = len(C)

        # S5: pb = t of Eq. (13), then a1, a2 by Eqs. (19), (20)
        pb = (1.0 - x_fe) * np.exp(a2 * x_fe)
        a1 = 2.0 * pb
        a2 = rng.random() if rng.random() < 0.5 else 1.0
        t = (1.0 - x_fe) ** (a2 * x_fe)          # Eq. (5)

        Ceq = best_x                              # S2
        for i in range(NP):
            # Eq. (14) candidate Ct (vector over all dimensions)
            lam = rng.random(D)
            r = rng.random(D)
            F = a1 * np.sign(r - 0.5) * (np.exp(-lam * t) - 1.0)   # Eqs. (4), (6)
            r1, r2 = rng.random(), rng.random()
            RCP = 0.5 * r1 if r2 > RP else 0.0                    # Eq. (9)
            G = RCP * (Ceq - lam * C[i]) * F                      # Eqs. (7), (8)
            if lam14 == 'int':
                lam_g = float(rng.integers(1, D + 1))
            else:
                lam_g = np.maximum(lam, EPS_SAFE)
            Ct = Ceq + F * (C[i] - Ceq) + (G / lam_g) * (1.0 - F)

            # Eq. (10): moderate strategy u
            k1 = int(rng.integers(NP - 1)); k1 += k1 >= i
            k2 = int(rng.integers(NP - 2))
            lo, hi = min(i, k1), max(i, k1)
            k2 += k2 >= lo; k2 += k2 >= hi
            u = C[i] + F1 * (Ceq - C[i]) + F2 * (C[k1] - C[k2])

            # Eqs. (11), (12)
            jr = rng.integers(D)
            take_u = rng.random(D) <= CR
            take_u[jr] = True
            take_t = rng.random(D) <= pb
            vec = np.where(take_u, u, np.where(take_t, Ct, C[i]))
            vec = _safe_clip(vec, C[i], lb, ub)        # S8

            fv = ev(vec)
            if fv <= fit[i]:                           # S3
                C[i] = vec
                fit[i] = fv
                CR = rng.random()                      # Eq. (15)
            else:
                CR = rng.random() * (0.1 - 0.05) + 0.05   # Eq. (16)
            F1 = rng.random()
            F2 = rng.random()

        j = int(np.argmin(fit))
        if fit[j] < best_f:
            best_f = float(fit[j])
            best_x = C[j].copy()


def self_eo(func, lb, ub, D, *, N=50, max_FEs=150_000, VTR=1e-8, seed=0, **kw):
    """self-EO  (Houssein et al. 2022)  NP_init = N, NP_min = 12, RP = 0.5"""
    kw = {k: v for k, v in kw.items() if k in ('NP_min', 'RP', 'lam14')}
    return _run(_self_eo_core, func, lb, ub, D, N, max_FEs, VTR, seed, **kw)


def self_eo_unit(func, lb, ub, D, *, N=50, max_FEs=150_000, VTR=1e-8, seed=0, **kw):
    """self-EO โดยอ่าน λ ของ Eq. (14) เป็นค่าใน [0, 1] แบบ Eq. (3)-(9) (lam14='unit', ดู S1)"""
    kw = {k: v for k, v in kw.items() if k in ('NP_min', 'RP')}
    return _run(_self_eo_core, func, lb, ub, D, N, max_FEs, VTR, seed, lam14='unit', **kw)


# ==============================================================================
#  AEO  (Wang et al. 2025)
# ==============================================================================
def _aeo_core(ev, rng, lb, ub, D, N, max_FEs, mu=0.3, w_max=0.9, w_min=0.2, c=1.0,
              mode='greedy2'):
    span = ub - lb
    C = lb + span * rng.random((N, D))
    fit = ev.many(C)
    pool = _Pool(D)
    for i in range(N):
        pool.offer(C[i], fit[i])
    C_old, fit_old = C.copy(), fit.copy()
    per_iter = N if mode == 'literal' else 2 * N
    max_iter = max(1, max_FEs // per_iter)
    it = 0

    while ev.fes < max_FEs:
        it += 1
        prog = min(1.0, it / max_iter)
        P = pool.build()
        t = (1.0 - prog) ** (A2_EO * prog)
        w = (w_max - w_min) * np.exp(-(it / (mu * max_iter)) ** 2) + w_min   # Eq. (12)

        # ---- phase 1: adaptive elite-guided update, Eq. (11) ----
        C1 = np.empty_like(C)
        for i in range(N):
            Ceq = P[rng.integers(5)]
            lam = rng.random(D)
            r = rng.random(D)
            F = A1_EO * np.sign(r - 0.5) * (np.exp(-lam * t) - 1.0)
            r1, r2 = rng.random(), rng.random()
            GCP = 0.5 * r1 if r2 >= GP_EO else 0.0
            G = GCP * (Ceq - lam * C[i]) * F
            x = w * Ceq + (C[i] - Ceq) * F + (G / (np.maximum(lam, EPS_SAFE) * V_EO)) * (1.0 - F)
            C1[i] = _safe_clip(x, Ceq, lb, ub)

        if mode == 'greedy2':
            f1 = ev.many(C1)
            worse = f1 > fit
            C1[worse] = C[worse]
            f1[worse] = fit[worse]
            for i in range(N):
                pool.offer(C1[i], f1[i])
            P = pool.build()
        else:
            f1 = None

        # ---- phase 2: inter-particle information interaction, Eqs. (13), (14) ----
        C2 = np.empty_like(C1)
        for i in range(N):
            k = rng.integers(N - 1)
            k = k + 1 if k >= i else k
            Di = np.abs(C1[k] - C1[i])
            l = rng.random()
            Ceq = P[rng.integers(5)]
            x = Di * np.exp(c * l) * np.cos(2.0 * np.pi * l) + Ceq
            C2[i] = _safe_clip(x, Ceq, lb, ub)

        f2 = ev.many(C2)
        if mode == 'greedy2':
            worse = f2 > f1
            C2[worse] = C1[worse]
            f2[worse] = f1[worse]
            C, fit = C2, f2
        else:
            # memory saving แบบ EO เทียบกับตำแหน่งเดิมของรอบก่อน
            worse = f2 > fit_old
            C2[worse] = C_old[worse]
            f2[worse] = fit_old[worse]
            C, fit = C2, f2
            C_old, fit_old = C.copy(), fit.copy()
        for i in range(N):
            pool.offer(C[i], fit[i])


def aeo(func, lb, ub, D, *, N=50, max_FEs=150_000, VTR=1e-8, seed=0, **kw):
    """AEO  (Wang et al. 2025)  μ = 0.3, ωmax = 0.9, ωmin = 0.2, c = 1"""
    kw = {k: v for k, v in kw.items() if k in ('mu', 'w_max', 'w_min', 'c', 'mode')}
    return _run(_aeo_core, func, lb, ub, D, N, max_FEs, VTR, seed, **kw)


# ==============================================================================
#  REGISTRY
# ==============================================================================
EOFAMILY = {
    'self-EO': dict(fn=self_eo, pop='N -> 12 (LPSR)',
                    note='Houssein et al. 2022: RP=0.5, NPmin=12, a1/a2/CR/F1/F2 self-adapted'),
    'self-EO-u': dict(fn=self_eo_unit, pop='N -> 12 (LPSR)',
                      note='self-EO with lambda in Eq. (14) read as a value in [0, 1]'),
    'AEO':     dict(fn=aeo, pop='N',
                    note='Wang et al. 2025: mu=0.3, w 0.9->0.2, c=1, a1=2, a2=1, GP=0.5'),
}


if __name__ == '__main__':
    import time
    print(f"pgm_eofamily {VERSION}  smoke test (not experimental results)")
    sphere = lambda x: float(np.sum(x * x))
    for D in (10, 30):
        print(f"\n  Sphere D={D}  [-100,100]  MaxFEs=60000  VTR=1e-8")
        for name, spec in EOFAMILY.items():
            t0 = time.perf_counter()
            nfe, fb, ex = spec['fn'](sphere, -100.0, 100.0, D, N=50, max_FEs=60000,
                                    VTR=1e-8, seed=1)
            print(f"    {name:<8s} NFE-to-VTR={str(nfe):>7s}  best={fb:.3e}  "
                  f"fes={ex['fes']:>6d}  ({time.perf_counter()-t0:.1f}s)")
