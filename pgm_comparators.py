# -*- coding: utf-8 -*-
"""
pgm_comparators.py
==================
อัลกอริทึมเปรียบเทียบแปดตัวของเปเปอร์ EO ต้นฉบับ
(Faramarzi et al. 2020, Knowledge-Based Systems 191:105190, Table 1)

    GA, PSO, GWO, GSA, SSA, CMA-ES, SHADE, LSHADE-SPACMA

ทุกตัวมี interface เดียวกับ pgm_eo.eo จึงใช้กับ run_trial, ตัวนับ NFE-to-VTR
และ cache เดิมของสายนี้ได้ทันที

    fn(func, lb, ub, D, *, N, max_FEs, VTR, seed, **kw)
        -> (nfe_to_vtr | None, best_value, {'best_x': [...], 'fes': int})

lb, ub เป็นสเกลาร์หรือเวกเตอร์ก็ได้ (ปัญหาวิศวกรรมใช้เวกเตอร์)

ที่มาของแต่ละตัวและสิ่งที่ต้องเขียน disclose
------------------------------------------
ค่าพารามิเตอร์ทั้งหมดมาจาก Table 1 ของเปเปอร์ EO ส่วนที่เปเปอร์ EO ไม่ได้ระบุ
เลือกตามโค้ดต้นฉบับของผู้คิดค้นแต่ละอัลกอริทึม และเขียนไว้ใน docstring ของ
แต่ละฟังก์ชันว่าเลือกอะไร เพราะอะไร

  LSHADE-SPACMA  แปลบรรทัดต่อบรรทัดจาก LSHADE_SPACMA.m ของผู้เขียน (Mohamed
                 et al. 2017) ที่อยู่ใน CEC2017-BoundContrained-master.zip
                 ไฟล์ Codes-of-Top-Methods-and-results.zip / LSHADE_SPACMA_1.0
  GSA            ตาม GSA ของ Rashedi et al. (2009): Gfield, massCalculation,
                 move, Gconstant; การจัดการขอบเขตใช้การหนีบที่ขอบตามสำเนา
                 GSA_orig.m ที่ตรวจได้ (ทางเลือกสุ่มใหม่ถูก comment ไว้)
  SSA            ตามโค้ดของผู้เขียน: ครึ่งแรกของประชากรเป็นผู้นำ, เกณฑ์ c3 < 0.5
                 (ยืนยันโดย Castelli et al., arXiv:2106.01900)
  GWO            ตาม GWO.m ของ Mirjalili et al. (2014)
  CMA-ES         ตาม purecmaes.m ของ Hansen; สูตรเดียวกับส่วน CMA-ES ใน
                 LSHADE_SPACMA.m
  SHADE          Tanabe & Fukunaga (2013) ด้วย pbest และ archive rate จาก Table 1
  PSO, GA        Table 1 ระบุครบเกือบทั้งหมด ส่วนที่ไม่ระบุดู docstring

VTR และ maximum number of function evaluations ถูกบังคับโดย _Eval ตัวเดียว
ทุกอัลกอริทึมจึงนับ NFE แบบเดียวกัน: นับทีละการประเมิน หยุดทันทีที่ค่า <= VTR

VERSION: 1.0
"""

import numpy as np

VERSION = "1.0"


# ==============================================================================
#  การนับ function evaluation (ใช้ร่วมกันทุกอัลกอริทึม)
# ==============================================================================
class _Done(Exception):
    pass


class _Eval:
    """ประเมินทีละจุด นับ FEs เก็บค่าดีที่สุด หยุดเมื่อถึง VTR หรือหมดจำนวนครั้ง"""

    __slots__ = ('func', 'max_FEs', 'VTR', 'fes', 'best', 'best_x', 'hit')

    def __init__(self, func, max_FEs, VTR):
        self.func = func
        self.max_FEs = int(max_FEs)
        self.VTR = VTR
        self.fes = 0
        self.best = np.inf
        self.best_x = None
        self.hit = None

    def __call__(self, x):
        if self.fes >= self.max_FEs:
            raise _Done
        f = float(self.func(x))
        if not np.isfinite(f):
            f = np.inf
        self.fes += 1
        if f < self.best:
            self.best = f
            self.best_x = np.array(x, dtype=float, copy=True)
        if f <= self.VTR:
            self.hit = self.fes
            raise _Done
        return f

    def many(self, X):
        out = np.empty(len(X))
        for i in range(len(X)):
            out[i] = self(X[i])
        return out


def _bounds(lb, ub, D):
    lb = np.broadcast_to(np.asarray(lb, dtype=float), (D,)).copy()
    ub = np.broadcast_to(np.asarray(ub, dtype=float), (D,)).copy()
    return lb, ub


def _finish(ev):
    return ev.hit, float(ev.best), dict(
        best_x=(None if ev.best_x is None else ev.best_x.tolist()), fes=ev.fes)


def _run(core, func, lb, ub, D, N, max_FEs, VTR, seed, **kw):
    ev = _Eval(func, max_FEs, VTR)
    rng = np.random.default_rng(seed)
    lb, ub = _bounds(lb, ub, D)
    try:
        core(ev, rng, lb, ub, D, N, max_FEs, **kw)
    except _Done:
        pass
    return _finish(ev)


# ==============================================================================
#  GA
# ==============================================================================
def _ga_core(ev, rng, lb, ub, D, N, max_FEs, pc=0.8, alpha_lo=-0.5,
             alpha_hi=1.5, pm=0.05, sigma_frac=0.1):
    span = ub - lb
    X = lb + span * rng.random((N, D))
    fit = ev.many(X)
    sigma = sigma_frac * span
    while True:
        # roulette wheel (proportionate) บนค่าที่แปลงสำหรับการหาค่าต่ำสุด
        worst = fit.max()
        w = worst - fit
        tot = w.sum()
        prob = (w / tot) if tot > 0 else np.full(N, 1.0 / N)
        cum = np.cumsum(prob)
        cum[-1] = 1.0

        def pick():
            return int(np.searchsorted(cum, rng.random(), side='right'))

        kids = np.empty((N, D))
        for k in range(0, N, 2):
            p1, p2 = X[pick()], X[pick()]
            if rng.random() < pc:
                a = rng.uniform(alpha_lo, alpha_hi)      # whole arithmetic: alpha ตัวเดียวทั้งเวกเตอร์
                c1 = a * p1 + (1.0 - a) * p2
                c2 = a * p2 + (1.0 - a) * p1
            else:
                c1, c2 = p1.copy(), p2.copy()
            kids[k] = c1
            if k + 1 < N:
                kids[k + 1] = c2
        mut = rng.random((N, D)) < pm                     # Gaussian mutation ต่อยีน
        kids = kids + mut * rng.normal(0.0, 1.0, (N, D)) * sigma
        np.clip(kids, lb, ub, out=kids)

        best_i = int(np.argmin(fit))
        elite_x, elite_f = X[best_i].copy(), fit[best_i]
        kfit = ev.many(kids)
        # generational replacement + elitism หนึ่งตัว
        w_i = int(np.argmax(kfit))
        if elite_f < kfit[w_i]:
            kids[w_i], kfit[w_i] = elite_x, elite_f
        X, fit = kids, kfit


def ga(func, lb, ub, D, *, N=50, max_FEs=150_000, VTR=1e-8, seed=0, **kw):
    """
    Real-coded GA ตาม Table 1: roulette wheel (proportionate), whole arithmetic
    crossover ความน่าจะเป็น 0.8 alpha ใน [-0.5, 1.5], Gaussian mutation 0.05

    ส่วนที่ Table 1 ไม่ระบุ (เลือกไว้แบบนี้):
      - alpha ตัวเดียวต่อคู่ (นิยามของ whole arithmetic)
      - mutation ต่อยีนด้วยความน่าจะเป็น 0.05, sigma = 0.1 x ความกว้างขอบเขต
      - roulette บน (ค่าแย่สุด - ค่า) เพื่อแปลงการหาค่าต่ำสุดเป็นสัดส่วน
      - generational replacement เก็บตัวที่ดีที่สุดไว้หนึ่งตัว
    """
    return _run(_ga_core, func, lb, ub, D, N, max_FEs, VTR, seed)


# ==============================================================================
#  PSO
# ==============================================================================
def _pso_core(ev, rng, lb, ub, D, N, max_FEs, c1=2.0, c2=2.0, w_max=0.9,
              w_min=0.1, vfrac=0.1):
    span = ub - lb
    vmax = vfrac * span
    X = lb + span * rng.random((N, D))
    V = np.zeros((N, D))
    fit = ev.many(X)
    P, Pf = X.copy(), fit.copy()
    g = int(np.argmin(Pf))
    G, Gf = P[g].copy(), Pf[g]
    T = max(1, max_FEs // N)
    it = 0
    while True:
        it += 1
        w = max(w_min, w_max - (w_max - w_min) * it / T)
        r1 = rng.random((N, D))
        r2 = rng.random((N, D))
        V = w * V + c1 * r1 * (P - X) + c2 * r2 * (G - X)
        np.clip(V, -vmax, vmax, out=V)
        X = X + V
        np.clip(X, lb, ub, out=X)
        for i in range(N):
            f = ev(X[i])
            if f < Pf[i]:
                Pf[i] = f
                P[i] = X[i]
                if f < Gf:
                    Gf = f
                    G = X[i].copy()


def pso(func, lb, ub, D, *, N=50, max_FEs=150_000, VTR=1e-8, seed=0, **kw):
    """
    PSO ตาม Table 1: fully connected (gbest), c1 = c2 = 2, inertia ลดเชิงเส้น
    0.9 -> 0.1, จำกัดความเร็ว 10% ของช่วง
    ส่วนที่ไม่ระบุ: ความเร็วเริ่มต้นศูนย์, สุ่ม r1 r2 แยกทุกมิติ, หนีบตำแหน่งที่ขอบ,
    จำนวนรอบที่ใช้ลด inertia = maximum number of function evaluations / N
    """
    return _run(_pso_core, func, lb, ub, D, N, max_FEs, VTR, seed)


# ==============================================================================
#  GWO  (ตาม GWO.m)
# ==============================================================================
def _gwo_core(ev, rng, lb, ub, D, N, max_FEs):
    X = lb + (ub - lb) * rng.random((N, D))
    Apos, Bpos, Dpos = np.zeros(D), np.zeros(D), np.zeros(D)
    As, Bs, Ds = np.inf, np.inf, np.inf
    T = max(1, max_FEs // N)
    l = 0
    while True:
        np.clip(X, lb, ub, out=X)
        for i in range(N):
            f = ev(X[i])
            if f < As:
                As, Apos = f, X[i].copy()
            if As < f < Bs:
                Bs, Bpos = f, X[i].copy()
            if f > As and f > Bs and f < Ds:
                Ds, Dpos = f, X[i].copy()
        a = 2.0 - l * (2.0 / T)
        A1 = 2 * a * rng.random((N, D)) - a
        C1 = 2 * rng.random((N, D))
        A2 = 2 * a * rng.random((N, D)) - a
        C2 = 2 * rng.random((N, D))
        A3 = 2 * a * rng.random((N, D)) - a
        C3 = 2 * rng.random((N, D))
        X1 = Apos - A1 * np.abs(C1 * Apos - X)
        X2 = Bpos - A2 * np.abs(C2 * Bpos - X)
        X3 = Dpos - A3 * np.abs(C3 * Dpos - X)
        X = (X1 + X2 + X3) / 3.0
        l += 1


def gwo(func, lb, ub, D, *, N=50, max_FEs=150_000, VTR=1e-8, seed=0, **kw):
    """
    GWO ตาม GWO.m (Mirjalili et al. 2014): a ลดเชิงเส้น 2 -> 0 ตาม Table 1
    ลำดับเหมือนโค้ดต้นฉบับ: หนีบขอบ, ประเมิน, อัปเดต alpha/beta/delta
    แบบ cascade, แล้วจึงย้ายทุกตัว
    """
    return _run(_gwo_core, func, lb, ub, D, N, max_FEs, VTR, seed)


# ==============================================================================
#  GSA  (Rashedi et al. 2009)
# ==============================================================================
def _gsa_core(ev, rng, lb, ub, D, N, max_FEs, G0=100.0, alpha=20.0,
              Rnorm=2, Rpower=1, final_per=2.0):
    X = lb + (ub - lb) * rng.random((N, D))
    V = np.zeros((N, D))
    T = max(1, max_FEs // N)
    eps = np.finfo(float).eps
    it = 0
    while True:
        it += 1
        np.clip(X, lb, ub, out=X)                      # space_bound
        fit = ev.many(X)
        best, worst = fit.min(), fit.max()             # massCalculation (min)
        if best == worst:
            M = np.ones(N)
        else:
            M = (fit - worst) / (best - worst)
        M = M / M.sum()
        G = G0 * np.exp(-alpha * it / T)               # Gconstant
        kbest = final_per + (1 - it / T) * (100 - final_per)
        kbest = int(round(N * kbest / 100))            # Gfield, elitist
        kbest = max(1, min(N, kbest))
        ds = np.argsort(-M, kind='stable')[:kbest]
        E = np.zeros((N, D))
        for i in range(N):
            js = ds[ds != i]
            if js.size == 0:
                continue
            diff = X[js] - X[i]
            R = np.linalg.norm(diff, ord=Rnorm, axis=1)
            E[i] = np.sum(rng.random((js.size, D)) * M[js, None]
                          * diff / (R[:, None] ** Rpower + eps), axis=0)
        a = E * G
        V = rng.random((N, D)) * V + a                 # move
        X = X + V


def gsa(func, lb, ub, D, *, N=50, max_FEs=150_000, VTR=1e-8, seed=0, **kw):
    """
    GSA ตาม Table 1: alpha = 20, G0 = 100, Rnorm = 2, Rpower = 1
    ตามโค้ดของ Rashedi: kbest ลดเชิงเส้นจาก N ถึง 2% ของ N, สุ่มน้ำหนักแยก
    ทุกมิติในผลรวมแรง, V = rand * V + a
    การจัดการขอบเขต: หนีบที่ขอบ (ตามสำเนา GSA_orig.m ที่ตรวจได้)
    """
    return _run(_gsa_core, func, lb, ub, D, N, max_FEs, VTR, seed)


# ==============================================================================
#  SSA  (Salp Swarm Algorithm, Mirjalili et al. 2017)
# ==============================================================================
def _ssa_core(ev, rng, lb, ub, D, N, max_FEs, leader_p=0.5):
    X = lb + (ub - lb) * rng.random((N, D))
    fit = ev.many(X)
    b = int(np.argmin(fit))
    F, Ff = X[b].copy(), fit[b]
    T = max(1, max_FEs // N)
    l = 2
    while True:
        c1 = 2 * np.exp(-(4 * l / T) ** 2)
        for i in range(N):                              # i เป็น 0-based
            if i + 1 <= N / 2:                          # ผู้นำ: ครึ่งแรกตามโค้ดต้นฉบับ
                c2 = rng.random(D)
                c3 = rng.random(D)
                step = c1 * ((ub - lb) * c2 + lb)
                X[i] = np.where(c3 < leader_p, F + step, F - step)
            else:                                       # ผู้ตาม
                X[i] = (X[i] + X[i - 1]) / 2.0
        np.clip(X, lb, ub, out=X)
        for i in range(N):
            f = ev(X[i])
            if f < Ff:
                Ff, F = f, X[i].copy()
        l += 1


def ssa(func, lb, ub, D, *, N=50, max_FEs=150_000, VTR=1e-8, seed=0, **kw):
    """
    SSA ตามโค้ดของผู้เขียน: ความน่าจะเป็นการอัปเดตผู้นำ 0.5 (Table 1),
    ครึ่งแรกของประชากรเป็นผู้นำ, c1 = 2 exp(-(4l/L)^2), ผู้นำ = F ± c1((ub-lb)c2+lb)
    """
    return _run(_ssa_core, func, lb, ub, D, N, max_FEs, VTR, seed)


# ==============================================================================
#  CMA-ES  (purecmaes.m ของ Hansen)
# ==============================================================================
def _cmaes_core(ev, rng, lb, ub, D, N, max_FEs, sigma0=0.3, lam=None):
    n = D
    span = ub - lb
    lam = int(lam or (4 + int(np.floor(3 * np.log(n)))))
    mu_f = lam / 2.0
    w = np.log(mu_f + 0.5) - np.log(np.arange(1, int(np.floor(mu_f)) + 1))
    mu = int(np.floor(mu_f))
    w = w / w.sum()
    mueff = w.sum() ** 2 / (w ** 2).sum()
    cc = (4 + mueff / n) / (n + 4 + 2 * mueff / n)
    cs = (mueff + 2) / (n + mueff + 5)
    c1 = 2 / ((n + 1.3) ** 2 + mueff)
    cmu = min(1 - c1, 2 * (mueff - 2 + 1 / mueff) / ((n + 2) ** 2 + mueff))
    damps = 1 + 2 * max(0.0, np.sqrt((mueff - 1) / (n + 1)) - 1) + cs
    chiN = n ** 0.5 * (1 - 1 / (4 * n) + 1 / (21 * n ** 2))
    # ทำงานในพิกัดที่ปรับสเกลเป็น [0, 1] ต่อมิติ จึงรองรับขอบเขตที่ต่างกันต่อมิติ
    xmean = rng.random(n)
    sigma = sigma0
    pc = np.zeros(n)
    ps = np.zeros(n)
    B = np.eye(n)
    Dd = np.ones(n)
    C = np.eye(n)
    invsqrtC = np.eye(n)
    eigeneval = 0
    counteval = 0
    while True:
        arz = rng.standard_normal((lam, n))
        Y = xmean + sigma * (arz * Dd) @ B.T
        np.clip(Y, 0.0, 1.0, out=Y)                     # repair ที่ขอบ
        fit = np.empty(lam)
        for k in range(lam):
            fit[k] = ev(lb + span * Y[k])
        counteval += lam
        idx = np.argsort(fit, kind='stable')
        xold = xmean
        xmean = w @ Y[idx[:mu]]
        ps = (1 - cs) * ps + np.sqrt(cs * (2 - cs) * mueff) * (invsqrtC @ (xmean - xold)) / sigma
        hsig = ((ps @ ps) / (1 - (1 - cs) ** (2 * counteval / lam)) / n) < 2 + 4 / (n + 1)
        pc = (1 - cc) * pc + hsig * np.sqrt(cc * (2 - cc) * mueff) * (xmean - xold) / sigma
        artmp = (Y[idx[:mu]] - xold) / sigma
        C = ((1 - c1 - cmu) * C
             + c1 * (np.outer(pc, pc) + (1 - hsig) * cc * (2 - cc) * C)
             + cmu * (artmp.T * w) @ artmp)
        sigma = sigma * np.exp((cs / damps) * (np.linalg.norm(ps) / chiN - 1))
        if counteval - eigeneval > lam / (c1 + cmu) / n / 10:
            eigeneval = counteval
            C = np.triu(C) + np.triu(C, 1).T
            if not np.all(np.isfinite(C)):
                C = np.eye(n)
            vals, B = np.linalg.eigh(C)
            Dd = np.sqrt(np.maximum(vals, 1e-300))
            invsqrtC = (B / Dd) @ B.T
        if not np.isfinite(sigma) or sigma <= 0:
            sigma = sigma0


def cmaes(func, lb, ub, D, *, N=50, max_FEs=150_000, VTR=1e-8, seed=0, **kw):
    """
    CMA-ES ตาม purecmaes.m ของ Hansen (Table 1 ของเปเปอร์ EO ไม่ระบุพารามิเตอร์)
      lambda = 4 + floor(3 ln D) ค่าเริ่มต้นของ Hansen ไม่ใช้ N
      ทำงานในพิกัด [0, 1] ต่อมิติ, จุดเริ่มต้นสุ่มในขอบเขต, sigma0 = 0.3
      (เท่ากับ 0.3 ของความกว้างแต่ละมิติ)
      จุดที่ออกนอกขอบถูกหนีบก่อนประเมิน และใช้จุดที่หนีบแล้วในการอัปเดต
      ไม่มี restart
    """
    return _run(_cmaes_core, func, lb, ub, D, N, max_FEs, VTR, seed)


# ==============================================================================
#  ส่วนที่ใช้ร่วมกันของตระกูล SHADE (แปลจาก gnR1R2.m, boundConstraint.m,
#  updateArchive.m ใน LSHADE_SPACMA_1.0)
# ==============================================================================
def _gn_r1r2(rng, NP1, NP2):
    r0 = np.arange(NP1)
    r1 = rng.integers(0, NP1, NP1)
    for _ in range(1000):
        pos = r1 == r0
        if not pos.any():
            break
        r1[pos] = rng.integers(0, NP1, pos.sum())
    r2 = rng.integers(0, NP2, NP1)
    for _ in range(1000):
        pos = (r2 == r1) | (r2 == r0)
        if not pos.any():
            break
        r2[pos] = rng.integers(0, NP2, pos.sum())
    return r1, r2


def _bound_constraint(vi, pop, lb, ub):
    lo = vi < lb
    vi[lo] = ((pop + lb) / 2.0)[lo]
    hi = vi > ub
    vi[hi] = ((pop + ub) / 2.0)[hi]
    return vi


def _update_archive(rng, arc, arc_f, arc_np, add, add_f):
    if arc_np <= 0:
        return arc, arc_f
    allp = np.vstack([arc, add]) if len(arc) else add.copy()
    allf = np.concatenate([arc_f, add_f]) if len(arc_f) else add_f.copy()
    if len(allp):
        _, ix = np.unique(allp, axis=0, return_index=True)
        if len(ix) < len(allp):
            allp, allf = allp[ix], allf[ix]
    if len(allp) <= arc_np:
        return allp, allf
    keep = rng.permutation(len(allp))[:int(arc_np)]
    return allp[keep], allf[keep]


# ==============================================================================
#  SHADE  (Tanabe & Fukunaga 2013)
# ==============================================================================
def _shade_core(ev, rng, lb, ub, D, N, max_FEs, p_best_rate=0.1, arc_rate=2.0,
                memory_size=None):
    H = int(memory_size or N)
    NP = N
    pop = lb + (ub - lb) * rng.random((NP, D))
    fit = ev.many(pop)
    m_sf = np.full(H, 0.5)
    m_cr = np.full(H, 0.5)
    k = 0
    arc_np = int(round(arc_rate * NP))
    arc = np.zeros((0, D))
    arc_f = np.zeros(0)
    pNP = max(int(round(p_best_rate * NP)), 2)
    while True:
        order = np.argsort(fit, kind='stable')
        ri = rng.integers(0, H, NP)
        cr = np.clip(rng.normal(m_cr[ri], 0.1), 0.0, 1.0)
        sf = m_sf[ri] + 0.1 * np.tan(np.pi * (rng.random(NP) - 0.5))
        bad = sf <= 0
        while bad.any():
            sf[bad] = m_sf[ri[bad]] + 0.1 * np.tan(np.pi * (rng.random(bad.sum()) - 0.5))
            bad = sf <= 0
        sf = np.minimum(sf, 1.0)
        popAll = np.vstack([pop, arc]) if len(arc) else pop
        r1, r2 = _gn_r1r2(rng, NP, len(popAll))
        pb = order[rng.integers(0, pNP, NP)]
        vi = pop + sf[:, None] * (pop[pb] - pop + pop[r1] - popAll[r2])
        vi = _bound_constraint(vi, pop, lb, ub)
        mask = rng.random((NP, D)) > cr[:, None]
        mask[np.arange(NP), rng.integers(0, D, NP)] = False
        ui = np.where(mask, pop, vi)
        cf = ev.many(ui)
        better = cf < fit
        if better.any():
            arc, arc_f = _update_archive(rng, arc, arc_f, arc_np, pop[better], fit[better])
            dif = np.abs(fit[better] - cf[better])
            wts = dif / dif.sum()
            gF, gCR = sf[better], cr[better]
            m_sf[k] = (wts @ gF ** 2) / (wts @ gF)
            m_cr[k] = wts @ gCR                           # SHADE: weighted arithmetic mean
            k = (k + 1) % H
        repl = cf <= fit                                  # SHADE แทนที่เมื่อไม่แย่ลง
        pop[repl] = ui[repl]
        fit[repl] = cf[repl]


def shade(func, lb, ub, D, *, N=50, max_FEs=150_000, VTR=1e-8, seed=0, **kw):
    """
    SHADE (Tanabe & Fukunaga 2013) ตาม Table 1: pbest = 0.1, archive rate = 2
    current-to-pbest/1/bin พร้อม archive, memory ขนาด H = N (ค่าของ SHADE ต้นฉบับ)
    F ~ Cauchy(M_F, 0.1), CR ~ N(M_CR, 0.1), M_F = weighted Lehmer mean,
    M_CR = weighted arithmetic mean, ขอบเขตใช้ค่ากลางระหว่างพ่อแม่กับขอบ
    pbest ใช้อัตราคงที่ 0.1 ตาม Table 1 แทนการสุ่ม p ในช่วง [2/N, 0.2]
    """
    return _run(_shade_core, func, lb, ub, D, N, max_FEs, VTR, seed)


# ==============================================================================
#  LSHADE-SPACMA  (แปลจาก LSHADE_SPACMA.m ของผู้เขียน)
# ==============================================================================
def _lshade_spacma_core(ev, rng, lb, ub, D, N, max_FEs, L_Rate=0.80,
                        p_best_rate=0.11, arc_rate=1.4, memory_size=5,
                        np_factor=18, min_pop_size=4.0,
                        first_class_percentage=0.5):
    n = D
    max_nfes = max_FEs
    pop_size = int(round(np_factor * n))
    max_pop_size = pop_size

    popold = lb + rng.random((pop_size, n)) * (ub - lb)
    pop = popold.copy()
    fitness = ev.many(pop)
    nfes = pop_size

    memory_sf = 0.5 * np.ones(memory_size)
    memory_cr = 0.5 * np.ones(memory_size)
    memory_pos = 0

    arc_np = int(np.floor(arc_rate * pop_size))
    arc = np.zeros((0, n))
    arc_f = np.zeros(0)

    mem_1st = first_class_percentage * np.ones(memory_size)

    # CMA-ES ตามโค้ดต้นฉบับ (sigma = 0.5, xmean = rand(D,1) ในพิกัดจริง)
    sigma = 0.5
    xmean = rng.random(n)
    mu_f = pop_size / 2.0
    weights = np.log(mu_f + 0.5) - np.log(np.arange(1, int(np.floor(mu_f)) + 1))
    mu = int(np.floor(mu_f))
    weights = weights / weights.sum()
    mueff = weights.sum() ** 2 / (weights ** 2).sum()
    cc = (4 + mueff / n) / (n + 4 + 2 * mueff / n)
    cs = (mueff + 2) / (n + mueff + 5)
    c1 = 2 / ((n + 1.3) ** 2 + mueff)
    cmu = min(1 - c1, 2 * (mueff - 2 + 1 / mueff) / ((n + 2) ** 2 + mueff))
    damps = 1 + 2 * max(0.0, np.sqrt((mueff - 1) / (n + 1)) - 1) + cs
    pc = np.zeros(n)
    ps = np.zeros(n)
    B = np.eye(n)
    Dd = np.ones(n)
    C = B @ np.diag(Dd ** 2) @ B.T
    invsqrtC = B @ np.diag(1.0 / Dd) @ B.T
    eigeneval = 0
    chiN = n ** 0.5 * (1 - 1 / (4 * n) + 1 / (21 * n ** 2))

    hybrid = True
    while nfes < max_nfes:
        pop = popold.copy()
        sorted_index = np.argsort(fitness, kind='stable')

        mem_rand_index = rng.integers(0, memory_size, pop_size)
        mu_sf = memory_sf[mem_rand_index]
        mu_cr = memory_cr[mem_rand_index]
        mem_rand_ratio = rng.random(pop_size)

        cr = rng.normal(mu_cr, 0.1)
        cr[mu_cr == -1] = 0.0
        cr = np.clip(cr, 0.0, 1.0)

        if nfes <= max_nfes / 2:                          # semi-parameter adaptation
            sf = 0.45 + 0.1 * rng.random(pop_size)
        else:
            sf = mu_sf + 0.1 * np.tan(np.pi * (rng.random(pop_size) - 0.5))
            bad = sf <= 0
            while bad.any():
                sf[bad] = mu_sf[bad] + 0.1 * np.tan(np.pi * (rng.random(bad.sum()) - 0.5))
                bad = sf <= 0
        sf = np.minimum(sf, 1.0)

        cls1 = mem_1st[mem_rand_index] >= mem_rand_ratio
        if not hybrid:
            cls1[:] = True

        popAll = np.vstack([pop, arc]) if len(arc) else pop
        r1, r2 = _gn_r1r2(rng, pop_size, len(popAll))
        pNP = max(int(round(p_best_rate * pop_size)), 2)
        randindex = np.maximum(1, np.ceil(rng.random(pop_size) * pNP).astype(int))
        pbest = pop[sorted_index[randindex - 1]]

        vi = np.empty((pop_size, n))
        if cls1.any():
            c = cls1
            vi[c] = pop[c] + sf[c, None] * (pbest[c] - pop[c] + pop[r1[c]] - popAll[r2[c]])
        if (~cls1).any():
            k2 = int((~cls1).sum())
            z = rng.standard_normal((k2, n))
            vi[~cls1] = xmean + sigma * (z * Dd) @ B.T
        if not np.all(np.isfinite(vi)):
            hybrid = False
            continue

        vi = _bound_constraint(vi, pop, lb, ub)
        mask = rng.random((pop_size, n)) > cr[:, None]
        mask[np.arange(pop_size), rng.integers(0, n, pop_size)] = False
        ui = np.where(mask, pop, vi)

        children = ev.many(ui)
        nfes += pop_size

        dif = np.abs(fitness - children)
        better = fitness > children
        goodCR = cr[better]
        goodF = sf[better]
        dif_val = dif[better]
        dif_c1 = dif[better & cls1]
        dif_c2 = dif[better & ~cls1]

        arc, arc_f = _update_archive(rng, arc, arc_f, arc_np, popold[better], fitness[better])

        fitness = np.where(better, children, fitness)
        popold = pop.copy()
        popold[better] = ui[better]

        if goodCR.size > 0:
            dv = dif_val / dif_val.sum()
            memory_sf[memory_pos] = (dv @ goodF ** 2) / (dv @ goodF)
            if goodCR.max() == 0 or memory_cr[memory_pos] == -1:
                memory_cr[memory_pos] = -1
            else:
                memory_cr[memory_pos] = (dv @ goodCR ** 2) / (dv @ goodCR)
            if hybrid:
                s1, s2 = dif_c1.sum(), dif_c2.sum()
                v = mem_1st[memory_pos] * L_Rate + (1 - L_Rate) * (s1 / (s1 + s2))
                mem_1st[memory_pos] = min(max(v, 0.2), 0.8)
            memory_pos = (memory_pos + 1) % memory_size

        # linear population size reduction
        plan = int(round(((min_pop_size - max_pop_size) / max_nfes) * nfes + max_pop_size))
        if pop_size > plan:
            red = pop_size - plan
            if pop_size - red < min_pop_size:
                red = int(pop_size - min_pop_size)
            for _ in range(red):
                worst = int(np.argsort(fitness, kind='stable')[-1])
                popold = np.delete(popold, worst, axis=0)
                pop = np.delete(pop, worst, axis=0)
                fitness = np.delete(fitness, worst)
            pop_size -= red
            arc_np = int(round(arc_rate * pop_size))
            if len(arc) > arc_np:
                keep = rng.permutation(len(arc))[:arc_np]
                arc, arc_f = arc[keep], arc_f[keep]
            mu_f = pop_size / 2.0
            weights = np.log(mu_f + 0.5) - np.log(np.arange(1, int(np.floor(mu_f)) + 1))
            mu = int(np.floor(mu_f))
            weights = weights / weights.sum()
            mueff = weights.sum() ** 2 / (weights ** 2).sum()

        if hybrid:
            popindex = np.argsort(fitness, kind='stable')
            xold = xmean
            xmean = weights @ popold[popindex[:mu]]
            ps = (1 - cs) * ps + np.sqrt(cs * (2 - cs) * mueff) * (invsqrtC @ (xmean - xold)) / sigma
            hsig = ((ps @ ps) / (1 - (1 - cs) ** (2 * nfes / pop_size)) / n) < 2 + 4 / (n + 1)
            pc = (1 - cc) * pc + hsig * np.sqrt(cc * (2 - cc) * mueff) * (xmean - xold) / sigma
            artmp = (popold[popindex[:mu]] - xold) / sigma
            C = ((1 - c1 - cmu) * C
                 + c1 * (np.outer(pc, pc) + (1 - hsig) * cc * (2 - cc) * C)
                 + cmu * (artmp.T * weights) @ artmp)
            sigma = sigma * np.exp((cs / damps) * (np.linalg.norm(ps) / chiN - 1))
            if nfes - eigeneval > pop_size / (c1 + cmu) / n / 10:
                eigeneval = nfes
                C = np.triu(C) + np.triu(C, 1).T
                if not np.all(np.isfinite(C)):
                    hybrid = False
                    continue
                vals, B = np.linalg.eigh(C)
                if np.any(vals < 0):
                    # MATLAB ได้ D เป็นจำนวนเชิงซ้อน แล้วปิด hybridization รอบถัดไป
                    hybrid = False
                    continue
                Dd = np.sqrt(vals)
                invsqrtC = B @ np.diag(1.0 / Dd) @ B.T
    # ครบ maximum number of function evaluations
    raise _Done


def lshade_spacma(func, lb, ub, D, *, N=50, max_FEs=150_000, VTR=1e-8, seed=0, **kw):
    """
    LSHADE-SPACMA แปลจาก LSHADE_SPACMA.m (Mohamed et al. 2017) ทุกขั้นตอน
    ค่าตาม Table 1 ของเปเปอร์ EO ซึ่งตรงกับโค้ดของผู้เขียน:
      L_Rate (c) = 0.8, threshold = max_nfes/2, NP = 18D, H = 5,
      pbest = 0.11, archive rate = 1.4, Fcp เริ่มต้น 0.5
    ประชากรลดเชิงเส้นจาก 18D ถึง 4 ตาม maximum number of function evaluations
    ของโปรโตคอลนี้ ไม่ใช้ N
    ความต่างจาก MATLAB: เมื่อ C มีค่าลักษณะเฉพาะติดลบ MATLAB ได้ค่าเชิงซ้อนและปิด
    hybridization ในรอบถัดไป ไฟล์นี้ปิดทันที ผลเหมือนกันยกเว้นลำดับเลขสุ่ม
    """
    return _run(_lshade_spacma_core, func, lb, ub, D, N, max_FEs, VTR, seed)


# ==============================================================================
#  REGISTRY
# ==============================================================================
COMPARATORS = {
    'GA':            dict(fn=ga,            pop='N', note='Table 1: roulette, whole arithmetic 0.8, Gaussian 0.05'),
    'PSO':           dict(fn=pso,           pop='N', note='Table 1: gbest, c1=c2=2, w 0.9->0.1, vmax 10%'),
    'GWO':           dict(fn=gwo,           pop='N', note='Table 1: a 2->0'),
    'GSA':           dict(fn=gsa,           pop='N', note='Table 1: alpha=20, G0=100, Rnorm=2, Rpower=1'),
    'SSA':           dict(fn=ssa,           pop='N', note='Table 1: leader probability 0.5'),
    'CMA-ES':        dict(fn=cmaes,         pop='4+floor(3 ln D)', note='Hansen defaults, sigma0 = 0.3 of range'),
    'SHADE':         dict(fn=shade,         pop='N', note='Table 1: pbest=0.1, arc rate=2; H=N'),
    'LSHADE-SPACMA': dict(fn=lshade_spacma, pop='18D -> 4', note='Table 1 = authors code: c=0.8, thr=max/2, H=5, pbest=0.11, arc=1.4, Fcp=0.5'),
}


if __name__ == '__main__':
    import time
    print(f"pgm_comparators {VERSION}  smoke test (ไม่ใช่ผลการทดลอง)")
    sphere = lambda x: float(np.sum(x * x))
    for D in (10, 30):
        print(f"\n  Sphere D={D}  [-100,100]  MaxFEs=60000  VTR=1e-8")
        for name, spec in COMPARATORS.items():
            t0 = time.perf_counter()
            nfe, fb, ex = spec['fn'](sphere, -100.0, 100.0, D, N=50, max_FEs=60000,
                                    VTR=1e-8, seed=1)
            print(f"    {name:<14s} NFE-to-VTR={str(nfe):>7s}  best={fb:.3e}  "
                  f"fes={ex['fes']:>6d}  ({time.perf_counter()-t0:.1f}s)")
