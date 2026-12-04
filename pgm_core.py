# -*- coding: utf-8 -*-
"""
pgm_core.py
===========
Shared core for the potential-guided metaheuristic line (PEO / PWOA).

หน้าที่ของไฟล์นี้
  - benchmark suite พร้อม dimension list ต่อฟังก์ชัน
  - Bandit (epsilon-greedy decay + constant-step-size update)
  - Guidance registry: ประกาศ "จุดที่ guide ได้" เป็น spec แล้วให้ทุกอัลกอริทึม
    เสียบเข้า Bandit ตัวเดียวกัน ablation driver ตัวเดียวกัน
  - run_trial / aggregate ที่ยึด NFE-to-VTR เป็นตัวชี้วัดหลัก
  - seed table, JSON I/O, Spyder-friendly CLI

หลักการสำคัญสองข้อ
------------------
1) ตัวชี้วัดหลักคือ NFE-to-VTR ไม่ใช่ final fitness
   final fitness เก็บไว้เพื่อวินิจฉัยเท่านั้น เพราะเมื่อทุก variant ถึง VTR
   ค่า final fitness จะกระจุกอยู่ใต้ threshold แบบสุ่มและแยกความต่างไม่ได้

2) guidance ปิด = baseline เป๊ะ
   จุด guide แบบ categorical/binary/coefficient ออกแบบด้วยวิธี "แบ่ง bin
   แล้วสุ่มสม่ำเสมอภายใน bin" ถ้า bandit เลือก bin แบบสม่ำเสมอ การกระจายตัว
   จะกลับไปเท่ากับการสุ่มเดิมของ baseline พอดี ทำให้ ablation สะอาด
   (ข้อยกเว้นคือจุดชนิด extension ซึ่งระบุไว้ชัดเจนในแต่ละอัลกอริทึม)

VERSION: 1.0
"""

import os
import json
import time
import argparse
import datetime
import numpy as np

VERSION = "1.0"

# ==============================================================================
#  DEFAULTS (แก้ที่เดียว ใช้ทุก stage)
# ==============================================================================
DEF_N_POP     = 50
DEF_MAX_FES   = 150_000
DEF_VTR       = 1e-8
DEF_N_RUNS    = 50
DEF_DIMS      = (50, 100)

DEF_NS        = 3        # จำนวน bin ของจุดชนิด coefficient
DEF_ALPHA     = 0.30     # learning rate ของ bandit
DEF_EPS_INIT  = 0.40
DEF_EPS_MIN   = 0.01

EPS_SAFE      = 1e-12


# ==============================================================================
#  BENCHMARK SUITE  (F01–F20 ตามเปเปอร์ EVO, Azizi et al. 2023)
# ==============================================================================
# ที่มาของสูตร: คัดมาจาก pevo_exp_suite.py ซึ่งเป็น implementation ที่ใช้จริง
# ในสาย PEVO ไม่ใช่การตีความสูตรใหม่ เพื่อให้ตัวเลขเทียบกับงานก่อนหน้าได้ตรง
# ขอบเขตและ global optimum ตรงกับ Table 2 ของ main_v3.pdf
#
# ค่า opt ไม่ได้เป็นศูนย์ทุกตัว (F04=-1, F05=-49, F18=1) เกณฑ์ VTR จึงต้องวัด
# จาก "ค่าผิดพลาด" f(x) - opt ไม่ใช่จาก f(x) ตรง ๆ ดู objective() ด้านล่าง

def f01_ackley1(x):
    D = x.size
    return float(-20.0 * np.exp(-0.2 * np.sqrt(np.sum(x * x) / D))
                 - np.exp(np.sum(np.cos(2.0 * np.pi * x)) / D) + 20.0 + np.e)


def f02_alpine1(x):
    return float(np.sum(np.abs(x * np.sin(x) + 0.1 * x)))


def f03_chung_reynolds(x):
    return float(np.sum(x * x) ** 2)


def f04_exponential(x):
    return float(-np.exp(-0.5 * np.sum(x * x)))


def f05_inv_cosine_wave(x):
    a = x[:-1]
    b = x[1:]
    q = a * a + b * b + 0.5 * a * b
    return float(-np.sum(np.exp(-q / 8.0) * np.cos(4.0 * np.sqrt(q))))


def f06_pinter(x):
    D = x.size
    i = np.arange(1, D + 1, dtype=float)
    xm = np.roll(x, 1)    # x_{i-1} (cyclic)
    xp = np.roll(x, -1)   # x_{i+1} (cyclic)
    A = xm * np.sin(x) + np.sin(xp)
    B = xm ** 2 - 2.0 * x + 3.0 * xp - np.cos(x) + 1.0
    return float(np.sum(i * x * x)
                 + np.sum(20.0 * i * np.sin(A) ** 2)
                 + np.sum(i * np.log10(1.0 + i * B * B)))


def f07_rastrigin(x):
    return float(np.sum(x * x - 10.0 * np.cos(2.0 * np.pi * x) + 10.0))


def f08_salomon(x):
    r = np.sqrt(np.sum(x * x))
    return float(1.0 - np.cos(2.0 * np.pi * r) + 0.1 * r)


def f09_schwefel12(x):
    c = np.cumsum(x)
    return float(np.sum(c * c))


def f10_schwefel221(x):
    return float(np.max(np.abs(x)))


def f11_griewank(x):
    i = np.arange(1, x.size + 1, dtype=float)
    return float(np.sum(x * x) / 4000.0 - np.prod(np.cos(x / np.sqrt(i))) + 1.0)


def f12_powell_singular2(x):
    # บล็อกละ 4 ตัวแปร ต้องการ D หารด้วย 4 ลงตัว
    D = x.size
    s = 0.0
    for i in range(0, D - 3, 4):
        s += ((x[i] + 10.0 * x[i + 1]) ** 2
              + 5.0 * (x[i + 2] - x[i + 3]) ** 2
              + (x[i + 1] - 2.0 * x[i + 2]) ** 4
              + 10.0 * (x[i] - x[i + 3]) ** 4)
    return float(s)


def f13_schumer_steiglitz(x):
    return float(np.sum(x ** 4))


def f14_schwefel24(x):
    i = np.arange(1, x.size + 1, dtype=float)
    return float(np.sum((x - i) ** 4))


def f15_schwefel225(x):
    # รูปแบบเดียวกับ Rosenbrock ค่าต่ำสุดอยู่ที่ x = (1,1,...,1)
    return float(np.sum((x[1:] - x[:-1] ** 2) ** 2) + (x[0] - 1.0) ** 2)


def f16_sphere(x):
    return float(np.sum(x * x))


def f17_step3(x):
    return float(np.sum(np.floor(np.abs(x))))


def f18_trigonometric2(x):
    d = (x - 0.9) ** 2
    return float(1.0 + np.sum(8.0 * np.sin(7.0 * d) ** 2
                              + 6.0 * np.sin(14.0 * d) ** 2 + d))


def f19_wavy(x):
    k = 10.0
    return float(1.0 - np.mean(np.cos(k * x) * np.exp(-(x * x) / 2.0)))


def f20_xinshe_yang6(x):
    return float((np.sum(np.sin(x) ** 2) - np.exp(-np.sum(x * x)))
                 * np.exp(-np.sum(np.sin(np.sqrt(np.abs(x))) ** 2)))


# dim_group คือมิติที่เปเปอร์ EVO กำหนดให้ฟังก์ชันนั้น (F01–F10 = 50, F11–F20 = 100)
# เก็บไว้เป็นข้อมูลอ้างอิง ส่วนมิติที่รันจริงมาจากโปรไฟล์หรือ --dims
BENCH = {
    'F01_Ackley1':          dict(func=f01_ackley1,         lb=-32.0,      ub=32.0,      opt=0.0,   type='M', dim_group=50),
    'F02_Alpine1':          dict(func=f02_alpine1,         lb=-10.0,      ub=10.0,      opt=0.0,   type='M', dim_group=50),
    'F03_ChungReynolds':    dict(func=f03_chung_reynolds,  lb=-100.0,     ub=100.0,     opt=0.0,   type='U', dim_group=50),
    'F04_Exponential':      dict(func=f04_exponential,     lb=-1.0,       ub=1.0,       opt=-1.0,  type='U', dim_group=50),
    'F05_InvCosWave':       dict(func=f05_inv_cosine_wave, lb=-5.0,       ub=5.0,       opt=None,  type='M', dim_group=50),
    'F06_Pinter':           dict(func=f06_pinter,          lb=-10.0,      ub=10.0,      opt=0.0,   type='M', dim_group=50),
    'F07_Rastrigin':        dict(func=f07_rastrigin,       lb=-5.12,      ub=5.12,      opt=0.0,   type='M', dim_group=50),
    'F08_Salomon':          dict(func=f08_salomon,         lb=-100.0,     ub=100.0,     opt=0.0,   type='M', dim_group=50),
    'F09_Schwefel12':       dict(func=f09_schwefel12,      lb=-100.0,     ub=100.0,     opt=0.0,   type='U', dim_group=50),
    'F10_Schwefel221':      dict(func=f10_schwefel221,     lb=-100.0,     ub=100.0,     opt=0.0,   type='U', dim_group=50),
    'F11_Griewank':         dict(func=f11_griewank,        lb=-600.0,     ub=600.0,     opt=0.0,   type='M', dim_group=100),
    'F12_PowellSingular2':  dict(func=f12_powell_singular2, lb=-4.0,      ub=5.0,       opt=0.0,   type='U', dim_group=100),
    'F13_SchumerSteiglitz': dict(func=f13_schumer_steiglitz, lb=-100.0,   ub=100.0,     opt=0.0,   type='U', dim_group=100),
    'F14_Schwefel24':       dict(func=f14_schwefel24,      lb=-100.0,     ub=100.0,     opt=0.0,   type='U', dim_group=100),
    'F15_Schwefel225':      dict(func=f15_schwefel225,     lb=-100.0,     ub=100.0,     opt=0.0,   type='U', dim_group=100),
    'F16_Sphere':           dict(func=f16_sphere,          lb=-100.0,     ub=100.0,     opt=0.0,   type='U', dim_group=100),
    'F17_Step3':            dict(func=f17_step3,           lb=-100.0,     ub=100.0,     opt=0.0,   type='U', dim_group=100),
    'F18_Trigonometric2':   dict(func=f18_trigonometric2,  lb=-500.0,     ub=500.0,     opt=1.0,   type='M', dim_group=100),
    'F19_Wavy':             dict(func=f19_wavy,            lb=-np.pi,     ub=np.pi,     opt=0.0,   type='M', dim_group=100),
    'F20_XinSheYang6':      dict(func=f20_xinshe_yang6,    lb=-2*np.pi,   ub=2*np.pi,   opt=-1.0,  type='M', dim_group=100),
}

# ---- หมายเหตุเรื่อง global optimum ที่ต่างจากเปเปอร์ EVO -------------------
# เปเปอร์ EVO ระบุว่า global best เป็น 0 ทุกฟังก์ชันยกเว้น F04=-1, F05=-49, F18=1
# แต่เมื่อตรวจกับสูตรจริงพบสองจุดที่ไม่ตรง
#
#   F20 Xin-She Yang 6 : ที่ x = 0 ได้ f = -1 ไม่ใช่ 0 ตามนิยามมาตรฐาน
#                        (Jamil & Yang 2013 #167) จึงตั้ง opt = -1
#   F05 Inverted cosine wave : ค่าต่ำสุดขึ้นกับ D (เปเปอร์ระบุ -49 ที่ D=50
#                        ซึ่งคือ -(D-1)) opt จึงคำนวณจาก D ตอนรัน ดู bench_opt()
#
# ถ้าจะยึดตามเปเปอร์เป๊ะ แก้ค่า opt ตรงนี้ได้ แต่ VTR จะวัดจากฐานที่ผิด
# ทำให้บางฟังก์ชัน "ถึง VTR" ทันทีและบางฟังก์ชันไปไม่ถึงตลอดกาล

# Rosenbrock ถูกตัดออกจากสายนี้ทั้งหมดโดยเจตนา:
# baseline EO ไปไม่ถึง VTR=1e-8 แม้ขยายเป็น 8 เท่า (240,000 FEs)
# เป็นข้อจำกัดของ baseline ไม่ใช่ของ guidance และต้องเขียนอธิบายไว้ในเปเปอร์
# ข้อควรระวัง: F15 Schwefel 2.25 มีรูปแบบเดียวกับ Rosenbrock จึงอาจเจอปัญหาเดียวกัน
# ให้ดูผล stage1 เป็นตัวตัดสิน

# Powell Singular 2 ต้องการ D หารด้วย 4 ลงตัว
DIM_OVERRIDE = {
    'F12_PowellSingular2': (52, 100),
}


def bench_opt(fname, D):
    """global optimum ของฟังก์ชันที่มิติ D (บางตัวขึ้นกับ D)"""
    o = BENCH[fname]['opt']
    if o is None:
        if fname == 'F05_InvCosWave':
            return -float(D - 1)
        raise KeyError(f"{fname}: ไม่ได้กำหนด opt")
    return float(o)


def objective(fname, D):
    """
    คืนฟังก์ชันเป้าหมายที่เลื่อนให้ค่าต่ำสุดเป็น 0 คือ g(x) = f(x) - opt

    จำเป็นเพราะเกณฑ์หยุดคือ g <= VTR ถ้าไม่เลื่อน
      F04 (opt=-1), F05 (opt=-(D-1)), F20 (opt=-1) จะ "ถึง VTR" แทบจะทันที
      F18 (opt=1) จะไปไม่ถึง VTR ตลอดกาล
    การเลื่อนด้วยค่าคงที่ไม่กระทบ EO และ WOA เพราะทั้งคู่ใช้เฉพาะการเปรียบเทียบ
    และ SLi ของ EO เป็นสัดส่วนที่ไม่เปลี่ยนเมื่อเลื่อน
    ค่า best_fitness ที่รายงานออกมาจึงเป็น "ค่าผิดพลาด" ไม่ใช่ f ดิบ
    """
    f = BENCH[fname]['func']
    o = bench_opt(fname, D)
    if o == 0.0:
        return f
    return lambda x: f(x) - o


_FP_CACHE = {}


def bench_fingerprint(fname):
    """
    ลายนิ้วมือเชิงพฤติกรรมของฟังก์ชัน จากค่าที่คำนวณได้ ณ จุดตรวจคงที่ บวกขอบเขต
    ใช้ประกอบ key ของ cache เพื่อไม่ให้ผลเก่าถูกนำกลับมาใช้เมื่อสูตรหรือขอบเขตเปลี่ยน
    """
    if fname in _FP_CACHE:
        return _FP_CACHE[fname]
    import hashlib
    info = BENCH[fname]
    rng = np.random.default_rng(987654321)
    parts = [f"{info['lb']!r}", f"{info['ub']!r}"]
    for _ in range(3):
        u = rng.random(12)
        x = info['lb'] + (info['ub'] - info['lb']) * u
        try:
            parts.append(f"{info['func'](x):.12e}")
        except Exception as e:
            parts.append(f"ERR:{type(e).__name__}")
    h = hashlib.md5('|'.join(parts).encode()).hexdigest()[:8]
    _FP_CACHE[fname] = h
    return h


def get_dims(fname, default=DEF_DIMS):
    return DIM_OVERRIDE.get(fname, default)


# ==============================================================================
#  BANDIT
# ==============================================================================
class Bandit:
    """
    non-stationary bandit
      - เลือก arm แบบ epsilon-greedy โดย epsilon ลดเชิงเส้นตาม progress
      - อัปเดตด้วย constant step size (ไม่ต้องมี periodic reset)
    """

    __slots__ = ('n', 'P', 'rng', 'alpha', 'eps_init', 'eps_min', 'last', 'pulls')

    def __init__(self, n_arms, rng, alpha=DEF_ALPHA,
                 eps_init=DEF_EPS_INIT, eps_min=DEF_EPS_MIN):
        self.n = int(n_arms)
        self.P = np.full(self.n, 1.0 / self.n, dtype=float)
        self.rng = rng
        self.alpha = float(alpha)
        self.eps_init = float(eps_init)
        self.eps_min = float(eps_min)
        self.last = None
        self.pulls = np.zeros(self.n, dtype=np.int64)

    def pick(self, progress):
        eps = self.eps_init + (self.eps_min - self.eps_init) * progress
        if self.rng.random() < eps:
            k = int(self.rng.integers(self.n))
        else:
            p = self.P / self.P.sum()
            k = int(self.rng.choice(self.n, p=p))
        self.last = k
        self.pulls[k] += 1
        return k

    def reward(self, r):
        if self.last is None:
            return
        k = self.last
        self.P[k] = (1.0 - self.alpha) * self.P[k] + self.alpha * float(r)
        np.clip(self.P, 1e-6, None, out=self.P)
        self.last = None

    def snapshot(self):
        return dict(P=self.P.tolist(), pulls=self.pulls.tolist())


# ==============================================================================
#  GUIDANCE REGISTRY
# ==============================================================================
# kind:
#   'categorical' เลือก 1 จาก n_arms ตัวเลือก (เช่น เลือกสมาชิกจาก pool)
#   'binary'      เลือก 0/1 (เช่น gate เปิด/ปิด, sign +/-)
#   'coefficient' แบ่ง [0,1] เป็น ns bin แล้วสุ่มสม่ำเสมอภายใน bin ที่เลือก
#
# extension=True หมายถึงจุดนั้นไม่ได้แทนที่การสุ่มเดิมของ baseline
# แต่เป็นการปลดค่าคงที่ของ baseline ให้ปรับตัวได้ "เปิดแล้ว" จึงไม่เท่ากับ
# baseline โดยนิยาม ส่วน "ปิดแล้ว" ต้องคืนค่าคงที่เดิมเป๊ะ จึงต้องระบุ default
# ด้วยเสมอ จุดชนิดนี้ต้องรายงานแยกในเปเปอร์ ไม่ปนกับจุดชนิด reparametrization
# ซึ่งแค่เปลี่ยนวิธีสุ่มโดยคงการกระจายตัวเดิม

class GuidancePoint:
    __slots__ = ('name', 'kind', 'n_arms', 'vector', 'extension',
                 'lo', 'hi', 'default', 'note')

    def __init__(self, name, kind, n_arms=None, vector=False,
                 extension=False, lo=0.0, hi=1.0, default=None, note=''):
        if kind not in ('categorical', 'binary', 'sign', 'coefficient'):
            raise ValueError(f"{name}: unknown kind '{kind}'")
        if kind == 'categorical' and not n_arms:
            raise ValueError(f"{name}: categorical ต้องระบุ n_arms")
        if extension and default is None:
            raise ValueError(f"{name}: extension ต้องระบุ default "
                             f"(ค่าคงที่ของ baseline เมื่อปิด guidance)")
        self.name = name
        self.kind = kind
        self.n_arms = n_arms
        self.vector = vector          # True = ค่าที่ใช้เป็นเวกเตอร์ขนาด D
        self.extension = extension
        self.lo = lo
        self.hi = hi
        self.default = default
        self.note = note


class Guidance:
    """
    ตัวกลางระหว่างอัลกอริทึมกับ Bandit

    เรียกใช้ในลูป:
        k   = g.cat('pool', progress)         -> int
        s   = g.sign('sign', D, progress)     -> +1/-1 (scalar หรือ vector)
        b   = g.binary('gate', progress)      -> 0/1
        lam = g.coeff('lam', D, progress)     -> float หรือ ndarray
        g.reward(1.0 if improved else 0.0)

    จุดที่ไม่ได้อยู่ใน active จะคืนค่าการสุ่มแบบ baseline เป๊ะ
    """

    def __init__(self, points, active, rng,
                 ns=DEF_NS, alpha=DEF_ALPHA,
                 eps_init=DEF_EPS_INIT, eps_min=DEF_EPS_MIN,
                 vector_mode='shared'):
        self.spec = {p.name: p for p in points}
        self.active = tuple(a for a in active)
        self.rng = rng
        self.ns = int(ns)
        self.vector_mode = vector_mode   # 'shared' = 1 bin ต่อ individual
                                         # 'perdim' = สุ่ม bin แยกทุกมิติ
        unknown = [a for a in self.active if a not in self.spec]
        if unknown:
            raise KeyError(f"unknown guidance point(s): {unknown}")

        self.bandits = {}
        for name in self.active:
            p = self.spec[name]
            if p.kind == 'coefficient':
                n_arms = self.ns
            elif p.kind in ('binary', 'sign'):
                n_arms = 2
            else:                         # categorical
                n_arms = p.n_arms
            self.bandits[name] = Bandit(n_arms, rng, alpha, eps_init, eps_min)
        self._touched = []

    # ---- helpers -----------------------------------------------------------
    def on(self, name):
        return name in self.bandits

    def _pull(self, name, progress):
        k = self.bandits[name].pick(progress)
        self._touched.append(name)
        return k

    # ---- draws -------------------------------------------------------------
    def cat(self, name, progress):
        """เลือก 1 จาก n_arms"""
        p = self.spec[name]
        if self.on(name):
            return self._pull(name, progress)
        return int(self.rng.integers(p.n_arms))

    def binary(self, name, progress):
        """
        คืน 0 หรือ 1
        ใช้ได้เฉพาะจุดที่ baseline สุ่มแบบ 50/50 จริง ๆ เท่านั้น
        ถ้า baseline มีความน่าจะเป็นที่ขึ้นกับรอบ ให้ใช้ binary_or แทน
        """
        if self.on(name):
            return self._pull(name, progress)
        return int(self.rng.random() < 0.5)

    def binary_or(self, name, fallback, progress):
        """
        คืน 0/1 จาก bandit เมื่อเปิด และคืน fallback (ค่าที่ baseline คำนวณเอง)
        เมื่อปิด ใช้กับจุดชนิด extension ที่ baseline ไม่ได้สุ่มแบบ 50/50
        เช่น สวิตช์ |A| < 1 ของ WOA ซึ่งความน่าจะเป็นเปลี่ยนไปตามรอบ
        การบังคับ invariant ไว้ตรงนี้ปลอดภัยกว่าให้ผู้เรียกเช็ค on() เอง
        """
        if self.on(name):
            return self._pull(name, progress)
        return int(fallback)

    def sign(self, name, D, progress):
        """
        คืน +1/-1
        baseline ของ EO/WOA สุ่ม sign แยกทุกมิติ
        โหมด 'shared' จะบังคับให้ทั้งเวกเตอร์เป็นเครื่องหมายเดียวกัน
        ซึ่งเป็นการเปลี่ยนโครงสร้างร่วม (marginal เท่าเดิม แต่ joint ต่างไป)
        ระบุไว้ตรงนี้เพื่อให้เขียน disclose ในเปเปอร์ได้ถูก
        """
        p = self.spec[name]
        if not self.on(name):
            if p.vector:
                return np.where(self.rng.random(D) < 0.5, -1.0, 1.0)
            return -1.0 if self.rng.random() < 0.5 else 1.0

        if self.vector_mode == 'perdim' and p.vector:
            ks = np.array([self._pull(name, progress) for _ in range(D)])
            return np.where(ks == 0, -1.0, 1.0)

        k = self._pull(name, progress)
        val = -1.0 if k == 0 else 1.0
        return np.full(D, val) if p.vector else val

    def coeff(self, name, D, progress):
        """
        แบ่ง [lo,hi] เป็น ns bin เท่า ๆ กัน แล้วสุ่มสม่ำเสมอภายใน bin ที่เลือก
        ถ้า bandit เลือก bin สม่ำเสมอ ผลลัพธ์จะเท่ากับ U(lo,hi) พอดี
        """
        p = self.spec[name]
        size = D if p.vector else None

        if not self.on(name):
            if p.extension:
                # ปิด = คืนค่าคงที่ของ baseline เป๊ะ ไม่ใช่สุ่มในช่วง
                return np.full(size, p.default) if size else p.default
            u = self.rng.random(size) if size else self.rng.random()
            return p.lo + (p.hi - p.lo) * u

        width = (p.hi - p.lo) / self.ns

        if self.vector_mode == 'perdim' and p.vector:
            ks = np.array([self._pull(name, progress) for _ in range(D)])
            return p.lo + width * (ks + self.rng.random(D))

        k = self._pull(name, progress)
        if size:
            return p.lo + width * (k + self.rng.random(size))
        return p.lo + width * (k + self.rng.random())

    # ---- reward ------------------------------------------------------------
    def reward(self, r):
        for name in self._touched:
            self.bandits[name].reward(r)
        self._touched.clear()

    def snapshot(self):
        return {n: b.snapshot() for n, b in self.bandits.items()}


# ==============================================================================
#  TRIAL RUNNER  (NFE-to-VTR เป็นหลัก)
# ==============================================================================
def run_trial(algo_fn, fname, D, *, N=DEF_N_POP, max_FEs=DEF_MAX_FES,
              VTR=DEF_VTR, seed=0, active=(), **kw):
    info = BENCH[fname]
    # ใช้ฟังก์ชันที่เลื่อนให้ค่าต่ำสุดเป็น 0 เกณฑ์ VTR จึงวัดจากค่าผิดพลาดเสมอ
    g = objective(fname, D)
    t0 = time.perf_counter()
    nfe, fbest, extra = algo_fn(g, info['lb'], info['ub'], D,
                                N=N, max_FEs=max_FEs, VTR=VTR,
                                seed=seed, active=active, **kw)
    return dict(
        nfe_to_vtr=nfe,                 # None = ไปไม่ถึง VTR
        reached=(nfe is not None),
        best_fitness=float(fbest),      # ค่าผิดพลาด f(x) - opt ใช้วินิจฉัยเท่านั้น
        f_opt=bench_opt(fname, D),      # ค่า f ดิบ = best_fitness + f_opt
        seconds=time.perf_counter() - t0,
        extra=extra,
    )


def aggregate(trials, max_FEs=DEF_MAX_FES):
    """
    สรุปผลโดยยึด NFE-to-VTR
      median_nfe  คิดเฉพาะรันที่ถึง VTR  (ใช้คำนวณ speedup)
      median_nfe_pen  แทนรันที่ไม่ถึงด้วย max_FEs (ใช้เมื่อ success < 100%)
    ต้องรายงาน success_rate คู่กับ median_nfe เสมอ มิฉะนั้น speedup จะหลอกตา
    """
    n = len(trials)
    ok = [t['nfe_to_vtr'] for t in trials if t['reached']]
    pen = [(t['nfe_to_vtr'] if t['reached'] else max_FEs) for t in trials]
    fins = [t['best_fitness'] for t in trials]
    return dict(
        n_runs=n,
        n_reached=len(ok),
        success_rate=(len(ok) / n if n else 0.0),
        median_nfe=(float(np.median(ok)) if ok else None),
        mean_nfe=(float(np.mean(ok)) if ok else None),
        std_nfe=(float(np.std(ok)) if ok else None),
        min_nfe=(int(np.min(ok)) if ok else None),
        median_nfe_pen=float(np.median(pen)),
        median_final=float(np.median(fins)),
        best_final=float(np.min(fins)),
        total_seconds=float(sum(t['seconds'] for t in trials)),
    )


def speedup(base_stat, var_stat):
    """speedup = median NFE ของ baseline หารด้วยของ variant (>1 คือเร็วขึ้น)"""
    b, v = base_stat.get('median_nfe'), var_stat.get('median_nfe')
    if not b or not v:
        return None
    return float(b / v)


def geo_mean(values):
    vals = [v for v in values if v and v > 0]
    if not vals:
        return None
    return float(np.exp(np.mean(np.log(vals))))


# ==============================================================================
#  SEEDS / IO / CLI
# ==============================================================================
def make_seeds(n_blocks, n_funcs, n_runs, master=20261004):
    ss = np.random.SeedSequence(master)
    child = ss.spawn(n_blocks * n_funcs)
    out, c = [], 0
    for _ in range(n_blocks):
        row = []
        for _ in range(n_funcs):
            row.append(list(child[c].generate_state(n_runs).astype(np.int64)))
            c += 1
        out.append(row)
    return out


def ensure_dir(p):
    os.makedirs(p, exist_ok=True)
    return p


# ---- cache กลาง -------------------------------------------------------------
# key ของ cache บรรจุทุกอย่างที่เปลี่ยนผลลัพธ์อยู่แล้ว (algo, function, D, config,
# N, MaxFEs, VTR, ns, จำนวนรัน, fingerprint ของฟังก์ชัน) จึงไม่มีเหตุผลให้แยก
# cache ตามสเตจ การแยกเคยทำให้ต้องก๊อปไฟล์ข้ามสเตจด้วยมือ และเปิดช่องให้
# สเตจคัดดีไซน์รันคนละเงื่อนไขกับสเตจที่คัด cell โดยไม่มีใครสังเกต
SHARED_CELLS = os.path.join('results', 'cells')
_LEGACY_CELLS = [os.path.join('results', f'stage{i}', 'cells') for i in (1, 2, 3, 4)]


def cache_dirs():
    """
    คืนรายการโฟลเดอร์ cache ตามลำดับที่จะค้น
    ตัวแรกคือที่เขียนผลใหม่ ที่เหลือเป็น cache เดิมของแต่ละสเตจ ซึ่งยังอ่านได้
    เพื่อไม่ให้งานที่รันไปแล้วสูญเปล่า ไม่ต้องย้ายไฟล์เอง
    """
    return [ensure_dir(SHARED_CELLS)] + [d for d in _LEGACY_CELLS if os.path.isdir(d)]


def save_json(obj, path, quiet=False):
    ensure_dir(os.path.dirname(path) or '.')
    with open(path, 'w', encoding='utf-8') as fh:
        json.dump(obj, fh, indent=2, ensure_ascii=False)
    if not quiet:
        print(f"[saved] {path}")
    return path


def load_json(path):
    if not os.path.exists(path):
        return None
    try:
        with open(path, 'r', encoding='utf-8') as fh:
            return json.load(fh)
    except Exception:
        return None


def cell_key(*parts):
    """ชื่อไฟล์ cache ต่อหนึ่ง (algo, func, dim, config)"""
    return '__'.join(str(p).replace('/', '-').replace(' ', '') for p in parts)


def stamp():
    return datetime.datetime.now().strftime('%Y%m%d_%H%M%S')


class Tee:
    """
    คัดลอก stdout ลงไฟล์ log ด้วย
    จำเป็นใน Spyder เพราะ console กินสกรollback หายเมื่อรันยาว

    ใช้แบบ:
        with Tee(path):
            ...
    """

    def __init__(self, path):
        import sys
        ensure_dir(os.path.dirname(path) or '.')
        self._sys = sys
        self._f = open(path, 'w', encoding='utf-8', buffering=1)
        self._s = sys.stdout

    def write(self, m):
        self._s.write(m)
        self._f.write(m)

    def flush(self):
        self._s.flush()
        self._f.flush()

    def __enter__(self):
        self._sys.stdout = self
        return self

    def __exit__(self, *exc):
        self._sys.stdout = self._s
        self._f.close()
        return False


# โปรไฟล์การรัน
#   smoke  ตรวจว่าสคริปต์ทำงาน ไม่ใช่ผลที่เอาไปใช้ได้
#   screen ใช้คัดดีไซน์ (stage 2 / stage 3) เร็วพอจะวนหลายรอบ
#   paper  ตั้งค่าจริงของเปเปอร์ ใช้กับ stage 1 และตารางสุดท้าย
PROFILES = {
    'smoke':  dict(runs=3,  max_fes=10_000,  dims=(30,)),
    'screen': dict(runs=15, max_fes=50_000,  dims=(50,)),
    'paper':  dict(runs=50, max_fes=150_000, dims=(50, 100)),
}


def spyder_args(extra=None, default_profile='paper'):
    """
    CLI ที่กด Run ใน Spyder ได้เลยโดยไม่ต้องใส่ argument
    ไม่ใส่อะไรเลย = --all ที่โปรไฟล์ default_profile
    """
    ap = argparse.ArgumentParser()
    ap.add_argument('--all', action='store_true')
    ap.add_argument('--profile', type=str, default=default_profile,
                    choices=sorted(PROFILES.keys()))
    ap.add_argument('--algos', type=str, default=None,
                    help='คั่นด้วยคอมมา เช่น EO,WOA')
    ap.add_argument('--funcs', type=str, default=None,
                    help='คั่นด้วยคอมมา เช่น F16_Sphere,F07_Rastrigin')
    ap.add_argument('--dims', type=str, default=None, help='เช่น 50,100')
    ap.add_argument('--runs', type=int, default=None)
    ap.add_argument('--max-fes', type=int, default=None)
    ap.add_argument('--vtr', type=float, default=None)
    ap.add_argument('--pop', type=int, default=None)
    ap.add_argument('--ns', type=int, default=None)
    ap.add_argument('--fresh', action='store_true',
                    help='ไม่ใช้ cache เดิม รันใหม่ทั้งหมด')
    ap.add_argument('--dry-run', action='store_true',
                    help='พิมพ์แผนและจำนวนรัน แล้วหยุด ไม่รันจริง')
    if extra:
        for a, kwa in extra:
            ap.add_argument(a, **kwa)
    args, _ = ap.parse_known_args()
    if not args.all and args.funcs is None:
        args.all = True

    prof = PROFILES[args.profile]
    args.runs = args.runs if args.runs is not None else prof['runs']
    args.max_fes = args.max_fes if args.max_fes is not None else prof['max_fes']
    args.vtr = args.vtr if args.vtr is not None else DEF_VTR
    args.pop = args.pop if args.pop is not None else DEF_N_POP
    args.ns = args.ns if args.ns is not None else DEF_NS
    args._prof_dims = prof['dims']
    return args


def resolve_funcs(args):
    if args.funcs:
        names = [s.strip() for s in args.funcs.split(',') if s.strip()]
        bad = [n for n in names if n not in BENCH]
        if bad:
            raise KeyError(f"unknown function(s): {bad}")
        return names
    return list(BENCH.keys())


def resolve_dims(args, fname):
    """
    ลำดับความสำคัญ: --dims > dims ของโปรไฟล์ > DIM_OVERRIDE ต่อฟังก์ชัน
    Powell Singular 2 ต้องการ D หาร 4 ลงตัว จึงปัดขึ้นให้อัตโนมัติ
    """
    if args.dims:
        dims = tuple(int(s) for s in args.dims.split(',') if s.strip())
    else:
        dims = tuple(getattr(args, '_prof_dims', DEF_DIMS))
    if fname == 'F12_PowellSingular2':
        dims = tuple(d if d % 4 == 0 else d + (4 - d % 4) for d in dims)
    return dims


if __name__ == '__main__':
    print(f"pgm_core {VERSION}")
    print(f"  benchmarks: {len(BENCH)} functions")
    for k, v in BENCH.items():
        print(f"    {k:<22s} [{v['lb']:>8.3f}, {v['ub']:>8.3f}]  {v['type']}  dims={get_dims(k)}")
    print("\n  โมดูลนี้เป็น library ไม่ใช่ตัวรันการทดลอง")
    print("  ใช้ผ่าน run_stage1.py / run_stage2.py / run_stage3.py")
