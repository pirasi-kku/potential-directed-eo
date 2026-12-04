# -*- coding: utf-8 -*-
"""
pgm_bandit2.py
==============
Bandit รุ่นที่ 2 สำหรับ PEO แก้ปัญหาที่ bandit รุ่นเดิม (pgm_core.Bandit)
แทบไม่เรียนรู้ ไฟล์นี้เป็นไฟล์ใหม่ ไม่แก้ไฟล์เดิมใด ๆ

ทำไมรุ่นเดิมไม่เรียนรู้ (วัดจาก run_peo.py บน 29 cell)
-----------------------------------------------------
gate เปิดแล้วดีขึ้น 66% ปิดแล้วดีขึ้น 39% แต่ bandit เปิด gate แค่ 52% ของครั้ง
สาเหตุมีสามข้อ ทั้งหมดอยู่ในกติกาการเลือก ไม่ใช่ใน EO

  1) epsilon ลดตาม FEs / MaxFEs แต่รันส่วนใหญ่ถึง VTR ภายใน 1-5% ของ MaxFEs
     epsilon จึงค้างอยู่ราว 0.39 ตลอดรัน (สุ่มล้วน 39% ของการตัดสินใจ)
  2) ช่วงที่ไม่สุ่ม เลือก arm ตามสัดส่วนของค่าประมาณ (probability matching)
     ไม่ใช่เลือกตัวที่ดีที่สุด ค่าประมาณ 0.66 กับ 0.39 ให้สัดส่วนแค่ 63:37
  3) step size คงที่ 0.3 ทำให้ค่าประมาณจำได้แค่ราว 3 ผลล่าสุดต่อ arm
     ค่าประมาณจึงแกว่งแรงจนแยก arm ไม่ออก

กติกาใหม่: discounted Thompson sampling
-------------------------------------
  เก็บจำนวนครั้งที่สำเร็จ S_k และล้มเหลว F_k ของแต่ละ arm
  เลือก:   สุ่ม theta_k ~ Beta(S_k + 1, F_k + 1) แล้วเลือก arm ที่ theta สูงสุด
  อัปเดต:  S <- gamma*S, F <- gamma*F ทุก arm  แล้ว S_k += r, F_k += 1 - r

แก้ทั้งสามข้อพร้อมกัน
  - ไม่มี epsilon จึงไม่ผูกกับ MaxFEs การสำรวจลดลงเองเมื่อหลักฐานชัด
  - เลือกตัวที่ดีที่สุดตามตัวอย่างจาก posterior ไม่ใช่ตามสัดส่วน
  - หน่วยความจำยาวขึ้นและกำหนดจากโครงสร้างของอัลกอริทึม

พารามิเตอร์ตัวเดียว: หน่วยความจำ M = 1 / (1 - gamma) นับเป็นจำนวนการตัดสินใจ
ตั้งค่าเริ่มต้นเป็น M = N (ขนาดประชากร) คือจำได้ราวหนึ่งรอบของ EO เหตุผล:
Ceq pool และ t ของ EO เปลี่ยนรอบละครั้ง ค่าตอบแทนของแต่ละ arm จึงเปลี่ยน
ในสเกลเวลาหนึ่งรอบ ค่านี้กำหนดล่วงหน้าจากโครงสร้าง ไม่ได้ปรับจากผลลัพธ์

ในของเล่นสองแขนที่ใช้ค่าตอบแทนจริงของ gate (0.66 กับ 0.39, 3000 ครั้ง)
  กติกาเดิม       เลือกแขนที่ดีกว่า 60%
  กติกาใหม่ M=50  เลือกแขนที่ดีกว่า 88%

กติกาที่มีให้เลือก (rule)
  'dts'      discounted Thompson sampling  (ค่าเริ่มต้นของ PEO รุ่นใหม่)
  'v1'       pgm_core.Bandit เดิมทุกประการ ใช้ตรวจว่า pgm_eo2 ให้ผลเท่ารุ่นเดิม
  'uniform'  สุ่มสม่ำเสมอ ไม่เรียนรู้ (ตัวควบคุม)

อ้างอิงของวิธี (ต้องตรวจรายละเอียดก่อนใส่ในเปเปอร์)
  Raj, V. & Kalyani, S. (2017). Taming non-stationary bandits: A Bayesian
  approach. arXiv:1707.09727

VERSION: 2.0
"""

import numpy as np

from pgm_core import (
    Guidance, Bandit, DEF_NS, DEF_ALPHA, DEF_EPS_INIT, DEF_EPS_MIN,
)

VERSION = "2.0"
RULES = ('dts', 'v1', 'uniform')


class DTSBandit:
    """discounted Thompson sampling บนรางวัล 0/1"""

    __slots__ = ('n', 'S', 'F', 'rng', 'gamma', 'last', 'pulls')

    def __init__(self, n_arms, rng, memory):
        self.n = int(n_arms)
        self.S = np.zeros(self.n)
        self.F = np.zeros(self.n)
        self.rng = rng
        m = float(memory)
        if m < 1.0:
            raise ValueError("memory ต้องไม่น้อยกว่า 1")
        self.gamma = 1.0 - 1.0 / m
        self.last = None
        self.pulls = np.zeros(self.n, dtype=np.int64)

    def pick(self, progress=None):
        theta = self.rng.beta(self.S + 1.0, self.F + 1.0)
        k = int(np.argmax(theta))
        self.last = k
        self.pulls[k] += 1
        return k

    def reward(self, r):
        if self.last is None:
            return
        k = self.last
        g = self.gamma
        self.S *= g
        self.F *= g
        r = float(r)
        self.S[k] += r
        self.F[k] += 1.0 - r
        self.last = None

    @property
    def P(self):
        """ค่าเฉลี่ย posterior ของแต่ละ arm (ไว้ดูเท่านั้น)"""
        return (self.S + 1.0) / (self.S + self.F + 2.0)

    def snapshot(self):
        return dict(P=self.P.tolist(), pulls=self.pulls.tolist(),
                    S=self.S.tolist(), F=self.F.tolist())


class UniformBandit:
    """สุ่มสม่ำเสมอ ไม่เรียนรู้"""

    __slots__ = ('n', 'rng', 'last', 'pulls')

    def __init__(self, n_arms, rng):
        self.n = int(n_arms)
        self.rng = rng
        self.last = None
        self.pulls = np.zeros(self.n, dtype=np.int64)

    def pick(self, progress=None):
        k = int(self.rng.integers(self.n))
        self.last = k
        self.pulls[k] += 1
        return k

    def reward(self, r):
        self.last = None

    def snapshot(self):
        return dict(pulls=self.pulls.tolist())


class Guidance2(Guidance):
    """
    Guidance เดิมทุกอย่าง (การสุ่มของจุดที่ไม่ได้ guide, การแบ่ง bin, sign
    แบบ shared ฯลฯ) ต่างกันแค่ชนิดของ bandit ที่สร้างให้แต่ละจุด
    """

    def __init__(self, points, active, rng, ns=DEF_NS, rule='dts', memory=None,
                 alpha=DEF_ALPHA, eps_init=DEF_EPS_INIT, eps_min=DEF_EPS_MIN,
                 vector_mode='shared'):
        if rule not in RULES:
            raise ValueError(f"rule ต้องเป็นหนึ่งใน {RULES}")
        super().__init__(points, active, rng, ns=ns, alpha=alpha,
                         eps_init=eps_init, eps_min=eps_min,
                         vector_mode=vector_mode)
        self.rule = rule
        if rule == 'v1':
            return                      # ใช้ Bandit เดิมที่ super() สร้างไว้แล้ว
        for name in list(self.bandits):
            n = self.bandits[name].n
            if rule == 'dts':
                if memory is None:
                    raise ValueError("rule='dts' ต้องระบุ memory")
                self.bandits[name] = DTSBandit(n, rng, memory)
            else:
                self.bandits[name] = UniformBandit(n, rng)


class _V1Fixed(Bandit):
    """Bandit เดิมที่ progress ค้างที่ ~0.02 เหมือนในรันจริง (ใช้ใน demo เท่านั้น)"""

    def pick(self, progress):
        return super().pick(0.02)


if __name__ == '__main__':
    # ของเล่นสองแขน: กติกาใหม่ต้องเลือกแขนที่ดีกว่าได้บ่อยกว่ากติกาเดิมชัดเจน
    p = np.array([0.39, 0.66])
    T = 3000

    def share(make, reps=20):
        out = []
        for s in range(reps):
            rng = np.random.default_rng(100 + s)
            b = make(rng)
            c = np.zeros(2)
            for t in range(T):
                k = b.pick(t / T)
                b.reward(rng.random() < p[k])
                c[k] += 1
            out.append(c[1] / T)
        return float(np.mean(out))

    print(f"pgm_bandit2 {VERSION}  ของเล่นสองแขน p = {p.tolist()}, {T} ครั้ง")
    print(f"  v1 (epsilon คงราว 0.39 แบบที่เกิดจริง)  "
          f"{share(lambda r: _V1Fixed(2, r)):.3f}")
    print(f"  dts memory=50                           "
          f"{share(lambda r: DTSBandit(2, r, 50)):.3f}")
    print(f"  uniform                                 "
          f"{share(lambda r: UniformBandit(2, r)):.3f}")
