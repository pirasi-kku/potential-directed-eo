# -*- coding: utf-8 -*-
"""
run_peo2.py
===========
เปเปอร์ PEO รอบที่ 2: bandit ที่เรียนรู้ได้จริง  (กด F5 ครั้งเดียว)

สำเนาของ run_peo.py ที่เปลี่ยนเฉพาะ bandit ไฟล์เดิมทั้งหมดไม่ถูกแก้
  PEO   = EO + guidance ที่ gate + sign + pool  ใช้ bandit รุ่น 2 (pgm_bandit2)
          discounted Thompson sampling, หน่วยความจำ = N การตัดสินใจ

ทำไมต้องมีรอบนี้
---------------
run_peo.py พบว่า 95.5% ของความเร็ว PEO มาจากการใช้ sign เดียวกันทุกมิติ
ไม่ใช่จากการเรียนรู้ bandit รุ่นเดิมเลือก arm เกือบ 50/50 แม้ arm จะให้ผล
ต่างกันมาก (gate เปิด ดีขึ้น 66%, ปิด 39%, แต่เปิดแค่ 52%) สาเหตุอยู่ที่กติกา
การเลือกสามข้อ ดูรายละเอียดใน pgm_bandit2.py

รอบนี้ตอบคำถามเดียว: เมื่อ bandit เรียนรู้ได้จริง PEO เร็วขึ้นหรือไม่
  - bandit เลือก arm ที่ดีกว่าบ่อยขึ้นจริงหรือไม่  (table_learning.csv)
  - PEO รุ่นใหม่เร็วกว่ารุ่นเดิมหรือไม่               (PEO เทียบ PEO@v1)
  - ส่วนแบ่งของการเรียนรู้เพิ่มจาก 4.5% หรือไม่        (table_path.csv)
  - แลกกับความน่าเชื่อถือหรือไม่                      (success rate)

สิ่งที่ใช้ซ้ำจากรอบแรก (ไม่ต้องรันใหม่)
-------------------------------------
config ที่ไม่ใช้ bandit รุ่นใหม่ถูกอ่านจาก results/peo โดยตรง seed เดียวกัน
key เดียวกัน จึงเทียบแบบจับคู่ได้ทันที
  baseline      EO ไม่มี bandit ผลเท่าเดิมทุกบิต
  sign~frozen   sign เดียวกันทุกมิติ สุ่ม 50/50 ไม่เรียนรู้ นิยามเดิม
  PEO@v1        PEO ด้วย bandit รุ่นเดิม ใช้เทียบตรง ๆ กับรุ่นใหม่
ถ้าไม่พบใน results/peo จะรันให้ด้วยโค้ดรุ่นเดิม (pgm_eo) แล้วเก็บใน results/peo2

config ที่ใช้ bandit รุ่นใหม่ทั้งหมดรันใหม่ (จุดเดี่ยว 7 จุด, gate+sign, PEO,
sign+lam+gate) key ของ cache มีแท็กของ bandit จึงไม่ชนกับผลรอบแรก

การรัน
------
    กด F5 หรือ  python -u run_peo2.py
    python run_peo2.py --dry-run          ดูแผนและเวลาโดยประมาณก่อน
    python run_peo2.py --no-eng           ข้ามปัญหาวิศวกรรม
    python run_peo2.py --memory 100       เปลี่ยนหน่วยความจำของ bandit
                                          (ค่าเริ่มต้น = N เขียนเหตุผลไว้แล้ว
                                           เปลี่ยนเฉพาะเมื่อทำ sensitivity)

หยุดกลางทางได้ สั่งใหม่แล้วข้ามส่วนที่เสร็จไปเอง

Output (results/peo2/)
----------------------
    ไฟล์ชุดเดียวกับ results/peo บวก
    table_learning.csv      สัดส่วนที่เลือก arm ที่ดีที่สุด รุ่นเดิมเทียบรุ่นใหม่
    peo2_summary.txt        ตัวเลขสำคัญทั้งหมด

VERSION: 2.0
"""

import os
import csv
import time
import hashlib
import argparse
import itertools
import warnings

import numpy as np

from pgm_core import (
    BENCH, bench_fingerprint, Tee, ensure_dir, save_json, load_json, stamp,
    geo_mean, make_seeds, run_trial, aggregate, cell_key, PROFILES, DEF_VTR,
    DEF_NS, SHARED_CELLS,
)
from pgm_eo import eo as eo_v1, VERSION as EO1_VERSION
from pgm_eo2 import eo as eo_v2, VERSION as EO_VERSION
from pgm_bandit2 import VERSION as BANDIT_VERSION, RULES
import run_stage4 as S4
import pgm_engineering as ENG

VERSION = "2.0"

STAGE1_LATEST = os.path.join('results', 'stage1', 'stage1_latest.json')

# ผลรอบแรก (run_peo.py) อ่านอย่างเดียว ใช้กับ config ที่ engine = v1
OLD_DIR = os.path.join('results', 'peo')

# cache เก่าที่อนุญาตให้รับมาใช้ (ต้องผ่านการตรวจก่อน)
# ไม่รวม stage1/cells โดยเจตนา เพราะตั้ง seed ตามลำดับฟังก์ชัน จับคู่ไม่ได้
LEGACY_DIRS = [os.path.join('results', 'stage4', 'cells'),
               SHARED_CELLS,
               os.path.join('results', 'stage3', 'cells'),
               os.path.join('results', 'stage2', 'cells')]

N_POP = 50
PEO_ACTIVE = ('gate', 'sign', 'pool')
PEO = 'gate+sign+pool'
FROZEN_KW = dict(eps_init=1.0, eps_min=1.0)

PEO_V1 = 'PEO@v1'

# ---- config ทั้งหมด ---------------------------------------------------------
# role:   main = เข้า Friedman (10 ตัวเหมือนตาราง ablation เดิม)
#         supp = ตารางเสริม ไม่เข้า Friedman
# engine: v1 = pgm_eo (bandit เดิม หรือไม่มี bandit) อ่านจาก results/peo ได้
#         v2 = pgm_eo2 (bandit รุ่นใหม่) รันใหม่
# store:  ชื่อที่ใช้ใน key ของ cache รอบแรก (ถ้าต่างจาก label)
CONFIGS = [
    dict(label='baseline',      active=(),                      role='main', engine='v1'),
    dict(label='pool',          active=('pool',),               role='main', engine='v2'),
    dict(label='sign',          active=('sign',),               role='main', engine='v2'),
    dict(label='gate',          active=('gate',),               role='main', engine='v2'),
    dict(label='lam',           active=('lam',),                role='main', engine='v2'),
    dict(label='r1',            active=('r1',),                 role='main', engine='v2'),
    dict(label='a1',            active=('a1',),                 role='main', engine='v2'),
    dict(label='a2',            active=('a2',),                 role='main', engine='v2'),
    dict(label='gate+sign',     active=('gate', 'sign'),        role='main', engine='v2'),
    dict(label=PEO,             active=PEO_ACTIVE,              role='main', engine='v2'),
    dict(label='sign~frozen',   active=('sign',),               role='supp', engine='v1',
         frozen=True),
    dict(label='sign+lam+gate', active=('sign', 'lam', 'gate'), role='supp', engine='v2'),
    dict(label=PEO_V1,          active=PEO_ACTIVE,              role='supp', engine='v1',
         store=PEO),
]
CFG = {c['label']: c for c in CONFIGS}
MAIN = [c['label'] for c in CONFIGS if c['role'] == 'main']
ALL = [c['label'] for c in CONFIGS]

TRACED = ['baseline', 'sign~frozen', 'sign', 'gate', 'pool',
          'gate+sign', PEO, 'sign+lam+gate', PEO_V1]

DISPLAY = {
    PEO: 'PEO (gate+sign+pool, DTS bandit)',
    PEO_V1: 'PEO, original bandit',
    'sign~frozen': 'sign, coherent, no learning',
}

# เส้นทางสะสมที่ใช้อธิบายว่า PEO ได้ความเร็วมาจากไหน
PATH = ['baseline', 'sign~frozen', 'sign', 'gate+sign', PEO]
PATH_NOTE = {
    ('baseline', 'sign~frozen'): 'coherent sign structure (no learning)',
    ('sign~frozen', 'sign'): 'learning the sign',
    ('sign', 'gate+sign'): 'adding guided gate',
    ('gate+sign', PEO): 'adding guided pool',
}

INTERACT = {
    'gate+sign': ['gate', 'sign'],
    PEO: ['gate', 'sign', 'pool'],
    'sign+lam+gate': ['sign', 'lam', 'gate'],
}

REPR_CELLS = ['F16_Sphere|D100', 'F07_Rastrigin|D100', 'F09_Schwefel12|D100',
              'F12_PowellSingular2|D52', 'F14_Schwefel24|D50', 'F19_Wavy|D100']

COLORS = {
    'baseline': '#555555', 'sign~frozen': '#8E44AD', 'sign': '#E67E22',
    'gate+sign': '#27AE60', PEO: '#C0392B', 'sign+lam+gate': '#2E86C1',
    'pool': '#7F8C8D', 'gate': '#16A085', PEO_V1: '#E39A8F',
}
POOL_NAMES = ['Ceq1', 'Ceq2', 'Ceq3', 'Ceq4', 'Ceq_ave']
# ตัวควบคุมที่ใช้วัด "arm ไหนดีจริง" (เลือกแบบสุ่ม ไม่มีการเรียนรู้)
REF_PAYOFF = {'sign': 'sign~frozen', 'gate': 'baseline', 'pool': 'baseline'}

U_BINS = 20
TRACE_COST = 1.25     # trace ใช้เวลามากกว่ารันปกติราว 20-25% (วัดจาก F01)
# config ที่รอบแรกรันพร้อม trace อยู่แล้ว เวลาในรอบแรกรวม trace ไว้แล้ว
TRACED_ROUND1 = {'baseline', 'sign~frozen', 'sign', 'gate', 'pool', 'gate+sign',
                 PEO, 'sign+lam+gate', PEO_V1}
GRID_PTS = 120
LOG_FLOOR = 1e-12


# ==============================================================================
#  CLI
# ==============================================================================
def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument('--profile', default='paper', choices=sorted(PROFILES))
    ap.add_argument('--runs', type=int, default=None)
    ap.add_argument('--max-fes', type=int, default=None)
    ap.add_argument('--funcs', type=str, default=None,
                    help='กรองฟังก์ชัน คั่นด้วยคอมมา')
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--fresh', action='store_true',
                    help='ไม่ใช้ cache ใด ๆ รันใหม่หมด')
    ap.add_argument('--no-trace', action='store_true')
    ap.add_argument('--no-eng', action='store_true')
    ap.add_argument('--eng-runs', type=int, default=30)
    ap.add_argument('--eng-max-fes', type=int, default=20000)
    ap.add_argument('--alpha', type=float, default=0.05)
    ap.add_argument('--rule', default='dts', choices=['dts'],
                    help='กติกาของ bandit รุ่นใหม่')
    ap.add_argument('--memory', type=int, default=None,
                    help='หน่วยความจำของ bandit (จำนวนการตัดสินใจ) ไม่ระบุ = N')
    args, _ = ap.parse_known_args()
    args.memory = args.memory or N_POP
    args.btag = f"{args.rule}M{args.memory}"
    prof = PROFILES[args.profile]
    args.runs = args.runs or prof['runs']
    args.max_fes = args.max_fes or prof['max_fes']
    args.vtr = DEF_VTR
    args.ns = DEF_NS
    if args.profile == 'smoke':
        args.eng_runs = min(args.eng_runs, 3)
        args.eng_max_fes = min(args.eng_max_fes, 2000)
    args.out = (os.path.join('results', 'peo2') if args.profile == 'paper'
                else os.path.join('results', f'peo2_{args.profile}'))
    args.old = (OLD_DIR if args.profile == 'paper'
                else os.path.join('results', f'peo_{args.profile}'))
    return args


def parse_cell(key):
    f, d = key.split('|')
    return f, int(d[1:])


# ==============================================================================
#  CACHE ที่จับคู่ seed
# ==============================================================================
def seed_hash(seeds):
    return hashlib.md5(','.join(str(int(s)) for s in seeds).encode()).hexdigest()[:8]


def new_key(label, fname, D, args, seeds):
    """
    config ของ engine v1 ใช้ key เดียวกับรอบแรกทุกตัวอักษร จึงอ่านผลเดิมได้
    config ของ engine v2 เติมแท็ก bandit (เช่น BdtsM50) ไม่ชนกับรอบแรก
    """
    c = CFG[label]
    parts = ['EO', fname, f'D{D}', c.get('store', label), f'N{N_POP}',
             f'FE{args.max_fes}', f'V{args.vtr:g}', f'ns{args.ns}',
             f'R{len(seeds)}', f'S{seed_hash(seeds)}',
             f'fp{bench_fingerprint(fname)}']
    if c['engine'] == 'v2':
        parts.append(f'B{args.btag}')
    return cell_key(*parts)


def find(kind, label, fname, D, args, seeds):
    """
    หาไฟล์ cache ที่มีอยู่  kind = 'cells' หรือ 'traces'
    engine v1 ค้นใน results/peo ก่อน แล้วค่อย results/peo2
    คืน path ที่พบ หรือ None
    """
    name = new_key(label, fname, D, args, seeds) + '.json'
    dirs = [os.path.join(args.out, kind)]
    if CFG[label]['engine'] == 'v1':
        dirs = [os.path.join(args.old, kind)] + dirs
    for d in dirs:
        p = os.path.join(d, name)
        if os.path.exists(p):
            return p
    return None


def legacy_paths(label, fname, D, args, runs):
    """ไฟล์ cache เก่าที่อาจเป็น config นี้ ลองทุกลำดับของชื่อจุด"""
    c = CFG[label]
    if c.get('frozen') or c['engine'] == 'v2':
        return []
    acts = c['active']
    labs = (['baseline'] if not acts
            else sorted({'+'.join(p) for p in itertools.permutations(acts)}))
    out = []
    for d in LEGACY_DIRS:
        for lab in labs:
            k = cell_key('EO', fname, f'D{D}', lab, f'N{N_POP}', f'FE{args.max_fes}',
                         f'V{args.vtr:g}', f'ns{args.ns}', f'R{runs}',
                         f'fp{bench_fingerprint(fname)}') + '.json'
            p = os.path.join(d, k)
            if os.path.exists(p):
                out.append(p)
    return out


def one_run(label, fname, D, seed, args, trace=False):
    c = CFG[label]
    if c['engine'] == 'v1':
        fn = eo_v1
        kw = dict(FROZEN_KW) if c.get('frozen') else {}
    else:
        fn = eo_v2
        kw = dict(rule=args.rule, memory=args.memory)
    return run_trial(fn, fname, D, N=N_POP, max_FEs=args.max_fes, VTR=args.vtr,
                     seed=int(seed), active=c['active'], ns=args.ns,
                     trace=trace, **kw)


def same_result(nfe_a, fin_a, nfe_b, fin_b):
    """
    NFE ต้องตรงเป๊ะ ส่วนค่าผิดพลาดสุดท้ายยอมคลาดได้ 1e-4 เชิงสัมพัทธ์
    เพราะค่าใกล้ VTR (~1e-9) ของบางฟังก์ชันเช่น Ackley เกิดจากการลบเลขใกล้กัน
    ทำให้ความต่างระดับ 1e-16 ของ numpy ต่างเครื่องขยายเป็น 1e-6 ได้
    """
    if nfe_a != nfe_b:
        return False
    return bool(np.isclose(fin_a, fin_b, rtol=1e-4, atol=0.0))


def pack(trials, label, fname, D, args, seeds, source):
    st = aggregate(trials, max_FEs=args.max_fes)
    st.update(algo='EO', function=fname, D=D, label=label,
              active=list(CFG[label]['active']),
              frozen=bool(CFG[label].get('frozen')),
              N=N_POP, max_FEs=args.max_fes, VTR=args.vtr, ns=args.ns,
              nfe_list=[t['nfe_to_vtr'] for t in trials],
              final_list=[t['best_fitness'] for t in trials],
              seeds=[int(s) for s in seeds], seed_hash=seed_hash(seeds),
              source=source,
              engine=CFG[label]['engine'],
              eo_version=(EO_VERSION if CFG[label]['engine'] == 'v2'
                          else EO1_VERSION),
              bandit=(args.btag if CFG[label]['engine'] == 'v2' else 'v1'))
    return st


def get_stats(label, fname, D, seeds, args, cells_dir, log):
    """
    ผลของ config ที่ไม่ต้อง trace
    ลำดับ: cache ใหม่ -> cache เก่าที่ตรวจแล้ว -> รันใหม่
    """
    path = os.path.join(cells_dir, new_key(label, fname, D, args, seeds) + '.json')
    if not args.fresh:
        fp = find('cells', label, fname, D, args, seeds)
        hit = load_json(fp) if fp else None
        if hit is not None:
            log['cache'] += 1
            return hit, 'cache'
        for lp in legacy_paths(label, fname, D, args, len(seeds)):
            old = load_json(lp)
            if old is None or len(old.get('nfe_list', [])) != len(seeds):
                continue
            t = one_run(label, fname, D, seeds[0], args)
            if same_result(t['nfe_to_vtr'], t['best_fitness'],
                           old['nfe_list'][0], old['final_list'][0]):
                st = dict(old)
                st.update(seeds=[int(s) for s in seeds], seed_hash=seed_hash(seeds),
                          source=f'adopted:{lp}', verified_seed0=True,
                          eo_version=EO1_VERSION, engine='v1', bandit='v1',
                          frozen=False)
                st.pop('_cached', None)
                save_json(st, path, quiet=True)
                log['adopted'] += 1
                return st, 'adopted'
            log['rejected'].append(lp)
    trials = [one_run(label, fname, D, s, args) for s in seeds]
    st = pack(trials, label, fname, D, args, seeds, 'ran')
    save_json(st, path, quiet=True)
    log['ran'] += 1
    return st, 'ran'


# ==============================================================================
#  TRACE
# ==============================================================================
_TR_SUM = {'n': (), 'imp': (), 'spos': (), 'gon': (), 'pool': (5,),
           'cs_n': (2,), 'cs_i': (2,), 'cg_n': (2,), 'cg_i': (2,),
           'cp_n': (5,), 'cp_i': (5,)}


def trace_agg(trs, grid):
    """
    ย่อ trace ของทุกรันใน (cell, config) หนึ่งให้เหลือขนาดเล็ก
      - เส้นบน grid ของ FEs จริง: quantile ของ log10(error), median diversity
      - ผลรวมนับตามสัดส่วนเวลาที่ผ่านไปของแต่ละรัน (u = FEs / FEs สุดท้ายของรันนั้น)
    """
    R, G = len(trs), len(grid)
    L = np.full((R, G), np.nan)
    DV = np.full((R, G), np.nan)
    alive_n = np.zeros(G, dtype=int)
    sums = {k: np.zeros((U_BINS,) + s) for k, s in _TR_SUM.items()}
    for r, t in enumerate(trs):
        if not t or not t['fes']:
            continue
        fes = np.asarray(t['fes'], float)
        best = np.asarray(t['best'], float)
        div = np.asarray(t['div'], float)
        idx = np.searchsorted(fes, grid, side='right') - 1
        ok = idx >= 0
        L[r, ok] = np.log10(np.maximum(best, LOG_FLOOR))[idx[ok]]
        alive = ok & (grid <= fes[-1])
        DV[r, alive] = div[idx[alive]]
        alive_n += alive.astype(int)
        u = fes / fes[-1]
        b = np.minimum(U_BINS - 1, (u * U_BINS).astype(int))
        for k in _TR_SUM:
            np.add.at(sums[k], b, np.asarray(t[k], float))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        q = np.nanpercentile(L, [25, 50, 75], axis=0)
        dmed = np.nanmedian(DV, axis=0)
    clean = lambda a: [None if not np.isfinite(v) else float(v) for v in a]
    return dict(grid=[float(g) for g in grid],
                logerr_q25=clean(q[0]), logerr_q50=clean(q[1]), logerr_q75=clean(q[2]),
                div_med=clean(dmed), n_alive=alive_n.tolist(),
                u_bins=U_BINS, sums={k: v.tolist() for k, v in sums.items()})


def make_grid(base_stat, args):
    top = base_stat.get('median_nfe_pen') or args.max_fes
    end = min(float(args.max_fes), 1.15 * float(top))
    return np.linspace(N_POP, max(end, 4 * N_POP), GRID_PTS)


def get_trace(label, fname, D, seeds, args, cells_dir, trace_dir, grid, log):
    """รันพร้อม trace ครบทุก seed ได้ทั้ง stats และ trace และเทียบกับ cache เก่า"""
    key = new_key(label, fname, D, args, seeds)
    tpath = os.path.join(trace_dir, key + '.json')
    spath = os.path.join(cells_dir, key + '.json')
    if not args.fresh:
        ft = find('traces', label, fname, D, args, seeds)
        fs = find('cells', label, fname, D, args, seeds)
        tr = load_json(ft) if ft else None
        st = load_json(fs) if fs else None
        if tr is not None and st is not None:
            log['cache'] += 1
            return st, tr, 'cache'

    trials, trs = [], []
    for s in seeds:
        t = one_run(label, fname, D, s, args, trace=True)
        trs.append(t['extra'].get('trace'))
        t['extra'] = None
        trials.append(t)
    st = pack(trials, label, fname, D, args, seeds, 'ran+trace')

    # เทียบกับ cache เก่าทุกรัน (ถ้ามี)
    for lp in legacy_paths(label, fname, D, args, len(seeds)):
        old = load_json(lp)
        if old is None or len(old.get('nfe_list', [])) != len(seeds):
            continue
        m = sum(same_result(a, fa, b, fb) for a, fa, b, fb in
                zip(st['nfe_list'], st['final_list'],
                    old['nfe_list'], old['final_list']))
        st['legacy_match'] = dict(path=lp, matched=int(m), of=len(seeds))
        log['legacy_checks'].append((label, fname, D, m, len(seeds)))
        break

    if grid is None:
        grid = make_grid(st, args)
    tr = trace_agg(trs, grid)
    tr.update(label=label, function=fname, D=D)
    save_json(st, spath, quiet=True)
    save_json(tr, tpath, quiet=True)
    log['ran'] += 1
    return st, tr, 'ran+trace'


# ==============================================================================
#  STATISTICS
# ==============================================================================
def pen(st, max_fes):
    return np.array([(v if v is not None else max_fes) for v in st['nfe_list']], float)


def holm(pvals):
    p = np.asarray(pvals, float)
    m = len(p)
    adj = np.full(m, np.nan)
    ok = np.isfinite(p)
    if not ok.any():
        return adj
    idx = np.where(ok)[0]
    order = idx[np.argsort(p[idx])]
    k = len(order)
    run = 0.0
    for j, i in enumerate(order):
        run = max(run, min(1.0, (k - j) * p[i]))
        adj[i] = run
    return adj


def wtl(syms):
    return f"{syms.count('+')}/{syms.count('=')}/{syms.count('-')}"


def med_ratio(a, b):
    """median NFE ของ a หารด้วยของ b  (>1 คือ b เร็วกว่า)"""
    if not a.get('median_nfe') or not b.get('median_nfe'):
        return None
    return a['median_nfe'] / b['median_nfe']


def compare(cells, R, A, B, args):
    """
    เทียบ A กับ B ราย cell แบบจับคู่ seed (A เป็นฝั่งที่สนใจ)
    คืน list ของ (cell, sym, p, ratio B/A) และสัญลักษณ์หลัง Holm
    """
    rows = []
    for c in cells:
        a, b = R[c][A], R[c][B]
        sym, p = S4.paired_wilcoxon(pen(a, args.max_fes), pen(b, args.max_fes),
                                    args.alpha)
        rows.append([c, sym, p, med_ratio(b, a)])
    adj = holm([r[2] for r in rows])
    for r, pa in zip(rows, adj):
        r.append(pa)
        r.append(r[1] if (np.isfinite(pa) and pa < args.alpha) else
                 ('=' if r[1] in '+-=' else r[1]))
    return rows   # [cell, sym, p, ratio, p_holm, sym_holm]


# ==============================================================================
#  OUTPUT HELPERS
# ==============================================================================
def write_csv(path, header, rows):
    S4.write_csv(path, header, rows)


fmt = S4.fmt


def _plt():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 8, 'axes.titlesize': 9,
                         'axes.labelsize': 8, 'legend.fontsize': 7})
    return plt


def savefig(fig, fig_dir, name):
    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(fig_dir, f'{name}.{ext}'),
                    bbox_inches='tight', dpi=300)
    print(f"  [fig] {name}.pdf / .png")


def disp(lab):
    return DISPLAY.get(lab, lab)


# ==============================================================================
#  ANALYSES
# ==============================================================================
def per_cell_rates(T, cells, label, point):
    """
    อัตรารายช่วงเวลา (u bin) ของจุดหนึ่ง เฉลี่ยแบบให้ทุก cell น้ำหนักเท่ากัน
    คืน dict: share[arm] (U_BINS,), payoff[arm] (U_BINS,)
    """
    spec = {'sign': ('cs_n', 'cs_i', ['-1', '+1']),
            'gate': ('cg_n', 'cg_i', ['off', 'on']),
            'pool': ('cp_n', 'cp_i', POOL_NAMES)}
    kn, ki, arms = spec[point]
    shares, pays = [], []
    for c in cells:
        tr = T.get(c, {}).get(label)
        if tr is None:
            continue
        S = {k: np.asarray(v, float) for k, v in tr['sums'].items()}
        n = S['n']
        with np.errstate(invalid='ignore', divide='ignore'):
            if point == 'sign':
                pos = S['spos'] / n
                share = np.stack([1 - pos, pos], axis=1)
            elif point == 'gate':
                on = S['gon'] / n
                share = np.stack([1 - on, on], axis=1)
            else:
                share = S['pool'] / n[:, None]
            pay = S[ki] / S[kn]
        shares.append(share)
        pays.append(pay)
    if not shares:
        return None
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        return dict(arms=arms, share=np.nanmean(np.stack(shares), axis=0),
                    payoff=np.nanmean(np.stack(pays), axis=0), n_cells=len(shares))


def totals(tr, point):
    """สัดส่วนที่เลือกและอัตราดีขึ้นต่อ arm ตลอดรัน ของ (cell, config) หนึ่ง"""
    S = {k: np.asarray(v, float).sum(axis=0) for k, v in tr['sums'].items()}
    n = S['n']
    with np.errstate(invalid='ignore', divide='ignore'):
        if point == 'sign':
            share = np.array([1 - S['spos'] / n, S['spos'] / n])
            cn, ci = S['cs_n'], S['cs_i']
            arms = ['-1', '+1']
        elif point == 'gate':
            share = np.array([1 - S['gon'] / n, S['gon'] / n])
            cn, ci = S['cg_n'], S['cg_i']
            arms = ['off', 'on']
        else:
            share = S['pool'] / n
            cn, ci = S['cp_n'], S['cp_i']
            arms = POOL_NAMES
        pay = ci / cn
    return arms, share, pay, cn, S['imp'] / n


# ==============================================================================
#  MAIN
# ==============================================================================
def main():
    args = parse_args()
    out = ensure_dir(args.out)
    cells_dir = ensure_dir(os.path.join(out, 'cells'))
    trace_dir = ensure_dir(os.path.join(out, 'traces'))
    fig_dir = ensure_dir(os.path.join(out, 'figures'))
    ts = stamp()

    s1 = load_json(STAGE1_LATEST)
    if s1 is None:
        raise SystemExit(f"ไม่พบ {STAGE1_LATEST} — ต้องรัน run_stage1.py ก่อน")
    all_cells = list(s1['usable'].get('EO', []))
    seeds_tab = make_seeds(1, len(all_cells), args.runs)[0]
    seed_of = {c: seeds_tab[i] for i, c in enumerate(all_cells)}
    cells = all_cells
    if args.funcs:
        want = {s.strip() for s in args.funcs.split(',') if s.strip()}
        cells = [c for c in all_cells if parse_cell(c)[0] in want]
    do_trace = not args.no_trace
    traced = TRACED if do_trace else []

    with Tee(os.path.join(out, f'peo2_{ts}.log')):
        print(f"PEO round 2 (learning bandit)   ({ts})   run_peo2 {VERSION}, "
              f"pgm_eo2 {EO_VERSION}, pgm_bandit2 {BANDIT_VERSION}")
        print(f"  PEO = EO + guidance ที่ {', '.join(PEO_ACTIVE)}  "
              f"bandit {args.rule}, memory {args.memory}")
        print(f"  profile={args.profile}  runs={args.runs}  MaxFEs={args.max_fes:,}  "
              f"VTR={args.vtr:g}  ns={args.ns}  pop={N_POP}")
        print(f"  stage1={s1['timestamp']}  cells={len(cells)}")
        print(f"  output -> {out}")
        print("=" * 78)

        # ---- แผน ----
        # เวลาของ config ใหม่ประมาณจาก config ชื่อเดียวกันในรอบแรก (results/peo)
        def round1_seconds(lab, f, D, seeds):
            c0 = CFG[lab]
            k = cell_key('EO', f, f'D{D}', c0.get('store', lab), f'N{N_POP}',
                         f'FE{args.max_fes}', f'V{args.vtr:g}', f'ns{args.ns}',
                         f'R{len(seeds)}', f'S{seed_hash(seeds)}',
                         f'fp{bench_fingerprint(f)}') + '.json'
            old = load_json(os.path.join(args.old, 'cells', k))
            if old and old.get('total_seconds'):
                return float(old['total_seconds'])
            return None

        est, n_runs, n_reuse = 0.0, 0, 0
        unknown = []
        for c in cells:
            f, D = parse_cell(c)
            seeds = seed_of[c]
            for lab in ALL:
                tdone = find('traces', lab, f, D, args, seeds) is not None
                sdone = find('cells', lab, f, D, args, seeds) is not None
                if args.fresh:
                    tdone = sdone = False
                need = (not (tdone and sdone)) if lab in traced else (not sdone)
                if not need:
                    n_reuse += 1
                    continue
                n_runs += len(seeds)
                sec = round1_seconds(lab, f, D, seeds)
                if sec is None:
                    sec = round1_seconds('baseline', f, D, seeds)
                if sec is None:
                    unknown.append((lab, c))
                    continue
                if lab in traced and lab not in TRACED_ROUND1:
                    sec *= TRACE_COST
                est += sec
        print(f"\n  config ({len(ALL)}): " + ', '.join(ALL))
        print(f"  trace  ({len(traced)}): " + (', '.join(traced) if traced else '-'))
        print(f"  sign~frozen = ทุกมิติใช้ sign เดียวกันแบบ PEO แต่สุ่ม 50/50 ไม่เรียนรู้")
        print(f"  bandit รุ่นใหม่ = {args.rule}, หน่วยความจำ {args.memory} การตัดสินใจ "
              f"(แท็ก B{args.btag})")
        print(f"  อ่านผลรอบแรกจาก {args.old}")
        print(f"\n  รันเต็มที่ต้องทำ   {n_runs:,} รัน")
        print(f"  ใช้ผลที่มีอยู่แล้ว  {n_reuse:,} (cell, config)")
        if unknown:
            print(f"  ประเมินเวลาไม่ได้ {len(unknown)} (cell, config)")
        if not args.no_eng:
            print(f"  ปัญหาวิศวกรรม     4 ปัญหา x {args.eng_runs} รัน x 2 config "
                  f"(baseline ใช้ cache เดิมได้)")
        print(f"  เวลาโดยประมาณ     ~{est/3600:.1f} ชั่วโมง "
              f"(จากเวลาของ config ชื่อเดียวกันในรอบแรก bandit ใหม่อาจเร็วหรือช้ากว่านี้)")

        if args.dry_run:
            print("\n  --dry-run จึงยังไม่รันอะไร")
            return 0

        # ---- รัน ----
        log = dict(cache=0, adopted=0, ran=0, rejected=[], legacy_checks=[])
        R, T = {}, {}
        t_all = time.perf_counter()
        for ci, c in enumerate(cells):
            f, D = parse_cell(c)
            seeds = seed_of[c]
            R[c], T[c] = {}, {}
            print(f"\n[{ci+1}/{len(cells)}] {f}  D={D}", flush=True)
            order = ['baseline'] + [l for l in ALL if l != 'baseline']
            grid = None
            for lab in order:
                t0 = time.perf_counter()
                if lab in traced:
                    # baseline สร้าง grid จาก median ของตัวเอง config อื่นใช้ grid เดียวกัน
                    st, tr, how = get_trace(lab, f, D, seeds, args, cells_dir,
                                            trace_dir, grid, log)
                    if grid is None:
                        grid = np.asarray(tr['grid'], float)
                    T[c][lab] = tr
                else:
                    st, how = get_stats(lab, f, D, seeds, args, cells_dir, log)
                R[c][lab] = st
                dt = time.perf_counter() - t0
                mn = f"{st['median_nfe']:.0f}" if st.get('median_nfe') else '-'
                lm = st.get('legacy_match')
                chk = (f"  เทียบผลเก่า {lm['matched']}/{lm['of']}"
                       if (lm and how != 'cache') else '')
                print(f"    {lab:<16s} medNFE={mn:>8s}  success="
                      f"{st['success_rate']*100:5.1f}%  [{how}, {dt:5.1f}s]{chk}",
                      flush=True)

        print(f"\n  รันเสร็จใน {(time.perf_counter()-t_all)/60:.1f} นาที   "
              f"cache={log['cache']}  รับผลเก่าหลังตรวจ={log['adopted']}  "
              f"รันใหม่={log['ran']}")
        if log['rejected']:
            print(f"  [เตือน] cache เก่า {len(log['rejected'])} ไฟล์ตรวจไม่ผ่าน "
                  f"จึงรันใหม่แทน:")
            for p in log['rejected'][:10]:
                print(f"     {p}")
        bad = [x for x in log['legacy_checks'] if x[3] != x[4]]
        if log['legacy_checks']:
            print(f"  trace เทียบผลเก่า {len(log['legacy_checks'])} ชุด "
                  f"ตรงทุกรัน {len(log['legacy_checks']) - len(bad)} ชุด")
        for lab, f, D, m, n in bad:
            print(f"     [ไม่ตรง] {lab} {f} D={D}: {m}/{n}")

        # ======================================================================
        #  ANALYSIS
        # ======================================================================
        print(f"\n{'='*78}\n  วิเคราะห์\n{'='*78}")
        mf = args.max_fes
        B = 'baseline'

        # ---- speedup + Wilcoxon ต่อ baseline ----
        vs_base = {}
        for lab in ALL:
            if lab == B:
                continue
            rows = compare(cells, R, lab, B, args)
            vs_base[lab] = {r[0]: r for r in rows}
            for r in rows:
                st = R[r[0]][lab]
                st['speedup'] = r[3]
                st['wil_sym'], st['wil_p'] = r[1], r[2]
                st['wil_p_holm'], st['wil_sym_holm'] = r[4], r[5]

        # ---- summary per config ----
        summ = {}
        for lab in ALL:
            srs = [R[c][lab]['success_rate'] for c in cells]
            worse = [c for c in cells
                     if R[c][lab]['success_rate'] < R[c][B]['success_rate']]
            fails = sum(R[c][lab]['n_runs'] - R[c][lab]['n_reached'] for c in cells)
            if lab == B:
                summ[lab] = dict(geo=None, n=len(cells), lo=None, hi=None,
                                 wtl='', wtl_h='', min_sr=min(srs), worse=[],
                                 fails=fails, never=[])
                continue
            sps = [R[c][lab]['speedup'] for c in cells if R[c][lab].get('speedup')]
            never = [c for c in cells if R[c][lab]['n_reached'] == 0]
            summ[lab] = dict(
                geo=geo_mean(sps), n=len(sps),
                lo=(min(sps) if sps else None), hi=(max(sps) if sps else None),
                wtl=wtl([vs_base[lab][c][1] for c in cells]),
                wtl_h=wtl([vs_base[lab][c][5] for c in cells]),
                min_sr=min(srs), worse=worse, fails=fails, never=never)

        print(f"\n  {'config':<30s}{'geo':>8s}{'ช่วง':>16s}{'W/T/L':>10s}"
              f"{'Holm':>10s}{'SRต่ำสุด':>10s}")
        for lab in ALL:
            s = summ[lab]
            g = f"{s['geo']:.3f}x" if s['geo'] else '-'
            rg = f"{s['lo']:.2f}-{s['hi']:.2f}x" if s['lo'] else '-'
            print(f"  {disp(lab):<30s}{g:>8s}{rg:>16s}{s['wtl']:>10s}"
                  f"{s['wtl_h']:>10s}{s['min_sr']*100:9.0f}%")

        # ---- Friedman / Nemenyi ----
        stats = None
        if len(cells) >= 2:
            M = np.array([[np.median(pen(R[c][lab], mf)) for lab in MAIN]
                          for c in cells])
            stats = S4.friedman_nemenyi(M, MAIN, args.alpha)
            stats['blocks'] = cells
            mr = sorted(zip(stats['labels'], stats['mean_ranks']), key=lambda t: t[1])
            print(f"\n  Friedman chi2={stats.get('friedman_chi2', float('nan')):.2f} "
                  f"p={stats.get('friedman_p', float('nan')):.2e}  "
                  f"CD={stats.get('CD', float('nan')):.3f}  (N={len(cells)}, k={len(MAIN)})")
            for lab, r in mr:
                print(f"    {disp(lab):<30s} {r:.3f}")

        # ---- head-to-head: PEO เทียบทุกตัว ----
        h2h = {}
        for lab in ALL:
            if lab == PEO:
                continue
            rows = compare(cells, R, PEO, lab, args)
            rat = [r[3] for r in rows if r[3]]
            h2h[lab] = dict(rows=rows, wtl=wtl([r[1] for r in rows]),
                            wtl_h=wtl([r[5] for r in rows]), geo=geo_mean(rat),
                            n=len(rat),
                            faster=sum(1 for r in rows if r[3] and r[3] > 1.0))
        print(f"\n  PEO เทียบทีละคู่ (W/T/L มองจากฝั่ง PEO, ratio = NFE อีกฝั่ง / NFE ของ PEO)")
        for lab in ALL:
            if lab == PEO:
                continue
            h = h2h[lab]
            g = f"{h['geo']:.3f}" if h['geo'] else '-'
            print(f"    vs {disp(lab):<30s} W/T/L={h['wtl']:>8s}  Holm={h['wtl_h']:>8s}"
                  f"  ratio={g}")

        # ---- เส้นทางสะสม ----
        path_rows = []
        common = [c for c in cells if all(R[c][l].get('median_nfe') for l in PATH)]
        tot_log = np.mean([np.log(R[c][B]['median_nfe'] / R[c][PEO]['median_nfe'])
                           for c in common]) if common else float('nan')
        print(f"\n  เส้นทางสะสม (บน {len(common)} cell ที่ทุกขั้นถึง VTR)")
        cum = 1.0
        for a, b in zip(PATH[:-1], PATH[1:]):
            lr = np.mean([np.log(R[c][a]['median_nfe'] / R[c][b]['median_nfe'])
                          for c in common]) if common else float('nan')
            step = float(np.exp(lr))
            cum *= step
            rows = compare(cells, R, b, a, args)
            share = lr / tot_log if tot_log else float('nan')
            minsr = min(R[c][b]['success_rate'] for c in cells)
            path_rows.append([a, b, PATH_NOTE[(a, b)], step, cum, share,
                              wtl([r[1] for r in rows]), wtl([r[5] for r in rows]),
                              minsr])
            print(f"    {a:>14s} -> {b:<16s} x{step:.3f}  สะสม x{cum:.3f}  "
                  f"ส่วนแบ่ง {share*100:5.1f}%  W/T/L={wtl([r[1] for r in rows])}  "
                  f"({PATH_NOTE[(a, b)]})")

        # ---- interaction ----
        inter_rows = []
        print(f"\n  interaction: ผลจริงเทียบผลคูณของจุดเดี่ยว")
        for combo, parts in INTERACT.items():
            cc = [c for c in cells if R[c][combo].get('speedup')
                  and all(R[c][p].get('speedup') for p in parts)]
            if not cc:
                continue
            obs = geo_mean([R[c][combo]['speedup'] for c in cc])
            pred = float(np.prod([geo_mean([R[c][p]['speedup'] for c in cc])
                                  for p in parts]))
            sub = sum(1 for c in cc if R[c][combo]['speedup'] <
                      np.prod([R[c][p]['speedup'] for p in parts]))
            excluded = [c for c in cells if c not in cc]
            inter_rows.append([combo, '+'.join(parts), len(cc), obs, pred, obs / pred,
                               sub, ';'.join(excluded)])
            print(f"    {combo:<16s} จริง {obs:.3f}  ทำนาย {pred:.3f}  "
                  f"จริง/ทำนาย {obs/pred:.3f}  sub-additive {sub}/{len(cc)} cell"
                  + (f"  (ตัดออก {len(excluded)} cell ที่ไม่ถึง VTR)" if excluded else ''))

        # ---- pool ในบริบท ----
        pool_rows = []
        gs_vs = {r[0]: r for r in compare(cells, R, PEO, 'gate+sign', args)}
        for c in cells:
            f, D = parse_cell(c)
            pool_rows.append([f, BENCH[f]['type'], D,
                              R[c][B]['success_rate'] * 100,
                              R[c]['pool']['success_rate'] * 100,
                              R[c]['pool'].get('speedup'),
                              R[c]['gate+sign']['success_rate'] * 100,
                              R[c][PEO]['success_rate'] * 100,
                              gs_vs[c][3], gs_vs[c][1], gs_vs[c][5]])

        # ---- arms ----
        arm_rows = []
        if do_trace:
            for lab in TRACED:
                for point in ('sign', 'gate', 'pool'):
                    acc_share, acc_pay = [], []
                    for c in cells:
                        tr = T[c].get(lab)
                        if tr is None:
                            continue
                        arms, share, pay, cn, imp = totals(tr, point)
                        acc_share.append(share)
                        acc_pay.append(pay)
                        f, D = parse_cell(c)
                        for a_i, a in enumerate(arms):
                            arm_rows.append([lab, f, D, point, a, share[a_i],
                                             pay[a_i], int(cn[a_i]), imp])
                    if acc_share:
                        with warnings.catch_warnings():
                            warnings.simplefilter('ignore', RuntimeWarning)
                            ms = np.nanmean(np.stack(acc_share), axis=0)
                            mp = np.nanmean(np.stack(acc_pay), axis=0)
                        for a_i, a in enumerate(arms):
                            arm_rows.append([lab, 'ALL', '', point, a, ms[a_i],
                                             mp[a_i], '', ''])
            print(f"\n  arm ที่เลือก (เฉลี่ยทุก cell): bandit เดิม -> bandit ใหม่ "
                  f"(อัตราดีขึ้นเมื่อสุ่มเลือก)")
            for point in ('sign', 'gate', 'pool'):
                s1_ = {r[4]: r[5] for r in arm_rows if r[0] == PEO_V1
                       and r[1] == 'ALL' and r[3] == point}
                s2_ = [r for r in arm_rows if r[0] == PEO and r[1] == 'ALL'
                       and r[3] == point]
                pay = {r[4]: r[6] for r in arm_rows if r[0] == REF_PAYOFF[point]
                       and r[1] == 'ALL' and r[3] == point}
                txt = '  '.join(f"{r[4]}: {s1_.get(r[4], float('nan'))*100:4.1f}% -> "
                                f"{r[5]*100:4.1f}% ({pay.get(r[4], float('nan'))*100:4.1f}%)"
                                for r in s2_)
                print(f"    {point:<5s} {txt}")

        # ---- learning: สัดส่วนที่เลือก arm ที่ดีที่สุด ----
        # arm ที่ดีที่สุดของแต่ละ cell วัดจากอัตราดีขึ้นเมื่อสุ่มเลือก (ตัวควบคุม)
        # ไม่ได้วัดจากรันของ PEO เอง จึงไม่วนกลับมาเข้าข้างตัวเอง
        learn_rows, learn_sum = [], {}
        if do_trace:
            for point in ('sign', 'gate', 'pool'):
                v1s, v2s = [], []
                for c in cells:
                    rt = T[c].get(REF_PAYOFF[point])
                    t1, t2 = T[c].get(PEO_V1), T[c].get(PEO)
                    if rt is None or t1 is None or t2 is None:
                        continue
                    arms, _, pay, _, _ = totals(rt, point)
                    if not np.isfinite(pay).any():
                        continue
                    kb = int(np.nanargmax(pay))
                    sh1 = totals(t1, point)[1][kb]
                    sh2 = totals(t2, point)[1][kb]
                    f, D = parse_cell(c)
                    learn_rows.append([f, D, point, arms[kb], pay[kb],
                                       1.0 / len(arms), sh1, sh2])
                    v1s.append(sh1)
                    v2s.append(sh2)
                if v1s:
                    learn_sum[point] = dict(
                        n=len(v1s), chance=1.0 / len(arms),
                        v1=float(np.mean(v1s)), v2=float(np.mean(v2s)),
                        up=int(sum(b > a for a, b in zip(v1s, v2s))))
            print(f"\n  bandit เลือก arm ที่ดีที่สุดบ่อยแค่ไหน (เฉลี่ยทุก cell)")
            for point, d in learn_sum.items():
                print(f"    {point:<5s} สุ่ม {d['chance']*100:4.1f}%   เดิม {d['v1']*100:4.1f}%   "
                      f"ใหม่ {d['v2']*100:4.1f}%   ใหม่สูงกว่าเดิม {d['up']}/{d['n']} cell")

        # ======================================================================
        #  CSV
        # ======================================================================
        print(f"\n  เขียนตาราง -> {out}")
        cell_header = ['Function', 'Type', 'D', 'Config', 'Display', 'Role',
                       'MedianNFE', 'MeanNFE', 'StdNFE', 'MinNFE', 'MedianNFE_penalized',
                       'SuccessPct', 'nReached', 'nRuns', 'Speedup',
                       'Wilcoxon', 'Wilcoxon_p', 'Wilcoxon_Holm', 'Wilcoxon_p_Holm',
                       'MedianFinalError']

        def cell_row(c, lab):
            f, D = parse_cell(c)
            st = R[c][lab]
            return [f, BENCH[f]['type'], D, lab, disp(lab), CFG[lab]['role'],
                    fmt(st.get('median_nfe'), '.0f'), fmt(st.get('mean_nfe'), '.1f'),
                    fmt(st.get('std_nfe'), '.1f'), fmt(st.get('min_nfe'), '.0f'),
                    fmt(st.get('median_nfe_pen'), '.0f'),
                    fmt(st['success_rate'] * 100, '.1f'), st['n_reached'], st['n_runs'],
                    fmt(st.get('speedup'), '.4f'), st.get('wil_sym', ''),
                    fmt(st.get('wil_p'), '.3e'), st.get('wil_sym_holm', ''),
                    fmt(st.get('wil_p_holm'), '.3e'), fmt(st.get('median_final'), '.3e')]

        write_csv(os.path.join(out, 'table_main.csv'), cell_header,
                  [cell_row(c, l) for c in cells for l in (B, PEO)])
        write_csv(os.path.join(out, 'table_ablation.csv'), cell_header,
                  [cell_row(c, l) for c in cells for l in ALL])
        write_csv(os.path.join(out, 'table_summary.csv'),
                  ['Config', 'Display', 'Role', 'GeoMeanSpeedup', 'nCells',
                   'MinSpeedup', 'MaxSpeedup', 'W/T/L', 'W/T/L_Holm',
                   'MinSuccessPct', 'nCellsSuccessBelowBaseline', 'TotalFailedRuns',
                   'CellsNeverReached', 'CellsSuccessBelowBaseline'],
                  [[l, disp(l), CFG[l]['role'], fmt(summ[l]['geo'], '.4f'),
                    summ[l]['n'], fmt(summ[l]['lo'], '.3f'), fmt(summ[l]['hi'], '.3f'),
                    summ[l]['wtl'], summ[l]['wtl_h'],
                    fmt(summ[l]['min_sr'] * 100, '.1f'), len(summ[l]['worse']),
                    summ[l]['fails'], ';'.join(summ[l]['never']),
                    ';'.join(summ[l]['worse'])] for l in ALL])
        if stats:
            write_csv(os.path.join(out, 'table_ranks.csv'),
                      ['Config', 'Display', 'MeanRank', 'CD', 'nBlocks', 'nTreatments',
                       'FriedmanChi2', 'FriedmanP', 'ImanDavenportF', 'ImanDavenportDF'],
                      [[l, disp(l), fmt(r, '.4f'), fmt(stats.get('CD'), '.4f'),
                        stats['n_blocks'], stats['n_treatments'],
                        fmt(stats.get('friedman_chi2'), '.4f'),
                        fmt(stats.get('friedman_p'), '.3e'),
                        fmt(stats.get('iman_davenport_F'), '.4f'),
                        str(stats.get('iman_davenport_df', ''))]
                       for l, r in sorted(zip(stats['labels'], stats['mean_ranks']),
                                          key=lambda t: t[1])])
        h_rows = []
        for lab in ALL:
            if lab == PEO:
                continue
            h = h2h[lab]
            h_rows.append([lab, disp(lab), 'ALL', '', h['wtl'], h['wtl_h'],
                           fmt(h['geo'], '.4f'), h['n'], h['faster'], ''])
            for r in h['rows']:
                f, D = parse_cell(r[0])
                h_rows.append([lab, disp(lab), f, D, r[1], r[5], fmt(r[3], '.4f'),
                               '', '', fmt(r[2], '.3e')])
        write_csv(os.path.join(out, 'table_headtohead.csv'),
                  ['Versus', 'Display', 'Function', 'D', 'Wilcoxon(PEO side)',
                   'Wilcoxon_Holm', 'RatioNFE(other/PEO)', 'nCellsRatio',
                   'nCellsPEOFaster', 'p'], h_rows)
        write_csv(os.path.join(out, 'table_path.csv'),
                  ['From', 'To', 'Meaning', 'StepSpeedup', 'CumulativeSpeedup',
                   'ShareOfLogSpeedup', 'W/T/L(To vs From)', 'W/T/L_Holm',
                   'MinSuccessTo'],
                  [[a, b, m, fmt(s, '.4f'), fmt(cu, '.4f'), fmt(sh, '.4f'), w, wh,
                    fmt(ms * 100, '.1f')] for a, b, m, s, cu, sh, w, wh, ms in path_rows])
        write_csv(os.path.join(out, 'table_interaction.csv'),
                  ['Combination', 'Parts', 'nCells', 'ObservedGeo', 'PredictedProduct',
                   'Observed/Predicted', 'nCellsSubAdditive', 'CellsExcluded'],
                  [[a, b, n, fmt(o, '.4f'), fmt(p, '.4f'), fmt(r, '.4f'), s, e]
                   for a, b, n, o, p, r, s, e in inter_rows])
        write_csv(os.path.join(out, 'table_pool.csv'),
                  ['Function', 'Type', 'D', 'BaselineSuccessPct', 'PoolSuccessPct',
                   'PoolSpeedup', 'GateSignSuccessPct', 'PEOSuccessPct',
                   'RatioNFE(gate+sign/PEO)', 'Wilcoxon(PEO vs gate+sign)',
                   'Wilcoxon_Holm'],
                  [[f, t, D, fmt(a, '.1f'), fmt(b, '.1f'), fmt(s, '.4f'), fmt(g, '.1f'),
                    fmt(p, '.1f'), fmt(r, '.4f'), w, wh]
                   for f, t, D, a, b, s, g, p, r, w, wh in pool_rows])
        if learn_rows:
            write_csv(os.path.join(out, 'table_learning.csv'),
                      ['Function', 'D', 'Point', 'BestArm', 'BestArmImprovementRate',
                       'Chance', 'ShareBestArm_OriginalBandit', 'ShareBestArm_DTS'],
                      [[f, D, p_, a, fmt(y, '.4f'), fmt(ch, '.4f'), fmt(s1_, '.4f'),
                        fmt(s2_, '.4f')] for f, D, p_, a, y, ch, s1_, s2_ in learn_rows])
        if arm_rows:
            write_csv(os.path.join(out, 'table_arms.csv'),
                      ['Config', 'Function', 'D', 'Point', 'Arm', 'ShareChosen',
                       'ImprovementRateWhenChosen', 'nDecisions', 'OverallImprovementRate'],
                      [[a, f, D, p, arm, fmt(s, '.4f'), fmt(y, '.4f'), n,
                        fmt(i, '.4f') if i != '' else '']
                       for a, f, D, p, arm, s, y, n, i in arm_rows])

        # ======================================================================
        #  FIGURES
        # ======================================================================
        print(f"\n  รูป -> {fig_dir}")
        blob = dict(stats=stats, locked_label=PEO, config_order=ALL,
                    cells={c: dict(configs={l: dict(speedup=R[c][l].get('speedup'),
                                                    success_rate=R[c][l]['success_rate'])
                                            for l in ALL}) for c in cells})
        try:
            S4.make_figures(fig_dir, {'PEO': blob}, args.alpha)
        except Exception as e:
            print(f"  [ข้าม CD/speedup/success] {e}")
        try:
            figures(fig_dir, cells, R, T, summ, path_rows, inter_rows, h2h, do_trace)
        except Exception as e:
            import traceback
            traceback.print_exc()
            print(f"  [รูปบางส่วนล้ม] {e}")

        # ======================================================================
        #  ENGINEERING
        # ======================================================================
        eng = None
        if not args.no_eng:
            eng = engineering(args, out)

        # ======================================================================
        #  SUMMARY
        # ======================================================================
        lines = summary_lines(args, cells, R, summ, stats, h2h, path_rows,
                              inter_rows, pool_rows, arm_rows, eng, log, learn_sum)
        with open(os.path.join(out, 'peo2_summary.txt'), 'w', encoding='utf-8') as fh:
            fh.write('\n'.join(lines) + '\n')
        print(f"\n  [saved] {os.path.join(out, 'peo2_summary.txt')}")
        print('\n'.join(lines))

        blob_out = dict(
            version=VERSION, eo_version=EO_VERSION, bandit_version=BANDIT_VERSION,
            bandit=dict(rule=args.rule, memory=args.memory, tag=args.btag),
            learning=learn_sum, timestamp=ts,
            stage1_timestamp=s1['timestamp'],
            config=dict(profile=args.profile, runs=args.runs, max_FEs=args.max_fes,
                        VTR=args.vtr, ns=args.ns, pop=N_POP, alpha=args.alpha,
                        peo=list(PEO_ACTIVE), frozen_kw=FROZEN_KW),
            cells=cells,
            results={c: {l: {k: v for k, v in R[c][l].items()
                             if k not in ('seeds',)} for l in ALL} for c in cells},
            summary=summ, stats=stats,
            path=path_rows, interaction=inter_rows,
            headtohead={l: dict(wtl=h['wtl'], wtl_h=h['wtl_h'], geo=h['geo'])
                        for l, h in h2h.items()},
            engineering=eng, log={k: v for k, v in log.items()},
        )
        save_json(blob_out, os.path.join(out, f'peo2_{ts}.json'))
        save_json(blob_out, os.path.join(out, 'peo2_latest.json'))
        print(f"\n  เสร็จทั้งหมด")
    return 0


# ==============================================================================
#  FIGURES
# ==============================================================================
def figures(fig_dir, cells, R, T, summ, path_rows, inter_rows, h2h, do_trace):
    plt = _plt()

    # ---- เส้นทางสะสม ----
    if path_rows:
        fig, ax = plt.subplots(figsize=(6.4, 2.6))
        labs = ['baseline'] + [r[1] for r in path_rows]
        cums = [1.0] + [r[4] for r in path_rows]
        cols = [COLORS.get(l, '#999999') for l in labs]
        ax.bar(range(len(labs)), cums, color=cols, alpha=0.9, width=0.62)
        for i, r in enumerate(path_rows):
            ax.annotate('', xy=(i + 1, cums[i + 1]), xytext=(i, cums[i]),
                        arrowprops=dict(arrowstyle='->', color='0.3', lw=0.8))
            ax.text(i + 1, cums[i + 1] * 1.03,
                    f"x{r[3]:.2f}\n{r[5]*100:.0f}%\nW/T/L {r[6]}",
                    ha='center', va='bottom', fontsize=6.5)
        ax.set_xticks(range(len(labs)))
        ax.set_xticklabels([disp(l).replace(', ', ',\n').replace(' (', '\n(')
                            for l in labs], fontsize=7)
        ax.set_ylabel('Cumulative speedup (geo-mean)')
        ax.set_ylim(0, max(cums) * 1.45)
        ax.axhline(1.0, color='0.5', lw=0.8, ls='--')
        ax.set_title('Where the speedup of PEO comes from '
                     '(step factor, share of log-speedup, paired W/T/L)')
        fig.tight_layout()
        savefig(fig, fig_dir, 'path_PEO')
        plt.close(fig)

    # ---- head-to-head ราย cell ----
    comp = ['sign~frozen', PEO_V1, PEO, 'sign+lam+gate']
    keys = [c for c in cells if R[c][PEO].get('speedup')]
    keys.sort(key=lambda c: R[c][PEO]['speedup'])
    if keys:
        fig, ax = plt.subplots(figsize=(6.6, 0.24 * len(keys) + 1.4))
        mk = {'sign~frozen': 'o', PEO_V1: 's', PEO: 'D', 'sign+lam+gate': 'x'}
        for lab in comp:
            xs, ys = [], []
            fail_y = []
            for i, c in enumerate(keys):
                sp = R[c][lab].get('speedup')
                if sp:
                    xs.append(sp)
                    ys.append(i)
                elif R[c][lab]['n_reached'] == 0:
                    fail_y.append(i)
            if lab == PEO_V1:
                ax.scatter(xs, ys, marker=mk[lab], s=16, facecolors='none',
                           edgecolors=COLORS[lab], label=disp(lab), zorder=3)
            else:
                ax.scatter(xs, ys, marker=mk[lab], s=(26 if lab == PEO else 16),
                           color=COLORS[lab], label=disp(lab), zorder=3)
            for y in fail_y:
                ax.text(0.55, y, 'never reached VTR', color=COLORS[lab],
                        fontsize=6, va='center')
        ax.axvline(1.0, color='0.5', lw=0.8, ls='--')
        ax.set_xscale('log')
        ax.set_yticks(range(len(keys)))
        ax.set_yticklabels([k.replace('|', ' ') for k in keys], fontsize=6.5)
        ax.set_xlabel('Speedup vs EO (median NFE ratio, log scale)')
        ax.grid(axis='x', alpha=0.3)
        ax.legend(loc='lower right', frameon=False)
        ax.set_title('Per-cell speedup')
        fig.tight_layout()
        savefig(fig, fig_dir, 'headtohead_PEO')
        plt.close(fig)

    # ---- interaction ----
    if inter_rows:
        fig, ax = plt.subplots(figsize=(4.8, 2.6))
        x = np.arange(len(inter_rows))
        obs = [r[3] for r in inter_rows]
        pred = [r[4] for r in inter_rows]
        ax.bar(x - 0.18, pred, width=0.34, color='0.8', label='product of single points')
        ax.bar(x + 0.18, obs, width=0.34,
               color=[COLORS.get(r[0], '#999') for r in inter_rows], label='observed')
        for i, r in enumerate(inter_rows):
            ax.text(i + 0.18, r[3] * 1.02, f"{r[5]:.2f}", ha='center', fontsize=7)
            if r[7]:
                ax.text(i, -0.08 * max(pred), f"excl. {len(r[7].split(';'))} cell",
                        ha='center', fontsize=6, color='0.3')
        ax.set_xticks(x)
        ax.set_xticklabels([disp(r[0]).replace(' (', '\n(') for r in inter_rows],
                           fontsize=7)
        ax.set_ylabel('Geo-mean speedup')
        ax.legend(frameon=False, loc='upper left')
        ax.set_title('Guidance points combine sub-additively (observed/predicted)')
        fig.tight_layout()
        savefig(fig, fig_dir, 'interaction_PEO')
        plt.close(fig)

    if not do_trace:
        return

    rep = [c for c in REPR_CELLS if c in cells and c in T and T[c]]
    if len(rep) < 2:
        rep = [c for c in cells if T.get(c)][:6]
    conv_labs = ['baseline', 'sign~frozen', PEO_V1, 'gate+sign', PEO, 'sign+lam+gate']

    # ---- convergence + diversity ----
    for what, key, ylab, name in [
            ('conv', 'logerr_q50', 'log10 error (median)', 'convergence_PEO'),
            ('div', 'div_med', 'Diversity (mean std / range)', 'diversity_PEO')]:
        if not rep:
            break
        ncol = 3
        nrow = int(np.ceil(len(rep) / ncol))
        fig, axes = plt.subplots(nrow, ncol, figsize=(7.2, 2.2 * nrow), squeeze=False)
        for ax, c in zip(axes.ravel(), rep):
            for lab in conv_labs:
                tr = T[c].get(lab)
                if tr is None:
                    continue
                g = np.asarray(tr['grid'])
                y = np.array([np.nan if v is None else v for v in tr[key]])
                lw = 1.6 if lab == PEO else 1.0
                ls = '--' if lab in ('sign~frozen', 'sign+lam+gate', PEO_V1) else '-'
                ax.plot(g, y, color=COLORS[lab], lw=lw, ls=ls, label=disp(lab))
                if what == 'conv' and lab in ('baseline', PEO):
                    lo = np.array([np.nan if v is None else v for v in tr['logerr_q25']])
                    hi = np.array([np.nan if v is None else v for v in tr['logerr_q75']])
                    ax.fill_between(g, lo, hi, color=COLORS[lab], alpha=0.12, lw=0)
            if what == 'div':
                ax.set_yscale('log')
            ax.set_title(c.replace('|', '  '), fontsize=8)
            ax.set_xlabel('FEs', fontsize=7)
            ax.tick_params(labelsize=6.5)
            ax.grid(alpha=0.25)
        for ax in axes.ravel()[len(rep):]:
            ax.axis('off')
        axes[0, 0].set_ylabel(ylab, fontsize=7)
        h, l = axes[0, 0].get_legend_handles_labels()
        fig.tight_layout(rect=(0, 0.10, 1, 1))
        fig.legend(h, l, loc='lower center', ncol=3, frameon=False, fontsize=7,
                   bbox_to_anchor=(0.5, 0.0))
        savefig(fig, fig_dir, name)
        plt.close(fig)

    # ---- arm ที่เลือกตามเวลา ----
    u = (np.arange(U_BINS) + 0.5) / U_BINS
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 4.6))
    a_sign = per_cell_rates(T, cells, PEO, 'sign')
    a_sign1 = per_cell_rates(T, cells, PEO_V1, 'sign')
    a_gate = per_cell_rates(T, cells, PEO, 'gate')
    a_gate1 = per_cell_rates(T, cells, PEO_V1, 'gate')
    a_pool = per_cell_rates(T, cells, PEO, 'pool')
    a_pool1 = per_cell_rates(T, cells, PEO_V1, 'pool')
    ax = axes[0, 0]
    if a_sign:
        ax.plot(u, a_sign['share'][:, 1], color=COLORS[PEO], lw=1.6, label='DTS bandit')
    if a_sign1:
        ax.plot(u, a_sign1['share'][:, 1], color=COLORS[PEO_V1], ls='--',
                label='original bandit')
    ax.axhline(0.5, color='0.5', lw=0.7, ls=':')
    ax.set_title('sign: share of +1 (reflect through Ceq)')
    ax = axes[0, 1]
    if a_gate:
        ax.plot(u, a_gate['share'][:, 1], color=COLORS[PEO], lw=1.6, label='DTS bandit')
    if a_gate1:
        ax.plot(u, a_gate1['share'][:, 1], color=COLORS[PEO_V1], ls='--',
                label='original bandit')
    ax.axhline(0.5, color='0.5', lw=0.7, ls=':')
    ax.set_title('gate: share open (generation rate on)')
    pc = plt.cm.viridis(np.linspace(0, 0.9, 5))
    for ax, a, ttl in [(axes[1, 0], a_pool, 'pool, DTS bandit'),
                       (axes[1, 1], a_pool1, 'pool, original bandit')]:
        if a:
            for k in range(5):
                ax.plot(u, a['share'][:, k], color=pc[k], label=POOL_NAMES[k],
                        lw=(1.6 if k == 0 else 1.0))
        ax.axhline(0.2, color='0.5', lw=0.7, ls=':')
        ax.set_title(f'{ttl}: share of each Ceq')
    for ax in axes.ravel():
        ax.set_xlabel('Fraction of run elapsed', fontsize=7)
        ax.set_ylim(0, 1)
        ax.grid(alpha=0.25)
        ax.legend(frameon=False, fontsize=6.5)
    fig.suptitle('What the bandits inside PEO choose (mean over cells, equal weight per cell)',
                 fontsize=9)
    fig.tight_layout()
    savefig(fig, fig_dir, 'arms_PEO')
    plt.close(fig)

    # ---- payoff ต่อ arm: เลือกแบบสุ่ม เทียบใน PEO ----
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.5))
    refs = [('sign', 'sign~frozen', axes[0]), ('gate', 'baseline', axes[1]),
            ('pool', 'baseline', axes[2])]
    for point, ref, ax in refs:
        r0 = per_cell_rates(T, cells, ref, point)
        r1 = per_cell_rates(T, cells, PEO, point)
        if r0 is None:
            continue
        cols = (plt.cm.viridis(np.linspace(0, 0.9, len(r0['arms'])))
                if point == 'pool' else ['#2E86C1', '#C0392B'])
        for k, arm in enumerate(r0['arms']):
            ax.plot(u, r0['payoff'][:, k], color=cols[k], lw=1.2,
                    label=f'{arm} (random)')
            if r1 is not None:
                ax.plot(u, r1['payoff'][:, k], color=cols[k], lw=0.9, ls='--')
        ax.set_title(f'{point}: improvement rate per arm', fontsize=8)
        ax.set_xlabel('Fraction of run elapsed', fontsize=7)
        ax.grid(alpha=0.25)
        ax.legend(frameon=False, fontsize=6)
    axes[0].set_ylabel('P(improve | arm)', fontsize=7)
    fig.suptitle('Payoff of each arm under random choice (solid) and inside PEO with DTS (dashed)',
                 fontsize=9)
    fig.tight_layout()
    savefig(fig, fig_dir, 'payoff_PEO')
    plt.close(fig)


# ==============================================================================
#  ENGINEERING
# ==============================================================================
def eng_run_v2(pname, seeds, args, cache_dir):
    """
    สำเนาของ pgm_engineering.run_one ที่ใช้ pgm_eo2 (bandit รุ่นใหม่)
    key ของ cache มีแท็ก bandit จึงไม่ชนกับผลของ PEO รุ่นเดิม
    """
    P = ENG.PROBLEMS[pname]
    key = cell_key('ENG', 'EO', pname, PEO, f'N{N_POP}', f'FE{args.eng_max_fes}',
                   f'ns{args.ns}', f'R{len(seeds)}', f'C{ENG.PENALTY:g}',
                   f'B{args.btag}')
    path = os.path.join(cache_dir, key + '.json')
    if not args.fresh:
        hit = load_json(path)
        if hit is not None:
            return hit
    F = ENG.penalized(pname)
    D = len(P['lb'])
    objs, feas, best_x, secs = [], [], None, 0.0
    best_feasible = np.inf
    for s_ in seeds:
        t0 = time.perf_counter()
        _, _, extra = eo_v2(F, P['lb'], P['ub'], D, N=N_POP, max_FEs=args.eng_max_fes,
                            VTR=-np.inf, seed=int(s_), active=PEO_ACTIVE, ns=args.ns,
                            rule=args.rule, memory=args.memory)
        secs += time.perf_counter() - t0
        x = extra.get('best_x')
        if x is None:
            objs.append(float('nan'))
            feas.append(False)
            continue
        x = np.asarray(x, dtype=float)
        f = P['obj'](x)
        ok = ENG.max_violation(pname, x) <= ENG.FEAS_TOL
        objs.append(float(f))
        feas.append(bool(ok))
        if ok and f < best_feasible:
            best_feasible = f
            best_x = x.tolist()
    objs = np.asarray(objs, dtype=float)
    feas = np.asarray(feas, dtype=bool)
    fv = objs[feas]
    out = dict(
        algo='EO', problem=pname, label=PEO, active=list(PEO_ACTIVE),
        bandit=args.btag, n_runs=len(seeds), n_feasible=int(feas.sum()),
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
    save_json(out, path, quiet=True)
    return out


def engineering(args, out):
    print(f"\n{'='*78}\n  ปัญหาวิศวกรรม  (runs={args.eng_runs}, MaxFEs={args.eng_max_fes:,}, "
          f"penalty={ENG.PENALTY:g})\n{'='*78}")
    ENG.verify()
    probs = list(ENG.PROBLEMS.keys())
    seeds_tab = make_seeds(1, len(probs), args.eng_runs)[0]
    shared = ensure_dir(SHARED_CELLS)          # ผลของ EO และ PEO รุ่นเดิม
    mine = ensure_dir(os.path.join(out, 'eng_cells'))
    rows, res = [], {}
    for pi, pname in enumerate(probs):
        base = ENG.run_one('EO', pname, (), seeds_tab[pi], N=N_POP,
                           max_FEs=args.eng_max_fes, ns=args.ns,
                           cache_dir=shared, fresh=False)
        old = ENG.run_one('EO', pname, PEO_ACTIVE, seeds_tab[pi], N=N_POP,
                          max_FEs=args.eng_max_fes, ns=args.ns,
                          cache_dir=shared, fresh=False)
        new = eng_run_v2(pname, seeds_tab[pi], args, mine)
        w_eo = ENG.paired_wilcoxon(new, base)
        w_v1 = ENG.paired_wilcoxon(new, old)
        res[pname] = dict(eo=base, v1=old, v2=new, w_eo=w_eo, w_v1=w_v1)
        print(f"\n    {pname}  (f* ที่รู้กัน {ENG.PROBLEMS[pname]['known_f']:.6g})")
        for lab, r in (('EO', base), ('PEO-v1', old), ('PEO', new)):
            print(f"      {lab:<7s} best={fmt(r['best'], '.6g'):>12s}  "
                  f"mean={fmt(r['mean'], '.6g'):>12s}  worst={fmt(r['worst'], '.6g'):>12s}"
                  f"  std={fmt(r['std'], '.3g'):>9s}  feasible={r['feasible_rate']*100:5.1f}%")
        print(f"      Wilcoxon PEO vs EO {w_eo[0]} (p={fmt(w_eo[1], '.3e')})   "
              f"PEO vs PEO-v1 {w_v1[0]} (p={fmt(w_v1[1], '.3e')})")
        for lab, r in (('baseline', base), (PEO_V1, old), (PEO, new)):
            is_new = lab == PEO
            rows.append([pname, lab, fmt(r['best'], '.10g'), fmt(r['mean'], '.10g'),
                         fmt(r['worst'], '.10g'), fmt(r['std'], '.6g'),
                         fmt(r['median'], '.10g'), r['n_feasible'], r['n_runs'],
                         fmt(r['feasible_rate'] * 100, '.1f'),
                         w_eo[0] if is_new else '', fmt(w_eo[1], '.3e') if is_new else '',
                         w_v1[0] if is_new else '', fmt(w_v1[1], '.3e') if is_new else '',
                         fmt(ENG.PROBLEMS[pname]['known_f'], '.10g')])
    write_csv(os.path.join(out, 'table_engineering.csv'),
              ['Problem', 'Config', 'Best', 'Mean', 'Worst', 'Std', 'Median',
               'nFeasible', 'nRuns', 'FeasiblePct', 'Wilcoxon(PEO vs EO)', 'p',
               'Wilcoxon(PEO vs PEO@v1)', 'p_v1', 'KnownBest'], rows)
    pick = lambda r: dict(best=r['best'], mean=r['mean'], worst=r['worst'],
                          std=r['std'], feasible=r['feasible_rate'])
    return {k: dict(wil=v['w_eo'][0], p=v['w_eo'][1], wil_v1=v['w_v1'][0],
                    p_v1=v['w_v1'][1], eo=pick(v['eo']), v1=pick(v['v1']),
                    peo=pick(v['v2']))
            for k, v in res.items()}


# ==============================================================================
#  SUMMARY TEXT
# ==============================================================================
def summary_lines(args, cells, R, summ, stats, h2h, path_rows, inter_rows,
                  pool_rows, arm_rows, eng, log, learn_sum=None):
    L = []
    s = summ[PEO]
    L.append('=' * 78)
    L.append('  PEO รอบ 2 (bandit ที่เรียนรู้ได้)  สรุปตัวเลขสำคัญ '
             '(ทุกตัวมาจากตารางใน folder นี้)')
    L.append('=' * 78)
    L.append(f"  เงื่อนไข: {len(cells)} cells, {args.runs} runs, MaxFEs {args.max_fes:,}, "
             f"VTR {args.vtr:g}, pop {N_POP}, ns {args.ns}")
    L.append(f"  bandit: {args.rule}, หน่วยความจำ {args.memory} การตัดสินใจ  "
             f"(PEO = รุ่นใหม่, {PEO_V1} = รุ่นเดิมจาก {args.old})")
    L.append(f"  baseline จับคู่ seed กับทุก config (seed hash ต่อ cell อยู่ใน cache)")
    L.append('')
    L.append('  [0] คำตอบหลัก: bandit ที่เรียนรู้ได้ทำให้ PEO ดีขึ้นหรือไม่')
    if learn_sum:
        for point, d in learn_sum.items():
            L.append(f"      {point:<5s} เลือก arm ที่ดีที่สุด  สุ่ม {d['chance']*100:4.1f}%  "
                     f"เดิม {d['v1']*100:4.1f}%  ใหม่ {d['v2']*100:4.1f}%  "
                     f"(ใหม่สูงกว่าเดิม {d['up']}/{d['n']} cell)")
    for lab, txt in ((PEO_V1, 'PEO ใหม่ เทียบ PEO เดิม'),
                     ('sign~frozen', 'PEO ใหม่ เทียบ sign เดียวกันไม่เรียนรู้')):
        h = h2h.get(lab)
        if h:
            g = f"{h['geo']:.3f}" if h['geo'] else '-'
            L.append(f"      {txt:<40s} W/T/L {h['wtl']}  Holm {h['wtl_h']}  "
                     f"ratio {g}  (ratio > 1 คือ PEO ใหม่เร็วกว่า)")
    s1 = summ.get(PEO_V1)
    if s1 and s1['geo'] and s['geo']:
        L.append(f"      speedup เทียบ EO: เดิม {s1['geo']:.3f}x -> ใหม่ {s['geo']:.3f}x   "
                 f"success ต่ำสุด เดิม {s1['min_sr']*100:.0f}% -> ใหม่ {s['min_sr']*100:.0f}%")
    if path_rows:
        lr = sum(r[5] for r in path_rows[1:])
        L.append(f"      ส่วนแบ่งของการเรียนรู้ใน log-speedup (ทุกขั้นหลัง sign~frozen) "
                 f"{lr*100:.1f}%  (รอบแรก 4.5%)")
    L.append('')
    L.append('  [1] PEO เทียบ EO')
    if s['geo']:
        L.append(f"      geo-mean speedup {s['geo']:.3f}x  ช่วง {s['lo']:.2f}-{s['hi']:.2f}x  "
                 f"บน {s['n']}/{len(cells)} cell")
    else:
        L.append(f"      ไม่มี cell ที่คำนวณ speedup ได้")
    L.append(f"      Wilcoxon W/T/L {s['wtl']}  หลัง Holm {s['wtl_h']}")
    L.append(f"      success ต่ำสุด {s['min_sr']*100:.0f}%  รันที่ไม่ถึง VTR รวม {s['fails']}")
    if s['worse']:
        L.append(f"      cell ที่ success ต่ำกว่า EO: " + ', '.join(
            f"{c} ({R[c][PEO]['success_rate']*100:.0f}% เทียบ "
            f"{R[c]['baseline']['success_rate']*100:.0f}%)" for c in s['worse']))
    L.append('')
    if stats:
        mr = sorted(zip(stats['labels'], stats['mean_ranks']), key=lambda t: t[1])
        L.append('  [2] Friedman (10 config หลัก)')
        L.append(f"      chi2={stats.get('friedman_chi2', float('nan')):.2f}  "
                 f"p={stats.get('friedman_p', float('nan')):.2e}  "
                 f"Iman-Davenport F={stats.get('iman_davenport_F', float('nan')):.2f}  "
                 f"CD={stats.get('CD', float('nan')):.3f}")
        L.append('      mean rank: ' + ', '.join(f"{l} {r:.2f}" for l, r in mr))
        L.append('')
    L.append('  [3] PEO เทียบทีละคู่ (W/T/L จากฝั่ง PEO, ratio = NFE อีกฝั่ง / NFE ของ PEO)')
    for lab in ALL:
        if lab == PEO:
            continue
        h = h2h[lab]
        g = f"{h['geo']:.3f}" if h['geo'] else '-'
        L.append(f"      vs {lab:<16s} {h['wtl']:>8s}  Holm {h['wtl_h']:>8s}  ratio {g}")
    L.append('')
    if path_rows:
        L.append('  [4] ความเร็วของ PEO มาจากไหน (ส่วนแบ่งของ log-speedup)')
        for a, b, m, st, cu, sh, w, wh, ms in path_rows:
            L.append(f"      {a:>12s} -> {b:<15s} x{st:.3f}  {sh*100:5.1f}%  "
                     f"W/T/L {w}  [{m}]")
        L.append('')
    if inter_rows:
        L.append('  [5] interaction')
        for a, b, n, o, p, r, sub, e in inter_rows:
            L.append(f"      {a:<15s} จริง {o:.3f}  ทำนาย {p:.3f}  จริง/ทำนาย {r:.3f}  "
                     f"sub-additive {sub}/{n}" + (f"  ตัดออก: {e}" if e else ''))
        L.append('')
    hurt = [r for r in pool_rows if r[4] < r[3]]
    L.append('  [6] pool เดี่ยวเทียบ pool ใน PEO')
    L.append(f"      pool เดี่ยว success ต่ำกว่า EO ใน {len(hurt)} cell: " +
             (', '.join(f"{r[0]}|D{r[2]} ({r[4]:.0f}% -> ใน PEO {r[7]:.0f}%)"
                        for r in hurt) if hurt else '-'))
    L.append(f"      PEO เทียบ gate+sign: {h2h['gate+sign']['wtl']}  "
             f"(Holm {h2h['gate+sign']['wtl_h']})")
    L.append('')
    if arm_rows:
        L.append('  [7] สัดส่วนที่เลือกแต่ละ arm: bandit เดิม -> ใหม่ '
                 '(อัตราดีขึ้นเมื่อสุ่มเลือก)')
        for point in ('sign', 'gate', 'pool'):
            sel = [r for r in arm_rows if r[0] == PEO and r[1] == 'ALL' and r[3] == point]
            old = {r[4]: r[5] for r in arm_rows if r[0] == PEO_V1 and r[1] == 'ALL'
                   and r[3] == point}
            pay = {r[4]: r[6] for r in arm_rows if r[0] == REF_PAYOFF[point]
                   and r[1] == 'ALL' and r[3] == point}
            L.append(f"      {point}: " + '  '.join(
                f"{r[4]} {old.get(r[4], float('nan'))*100:.1f}% -> {r[5]*100:.1f}% "
                f"({pay.get(r[4], float('nan'))*100:.1f}%)" for r in sel))
        L.append('')
    slg = summ.get('sign+lam+gate')
    if slg and slg['geo']:
        L.append('  [8] ข้อควรเขียนไว้ในเปเปอร์')
        L.append(f"      sign+lam+gate geo {slg['geo']:.3f}x บน {slg['n']} cell "
                 f"แต่ไม่ถึง VTR เลยใน: {', '.join(slg['never']) or '-'}  "
                 f"success ต่ำสุด {slg['min_sr']*100:.0f}%")
        L.append(f"      PEO จึงเป็นตัวที่เร็วที่สุดในกลุ่มที่ไม่ทำให้ cell ใดล้มทั้งหมด "
                 f"ไม่ใช่เร็วที่สุดโดยไม่มีเงื่อนไข")
        L.append('')
    if eng:
        L.append('  [9] ปัญหาวิศวกรรม (Wilcoxon จับคู่ seed บนรันที่ feasible ทั้งคู่)')
        for k, v in eng.items():
            L.append(f"      {k:<20s} mean EO {fmt(v['eo']['mean'], '.6g'):>11s}  "
                     f"PEO-v1 {fmt(v['v1']['mean'], '.6g'):>11s}  "
                     f"PEO {fmt(v['peo']['mean'], '.6g'):>11s}  "
                     f"W vs EO {v['wil']}  vs v1 {v['wil_v1']}  "
                     f"feasible {v['eo']['feasible']*100:.0f}/"
                     f"{v['v1']['feasible']*100:.0f}/{v['peo']['feasible']*100:.0f}%")
        L.append('')
    L.append('  [10] ความถูกต้องของข้อมูล')
    L.append(f"      cache ใหม่ {log['cache']}  รับผลเก่าหลังตรวจ seed แรก {log['adopted']}  "
             f"รันใหม่ {log['ran']}  ตรวจไม่ผ่าน {len(log['rejected'])}")
    chk = log['legacy_checks']
    bad = [x for x in chk if x[3] != x[4]]
    if chk:
        L.append(f"      trace รันซ้ำแล้วตรงกับผลเก่าทุกรัน {len(chk)-len(bad)}/{len(chk)} ชุด")
    L.append('      สถิติใช้ penalized NFE (รันที่ไม่ถึง VTR = MaxFEs) ต้องเขียน disclose')
    return L


if __name__ == '__main__':
    raise SystemExit(main())
