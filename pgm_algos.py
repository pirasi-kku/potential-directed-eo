# -*- coding: utf-8 -*-
"""
pgm_algos.py
============
Registry กลางของอัลกอริทึมในสายนี้ ทำให้ run_stage*.py ไม่ต้องรู้จัก
อัลกอริทึมเป็นรายตัว เพิ่มอัลกอริทึมใหม่โดยแก้ไฟล์นี้ไฟล์เดียว

VERSION: 1.0
"""

import os

from pgm_core import (
    run_trial, aggregate, cell_key, load_json, save_json, bench_fingerprint,
)
from pgm_eo import (
    eo, EO_POINTS, EO_POINT_NAMES, EO_REPARAM, EO_EXTENSION,
    EO_SINGLES, EO_LEGACY,
)
from pgm_woa import (
    woa, WOA_POINTS, WOA_POINT_NAMES, WOA_REPARAM, WOA_EXTENSION,
    WOA_SINGLES, WOA_LEGACY,
)

VERSION = "1.0"

ALGOS = {
    'EO': dict(
        fn=eo,
        paper='Faramarzi et al. 2019, Knowledge-Based Systems 191:105190',
        points=EO_POINTS,
        names=EO_POINT_NAMES,
        reparam=EO_REPARAM,
        extension=EO_EXTENSION,
        singles=EO_SINGLES,
        legacy=EO_LEGACY,
        pop=50,
        guided_name='PEO',
    ),
    'WOA': dict(
        fn=woa,
        paper='Mirjalili & Lewis 2016, Advances in Engineering Software 95:51-67',
        points=WOA_POINTS,
        names=WOA_POINT_NAMES,
        reparam=WOA_REPARAM,
        extension=WOA_EXTENSION,
        singles=WOA_SINGLES,
        legacy=WOA_LEGACY,
        pop=30,
        guided_name='PWOA',
    ),
}


def resolve_algos(args):
    if getattr(args, 'algos', None):
        names = [s.strip().upper() for s in args.algos.split(',') if s.strip()]
        bad = [n for n in names if n not in ALGOS]
        if bad:
            raise KeyError(f"unknown algorithm(s): {bad}")
        return names
    return list(ALGOS.keys())


def pop_for(algo, args):
    """ขนาดประชากร: --pop ถ้าระบุ ไม่งั้นใช้ค่าประจำอัลกอริทึม"""
    if getattr(args, 'pop', None) and args.pop != 50:
        return args.pop
    return ALGOS[algo]['pop']


def config_label(active):
    return 'baseline' if not active else '+'.join(active)


def run_config(algo, fname, D, active, seeds, *, N, max_FEs, VTR, ns,
               cache_dir=None, fresh=False):
    """
    รันหนึ่ง config (algo, function, dim, ชุดจุด guidance) ครบทุก seed
    คืน dict จาก aggregate() พร้อม nfe_list ต่อรัน (ไว้ทำสถิติ paired ภายหลัง)

    ใช้ cache ต่อ cell เพื่อให้รันต่อได้เมื่อ kernel ของ Spyder หลุด
    key ของ cache ผูกกับทุกพารามิเตอร์ที่เปลี่ยนผลลัพธ์ เปลี่ยนค่าแล้วจะไม่
    หยิบของเก่ามาใช้ผิด
    """
    label = config_label(active)
    path = None
    roots = ([cache_dir] if isinstance(cache_dir, str)
             else list(cache_dir or []))
    if roots:
        # fingerprint ของฟังก์ชันอยู่ใน key ด้วย ถ้าสูตรหรือขอบเขตเปลี่ยน
        # ไฟล์ cache เก่าจะไม่ถูกหยิบมาใช้โดยอัตโนมัติ
        key = cell_key(algo, fname, f'D{D}', label,
                       f'N{N}', f'FE{max_FEs}', f'V{VTR:g}',
                       f'ns{ns}', f'R{len(seeds)}',
                       f'fp{bench_fingerprint(fname)}')
        fn_name = key + '.json'
        path = os.path.join(roots[0], fn_name)
        if not fresh:
            for r in roots:
                hit = load_json(os.path.join(r, fn_name))
                if hit is not None:
                    hit['_cached'] = True
                    return hit

    fn = ALGOS[algo]['fn']
    trials = []
    for s in seeds:
        trials.append(run_trial(fn, fname, D, N=N, max_FEs=max_FEs, VTR=VTR,
                                seed=int(s), active=active, ns=ns))

    st = aggregate(trials, max_FEs=max_FEs)
    st.update(
        algo=algo, function=fname, D=D, active=list(active), label=label,
        N=N, max_FEs=max_FEs, VTR=VTR, ns=ns,
        nfe_list=[t['nfe_to_vtr'] for t in trials],
        final_list=[t['best_fitness'] for t in trials],
        _cached=False,
    )
    if path:
        save_json(st, path, quiet=True)
    return st


if __name__ == '__main__':
    print(f"pgm_algos {VERSION}")
    for k, v in ALGOS.items():
        print(f"\n  {k}  ->  {v['guided_name']}   (pop={v['pop']})")
        print(f"    {v['paper']}")
        print(f"    reparametrization : {', '.join(v['reparam'])}")
        print(f"    extension         : {', '.join(v['extension'])}")
