# -*- coding: utf-8 -*-
"""
run_stage1.py
=============
Design stage A — baseline ไปถึง VTR ได้หรือไม่

ทำไมต้องมีขั้นนี้ก่อน
--------------------
ถ้า baseline ไปไม่ถึง VTR ในฟังก์ชันไหน NFE-to-VTR ของฟังก์ชันนั้นไม่มีค่า
ให้วัด และการเทียบ speedup จะไร้ความหมาย ฟังก์ชันแบบนั้นต้องตัดออกจาก
ขั้นต่อไป แล้วเขียนอธิบายในเปเปอร์ว่าเป็นข้อจำกัดของ baseline ไม่ใช่ของ guidance
(กรณีที่เคยเจอ: EO ไปไม่ถึง VTR=1e-8 บน Rosenbrock แม้ขยายเป็น 8 เท่า
 Rosenbrock จึงถูกตัดออกจากสายนี้ทั้งหมดและไม่อยู่ใน BENCH ตั้งแต่ต้น)

การรัน (Spyder กด Run ได้เลย)
    %runfile run_stage1.py

ตัวอย่างการจำกัดขอบเขต
    %runfile run_stage1.py --args "--profile screen"
    %runfile run_stage1.py --args "--algos EO --funcs F16_Sphere,F07_Rastrigin"

Output
    results/stage1/cells/*.json       cache ต่อ cell (รันต่อได้เมื่อ kernel หลุด)
    results/stage1/stage1_<ts>.json   ผลรวม + รายชื่อฟังก์ชันที่ใช้ได้
    results/stage1/stage1_<ts>.log

VERSION: 1.0
"""

import os
import numpy as np

from pgm_core import (
    BENCH, Tee, ensure_dir, cache_dirs, save_json, stamp,
    spyder_args, resolve_funcs, resolve_dims, make_seeds,
)
from pgm_algos import ALGOS, resolve_algos, pop_for, run_config

VERSION = "1.0"

# เกณฑ์ว่าฟังก์ชันนั้นใช้ได้ใน stage ถัดไป
SUCCESS_THRESHOLD = 0.90

OUT_BASE = os.path.join('results', 'stage1')


def main():
    args = spyder_args(default_profile='paper')
    algos = resolve_algos(args)
    funcs = resolve_funcs(args)
    cache = cache_dirs()
    ts = stamp()

    with Tee(os.path.join(OUT_BASE, f'stage1_{ts}.log')):
        print(f"Design stage A — baseline VTR reachability   ({ts})")
        print(f"  profile={args.profile}  runs={args.runs}  "
              f"MaxFEs={args.max_fes}  VTR={args.vtr:g}")
        print(f"  algos={algos}")
        print(f"  functions={len(funcs)}")

        cells = sum(len(resolve_dims(args, f)) for f in funcs) * len(algos)
        print(f"  จำนวน cell ทั้งหมด {cells}  "
              f"= {cells * args.runs} รัน  (cache เดิมจะถูกข้าม)")
        if args.dry_run:
            print("\n  --dry-run จึงยังไม่รันอะไร")
            return None
        print("=" * 72)

        out = {'version': VERSION, 'timestamp': ts,
               'config': dict(profile=args.profile, runs=args.runs,
                              max_FEs=args.max_fes, VTR=args.vtr, ns=args.ns,
                              success_threshold=SUCCESS_THRESHOLD),
               'results': {}, 'usable': {}}

        for algo in algos:
            N = pop_for(algo, args)
            seeds_tab = make_seeds(1, len(funcs), args.runs)
            print(f"\n  {algo}  (pop={N}, {ALGOS[algo]['paper']})")
            out['results'][algo] = {}
            usable = []

            for fi, fname in enumerate(funcs):
                for D in resolve_dims(args, fname):
                    st = run_config(algo, fname, D, (), seeds_tab[0][fi],
                                    N=N, max_FEs=args.max_fes, VTR=args.vtr,
                                    ns=args.ns, cache_dir=cache,
                                    fresh=args.fresh)
                    key = f'{fname}|D{D}'
                    out['results'][algo][key] = st

                    good = st['success_rate'] >= SUCCESS_THRESHOLD
                    if good:
                        usable.append(key)
                    med = f"{st['median_nfe']:.0f}" if st['median_nfe'] else '—'
                    tag = 'OK' if good else 'EXCLUDE'
                    mark = ' (cache)' if st.get('_cached') else ''
                    print(f"    {fname:<22s} D={D:<4d} "
                          f"success={st['success_rate']*100:5.1f}%  "
                          f"medNFE={med:>8s}  medFinal={st['median_final']:.2e}  "
                          f"[{tag}]{mark}")

            out['usable'][algo] = usable
            n_all = sum(len(resolve_dims(args, f)) for f in funcs)
            print(f"    -> ใช้ได้ {len(usable)}/{n_all} cell")

        print("\n" + "=" * 72)
        print("  สรุป")
        for algo in algos:
            n_all = sum(len(resolve_dims(args, f)) for f in funcs)
            ex = [k for k in out['results'][algo] if k not in out['usable'][algo]]
            print(f"    {algo}: ใช้ได้ {len(out['usable'][algo])}/{n_all}")
            if ex:
                print(f"      ตัดออก: {', '.join(ex)}")
                print(f"      (ต้องเขียนในเปเปอร์ว่าเป็นข้อจำกัดของ baseline)")

        path = save_json(out, os.path.join(OUT_BASE, f'stage1_{ts}.json'))
        save_json(out, os.path.join(OUT_BASE, 'stage1_latest.json'))
        print(f"\n  run_stage2.py จะอ่าน stage1_latest.json โดยอัตโนมัติ")
    return path


if __name__ == '__main__':
    main()
