# -*- coding: utf-8 -*-
"""
run_stage2.py
=============
Design stage B — ablation ชั้น A: เปิด guidance ทีละจุด

ตอบคำถามเดียว: จุดไหนช่วยเมื่อใช้เดี่ยว ๆ
วัดด้วย speedup = median NFE-to-VTR ของ baseline หารด้วยของ variant
รันเฉพาะ cell ที่ stage 1 บอกว่า baseline ไปถึง VTR ได้

ทำไมไม่ใช้ full factorial
------------------------
EO มี 7 จุด WOA มี 7 จุด full factorial คือ 2^7 = 128 ชุดต่ออัลกอริทึม
ชั้น A (เปิดทีละจุด) ใช้แค่ 7 ชุด แล้วส่งเฉพาะจุดที่ผ่านไปรวมกันใน stage 3
แบบ forward selection จำนวนรันจึงโตเชิงเส้นไม่ใช่เอ็กซ์โพเนนเชียล

ทุก config ในหนึ่ง cell ใช้ seed ชุดเดียวกัน (common random numbers)
ลดความแปรปรวนของการเปรียบเทียบ และทำให้ทำ Wilcoxon แบบจับคู่ได้ภายหลัง
เพราะเก็บ nfe_list ต่อรันไว้ด้วย

การรัน
    %runfile run_stage2.py
    %runfile run_stage2.py --args "--profile screen --algos EO"

Output
    results/stage2/cells/*.json
    results/stage2/stage2_<ts>.json   + stage2_latest.json
    results/stage2/stage2_<ts>.log

VERSION: 1.0
"""

import os
import numpy as np

from pgm_core import (
    Tee, ensure_dir, cache_dirs, save_json, load_json, stamp, geo_mean, speedup,
    spyder_args, make_seeds,
)
from pgm_algos import ALGOS, resolve_algos, pop_for, run_config

VERSION = "1.0"

OUT_BASE = os.path.join('results', 'stage2')
STAGE1_LATEST = os.path.join('results', 'stage1', 'stage1_latest.json')

# จุดจะ "ผ่าน" เมื่อ geo-mean speedup เกินค่านี้ และไม่ทำ success rate แย่ลง
PASS_GAIN = 1.05


def max_success_drop(n_runs):
    """
    เพดาน success drop ที่ยอมรับได้
    ค่าคงที่ 5% ใช้ไม่ได้กับ n_runs น้อย เพราะความละเอียดของ success rate
    คือ 1/n_runs ที่ 15 runs การพลาดรันเดียวคิดเป็น 6.67% ซึ่งเกิน 5% ทันที
    ทำให้เกณฑ์กลายเป็น 'ห้ามพลาดแม้รันเดียว' โดยไม่ได้ตั้งใจ
    สูตรนี้อนุญาตให้พลาดได้ราวหนึ่งรันเสมอ และลู่เข้า 5% เมื่อ n_runs ใหญ่
    """
    return max(0.05, 1.5 / max(1, n_runs))


def parse_cell(key):
    fname, dpart = key.split('|')
    return fname, int(dpart[1:])


def main():
    args = spyder_args(default_profile='screen')
    algos = resolve_algos(args)
    cache = cache_dirs()
    ts = stamp()

    s1 = load_json(STAGE1_LATEST)
    if s1 is None:
        raise SystemExit(
            f"ไม่พบ {STAGE1_LATEST}\n"
            f"  ต้องรัน run_stage1.py ก่อน เพื่อให้รู้ว่า cell ไหน baseline\n"
            f"  ไปถึง VTR ได้ สคริปต์นี้ไม่เดาเองเพราะถ้าเดาผิดจะได้ speedup\n"
            f"  ที่คำนวณจาก cell ที่ baseline ไปไม่ถึงเป้า ซึ่งไร้ความหมาย")

    with Tee(os.path.join(OUT_BASE, f'stage2_{ts}.log')):
        print(f"Design stage B — single-point ablation   ({ts})")
        drop_cap = max_success_drop(args.runs)
        print(f"  profile={args.profile}  runs={args.runs}  "
              f"MaxFEs={args.max_fes}  VTR={args.vtr:g}  ns={args.ns}")
        print(f"  เกณฑ์ผ่าน: geo >= {PASS_GAIN}  และ success ตกไม่เกิน "
              f"{drop_cap*100:.1f}% (= {drop_cap*args.runs:.1f} รันจาก {args.runs})")
        print(f"  stage1: {s1['timestamp']}  "
              f"(profile={s1['config']['profile']}, runs={s1['config']['runs']})")
        if s1['config']['max_FEs'] != args.max_fes:
            print(f"  [เตือน] stage1 ใช้ MaxFEs={s1['config']['max_FEs']} "
                  f"แต่ stage2 ใช้ {args.max_fes}")
            print(f"          cell ที่ stage1 บอกว่าใช้ได้ อาจไปไม่ถึง VTR "
                  f"ที่ค่านี้ ดู success rate ของ baseline ประกอบ")
        print("=" * 72)

        out = {'version': VERSION, 'timestamp': ts,
               'stage1_timestamp': s1['timestamp'],
               'config': dict(profile=args.profile, runs=args.runs,
                              max_FEs=args.max_fes, VTR=args.vtr, ns=args.ns,
                              pass_gain=PASS_GAIN, drop_cap=drop_cap),
               'results': {}, 'ranking': {}, 'passed': {}}

        for algo in algos:
            cells = s1['usable'].get(algo, [])
            if not cells:
                print(f"\n  {algo}: stage1 ไม่มี cell ที่ใช้ได้ ข้าม")
                out['results'][algo] = {}
                out['passed'][algo] = []
                continue

            N = pop_for(algo, args)
            names = ALGOS[algo]['names']
            singles = ALGOS[algo]['singles']
            configs = [('baseline', ())] + [(n, singles[n]) for n in names]

            print(f"\n  {algo}  (pop={N})  cells={len(cells)}  "
                  f"configs={len(configs)}  "
                  f"= {len(cells) * len(configs) * args.runs} รัน")
            if args.dry_run:
                continue

            seeds_tab = make_seeds(1, len(cells), args.runs)
            out['results'][algo] = {}

            for ci, key in enumerate(cells):
                fname, D = parse_cell(key)
                seeds = seeds_tab[0][ci]
                row = {}
                for label, active in configs:
                    row[label] = run_config(
                        algo, fname, D, active, seeds,
                        N=N, max_FEs=args.max_fes, VTR=args.vtr, ns=args.ns,
                        cache_dir=cache, fresh=args.fresh)
                base = row['baseline']
                for label in row:
                    row[label]['speedup'] = (None if label == 'baseline'
                                             else speedup(base, row[label]))
                out['results'][algo][key] = row

                bn = f"{base['median_nfe']:.0f}" if base['median_nfe'] else '—'
                print(f"\n    {fname}  D={D}   baseline medNFE={bn}  "
                      f"success={base['success_rate']*100:.0f}%")
                for label, _ in configs[1:]:
                    r = row[label]
                    sp = r['speedup']
                    sps = f"{sp:.2f}x" if sp else '—'
                    mn = f"{r['median_nfe']:.0f}" if r['median_nfe'] else '—'
                    flag = ''
                    if r['success_rate'] < base['success_rate'] - drop_cap:
                        flag = '  [success ตก]'
                    print(f"      {label:<8s} medNFE={mn:>8s}  "
                          f"success={r['success_rate']*100:5.1f}%  "
                          f"speedup={sps:>7s}{flag}")

            # ---- สรุปต่อจุด ----
            rank = []
            for name in names:
                sps, drops = [], []
                for key in cells:
                    row = out['results'][algo][key]
                    sps.append(row[name]['speedup'])
                    drops.append(row['baseline']['success_rate']
                                 - row[name]['success_rate'])
                gm = geo_mean(sps)
                worst_drop = max(drops) if drops else 0.0
                ok = (gm is not None and gm >= PASS_GAIN
                      and worst_drop <= drop_cap)
                rank.append(dict(point=name, geo_speedup=gm,
                                 worst_success_drop=float(worst_drop),
                                 n_cells=len([s for s in sps if s]),
                                 extension=(name in ALGOS[algo]['extension']),
                                 passed=bool(ok)))
            rank.sort(key=lambda r: (r['geo_speedup'] or 0.0), reverse=True)
            out['ranking'][algo] = rank
            out['passed'][algo] = [r['point'] for r in rank if r['passed']]

            print(f"\n    สรุป {algo}  (geo-mean speedup ข้ามทุก cell)")
            for r in rank:
                g = f"{r['geo_speedup']:.3f}x" if r['geo_speedup'] else '—'
                kind = 'ext   ' if r['extension'] else 'reparam'
                mark = 'ผ่าน' if r['passed'] else '-'
                print(f"      {r['point']:<8s} {kind}  {g:>8s}  "
                      f"success drop สูงสุด {r['worst_success_drop']*100:5.1f}%  {mark}")
            print(f"    -> ส่งต่อ stage 3: "
                  f"{', '.join(out['passed'][algo]) or '(ไม่มีจุดใดผ่าน)'}")

        if args.dry_run:
            print("\n  --dry-run จึงยังไม่รันอะไร และไม่เขียนทับผลเดิม")
            return
        save_json(out, os.path.join(OUT_BASE, f'stage2_{ts}.json'))
        save_json(out, os.path.join(OUT_BASE, 'stage2_latest.json'))
        print(f"\n  run_stage3.py จะอ่าน stage2_latest.json โดยอัตโนมัติ")


if __name__ == '__main__':
    main()
