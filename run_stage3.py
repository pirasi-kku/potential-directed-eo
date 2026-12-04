# -*- coding: utf-8 -*-
"""
run_stage3.py
=============
Design stage C — ชั้น B: รวมจุดที่ผ่าน stage 2 แบบ forward selection

วิธี
----
เริ่มจากชุดว่าง แล้ววนเพิ่มทีละจุด เลือกจุดที่ทำให้ geo-mean speedup สูงสุด
หยุดเมื่อรอบนั้นไม่มีจุดไหนทำให้ดีขึ้นเกิน MIN_GAIN หรือครบ MAX_POINTS
ผลลัพธ์คือดีไซน์ที่ล็อกสำหรับเปเปอร์

จุดชนิด extension จะถูกบันทึกแยกในผลลัพธ์เสมอ ถ้าดีไซน์สุดท้ายมี extension
อยู่ด้วย ต้องรายงานเป็นการเปลี่ยนตัวอัลกอริทึม ไม่ใช่แค่เปลี่ยนวิธีสุ่ม

ข้อควรระวังที่ควรดูในผล
----------------------
EO: ถ้า lam ถูกเลือก ให้ดูว่ามันไปกินผลของ sign หรือไม่ เพราะทั้งคู่อยู่ใน F
WOA: r1 กำหนด |A| ซึ่งกำหนดสวิตช์ asw อยู่แล้ว ถ้าทั้งคู่ถูกเลือกพร้อมกัน
     แปลว่า forward selection เห็นประโยชน์เกินความซ้ำซ้อน ควรตรวจด้วยตา

การรัน
    %runfile run_stage3.py
    %runfile run_stage3.py --args "--profile screen --algos WOA --max-points 3"

Output
    results/stage3/cells/*.json
    results/stage3/stage3_<ts>.json   + stage3_latest.json
    results/stage3/stage3_<ts>.log

VERSION: 1.0
"""

import os
import numpy as np

from pgm_core import (
    Tee, ensure_dir, cache_dirs, save_json, load_json, stamp, geo_mean, speedup,
    spyder_args, make_seeds,
)
from pgm_algos import ALGOS, resolve_algos, pop_for, run_config, config_label

VERSION = "1.0"

OUT_BASE = os.path.join('results', 'stage3')
STAGE2_LATEST = os.path.join('results', 'stage2', 'stage2_latest.json')

MIN_GAIN = 1.02          # ต้องดีขึ้นอย่างน้อยเท่านี้จึงจะรับจุดเพิ่ม


def max_success_drop(n_runs):
    """ดูคำอธิบายใน run_stage2.py — เพดานผูกกับจำนวนรัน"""
    return max(0.05, 1.5 / max(1, n_runs))


def parse_cell(key):
    fname, dpart = key.split('|')
    return fname, int(dpart[1:])


def sweep(algo, active, cells, seeds_tab, args, cache):
    """รัน active หนึ่งชุดข้ามทุก cell คืน dict ของผลต่อ cell"""
    N = pop_for(algo, args)
    detail = {}
    for ci, key in enumerate(cells):
        fname, D = parse_cell(key)
        detail[key] = run_config(
            algo, fname, D, active, seeds_tab[0][ci],
            N=N, max_FEs=args.max_fes, VTR=args.vtr, ns=args.ns,
            cache_dir=cache, fresh=args.fresh)
    return detail


def evaluate(algo, active, cells, seeds_tab, baselines, args, cache):
    """คืน (geo-mean speedup, worst success drop) ของ active เทียบ baselines"""
    detail = sweep(algo, active, cells, seeds_tab, args, cache)
    sps, drops = [], []
    for key in cells:
        base, st = baselines[key], detail[key]
        st['speedup'] = speedup(base, st)
        sps.append(st['speedup'])
        drops.append(base['success_rate'] - st['success_rate'])
    return geo_mean(sps), (max(drops) if drops else 0.0), detail


def main():
    args = spyder_args(
        default_profile='screen',
        extra=[('--max-points', dict(type=int, default=4))])
    algos = resolve_algos(args)
    cache = cache_dirs()
    ts = stamp()

    s2 = load_json(STAGE2_LATEST)
    if s2 is None:
        raise SystemExit(f"ไม่พบ {STAGE2_LATEST}\n  ต้องรัน run_stage2.py ก่อน")

    with Tee(os.path.join(OUT_BASE, f'stage3_{ts}.log')):
        print(f"Design stage C — forward selection   ({ts})")
        drop_cap = max_success_drop(args.runs)
        print(f"  profile={args.profile}  runs={args.runs}  "
              f"MaxFEs={args.max_fes}  ns={args.ns}  max_points={args.max_points}")
        print(f"  เพดาน success drop {drop_cap*100:.1f}% "
              f"(= {drop_cap*args.runs:.1f} รันจาก {args.runs})")
        print(f"  stage2: {s2['timestamp']}")
        print("=" * 72)

        out = {'version': VERSION, 'timestamp': ts,
               'stage2_timestamp': s2['timestamp'],
               'config': dict(profile=args.profile, runs=args.runs,
                              max_FEs=args.max_fes, VTR=args.vtr, ns=args.ns,
                              min_gain=MIN_GAIN, max_points=args.max_points,
                              drop_cap=drop_cap),
               'trace': {}, 'locked': {}}

        for algo in algos:
            cand = list(s2['passed'].get(algo, []))
            cells = list(s2['results'].get(algo, {}).keys())
            if not cand or not cells:
                print(f"\n  {algo}: ไม่มีจุดที่ผ่าน stage 2 หรือไม่มี cell ข้าม")
                out['locked'][algo] = []
                continue

            k = min(args.max_points, len(cand))
            est = sum(len(cand) - r for r in range(k)) * len(cells) * args.runs
            print(f"\n  {algo}  candidates={cand}  cells={len(cells)}")
            print(f"    ประเมินสูงสุดราว {est} รัน (ยังไม่หัก cache)")
            if args.dry_run:
                continue

            seeds_tab = make_seeds(1, len(cells), args.runs)
            baselines = {key: s2['results'][algo][key]['baseline']
                         for key in cells}

            # baseline ของ stage 2 อาจมาจากพารามิเตอร์คนละชุด ถ้าต่างต้องรันใหม่
            # ไม่งั้น speedup จะเทียบข้ามเงื่อนไขซึ่งไม่มีความหมาย
            if (s2['config']['max_FEs'] != args.max_fes
                    or s2['config']['runs'] != args.runs
                    or s2['config']['ns'] != args.ns):
                print(f"    [เตือน] พารามิเตอร์ต่างจาก stage 2 รัน baseline ใหม่")
                baselines = sweep(algo, (), cells, seeds_tab, args, cache)

            current, cur_gm = (), 1.0
            trace = []
            remaining = list(cand)

            for step in range(k):
                best = None
                for c in remaining:
                    trial = current + (c,)
                    gm, drop, _ = evaluate(algo, trial, cells, seeds_tab,
                                           baselines, args, cache)
                    gms = f"{gm:.3f}x" if gm else '—'
                    ok = (gm is not None and drop <= drop_cap)
                    print(f"      รอบ {step+1}: {config_label(trial):<28s} "
                          f"geo={gms:>8s}  drop={drop*100:5.1f}%"
                          f"{'' if ok else '  [success ตก]'}")
                    if ok and (best is None or gm > best[1]):
                        best = (c, gm, drop)

                if best is None or best[1] < cur_gm * MIN_GAIN:
                    why = ('ไม่มีจุดที่ไม่ทำให้ success ตก' if best is None
                           else f"ดีขึ้นไม่ถึง {MIN_GAIN:.2f}x")
                    print(f"      หยุดที่รอบ {step+1}: {why}")
                    break

                c, gm, drop = best
                current = current + (c,)
                cur_gm = gm
                remaining.remove(c)
                trace.append(dict(step=step + 1, added=c,
                                  active=list(current), geo_speedup=gm,
                                  worst_success_drop=float(drop)))
                print(f"      -> รับ '{c}'  ชุดปัจจุบัน {config_label(current)}  "
                      f"geo={gm:.3f}x")

            out['trace'][algo] = trace
            ext = [c for c in current if c in ALGOS[algo]['extension']]
            out['locked'][algo] = dict(
                active=list(current),
                label=config_label(current),
                geo_speedup=cur_gm,
                extension_points=ext,
                guided_name=ALGOS[algo]['guided_name'],
            )

            if current:
                print(f"\n    ดีไซน์ที่ล็อกสำหรับ {ALGOS[algo]['guided_name']}: "
                      f"{config_label(current)}")
                print(f"      geo-mean speedup = {cur_gm:.3f}x")
            else:
                print(f"\n    {ALGOS[algo]['guided_name']}: ไม่มีจุดใดถูกรับ")
            if ext:
                print(f"      มี extension อยู่ด้วย: {', '.join(ext)}")
                print(f"      ต้องรายงานเป็นการเปลี่ยนตัวอัลกอริทึม "
                      f"ไม่ใช่แค่เปลี่ยนวิธีสุ่ม")

        print("\n" + "=" * 72)
        print("  ดีไซน์ที่ล็อก")
        for algo in algos:
            lk = out['locked'].get(algo)
            if isinstance(lk, dict) and lk.get('active'):
                print(f"    {lk['guided_name']:<6s} = {lk['label']}  "
                      f"({lk['geo_speedup']:.3f}x)")
            else:
                print(f"    {algo}: ไม่มีจุดใดถูกรับ")

        if args.dry_run:
            print("\n  --dry-run จึงยังไม่รันอะไร และไม่เขียนทับผลเดิม")
            return
        save_json(out, os.path.join(OUT_BASE, f'stage3_{ts}.json'))
        save_json(out, os.path.join(OUT_BASE, 'stage3_latest.json'))
        print(f"\n  ขั้นถัดไปคือตารางเปรียบเทียบหลักของเปเปอร์ "
              f"ที่ --profile paper ด้วยดีไซน์นี้")


if __name__ == '__main__':
    main()
