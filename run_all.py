# -*- coding: utf-8 -*-
"""
run_all.py
==========
ต่อสเตจ 1 ถึง 4 ให้จบในคำสั่งเดียว

สี่สเตจรันพร้อมกันไม่ได้ เพราะกินผลของกันและกันเป็นทอด ๆ
    stage1  ->  stage2  ->  stage3  ->  stage4
                                  '->  stage5 (ปัญหาวิศวกรรม)
    (usable cells)  (คัดจุดเดี่ยว)  (รวมจุด)  (ตารางเปเปอร์)

stage5 ใช้ดีไซน์ที่ stage3 ล็อก และมีค่าตั้งต้นของตัวเอง (30 runs, 20,000 FEs)
ตามที่เปเปอร์ EVO ใช้กับปัญหาวิศวกรรม จึงไม่ขึ้นกับโปรไฟล์ของสเตจอื่น
สคริปต์นี้จึงรันเรียงกันให้อัตโนมัติ ไม่ใช่ขนานกัน หยุดทันทีเมื่อสเตจใดล้ม

โปรไฟล์ต่อสเตจ
--------------
ค่าเริ่มต้นแยกโปรไฟล์ตามหน้าที่ของแต่ละสเตจ

ทุกสเตจใช้ paper เหมือนกันหมด

เคยตั้ง stage2/3 ไว้ที่ screen เพื่อประหยัดเวลา แต่มันผิด เพราะ stage1 คัด cell
ที่ 150,000 FEs ส่วน screen รันที่ 50,000 cell ที่ baseline ต้องใช้ระหว่างสองค่านั้น
จึงหลุดจากการคำนวณ speedup แบบเงียบ ๆ ตอนคัดดีไซน์ ผลคือดีไซน์ที่ล้มเหลวใน cell
เหล่านั้นไม่เคยถูกลงโทษ และเล็ดลอดมาเป็นดีไซน์ที่ล็อก (เกิดขึ้นจริงกับ EO บน
F14 Schwefel 2.4 D=50 ซึ่ง sign+lam+gate ได้ success 0% ขณะที่ baseline ได้ 100%)

การคัดดีไซน์ต้องวัดที่เงื่อนไขเดียวกับที่ใช้คัด cell เสมอ

เปลี่ยนได้ด้วย --p1 --p2 --p3 --p4 เช่น --p2 paper --p3 paper

การรัน
------
    %runfile run_all.py --args "--dry-run"        ดูแผนและจำนวนรันทุกสเตจก่อน
    %runfile run_all.py                           รันทั้งสี่สเตจ
    %runfile run_all.py --args "--algos EO"       ทีละอัลกอริทึม
    %runfile run_all.py --args "--from 2"         เริ่มที่ stage2 (ข้ามที่เสร็จแล้ว)

รันซ้ำได้เสมอ เพราะทุกสเตจอ่าน cache ต่อ cell ถ้า kernel หลุดกลางทาง
สั่งใหม่แล้วมันจะข้ามส่วนที่เสร็จไปเอง

VERSION: 1.0
"""

import os
import sys
import glob
import json
import time
import subprocess
import argparse

from pgm_core import PROFILES, load_json

VERSION = "1.0"

STAGES = [
    (1, 'run_stage1.py', 'paper',  'หา usable cells จาก baseline'),
    (2, 'run_stage2.py', 'paper',  'คัดจุด guidance ทีละจุด'),
    (3, 'run_stage3.py', 'paper',  'รวมจุดแบบ forward selection'),
    (4, 'run_stage4.py', 'paper',  'ตารางหลัก + ablation + สถิติ'),
    (5, 'pgm_engineering.py', 'paper', 'ปัญหาวิศวกรรมที่มีข้อจำกัด'),
]

CACHE_GLOB = os.path.join('results', '**', 'cells', '*.json')

# ไฟล์ผลล่าสุดของแต่ละสเตจ
LATEST = {
    1: os.path.join('results', 'stage1', 'stage1_latest.json'),
    2: os.path.join('results', 'stage2', 'stage2_latest.json'),
    3: os.path.join('results', 'stage3', 'stage3_latest.json'),
    4: os.path.join('results', 'stage4', 'stage4_latest.json'),
    5: os.path.join('results', 'engineering', 'engineering_latest.json'),
}

# สเตจไหนกินผลของสเตจไหน และเก็บ timestamp ของต้นทางไว้ใต้คีย์อะไร
UPSTREAM = {
    2: [(1, 'stage1_timestamp')],
    3: [(2, 'stage2_timestamp')],
    4: [(1, 'stage1_timestamp'), (3, 'stage3_timestamp')],
    5: [(3, 'stage3_timestamp')],
}


def _latest(n):
    return load_json(LATEST[n])


def needs_run(n, want_profile):
    """
    ตัดสินว่าสเตจนี้ต้องรันใหม่หรือไม่ คืน (ต้องรัน, เหตุผล)

    เงื่อนไขที่ถือว่าต้องรันใหม่
      - ยังไม่เคยรัน
      - เคยรันแต่คนละโปรไฟล์ หรือคนละจำนวนรัน หรือคนละ MaxFEs
      - ผลของสเตจต้นทางใหม่กว่าที่สเตจนี้เคยใช้
    """
    d = _latest(n)
    if d is None:
        return True, 'ยังไม่เคยรัน'

    if n <= 4:
        cfg = d.get('config', {})
        want = PROFILES[want_profile]
        if cfg.get('profile') != want_profile:
            return True, f"เคยรันที่ {cfg.get('profile')} ต้องการ {want_profile}"
        if cfg.get('runs') != want['runs']:
            return True, f"จำนวนรันไม่ตรง ({cfg.get('runs')} เทียบ {want['runs']})"
        if cfg.get('max_FEs') != want['max_fes']:
            return True, f"MaxFEs ไม่ตรง ({cfg.get('max_FEs')} เทียบ {want['max_fes']})"

    for up, key in UPSTREAM.get(n, []):
        u = _latest(up)
        if u is None:
            continue
        if d.get(key) != u.get('timestamp'):
            return True, f'ผลของ stage{up} ใหม่กว่าที่สเตจนี้เคยใช้'

    return False, 'ผลล่าสุดตรงเงื่อนไขแล้ว'


def seconds_per_run():
    """
    ประมาณเวลาต่อหนึ่งรันจาก cache ที่มีอยู่แล้วบนเครื่องนี้
    คืน (วินาทีต่อรัน, จำนวน cell ที่ใช้ประมาณ) หรือ (None, 0) ถ้ายังไม่มีข้อมูล
    """
    tot_s, tot_n = 0.0, 0
    cells = 0
    for p in glob.glob(CACHE_GLOB, recursive=True):
        try:
            with open(p, encoding='utf-8') as fh:
                d = json.load(fh)
            s, n = d.get('total_seconds'), d.get('n_runs')
            if s and n:
                tot_s += float(s)
                tot_n += int(n)
                cells += 1
        except Exception:
            continue
    if tot_n == 0:
        return None, 0
    return tot_s / tot_n, cells


def fmt_dur(sec):
    if sec is None:
        return 'ไม่ทราบ'
    if sec < 90:
        return f'{sec:.0f} วินาที'
    if sec < 5400:
        return f'{sec/60:.0f} นาที'
    if sec < 86400 * 2:
        return f'{sec/3600:.1f} ชั่วโมง'
    return f'{sec/86400:.1f} วัน'


def _filter_pass(script, passthrough):
    """stage5 ใช้ชื่อปัญหาคนละชุดกับ benchmark จึงไม่ส่ง --funcs ต่อ"""
    if 'engineering' not in script:
        return passthrough
    out, skip = [], False
    for t in passthrough:
        if skip:
            skip = False
            continue
        if t == '--funcs':
            skip = True
            continue
        out.append(t)
    return out


def run_stage(script, profile, passthrough, dry):
    # -u สำคัญ: ถ้าไม่ใส่ Python จะกักเอาต์พุตเป็นบล็อกเมื่อ stdout ไม่ใช่
    # เทอร์มินัลจริง (เช่น console ของ Spyder) ทำให้ดูเหมือนค้างทั้งที่รันอยู่
    cmd = ([sys.executable, '-u', script, '--profile', profile]
           + _filter_pass(script, passthrough))
    if dry:
        cmd.append('--dry-run')
    print(f"\n$ {' '.join(cmd)}\n", flush=True)
    return subprocess.run(cmd).returncode


def parse_planned_runs(script, profile, passthrough):
    """รัน --dry-run ของสเตจนั้นแล้วดึงจำนวนรันที่วางแผนไว้จาก stdout"""
    cmd = ([sys.executable, '-u', script, '--profile', profile]
           + _filter_pass(script, passthrough) + ['--dry-run'])
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    except Exception as e:
        return None, f'เรียกไม่สำเร็จ: {e}'
    out = (r.stdout or '') + (r.stderr or '')
    if r.returncode != 0:
        first = next((ln.strip() for ln in out.splitlines()
                      if ln.strip() and not ln.startswith('Traceback')), '')
        return None, (first or f'จบด้วยรหัส {r.returncode}')
    total = None
    for ln in out.splitlines():
        s = ln.strip()
        if s.startswith('รวมทั้งหมด') or s.startswith('รวม '):
            digits = ''.join(c for c in s if c.isdigit())
            if digits:
                total = int(digits)
        elif total is None and 'รัน' in s and '=' in s:
            tail = s.split('=')[-1]
            digits = ''.join(c for c in tail if c.isdigit())
            if digits:
                total = (total or 0) + int(digits)
    return total, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--from', dest='start', type=int, default=None,
                    choices=[1, 2, 3, 4, 5],
                    help='บังคับเริ่มที่สเตจนี้ ไม่ใส่ = ตรวจเองว่าต้องรันอะไร')
    ap.add_argument('--force', action='store_true',
                    help='รันใหม่ทุกสเตจแม้ผลเดิมจะใช้ได้')
    ap.add_argument('--to', dest='stop', type=int, default=5,
                    choices=[1, 2, 3, 4, 5])
    for n, _, prof, _ in STAGES:
        if n == 5:
            continue
        ap.add_argument(f'--p{n}', type=str, default=prof,
                        choices=['smoke', 'screen', 'paper'])
    ap.add_argument('--algos', type=str, default=None)
    ap.add_argument('--funcs', type=str, default=None)
    ap.add_argument('--fresh', action='store_true')
    args, _ = ap.parse_known_args()

    passthrough = []
    if args.algos:
        passthrough += ['--algos', args.algos]
    if args.funcs:
        passthrough += ['--funcs', args.funcs]
    if args.fresh:
        passthrough += ['--fresh']

    # ถ้าไม่ได้บังคับ --from ให้ตรวจเองว่าสเตจไหนยังไม่ทันสมัย
    if args.start is not None or args.force:
        start = args.start or 1
        todo = [s for s in STAGES if start <= s[0] <= args.stop]
        skipped = []
    else:
        todo, skipped = [], []
        stale_from = None
        for st in STAGES:
            n = st[0]
            if n > args.stop:
                continue
            prof = getattr(args, f'p{n}', 'paper')
            if stale_from is not None:
                todo.append(st)
                continue
            need, why = needs_run(n, prof)
            if need:
                stale_from = n
                todo.append(st)
            else:
                skipped.append((n, why))

    spr, ncell = seconds_per_run()

    print("=" * 76)
    print(f"  run_all {VERSION}  —  ต่อสเตจให้จบในคำสั่งเดียว")
    print("=" * 76)
    for n, script, _, desc in todo:
        prof = getattr(args, f'p{n}', 'paper')
        print(f"  stage{n}  {script:<20s} profile={prof:<7s} {desc}")
    for n, why in skipped:
        print(f"  stage{n}  ข้าม — {why}")
    if not todo:
        print("\n  ทุกสเตจทันสมัยแล้ว ไม่มีอะไรต้องรัน")
        print("  ถ้าต้องการรันซ้ำใช้ --force หรือ --from N")
        return 0
    if passthrough:
        print(f"  ส่งต่อ: {' '.join(passthrough)}")
    if spr:
        print(f"\n  เวลาต่อรันบนเครื่องนี้ ~{spr:.2f} วินาที "
              f"(ประมาณจาก cache {ncell} cells)")
    else:
        print("\n  ยังไม่มี cache พอจะประมาณเวลา")

    # ---- วางแผน ----
    print("\n" + "-" * 76)
    print("  แผน")
    print("-" * 76)
    grand = 0
    unknown = []
    for n, script, _, _ in todo:
        prof = getattr(args, f'p{n}', 'paper')
        total, info = parse_planned_runs(script, prof, passthrough)
        if total is None:
            unknown.append(n)
            print(f"  stage{n}: ประเมินยังไม่ได้ ({info.strip()[:70]})")
            print(f"           ปกติเพราะต้องรอผลของสเตจก่อนหน้า")
        else:
            grand += total
            est = f"  ~{fmt_dur(total * spr)}" if spr else ""
            print(f"  stage{n}: {total:,} รัน{est}")

    if grand:
        est = f"  ~{fmt_dur(grand * spr)}" if spr else ""
        tail = " (ยังไม่รวมสเตจที่ประเมินไม่ได้)" if unknown else ""
        print(f"\n  รวมที่ประเมินได้ {grand:,} รัน{est}{tail}")
    if unknown:
        print(f"  สเตจที่ประเมินไม่ได้ตอนนี้: {', '.join(f'stage{n}' for n in unknown)}")

    if args.dry_run:
        print("\n  --dry-run จึงยังไม่รันอะไร")
        return 0

    # ---- รันจริง ----
    print("\n" + "=" * 76)
    print("  เริ่มรัน  (Ctrl+C เพื่อหยุด รันใหม่แล้วจะข้ามส่วนที่เสร็จไปเอง)")
    print("=" * 76)
    t_all = time.perf_counter()
    for n, script, _, desc in todo:
        prof = getattr(args, f'p{n}', 'paper')
        print("\n" + "#" * 76)
        print(f"#  stage{n}  {desc}   (profile={prof})")
        print("#" * 76)
        print(f"#  log สด: results/stage{n}/stage{n}_<timestamp>.log")
        print("#" * 76, flush=True)
        t0 = time.perf_counter()
        try:
            rc = run_stage(script, prof, passthrough, dry=False)
        except KeyboardInterrupt:
            print(f"\n  หยุดที่ stage{n} ตามคำสั่ง "
                  f"สั่ง run_all.py ใหม่เพื่อรันต่อจากเดิม")
            return 130
        dt = time.perf_counter() - t0
        if rc != 0:
            print(f"\n  stage{n} จบด้วยรหัส {rc} หลังผ่านไป {fmt_dur(dt)}")
            print(f"  หยุดทั้งชุด เพราะสเตจถัดไปต้องใช้ผลของสเตจนี้")
            return rc
        print(f"\n  stage{n} เสร็จใน {fmt_dur(dt)}")

    print("\n" + "=" * 76)
    print(f"  ครบทุกสเตจ ใช้เวลารวม {fmt_dur(time.perf_counter() - t_all)}")
    print(f"  ตาราง CSV สำหรับเปเปอร์อยู่ใน results/stage4")
    print("=" * 76)
    return 0


if __name__ == '__main__':
    sys.exit(main())
