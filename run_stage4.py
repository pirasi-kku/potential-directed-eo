# -*- coding: utf-8 -*-
"""
run_stage4.py
=============
Paper stage — ตารางหลัก + ablation + สถิติ + รายงาน failure ในสคริปต์เดียว

ครอบแผนเปเปอร์สี่ขั้นในการรันครั้งเดียว
  (2) ตารางเปรียบเทียบหลัก baseline เทียบดีไซน์ที่ล็อก
  (3) ablation ทุกจุด guidance รวมดีไซน์เดิมเพื่อเทียบกับงานก่อนหน้า
  (4) ทดสอบนัยสำคัญ Wilcoxon จับคู่, Friedman, Nemenyi post-hoc
  (5) รายงาน success rate และ stagnation อย่างโปร่งใส

อ่าน usable cells จาก stage1 และดีไซน์ที่ล็อกจาก stage3 โดยอัตโนมัติ

ทำไมต้องรันซ้ำที่ paper settings
-------------------------------
ดีไซน์ที่ stage3 ล็อกมาวัดที่ 15 runs / 50,000 FEs ซึ่งพอสำหรับ "เลือก" ว่า
จุดไหนควรอยู่ แต่ไม่พอสำหรับเป็นตัวเลขในเปเปอร์ สองเหตุผล

  1. ที่ 15 runs ความละเอียดของ success rate คือ 1/15 = 6.67% ทำให้รันที่พลาด
     เพียงรันเดียวดูเหมือน success ตก 6.7% ซึ่งเกินเพดาน 5% ที่ใช้คัด
  2. stage1 คัด cell ที่ 150,000 FEs แต่ stage2/3 รันที่ 50,000 FEs บาง cell
     จึงมี baseline ไม่ครบและหลุดจากการคำนวณ speedup แบบเงียบ

สคริปต์นี้รันทุก config ที่เงื่อนไขเดียวกันหมด (paper profile) จึงเทียบได้ตรง

การจัดการรันที่ไม่ถึง VTR
------------------------
สถิติทั้งหมดใช้ penalized NFE คือแทนรันที่ไม่ถึง VTR ด้วย MaxFEs
จำเป็นเพราะ Wilcoxon แบบจับคู่ต้องมีค่าทุกคู่ ต้องเขียน disclose ในเปเปอร์
ส่วนคอลัมน์ median NFE ในตารางคิดจากรันที่ถึง VTR เท่านั้น และรายงาน
success rate ควบคู่เสมอ ห้ามอ่าน median NFE โดยไม่ดู success rate

การรัน
------
    %runfile run_stage4.py --args "--dry-run"            ดูแผนและจำนวนรันก่อน
    %runfile run_stage4.py                               รันทั้งหมด (configs=all)
    %runfile run_stage4.py --args "--configs main"       เฉพาะตารางหลัก
    %runfile run_stage4.py --args "--algos EO"           ทีละอัลกอริทึม

แบ่งรันหลายหน้าต่าง Spyder ได้ด้วย --funcs เพราะ cache แยกต่อ cell
    หน้าต่าง 1: --args "--algos EO --funcs F01_Ackley1,F06_Pinter,F07_Rastrigin"
    หน้าต่าง 2: --args "--algos EO --funcs F08_Salomon,F09_Schwefel12,F11_Griewank"
    ...
แล้วรันรวบยอดอีกครั้งโดยไม่ใส่ --funcs เพื่อให้สรุปผลจาก cache ทั้งหมด

Output
------
    results/stage4/cells/*.json          cache ต่อ cell รันต่อได้
    results/stage4/table_main.csv        ตารางหลัก พร้อม Wilcoxon
    results/stage4/table_ablation.csv    ablation ทุก config
    results/stage4/table_ranks.csv       mean rank + Friedman + CD
    results/stage4/table_failures.csv    success rate และ stagnation
    results/stage4/table_rescue.csv      cell ที่ guided ถึง VTR แต่ baseline ไม่ถึง
    results/stage4/figures/*.pdf         CD diagram, speedup, success heatmap
    results/stage4/stage4_<ts>.json      ผลรวมดิบ
    results/stage4/stage4_<ts>.log

VERSION: 1.0
"""

import os
import csv
import numpy as np

from pgm_core import (
    BENCH, bench_opt, Tee, ensure_dir, cache_dirs, save_json, load_json, stamp, geo_mean,
    spyder_args, make_seeds, resolve_funcs,
)
from pgm_algos import ALGOS, resolve_algos, pop_for, run_config, config_label

VERSION = "1.0"

OUT_BASE = os.path.join('results', 'stage4')
STAGE1_LATEST = os.path.join('results', 'stage1', 'stage1_latest.json')
STAGE3_LATEST = os.path.join('results', 'stage3', 'stage3_latest.json')

ALPHA = 0.05

# ค่าวิกฤตของ Studentized range หารด้วย sqrt(2) สำหรับ Nemenyi
# (Demsar 2006, Statistical Comparisons of Classifiers over Multiple Data Sets)
Q_ALPHA = {
    0.05: {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949,
           8: 3.031, 9: 3.102, 10: 3.164, 11: 3.219, 12: 3.268, 13: 3.313,
           14: 3.354, 15: 3.391, 16: 3.426, 17: 3.458, 18: 3.489, 19: 3.517,
           20: 3.544},
    0.10: {2: 1.645, 3: 2.052, 4: 2.291, 5: 2.459, 6: 2.589, 7: 2.693,
           8: 2.780, 9: 2.855, 10: 2.920, 11: 2.978, 12: 3.030, 13: 3.077,
           14: 3.121, 15: 3.161, 16: 3.199, 17: 3.234, 18: 3.267, 19: 3.298,
           20: 3.328},
}

try:
    from scipy.stats import wilcoxon as _wilcoxon, friedmanchisquare as _friedman
    SCIPY = True
except ImportError:
    SCIPY = False
    print("[เตือน] ไม่พบ scipy การทดสอบสถิติจะถูกข้าม ตารางผลยังสร้างปกติ")


# ==============================================================================
#  CONFIG ASSEMBLY
# ==============================================================================
def build_configs(algo, locked_active, group):
    """
    คืน (configs, roles)
      configs : label -> tuple ของจุดที่เปิด
      roles   : label -> list บทบาท ('baseline','single','locked','legacy:<name>')

    ยุบ config ที่เป็น "ชุดจุดเดียวกัน" ให้เหลือแถวเดียว โดยเทียบจากเซตของจุด
    ไม่ใช่จากข้อความ label เพราะ label ขึ้นกับลำดับ เช่น ดีไซน์ที่ stage3 ล็อก
    อาจออกมาเป็น 'sign+gate' ส่วน legacy GateSign เขียนเป็น 'gate+sign'
    ทั้งที่เป็น config เดียวกัน ถ้าเทียบด้วย label จะรันซ้ำสองรอบและ Friedman
    จะนับเป็นสอง treatment ทำให้ mean rank เพี้ยน

    label ที่ใช้คือของตัวที่ถูกเพิ่มเข้ามาก่อน และ roles จะรวมทุกบทบาท
    เช่น 'p' ของ WOA เป็นทั้ง single และ legacy Gate
    """
    A = ALGOS[algo]
    configs, roles = {}, {}
    by_set = {}

    def add(active, role):
        key = frozenset(active)
        lab = by_set.get(key)
        if lab is None:
            lab = config_label(tuple(active))
            by_set[key] = lab
            configs[lab] = tuple(active)
            roles[lab] = []
        if role not in roles[lab]:
            roles[lab].append(role)

    add((), 'baseline')

    if group in ('ablation', 'all'):
        for n in A['names']:
            add((n,), 'single')

    if locked_active:
        add(tuple(locked_active), 'locked')

    if group in ('legacy', 'all'):
        for name, act in A['legacy'].items():
            add(tuple(act), f'legacy:{name}')

    return configs, roles


# ==============================================================================
#  STATISTICS
# ==============================================================================
def pen_array(st, max_FEs):
    """NFE ต่อรันโดยแทนรันที่ไม่ถึง VTR ด้วย MaxFEs (penalized)"""
    return np.array([(v if v is not None else max_FEs)
                     for v in st['nfe_list']], dtype=float)


def paired_wilcoxon(a_pen, b_pen, alpha=ALPHA):
    """
    Wilcoxon signed-rank สองทาง จับคู่ตาม seed
    คืน (symbol, p) โดย symbol มองจากฝั่ง a
      '+' a ดีกว่า (NFE น้อยกว่า) อย่างมีนัยสำคัญ
      '-' a แย่กว่าอย่างมีนัยสำคัญ
      '=' ไม่ต่างอย่างมีนัยสำคัญ
    """
    if not SCIPY or len(a_pen) != len(b_pen) or len(a_pen) == 0:
        return ('?', float('nan'))
    d = a_pen - b_pen
    if np.allclose(d, 0.0):
        return ('=', 1.0)
    try:
        _, p = _wilcoxon(a_pen, b_pen, alternative='two-sided',
                         zero_method='wilcox')
    except Exception:
        return ('?', float('nan'))
    if p < alpha:
        return ('+' if np.median(a_pen) < np.median(b_pen) else '-', float(p))
    return ('=', float(p))


def friedman_nemenyi(matrix, labels, alpha=ALPHA):
    """
    matrix : ndarray (n_blocks, n_treatments) ค่าที่ยิ่งน้อยยิ่งดี
    คืน dict พร้อม mean ranks, Friedman chi2/p, Iman-Davenport F/p, CD
    """
    n, k = matrix.shape
    ranks = np.apply_along_axis(_rankdata, 1, matrix)
    mean_ranks = ranks.mean(axis=0)

    out = dict(labels=list(labels),
               mean_ranks=[float(v) for v in mean_ranks],
               n_blocks=int(n), n_treatments=int(k))

    if SCIPY and n >= 2 and k >= 3:
        try:
            chi2, p = _friedman(*[matrix[:, j] for j in range(k)])
            out['friedman_chi2'] = float(chi2)
            out['friedman_p'] = float(p)
            # Iman-Davenport correction
            if n * (k - 1) - chi2 != 0:
                F = (n - 1) * chi2 / (n * (k - 1) - chi2)
                out['iman_davenport_F'] = float(F)
                out['iman_davenport_df'] = [k - 1, (k - 1) * (n - 1)]
        except Exception:
            pass

    q = Q_ALPHA.get(alpha, Q_ALPHA[0.05]).get(k)
    if q and n > 0:
        out['CD'] = float(q * np.sqrt(k * (k + 1) / (6.0 * n)))
        out['alpha'] = alpha
    return out


def _rankdata(row):
    """average ranks (1 = ดีที่สุด = ค่าน้อยที่สุด) เขียนเองเพื่อไม่ผูกกับ scipy"""
    order = np.argsort(row, kind='mergesort')
    ranks = np.empty(len(row), dtype=float)
    i = 0
    while i < len(row):
        j = i
        while j + 1 < len(row) and row[order[j + 1]] == row[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for t in range(i, j + 1):
            ranks[order[t]] = avg
        i = j + 1
    return ranks


# ==============================================================================
#  CSV HELPERS
# ==============================================================================
def write_csv(path, header, rows):
    ensure_dir(os.path.dirname(path) or '.')
    with open(path, 'w', encoding='utf-8-sig', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)
    print(f"  [csv] {path}  ({len(rows)} แถว)")


def fmt(v, spec='.6g'):
    if v is None:
        return ''
    if isinstance(v, float) and not np.isfinite(v):
        return ''
    return format(v, spec) if isinstance(v, (int, float)) else str(v)


# ==============================================================================
#  FIGURES
# ==============================================================================
def make_figures(fig_dir, per_algo, alpha=ALPHA):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except Exception as e:
        print(f"  [ข้าม figures] matplotlib ใช้ไม่ได้: {e}")
        return

    ensure_dir(fig_dir)

    for algo, blob in per_algo.items():
        stats = blob.get('stats')
        cells = blob['cells']
        locked = blob['locked_label']

        # ---- CD diagram ----
        if stats and stats.get('CD'):
            try:
                labels = stats['labels']
                mr = np.array(stats['mean_ranks'])
                CD = stats['CD']
                order = np.argsort(mr)
                labels = [labels[i] for i in order]
                mr = mr[order]
                k = len(labels)

                # กลุ่มที่ไม่ต่างกันอย่างมีนัยสำคัญ เก็บเฉพาะกลุ่มสูงสุด
                # (ตัดกลุ่มที่เป็นสับเซตของกลุ่มก่อนหน้า) ไม่งั้นแถบจะซ้อนกัน
                groups = []
                for i in range(k):
                    j = i
                    while j + 1 < k and mr[j + 1] - mr[i] <= CD:
                        j += 1
                    if j > i and not any(a <= i and j <= b for a, b in groups):
                        groups.append((i, j))

                bar_gap = 0.20
                head = 0.5 + bar_gap * max(1, len(groups))
                fig, ax = plt.subplots(figsize=(9, 1.4 + 0.34 * k))
                lo, hi = 1, k
                top = k + head + 1.0
                ax.set_xlim(hi + 0.4, lo - 0.4)
                ax.set_ylim(0, top + 0.9)
                ax.axis('off')

                axis_y = k + head
                ax.plot([lo, hi], [axis_y, axis_y], 'k-', lw=1.1)
                for t in range(int(np.floor(lo)), int(np.ceil(hi)) + 1):
                    ax.plot([t, t], [axis_y, axis_y + 0.16], 'k-', lw=1.0)
                    ax.text(t, axis_y + 0.3, str(t), ha='center', va='bottom',
                            fontsize=8)

                for i, (lab, r) in enumerate(zip(labels, mr)):
                    y = k - i
                    ax.plot([r, r], [axis_y, y], color='0.55', lw=0.9)
                    ax.plot([r, lo - 0.25], [y, y], color='0.55', lw=0.9)
                    mark = ' *' if lab == locked else ''
                    ax.text(lo - 0.3, y, f"{lab}{mark}  ({r:.2f})",
                            ha='right', va='center', fontsize=9,
                            fontweight=('bold' if lab == locked else 'normal'))

                for g, (i, j) in enumerate(groups):
                    ybar = axis_y - 0.22 - bar_gap * g
                    ax.plot([mr[i], mr[j]], [ybar, ybar], 'k-', lw=2.6,
                            solid_capstyle='butt')

                note = (f"CD = {CD:.3f}  (Nemenyi, alpha={alpha}, "
                        f"N={stats['n_blocks']}, k={k})")
                if groups and groups[0] == (0, k - 1):
                    note += "  — CD spans all ranks: no pair is significant"
                ax.text(hi, 0.25, note, ha='left', va='bottom', fontsize=8)
                ax.set_title(f"{algo}: critical difference diagram "
                             f"(lower rank = fewer function evaluations)",
                             fontsize=10)
                fig.tight_layout()
                fig.savefig(os.path.join(fig_dir, f'cd_{algo}.pdf'),
                            bbox_inches='tight')
                plt.close(fig)
                print(f"  [fig] cd_{algo}.pdf")
            except Exception as e:
                print(f"  [ข้าม cd_{algo}] {e}")

        # ---- speedup ของดีไซน์ที่ล็อก ต่อ cell ----
        try:
            keys, sps = [], []
            for key in sorted(cells):
                sp = cells[key]['configs'].get(locked, {}).get('speedup')
                if sp:
                    keys.append(key.replace('|', ' '))
                    sps.append(sp)
            if sps:
                idx = np.argsort(sps)
                keys = [keys[i] for i in idx]
                sps = [sps[i] for i in idx]
                fig, ax = plt.subplots(figsize=(7.4, 0.3 * len(keys) + 1.6))
                ax.barh(range(len(sps)), sps, color='#2E6FA3', alpha=0.9)
                ax.axvline(1.0, color='0.35', lw=1.0, ls='--')
                g = geo_mean(sps)
                if g:
                    ax.axvline(g, color='#C0392B', lw=1.2)
                    ax.text(g, len(sps) - 0.4, f" geo-mean {g:.2f}x",
                            color='#C0392B', fontsize=8, va='top')
                ax.set_yticks(range(len(keys)))
                ax.set_yticklabels(keys, fontsize=8)
                ax.set_xlabel('Speedup vs baseline (median NFE ratio)', fontsize=9)
                ax.set_title(f"{algo}: {locked}", fontsize=10)
                ax.grid(axis='x', alpha=0.3)
                fig.tight_layout()
                fig.savefig(os.path.join(fig_dir, f'speedup_{algo}.pdf'),
                            bbox_inches='tight')
                plt.close(fig)
                print(f"  [fig] speedup_{algo}.pdf")
        except Exception as e:
            print(f"  [ข้าม speedup_{algo}] {e}")

        # ---- success-rate heatmap ----
        try:
            labs = blob['config_order']
            keys = sorted(cells)
            M = np.full((len(keys), len(labs)), np.nan)
            for i, key in enumerate(keys):
                for j, lab in enumerate(labs):
                    c = cells[key]['configs'].get(lab)
                    if c:
                        M[i, j] = c['success_rate'] * 100.0
            fig, ax = plt.subplots(figsize=(0.62 * len(labs) + 3.2,
                                            0.3 * len(keys) + 2.0))
            im = ax.imshow(M, aspect='auto', cmap='RdYlGn', vmin=0, vmax=100)
            ax.set_xticks(range(len(labs)))
            ax.set_xticklabels(labs, rotation=45, ha='right', fontsize=8)
            ax.set_yticks(range(len(keys)))
            ax.set_yticklabels([k.replace('|', ' ') for k in keys], fontsize=7)
            for i in range(len(keys)):
                for j in range(len(labs)):
                    if np.isfinite(M[i, j]) and M[i, j] < 100:
                        ax.text(j, i, f"{M[i, j]:.0f}", ha='center', va='center',
                                fontsize=6)
            fig.colorbar(im, ax=ax, label='Success rate (%)')
            ax.set_title(f"{algo}: success rate per cell", fontsize=10)
            fig.tight_layout()
            fig.savefig(os.path.join(fig_dir, f'success_{algo}.pdf'),
                        bbox_inches='tight')
            plt.close(fig)
            print(f"  [fig] success_{algo}.pdf")
        except Exception as e:
            print(f"  [ข้าม success_{algo}] {e}")


# ==============================================================================
#  MAIN
# ==============================================================================
def parse_cell(key):
    fname, dpart = key.split('|')
    return fname, int(dpart[1:])


def main():
    args = spyder_args(
        default_profile='paper',
        extra=[('--configs', dict(type=str, default='all',
                                  choices=['main', 'ablation', 'legacy', 'all'])),
               ('--alpha', dict(type=float, default=ALPHA))])
    algos = resolve_algos(args)
    cache = cache_dirs()
    ts = stamp()

    s1 = load_json(STAGE1_LATEST)
    s3 = load_json(STAGE3_LATEST)
    if s1 is None:
        raise SystemExit(f"ไม่พบ {STAGE1_LATEST} — ต้องรัน run_stage1.py ก่อน")
    if s3 is None:
        raise SystemExit(f"ไม่พบ {STAGE3_LATEST} — ต้องรัน run_stage3.py ก่อน")

    want_funcs = None
    if args.funcs:
        want_funcs = set(resolve_funcs(args))

    with Tee(os.path.join(OUT_BASE, f'stage4_{ts}.log')):
        print(f"Paper stage — main table + ablation + statistics   ({ts})")
        print(f"  profile={args.profile}  runs={args.runs}  "
              f"MaxFEs={args.max_fes}  VTR={args.vtr:g}  ns={args.ns}")
        print(f"  configs={args.configs}  alpha={args.alpha}")
        print(f"  stage1={s1['timestamp']}  stage3={s3['timestamp']}")
        print(f"  benchmark ที่มีอยู่ {len(BENCH)} ฟังก์ชัน")
        if len(BENCH) < 20:
            print(f"  [เตือน] ชุดเบนช์มาร์กของเปเปอร์ EVO มี 20 ฟังก์ชัน "
                  f"ตอนนี้มี {len(BENCH)} ผลที่ได้จึงยังไม่ครบชุด")
        print("=" * 76)

        # ---- วางแผน ----
        plan = {}
        total = 0
        for algo in algos:
            lk = s3['locked'].get(algo)
            locked_active = lk['active'] if isinstance(lk, dict) else []
            cells = [c for c in s1['usable'].get(algo, [])
                     if want_funcs is None or parse_cell(c)[0] in want_funcs]
            configs, roles = build_configs(algo, locked_active, args.configs)
            plan[algo] = dict(cells=cells, configs=configs, roles=roles,
                              locked_label=(config_label(tuple(locked_active))
                                            if locked_active else None))
            n = len(cells) * len(configs) * args.runs
            total += n
            print(f"\n  {algo}  pop={pop_for(algo, args)}")
            print(f"    cells   {len(cells)}")
            print(f"    configs {len(configs)}: {', '.join(configs.keys())}")
            print(f"    locked  {plan[algo]['locked_label']}")
            print(f"    รัน     {n:,}")
        print(f"\n  รวมทั้งหมด {total:,} รัน (cache เดิมจะถูกข้าม)")
        print(f"  MaxFEs ต่อรัน {args.max_fes:,} — รันที่ไม่ถึง VTR จะใช้เต็มจำนวน")

        if args.dry_run:
            print("\n  --dry-run จึงยังไม่รันอะไร")
            print("  ถ้าจำนวนรันมากเกินไป แบ่งด้วย --algos / --funcs / --configs")
            return

        # ---- รัน ----
        per_algo = {}
        for algo in algos:
            P = plan[algo]
            if not P['cells'] or not P['configs']:
                print(f"\n  {algo}: ไม่มี cell หรือ config ข้าม")
                continue
            N = pop_for(algo, args)
            seeds_tab = make_seeds(1, len(P['cells']), args.runs)
            order = list(P['configs'].keys())
            cells_out = {}

            print(f"\n{'='*76}\n  {algo}  กำลังรัน\n{'='*76}")
            for ci, key in enumerate(P['cells']):
                fname, D = parse_cell(key)
                seeds = seeds_tab[0][ci]
                row = {}
                for lab in order:
                    row[lab] = run_config(
                        algo, fname, D, P['configs'][lab], seeds,
                        N=N, max_FEs=args.max_fes, VTR=args.vtr, ns=args.ns,
                        cache_dir=cache, fresh=args.fresh)

                base = row['baseline']
                bpen = pen_array(base, args.max_fes)
                for lab in order:
                    st = row[lab]
                    st['speedup'] = (None if lab == 'baseline' or
                                     not base['median_nfe'] or not st['median_nfe']
                                     else base['median_nfe'] / st['median_nfe'])
                    if lab == 'baseline':
                        st['wil_sym'], st['wil_p'] = '', float('nan')
                    else:
                        st['wil_sym'], st['wil_p'] = paired_wilcoxon(
                            pen_array(st, args.max_fes), bpen, args.alpha)
                    st['n_failed'] = st['n_runs'] - st['n_reached']

                cells_out[key] = dict(configs=row)

                bn = f"{base['median_nfe']:.0f}" if base['median_nfe'] else '—'
                print(f"\n    {fname}  D={D}")
                print(f"      {'baseline':<24s} medNFE={bn:>9s}  "
                      f"success={base['success_rate']*100:5.1f}%")
                for lab in order:
                    if lab == 'baseline':
                        continue
                    st = row[lab]
                    mn = f"{st['median_nfe']:.0f}" if st['median_nfe'] else '—'
                    sp = f"{st['speedup']:.2f}x" if st['speedup'] else '—'
                    star = ' *' if lab == P['locked_label'] else ''
                    print(f"      {lab+star:<24s} medNFE={mn:>9s}  "
                          f"success={st['success_rate']*100:5.1f}%  "
                          f"speedup={sp:>7s}  W={st['wil_sym']}")

            per_algo[algo] = dict(cells=cells_out, config_order=order,
                                  roles=P['roles'],
                                  locked_label=P['locked_label'])

            # ---- Friedman / Nemenyi ต่ออัลกอริทึม ----
            keys = sorted(cells_out)
            if len(keys) >= 2 and len(order) >= 3:
                M = np.array([[np.median(pen_array(cells_out[k]['configs'][lab],
                                                   args.max_fes))
                               for lab in order] for k in keys])
                per_algo[algo]['stats'] = friedman_nemenyi(M, order, args.alpha)
                per_algo[algo]['stats']['blocks'] = keys

        # ---- สรุป ----
        print(f"\n{'='*76}\n  สรุป\n{'='*76}")
        for algo, blob in per_algo.items():
            order = blob['config_order']
            cells = blob['cells']
            locked = blob['locked_label']
            print(f"\n  {algo}   ดีไซน์ที่ล็อก = {locked}  "
                  f"({ALGOS[algo]['guided_name']})")
            print(f"    {'config':<24s} {'geo-mean':>9s} {'ช่วง':>17s} "
                  f"{'W(+/=/-)':>10s} {'success ต่ำสุด':>14s}")
            for lab in order:
                if lab == 'baseline':
                    srs = [cells[k]['configs'][lab]['success_rate'] for k in cells]
                    print(f"    {lab:<24s} {'—':>9s} {'—':>17s} {'—':>10s} "
                          f"{min(srs)*100:13.1f}%")
                    continue
                sps = [cells[k]['configs'][lab]['speedup'] for k in cells]
                ok = [s for s in sps if s]
                g = geo_mean(ok)
                syms = [cells[k]['configs'][lab]['wil_sym'] for k in cells]
                srs = [cells[k]['configs'][lab]['success_rate'] for k in cells]
                rng = f"{min(ok):.2f}-{max(ok):.2f}x" if ok else '—'
                tag = ''
                if lab == locked:
                    tag = ' *'
                leg = [r for r in blob['roles'].get(lab, []) if r.startswith('legacy')]
                if leg:
                    tag += ' (' + ','.join(r.split(':', 1)[1] for r in leg) + ')'
                print(f"    {lab+tag:<24s} {(f'{g:.3f}x' if g else '—'):>9s} "
                      f"{rng:>17s} "
                      f"{f'{syms.count(chr(43))}/{syms.count(chr(61))}/{syms.count(chr(45))}':>10s} "
                      f"{min(srs)*100:13.1f}%")

            st = blob.get('stats')
            if st:
                print(f"\n    Friedman: ", end='')
                if 'friedman_chi2' in st:
                    print(f"chi2={st['friedman_chi2']:.3f}  "
                          f"p={st['friedman_p']:.3e}", end='')
                    if 'iman_davenport_F' in st:
                        df = st['iman_davenport_df']
                        print(f"   Iman-Davenport F({df[0]},{df[1]})="
                              f"{st['iman_davenport_F']:.3f}", end='')
                print()
                mr = sorted(zip(st['labels'], st['mean_ranks']), key=lambda t: t[1])
                print(f"    mean rank (น้อย = ดี), CD={st.get('CD', float('nan')):.3f}")
                for lab, r in mr:
                    print(f"      {lab:<24s} {r:.3f}")

        # ---- CSV ----
        print(f"\n  เขียนตาราง")

        main_rows, abl_rows, fail_rows, rank_rows, rescue_rows = [], [], [], [], []
        for algo, blob in per_algo.items():
            order = blob['config_order']
            locked = blob['locked_label']
            for key in sorted(blob['cells']):
                fname, D = parse_cell(key)
                ftype = BENCH[fname]['type']
                cfgs = blob['cells'][key]['configs']
                base = cfgs['baseline']
                for lab in order:
                    st = cfgs[lab]
                    roles = ','.join(blob['roles'].get(lab, []))
                    rec = [algo, fname, ftype, D, lab, roles,
                           fmt(st['median_nfe'], '.0f'), fmt(st['mean_nfe'], '.1f'),
                           fmt(st['std_nfe'], '.1f'), fmt(st['min_nfe'], '.0f'),
                           fmt(st['median_nfe_pen'], '.0f'),
                           fmt(st['success_rate'] * 100, '.1f'),
                           st['n_failed'], st['n_runs'],
                           fmt(st['speedup'], '.4f'),
                           st['wil_sym'], fmt(st['wil_p'], '.3e'),
                           fmt(st['median_final'], '.3e'),
                           fmt(bench_opt(fname, D), '.6g')]
                    abl_rows.append(rec)
                    if lab in ('baseline', locked):
                        main_rows.append(rec)
                    fail_rows.append([algo, fname, ftype, D, lab, roles,
                                      st['n_runs'], st['n_reached'], st['n_failed'],
                                      fmt(st['success_rate'] * 100, '.1f'),
                                      fmt(st['median_final'], '.3e')])
                    # cell ที่ guided ถึง VTR แต่ baseline ไม่ถึง
                    if (lab != 'baseline' and base['n_reached'] == 0
                            and st['n_reached'] > 0):
                        rescue_rows.append([algo, fname, ftype, D, lab, roles,
                                            fmt(base['success_rate'] * 100, '.1f'),
                                            fmt(st['success_rate'] * 100, '.1f'),
                                            fmt(st['median_nfe'], '.0f'),
                                            fmt(base['median_final'], '.3e'),
                                            fmt(st['median_final'], '.3e')])
            st = blob.get('stats')
            if st:
                for lab, r in zip(st['labels'], st['mean_ranks']):
                    rank_rows.append([algo, lab,
                                      ','.join(blob['roles'].get(lab, [])),
                                      fmt(r, '.4f'), fmt(st.get('CD'), '.4f'),
                                      st['n_blocks'], st['n_treatments'],
                                      fmt(st.get('friedman_chi2'), '.4f'),
                                      fmt(st.get('friedman_p'), '.3e'),
                                      fmt(st.get('iman_davenport_F'), '.4f')])

        cell_header = ['Algorithm', 'Function', 'Type', 'D', 'Config', 'Roles',
                       'MedianNFE', 'MeanNFE', 'StdNFE', 'MinNFE',
                       'MedianNFE_penalized', 'SuccessPct', 'nFailed', 'nRuns',
                       'Speedup', 'Wilcoxon', 'Wilcoxon_p', 'MedianFinalError', 'f_opt']
        write_csv(os.path.join(OUT_BASE, 'table_main.csv'), cell_header, main_rows)
        write_csv(os.path.join(OUT_BASE, 'table_ablation.csv'), cell_header, abl_rows)
        write_csv(os.path.join(OUT_BASE, 'table_failures.csv'),
                  ['Algorithm', 'Function', 'Type', 'D', 'Config', 'Roles',
                   'nRuns', 'nReached', 'nFailed', 'SuccessPct',
                   'MedianFinalError'], fail_rows)
        write_csv(os.path.join(OUT_BASE, 'table_ranks.csv'),
                  ['Algorithm', 'Config', 'Roles', 'MeanRank', 'CD',
                   'nBlocks', 'nTreatments', 'FriedmanChi2', 'FriedmanP',
                   'ImanDavenportF'], rank_rows)
        write_csv(os.path.join(OUT_BASE, 'table_rescue.csv'),
                  ['Algorithm', 'Function', 'Type', 'D', 'Config', 'Roles',
                   'BaselineSuccessPct', 'GuidedSuccessPct', 'GuidedMedianNFE',
                   'BaselineMedianError', 'GuidedMedianError'], rescue_rows)

        if rescue_rows:
            print(f"\n  พบ {len(rescue_rows)} กรณีที่ guided ถึง VTR แต่ baseline ไม่ถึงเลย")
            print(f"  เป็นผลที่แรงกว่าการเร็วขึ้น และ speedup วัดไม่ได้ "
                  f"ต้องรายงานแยกในเปเปอร์")

        make_figures(os.path.join(OUT_BASE, 'figures'), per_algo, args.alpha)

        blob_out = {
            'version': VERSION, 'timestamp': ts,
            'stage1_timestamp': s1['timestamp'],
            'stage3_timestamp': s3['timestamp'],
            'config': dict(profile=args.profile, runs=args.runs,
                           max_FEs=args.max_fes, VTR=args.vtr, ns=args.ns,
                           configs=args.configs, alpha=args.alpha,
                           n_benchmark_functions=len(BENCH)),
            'results': per_algo,
        }
        save_json(blob_out, os.path.join(OUT_BASE, f'stage4_{ts}.json'))
        save_json(blob_out, os.path.join(OUT_BASE, 'stage4_latest.json'))

        print(f"\n  เสร็จ ตาราง CSV พร้อมใช้เขียนเปเปอร์อยู่ใน {OUT_BASE}")
        print(f"  อ่าน median NFE คู่กับ success rate เสมอ")
        print(f"  สถิติทุกตัวใช้ penalized NFE (แทนรันที่ไม่ถึง VTR ด้วย MaxFEs) "
              f"ต้องเขียน disclose")


if __name__ == '__main__':
    main()
