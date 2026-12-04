# -*- coding: utf-8 -*-
"""
make_paper_v2.py
================
สร้างตารางดิบ (LaTeX) และรูปสำหรับเปเปอร์ฉบับวารสาร (Elsevier) จากผลที่มีอยู่แล้ว
ไม่รันการทดลองใหม่ อ่านจาก results/compare, results/peo, results/cells เท่านั้น
ผลอยู่ใน paper_v2/tables/*.tex และ paper_v2/figures/*.pdf

    python make_paper_v2.py

VERSION: 1.0
"""

import os
import re
import csv
import glob
import json
import math

import numpy as np
from scipy.stats import norm

OUT = 'paper_v2'
TAB = os.path.join(OUT, 'tables')
FIG = os.path.join(OUT, 'figures')
ALGS = ['PEO', 'EO', 'GWO', 'CMA-ES', 'SHADE', 'GSA', 'LSHADE-SPACMA', 'PSO', 'SSA', 'GA']
ALG_TEX = {a: a for a in ALGS}
MAXFE = 150_000
VTR = 1e-8
FNAME = {
    'F01_Ackley1': 'F01 Ackley 1', 'F02_Alpine1': 'F02 Alpine 1',
    'F03_ChungReynolds': 'F03 Chung--Reynolds', 'F04_Exponential': 'F04 Exponential',
    'F06_Pinter': 'F06 Pint\\\'er', 'F07_Rastrigin': 'F07 Rastrigin',
    'F09_Schwefel12': 'F09 Schwefel 1.2', 'F10_Schwefel221': 'F10 Schwefel 2.21',
    'F11_Griewank': 'F11 Griewank', 'F12_PowellSingular2': 'F12 Powell singular 2',
    'F13_SchumerSteiglitz': 'F13 Schumer--Steiglitz', 'F14_Schwefel24': 'F14 Schwefel 2.4',
    'F16_Sphere': 'F16 Sphere', 'F17_Step3': 'F17 Step 3', 'F19_Wavy': 'F19 Wavy',
}
PEO_LABEL = {'PEO': 'gate+sign+pool', 'EO': 'baseline'}


def ensure(p):
    os.makedirs(p, exist_ok=True)
    return p


def read_csv(p):
    with open(p, encoding='utf-8-sig') as fh:
        return list(csv.DictReader(fh))


def sci(v, digits=2):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return '--'
    if v == 0:
        return '0'
    a = abs(v)
    if 100 <= a < 1e5:
        return f"{v:.1f}" if a < 1000 else f"{v:.0f}"
    if 1e-2 <= a < 100:
        return f"{v:.{digits + 1}g}"
    m, e = f"{v:.{digits}e}".split('e')
    return f"{m}e{int(e)}"


def num(v):
    return '--' if v is None else f"{v:,.0f}".replace(',', '{,}')


# ==============================================================================
#  LOAD per-cell run lists for the ten algorithms
# ==============================================================================
def load_runs():
    rows = read_csv('results/compare/table_cells.csv')
    cells = []
    for r in rows:
        c = (r['Function'], int(r['D']))
        if c not in cells:
            cells.append(c)
    runs = {}
    for f, D in cells:
        cmp_files = glob.glob(f'results/compare/cells/CMP__*__{f}__D{D}__*.json')
        if not cmp_files:
            raise SystemExit(f"ไม่พบ compare cell ของ {f} D{D}")
        shash = re.search(r'__S([0-9a-f]{8})__', cmp_files[0]).group(1)
        for a in ALGS:
            if a in PEO_LABEL:
                pat = f'results/peo/cells/EO__{f}__D{D}__{PEO_LABEL[a]}__*__S{shash}__*.json'
            else:
                pat = f'results/compare/cells/CMP__{a}__{f}__D{D}__*__S{shash}__*.json'
            hits = glob.glob(pat)
            if len(hits) != 1:
                raise SystemExit(f"{a} {f} D{D}: พบ {len(hits)} ไฟล์ ({pat})")
            d = json.load(open(hits[0], encoding='utf-8'))
            runs[(f, D, a)] = dict(nfe=d['nfe_list'], fin=d['final_list'])
    return cells, runs, rows


def stats(r):
    ok = [v for v in r['nfe'] if v is not None]
    fin = np.array([max(x, 0.0) for x in r['fin']], float)
    return dict(sr=100.0 * len(ok) / len(r['nfe']),
                mean=(float(np.mean(ok)) if ok else None),
                std=(float(np.std(ok, ddof=1)) if len(ok) > 1 else (0.0 if ok else None)),
                emean=float(np.mean(fin)), estd=float(np.std(fin, ddof=1)),
                pen=np.array([v if v is not None else MAXFE for v in r['nfe']], float))


# ==============================================================================
#  TABLE A  raw NFE-to-VTR (mean, std, SR) per cell x algorithm
# ==============================================================================
def table_nfe(cells, S):
    L = [r'\begin{landscape}', r'\scriptsize', r'\setlength{\tabcolsep}{3pt}',
         r'\begin{longtable}{ll' + 'r' * len(ALGS) + '}',
         r'\caption{Function evaluations needed to reach $10^{-8}$ on the 29 cells: mean and standard deviation over the successful runs, and success rate (SR, \%) over 50 seed-paired runs. A dash means no run reached the target. The best mean of each cell is in bold.}\label{tab:raw_nfe}\\',
         r'\hline', 'Cell & & ' + ' & '.join(ALG_TEX[a] for a in ALGS) + r' \\', r'\hline', r'\endfirsthead',
         r'\hline', 'Cell & & ' + ' & '.join(ALG_TEX[a] for a in ALGS) + r' \\', r'\hline', r'\endhead',
         r'\hline', r'\endfoot']
    for f, D in cells:
        means = {a: S[(f, D, a)]['mean'] for a in ALGS}
        valid = [m for m in means.values() if m is not None]
        best = min(valid) if valid else None
        name = f"{FNAME[f]}, $D={D}$"
        row = []
        for a in ALGS:
            m = means[a]
            s = num(m)
            row.append(r'\textbf{' + s + '}' if (m is not None and m == best) else s)
        L.append(f"{name} & Mean & " + ' & '.join(row) + r' \\')
        L.append(' & Std & ' + ' & '.join(num(S[(f, D, a)]['std']) for a in ALGS) + r' \\')
        L.append(' & SR & ' + ' & '.join(f"{S[(f, D, a)]['sr']:.0f}" for a in ALGS) + r' \\[2pt]')
    L += [r'\end{longtable}', r'\end{landscape}']
    return '\n'.join(L)


# ==============================================================================
#  TABLE B  final error at the end of each run (mean, std)
# ==============================================================================
def table_err(cells, S, ranks):
    L = [r'\begin{landscape}', r'\scriptsize', r'\setlength{\tabcolsep}{3pt}',
         r'\begin{longtable}{ll' + 'r' * len(ALGS) + '}',
         r'\caption{Error $f(\mathbf{x}) - f^*$ of the best solution at the end of each run (mean and standard deviation over 50 runs). A run ends at the value-to-reach $10^{-8}$ or at 150{,}000 function evaluations. The last rows give the Friedman mean rank on penalized NFE (Table~\ref{tab:holm}).}\label{tab:raw_err}\\',
         r'\hline', 'Cell & & ' + ' & '.join(ALGS) + r' \\', r'\hline', r'\endfirsthead',
         r'\hline', 'Cell & & ' + ' & '.join(ALGS) + r' \\', r'\hline', r'\endhead',
         r'\hline', r'\endfoot']
    for f, D in cells:
        L.append(f"{FNAME[f]}, $D={D}$ & Mean & " + ' & '.join(sci(S[(f, D, a)]['emean']) for a in ALGS) + r' \\')
        L.append(' & Std & ' + ' & '.join(sci(S[(f, D, a)]['estd']) for a in ALGS) + r' \\[2pt]')
    L.append(r'\hline')
    L.append('Mean rank & & ' + ' & '.join(f"{ranks[a]:.2f}" for a in ALGS) + r' \\')
    order = sorted(ALGS, key=lambda a: ranks[a])
    L.append('Overall rank & & ' + ' & '.join(str(order.index(a) + 1) for a in ALGS) + r' \\')
    L += [r'\end{longtable}', r'\end{landscape}']
    return '\n'.join(L)


# ==============================================================================
#  TABLE C  Holm post-hoc with PEO as control (Friedman ranks)
# ==============================================================================
def table_holm(ranks, n_blocks):
    k = len(ALGS)
    se = math.sqrt(k * (k + 1) / (6.0 * n_blocks))
    others = [a for a in ALGS if a != 'PEO']
    rows = []
    for a in others:
        z = (ranks[a] - ranks['PEO']) / se
        p = 2.0 * norm.sf(abs(z))
        rows.append([a, ranks[a], z, p])
    rows.sort(key=lambda r: r[3])
    m = len(rows)
    out = []
    adj_run = 0.0
    for i, (a, rk, z, p) in enumerate(rows):
        thr05 = 0.05 / (m - i)
        thr10 = 0.10 / (m - i)
        adj_run = max(adj_run, min(1.0, (m - i) * p))
        out.append((a, rk, z, p, thr05, thr10, adj_run))
    L = [r'\begin{table}[t]', r'\centering', r'\small',
         r'\caption{Holm post-hoc procedure on the Friedman ranks of Table~\ref{tab:raw_err}, with PEO as the control algorithm ($k = 10$ algorithms, $n = 29$ cells; mean rank of PEO ' + f"{ranks['PEO']:.2f}" + r'). $z = (R_j - R_{\mathrm{PEO}}) / \sqrt{k(k+1)/(6n)}$.}',
         r'\label{tab:holm}', r'\begin{tabular}{lrrrrrr}', r'\hline',
         r'Algorithm & Mean rank & $z$ & $p$ & Holm $\alpha/i$ (0.05) & Holm $\alpha/i$ (0.10) & Adjusted $p$ \\', r'\hline']
    for a, rk, z, p, t5, t10, ap in out:
        L.append(f"{a} & {rk:.2f} & {z:.3f} & {sci(p, 2)} & {t5:.4f} & {t10:.4f} & {sci(ap, 2)} \\\\")
    L += [r'\hline', r'\end{tabular}', r'\end{table}']
    return '\n'.join(L), out


# ==============================================================================
#  TABLE D  ablation per cell: speedup of each configuration over EO
# ==============================================================================
CFG_ORDER = ['gate+sign+pool', 'gate+sign', 'sign', 'sign~frozen', 'lam', 'gate', 'pool', 'r1', 'a2', 'a1', 'sign+lam+gate']
CFG_TEX = {'gate+sign+pool': 'PEO', 'gate+sign': 'g+s', 'sign': 'sign', 'sign~frozen': r'sign$\sim$fr.',
           'lam': 'lam', 'gate': 'gate', 'pool': 'pool', 'r1': 'r1', 'a2': 'a2', 'a1': 'a1',
           'sign+lam+gate': 's+l+g'}


def table_ablation():
    rows = read_csv('results/peo/table_ablation.csv')
    base = {(r['Function'], r['D']): r for r in rows if r['Config'] == 'baseline'}
    idx = {(r['Function'], r['D'], r['Config']): r for r in rows}
    cells = list(base)
    L = [r'\begin{landscape}', r'\scriptsize', r'\setlength{\tabcolsep}{3pt}',
         r'\begin{longtable}{lr' + 'r' * len(CFG_ORDER) + '}',
         r'\caption{Ablation per cell. EO: median NFE-to-VTR of EO. Other columns: speedup over EO (median NFE of EO divided by that of the configuration), followed by $^{+}$ or $^{-}$ when the paired Wilcoxon test after Holm correction finds the configuration faster or slower. A dash means the configuration reached the target in fewer than half of the runs; the success rate is then given in brackets.}\label{tab:abl_cells}\\',
         r'\hline', 'Cell & EO & ' + ' & '.join(CFG_TEX[c] for c in CFG_ORDER) + r' \\', r'\hline', r'\endfirsthead',
         r'\hline', 'Cell & EO & ' + ' & '.join(CFG_TEX[c] for c in CFG_ORDER) + r' \\', r'\hline', r'\endhead',
         r'\hline', r'\endfoot']
    for f, D in cells:
        b = base[(f, D)]
        cols = []
        for c in CFG_ORDER:
            r = idx.get((f, D, c))
            if r is None:
                cols.append('')
                continue
            sr = float(r['SuccessPct'])
            sp = r['Speedup']
            mark = {'+': '$^{+}$', '-': '$^{-}$'}.get(r.get('Wilcoxon_Holm', ''), '')
            if sr < 50 or not sp:
                cols.append(f"-- [{sr:.0f}]")
            else:
                cols.append(f"{float(sp):.2f}{mark}")
        L.append(f"{FNAME.get(f, f)}, $D={D}$ & {num(float(b['MedianNFE']))} & " + ' & '.join(cols) + r' \\')
    L += [r'\end{longtable}', r'\end{landscape}']
    return '\n'.join(L)


# ==============================================================================
#  TABLES E  engineering: best design and statistics per problem
# ==============================================================================
PROB = {
    'P1_SpeedReducer': ('Speed reducer', ['b', 'm', 'z', 'l_1', 'l_2', 'd_1', 'd_2'], 2994.4245),
    'P2_PressureVessel': ('Pressure vessel', ['T_s', 'T_h', 'R', 'L'], 5885.3328),
    'P3_WeldedBeam': ('Welded beam', ['h', 'l', 't', 'b'], 1.724852),
    'P4_TensionSpring': ('Tension/compression spring', ['d', 'D', 'N'], 0.012665),
}


def eng_cell(a, p):
    if a in PEO_LABEL:
        hits = glob.glob(f'results/cells/ENG__EO__{p}__{PEO_LABEL[a]}__N50__FE20000__*R30__*.json')
    else:
        hits = glob.glob(f'results/compare/eng_cells/ENGCMP__{a}__{p}__*.json')
    if len(hits) != 1:
        raise SystemExit(f"engineering {a} {p}: พบ {len(hits)} ไฟล์")
    return json.load(open(hits[0], encoding='utf-8'))


def tables_eng():
    stat_rows = read_csv('results/compare/table_engineering.csv')
    sidx = {(r['Problem'], r['Algorithm']): r for r in stat_rows}
    out = []
    for p, (title, vars_, known) in PROB.items():
        nv = len(vars_)
        L = [r'\begin{table}[t]', r'\centering', r'\scriptsize', r'\setlength{\tabcolsep}{3pt}',
             r'\caption{' + title + r' (30 seed-paired runs, 20{,}000 function evaluations, best known cost ' + f"{known}" + r'). Left: design variables of the best run, whose cost is the Best column. Right: statistics of the final cost over the runs; FR is the percentage of runs that ended feasible; the sign compares PEO with the algorithm by a Wilcoxon signed-rank test ($+$ PEO better, $-$ PEO worse, $=$ no difference, $\alpha = 0.05$).}',
             r'\label{tab:eng_' + p.split('_')[0].lower() + '}',
             r'\begin{tabular}{l' + 'r' * nv + '|rrrrrrc}', r'\hline',
             'Algorithm & ' + ' & '.join(f'${v}$' for v in vars_) + r' & Best & Mean & Worst & Std & Median & FR & \\', r'\hline']
        for a in ALGS:
            d = eng_cell(a, p)
            s = sidx[(p, a)]
            x = d['best_x']
            sign = {'+': '$+$', '-': '$-$', '=': '$=$'}.get(s.get('Wilcoxon(PEO side)', ''), '') if a != 'PEO' else ''
            L.append(f"{a} & " + ' & '.join(f"{v:.6g}" for v in x)
                     + f" & {float(s['Best']):.6g} & {float(s['Mean']):.6g} & {float(s['Worst']):.6g}"
                     + f" & {sci(float(s['Std']), 2)} & {float(s['Median']):.6g} & {float(s['FeasiblePct']):.0f} & {sign} \\\\")
        L += [r'\hline', r'\end{tabular}', r'\end{table}']
        out.append('\n'.join(L))
    return out


# ==============================================================================
#  FIGURE  box plots of penalized NFE on six cells
# ==============================================================================
BOX_CELLS = [('F01_Ackley1', 50), ('F07_Rastrigin', 100), ('F09_Schwefel12', 100),
             ('F11_Griewank', 50), ('F14_Schwefel24', 50), ('F16_Sphere', 100)]


def fig_box(S):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(2, 3, figsize=(12, 6.4), sharey=False)
    for ax, (f, D) in zip(axs.ravel(), BOX_CELLS):
        data = [S[(f, D, a)]['pen'] for a in ALGS]
        bp = ax.boxplot(data, widths=0.6, showfliers=True, patch_artist=True,
                        medianprops=dict(color='black', lw=1.2),
                        flierprops=dict(marker='.', ms=3, alpha=0.5))
        for i, b in enumerate(bp['boxes']):
            b.set_facecolor('#c0392b' if ALGS[i] == 'PEO' else ('#7f7f7f' if ALGS[i] == 'EO' else '#d9d9d9'))
            b.set_alpha(0.85)
        ax.set_yscale('log')
        ax.axhline(MAXFE, color='grey', ls=':', lw=0.8)
        ax.set_title(f"{FNAME[f].replace(chr(92)+chr(39), '')}, D={D}", fontsize=10)
        ax.set_xticks(range(1, len(ALGS) + 1))
        ax.set_xticklabels(ALGS, rotation=60, fontsize=7.5)
        ax.tick_params(axis='y', labelsize=8)
        ax.grid(axis='y', alpha=0.3)
    axs[0, 0].set_ylabel('Function evaluations to $10^{-8}$')
    axs[1, 0].set_ylabel('Function evaluations to $10^{-8}$')
    fig.tight_layout()
    p = os.path.join(FIG, 'box_nfe.pdf')
    fig.savefig(p)
    fig.savefig(p.replace('.pdf', '.png'), dpi=200)
    plt.close(fig)
    return p


# ==============================================================================
#  FIGURES redrawn with paper labels: convergence, diversity, critical difference
# ==============================================================================
REPR = [('F16_Sphere', 100), ('F07_Rastrigin', 100), ('F09_Schwefel12', 100),
        ('F12_PowellSingular2', 52), ('F14_Schwefel24', 50), ('F19_Wavy', 100)]
TR_LABS = [('baseline', 'EO', '#555555', '-', 1.0),
           ('sign~frozen', 'Shared sign, no learning', '#8E44AD', '--', 1.0),
           ('sign', 'Learned shared sign', '#E67E22', '-', 1.0),
           ('gate+sign', 'Gate + sign', '#27AE60', '-', 1.0),
           ('gate+sign+pool', 'PEO', '#C0392B', '-', 1.8),
           ('sign+lam+gate', 'Sign + lam + gate', '#2E86C1', '--', 1.0)]
FNAME_PLAIN = {k: v.replace("\\'", '').replace('--', '-') for k, v in FNAME.items()}


def load_trace(f, D, lab):
    hits = glob.glob(f'results/peo/traces/EO__{f}__D{D}__{lab}__*.json')
    if len(hits) != 1:
        raise SystemExit(f"trace {f} D{D} {lab}: พบ {len(hits)} ไฟล์")
    return json.load(open(hits[0], encoding='utf-8'))


def fig_traces():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for what, key, ylab, name, logy in [
            ('conv', 'logerr_q50', r'$\log_{10}$ error (median of 50 runs)', 'convergence', False),
            ('div', 'div_med', 'Diversity (mean std / range)', 'diversity', True)]:
        fig, axs = plt.subplots(2, 3, figsize=(11, 6.2))
        for ax, (f, D) in zip(axs.ravel(), REPR):
            for lab, disp, col, ls, lw in TR_LABS:
                t = load_trace(f, D, lab)
                g = np.asarray(t['grid'], float)
                y = np.array([np.nan if v is None else v for v in t[key]], float)
                ax.plot(g, y, color=col, ls=ls, lw=lw, label=disp)
                if what == 'conv' and lab in ('baseline', 'gate+sign+pool'):
                    lo = np.array([np.nan if v is None else v for v in t['logerr_q25']], float)
                    hi = np.array([np.nan if v is None else v for v in t['logerr_q75']], float)
                    ax.fill_between(g, lo, hi, color=col, alpha=0.15, lw=0)
            if logy:
                ax.set_yscale('log')
            ax.set_title(f"{FNAME_PLAIN[f]}, D = {D}", fontsize=10)
            ax.set_xlabel('Function evaluations', fontsize=9)
            ax.tick_params(labelsize=8)
            ax.grid(alpha=0.25)
        axs[0, 0].set_ylabel(ylab, fontsize=9)
        axs[1, 0].set_ylabel(ylab, fontsize=9)
        h, l = axs[0, 0].get_legend_handles_labels()
        fig.tight_layout(rect=(0, 0.07, 1, 1))
        fig.legend(h, l, loc='lower center', ncol=6, frameon=False, fontsize=8.5)
        p = os.path.join(FIG, f'{name}.pdf')
        fig.savefig(p)
        fig.savefig(p.replace('.pdf', '.png'), dpi=200)
        plt.close(fig)


def fig_cd(ranks, cd):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    names = sorted(ALGS, key=lambda a: ranks[a])
    k = len(names)
    fig, ax = plt.subplots(figsize=(8.5, 3.4))
    ax.set_xlim(k + 2.2, -1.2)
    ax.set_ylim(0, 1)
    ax.axis('off')
    y0 = 0.82
    ax.plot([1, k], [y0, y0], color='black', lw=1)
    for i in range(1, k + 1):
        ax.plot([i, i], [y0, y0 + 0.03], color='black', lw=1)
        ax.text(i, y0 + 0.05, str(i), ha='center', va='bottom', fontsize=9)
    # cliques: maximal runs of consecutive algorithms within CD
    r = [ranks[a] for a in names]
    cliques = []
    for i in range(k):
        j = i
        while j + 1 < k and r[j + 1] - r[i] < cd:
            j += 1
        if j > i and not any(a <= i and j <= b for a, b in cliques):
            cliques.append((i, j))
    for n, (i, j) in enumerate(cliques):
        yy = y0 - 0.06 - 0.045 * n
        ax.plot([r[i] - 0.03, r[j] + 0.03], [yy, yy], color='black', lw=3)
    half = (k + 1) // 2
    for n, a in enumerate(names):
        if n < half:
            yy = y0 - 0.30 - 0.11 * n
            ax.plot([r[n], r[n], 0.9], [y0, yy, yy], color='0.35', lw=0.8)
            ax.text(0.85, yy, f"{a} ({r[n]:.2f})", ha='left', va='center', fontsize=9,
                    fontweight=('bold' if a == 'PEO' else 'normal'))
        else:
            m = n - half
            yy = y0 - 0.30 - 0.11 * (k - 1 - n)
            ax.plot([r[n], r[n], k + 0.1], [y0, yy, yy], color='0.35', lw=0.8)
            ax.text(k + 0.15, yy, f"({r[n]:.2f}) {a}", ha='right', va='center', fontsize=9)
    ax.plot([1, 1 + cd], [0.04, 0.04], color='black', lw=1.5)
    ax.text(1 + cd / 2, 0.07, f"CD = {cd:.3f}", ha='center', va='bottom', fontsize=9)
    fig.tight_layout()
    p = os.path.join(FIG, 'cd.pdf')
    fig.savefig(p)
    fig.savefig(p.replace('.pdf', '.png'), dpi=200)
    plt.close(fig)


def main():
    ensure(TAB)
    ensure(FIG)
    cells, runs, _ = load_runs()
    S = {k: stats(v) for k, v in runs.items()}
    rk = {r['Algorithm']: float(r['MeanRank']) for r in read_csv('results/compare/table_ranks.csv')}
    n_blocks = int(read_csv('results/compare/table_ranks.csv')[0]['nBlocks'])

    open(os.path.join(TAB, 'raw_nfe.tex'), 'w', encoding='utf-8').write(table_nfe(cells, S))
    open(os.path.join(TAB, 'raw_err.tex'), 'w', encoding='utf-8').write(table_err(cells, S, rk))
    holm_tex, holm_rows = table_holm(rk, n_blocks)
    open(os.path.join(TAB, 'holm.tex'), 'w', encoding='utf-8').write(holm_tex)
    open(os.path.join(TAB, 'ablation_cells.tex'), 'w', encoding='utf-8').write(table_ablation())
    for p, t in zip(PROB, tables_eng()):
        open(os.path.join(TAB, f"eng_{p.split('_')[0].lower()}.tex"), 'w', encoding='utf-8').write(t)
    fig_box(S)
    fig_traces()
    fig_cd(rk, float(read_csv('results/compare/table_ranks.csv')[0]['CD']))

    # ---- สรุปไว้ตรวจ ----
    chk = {}
    for (f, D, a), s in S.items():
        chk[f"{f}|D{D}|{a}"] = dict(sr=s['sr'], mean=s['mean'], std=s['std'],
                                     emean=s['emean'], estd=s['estd'])
    json.dump(dict(cells=[f"{f}|D{D}" for f, D in cells], stats=chk,
                   holm=[dict(alg=a, rank=r, z=z, p=p, adj=ap) for a, r, z, p, _, _, ap in holm_rows]),
              open(os.path.join(OUT, 'check_values.json'), 'w'), indent=1)
    print(f"ตารางและรูปอยู่ใน {OUT}/  ({len(cells)} cells, {len(ALGS)} algorithms)")
    for a, r, z, p, t5, t10, ap in holm_rows:
        print(f"  Holm  {a:<14s} rank {r:5.2f}  z {z:6.3f}  p {p:.2e}  adj {ap:.2e}")


if __name__ == '__main__':
    main()
