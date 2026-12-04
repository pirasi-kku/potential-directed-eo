# -*- coding: utf-8 -*-
"""
make_peo_extra.py
=================
ตารางและรูปของเปเปอร์ PEO ที่ make_paper_v2.py ไม่ได้ทำ  อ่านผลที่มีอยู่แล้วเท่านั้น ไม่รันการทดลอง

ไฟล์ที่เขียน
    results/_derived/cec17_runs.json    error ราย run ของทุกอัลกอริทึมบน CEC 2017 (51 รัน ต่อ ฟังก์ชัน ต่อ D)
    results/_derived/eng_raw.json       สถิติของปัญหาวิศวกรรมสี่ข้อ ต่ออัลกอริทึม (รวม best_x)
    results/_derived/sens_nfe.json      NFE ราย run ของ 75 ชุดพารามิเตอร์ และของ EO (25 รันแรก)
    paper_v2/tables/cec_d10.tex, cec_d30.tex, cec_d50.tex   mean (std) ของ error ต่อฟังก์ชัน
    paper_v2/tables/cec_summary.tex        Friedman mean rank, Holm (PEO เป็น control), +/=/-
    paper_v2/tables/eng_p1.tex ... eng_p4.tex             ปัญหาวิศวกรรม ทีละข้อ
    paper_v2/figures/sign_step.pdf, .png   รูปที่ 1: ตำแหน่งใหม่เมื่อ sign แยกรายมิติกับ sign ร่วม

แหล่งข้อมูล
    results/cec17/cells              run_cec17.py     PEO, EO และคู่เทียบ 8 ตัว
    results/eofamily/cec17/cells     run_eofamily.py  self-EO, self-EO-u, AEO
    results/cells/ENG__EO__*         run_peo.py       EO (baseline) และ PEO (gate+sign+pool) บนปัญหาวิศวกรรม
    results/compare/eng_cells        run_compare.py   คู่เทียบ 8 ตัว บนปัญหาวิศวกรรม
    results/eofamily/eng/cells       run_eofamily.py  self-EO, self-EO-u, AEO บนปัญหาวิศวกรรม
    results/peo_sens/cells           run_peo_sens.py  74 ชุดพารามิเตอร์
    results/peo/cells                run_peo.py       PEO (ชุดที่ใช้ในเปเปอร์) และ EO

ในตารางของเปเปอร์ คอลัมน์ self-EO คือ self-EO-u (lambda ใน [0, 1]) ดูเหตุผลใน pgm_eofamily.py

สถิติ
    CEC 2017: error <= 1e-8 นับเป็น 0 ก่อนคิดค่าใด ๆ, Wilcoxon signed-rank จับคู่ seed
    (zero_method='zsplit', alpha 0.05) เหมือน run_cec17.analyse, Friedman บน mean error,
    Holm ของ z = (R_i - R_PEO) / sqrt(k(k+1)/(6n))
    ปัญหาวิศวกรรม: pgm_engineering.paired_wilcoxon (seed ที่ feasible ทั้งคู่)

การรัน
    python make_peo_extra.py

VERSION: 1.0
"""

import os
import re
import glob
import json

import numpy as np

VERSION = "1.0"
RES = 'results'
DER = os.path.join(RES, '_derived')
TAB = os.path.join('paper_v2', 'tables')
FIG = os.path.join('paper_v2', 'figures')
VTR = 1e-8
ALPHA = 0.05
DIMS = (10, 30, 50)
FUNCS = [1] + list(range(3, 31))

# ชื่อในเปเปอร์ -> ชื่อในผล
CEC_ALGS = {'PEO': 'PEO', 'EO': 'EO', 'self-EO': 'self-EO-u', 'AEO': 'AEO',
            'LSHADE-SPACMA': 'LSHADE-SPACMA', 'SHADE': 'SHADE', 'CMA-ES': 'CMA-ES',
            'GWO': 'GWO', 'GSA': 'GSA', 'PSO': 'PSO', 'SSA': 'SSA', 'GA': 'GA'}
CEC_PART1 = ['PEO', 'EO', 'self-EO', 'AEO', 'LSHADE-SPACMA', 'SHADE']
CEC_PART2 = ['PEO', 'CMA-ES', 'GWO', 'GSA', 'PSO', 'SSA', 'GA']
ENG_ROWS = ['PEO', 'EO', 'GWO', 'CMA-ES', 'SHADE', 'GSA', 'LSHADE-SPACMA', 'PSO', 'SSA', 'GA']
ENG_ALL = ENG_ROWS + ['self-EO', 'AEO']
PROBLEMS = ['P1_SpeedReducer', 'P2_PressureVessel', 'P3_WeldedBeam', 'P4_TensionSpring']
ENG_FMT = {   # caption, ชื่อตัวแปร, ทศนิยมของตัวแปร, ทศนิยมของค่าเป้าหมาย
    'P1_SpeedReducer': ('Results on the speed reducer.',
                        ['$b$', '$m$', '$z$', '$l_1$', '$l_2$', '$d_1$', '$d_2$'], [4] * 7, 2),
    'P2_PressureVessel': ('Results on the pressure vessel.',
                          ['$T_s$', '$T_h$', '$R$', '$L$'], [4, 4, 3, 3], 2),
    'P3_WeldedBeam': ('Results on the welded beam.', ['$h$', '$l$', '$t$', '$b$'], [4] * 4, 5),
    'P4_TensionSpring': ('Results on the tension/compression spring.',
                         ['$d$', '$D$', '$N$'], [5, 5, 3], 6),
}


def load(path):
    with open(path, encoding='utf-8') as fh:
        return json.load(fh)


def save(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as fh:
        json.dump(obj, fh)


def write(name, text):
    os.makedirs(TAB, exist_ok=True)
    with open(os.path.join(TAB, name), 'w', encoding='utf-8') as fh:
        fh.write(text)
    print(f"  wrote {os.path.join(TAB, name)}")


# ==============================================================================
#  DERIVED DATA
# ==============================================================================
def cec_runs():
    """{alg|fid|D: {err, seeds, max_fes}} รวม 3 chunk ตามลำดับ"""
    pat = re.compile(r'__(?P<alg>[^_][^/]*?)__F(?P<fid>\d+)__D(?P<D>\d+)__.*__c(?P<c>\d+)of(?P<n>\d+)__')
    parts = {}
    for d in (os.path.join(RES, 'cec17', 'cells'), os.path.join(RES, 'eofamily', 'cec17', 'cells')):
        for f in glob.glob(os.path.join(d, '*.json')):
            m = pat.search(os.path.basename(f))
            if m is None:
                continue
            key = f"{m['alg']}|{int(m['fid'])}|{int(m['D'])}"
            parts.setdefault(key, {})[int(m['c'])] = load(f)
    out = {}
    for key in sorted(parts):
        ch = parts[key]
        if sorted(ch) != list(range(ch[0]['n_chunks'])):
            raise SystemExit(f"incomplete CEC 2017 cell: {key}")
        out[key] = dict(err=[e for k in sorted(ch) for e in ch[k]['err']],
                        seeds=[s for k in sorted(ch) for s in ch[k]['seeds']],
                        max_fes=ch[0]['max_fes'])
    return out


def eng_cells():
    """{alg: {problem: cell}} ของทุกอัลกอริทึมบนปัญหาวิศวกรรม (รวม obj_list, feas_list)"""
    cells = {}
    for p in PROBLEMS:
        for lab, name in (('baseline', 'EO'), ('gate+sign+pool', 'PEO')):
            f = glob.glob(os.path.join(RES, 'cells', f'ENG__EO__{p}__{lab}__N50__*.json'))
            cells.setdefault(name, {})[p] = load(f[0])
        for f in glob.glob(os.path.join(RES, 'compare', 'eng_cells', f'ENGCMP__*__{p}__*.json')):
            c = load(f)
            cells.setdefault(c['algo'], {})[p] = c
        for f in glob.glob(os.path.join(RES, 'eofamily', 'eng', 'cells', f'EOFENG__*__{p}__*.json')):
            c = load(f)
            name = {'self-EO-u': 'self-EO', 'self-EO': 'self-EO-int'}.get(c['algo'], c['algo'])
            cells.setdefault(name, {})[p] = c
    return cells


def eng_raw(cells):
    keys = ('best', 'mean', 'worst', 'std', 'median', 'n_feasible', 'n_runs', 'best_x')
    return {f"{a}|{p}": {k: cells[a][p][k] for k in keys}
            for a in sorted(cells) if a in ENG_ALL for p in PROBLEMS}


def sens_nfe():
    pat = re.compile(r'SENS__(?P<f>.+?)__D(?P<D>\d+)__a(?P<a>[\d.]+)_e(?P<e>[\d.]+)_m(?P<m>[\d.]+)__R(?P<R>\d+)__')
    out, runs = {}, None
    for f in sorted(glob.glob(os.path.join(RES, 'peo_sens', 'cells', 'SENS__*.json'))):
        m = pat.search(os.path.basename(f))
        c = load(f)
        runs = c['n_runs']
        out[f"{float(m['a'])}|{float(m['e'])}|{float(m['m'])}|{m['f']}|D{int(m['D'])}"] = c['nfe_list']
    for lab, name in (('gate+sign+pool', 'PEO'), ('baseline', 'EO')):
        for f in sorted(glob.glob(os.path.join(RES, 'peo', 'cells', f'EO__*__{lab}__N50__*.json'))):
            c = load(f)
            out[f"{name}|{c['function']}|D{c['D']}"] = c['nfe_list'][:runs]
    return out


# ==============================================================================
#  CEC 2017 TABLES
# ==============================================================================
def sci(v, digits=2):
    if v == 0:
        return '0'
    m, e = f"{v:.{digits}e}".split('e')
    return f"{m}e{int(e)}"


def cec_stats(runs):
    from scipy.stats import wilcoxon
    E, S = {}, {}
    for D in DIMS:
        for fid in FUNCS:
            for a, src in CEC_ALGS.items():
                e = np.asarray(runs[f"{src}|{fid}|{D}"]['err'], float)
                E[(D, fid, a)] = np.where(e <= VTR, 0.0, e)
            base = E[(D, fid, 'PEO')]
            for a in CEC_ALGS:
                if a == 'PEO':
                    continue
                d = E[(D, fid, a)] - base
                if np.allclose(d, 0):
                    S[(D, fid, a)] = '='
                    continue
                p = float(wilcoxon(base, E[(D, fid, a)], zero_method='zsplit').pvalue)
                S[(D, fid, a)] = ('=' if p >= ALPHA else
                                  ('+' if np.median(d) > 0 or (np.median(d) == 0 and np.mean(d) > 0) else '-'))
    return E, S


def holm(p):
    p = np.asarray(p, float)
    adj = np.full(len(p), np.nan)
    order = np.argsort(p)
    run = 0.0
    for j, i in enumerate(order):
        run = max(run, min(1.0, (len(order) - j) * p[i]))
        adj[i] = run
    return adj


def cec_ranks(E):
    from scipy.stats import rankdata, norm
    algs = list(CEC_ALGS)
    out = {}
    for D in DIMS:
        M = np.array([[np.mean(E[(D, fid, a)]) for a in algs] for fid in FUNCS])
        R = np.array([rankdata(r) for r in M])
        mr = R.mean(axis=0)
        n, k = R.shape
        se = np.sqrt(k * (k + 1) / (6.0 * n))
        ci = algs.index('PEO')
        others = [a for a in algs if a != 'PEO']
        z = [(mr[algs.index(a)] - mr[ci]) / se for a in others]
        adj = holm([2 * norm.sf(abs(v)) for v in z])
        out[D] = dict(rank=dict(zip(algs, mr)), adj=dict(zip(others, adj)))
    return out


def cec_table(E, S, D):
    algs = list(CEC_ALGS)
    best = {fid: min(np.mean(E[(D, fid, a)]) for a in algs) for fid in FUNCS}
    L = []
    for part, cols, lab in ((1, CEC_PART1, f'tab:cec_d{D}'), (2, CEC_PART2, f'tab:cec_d{D}b')):
        head = 'Test function & ' + ' & '.join(cols) + r' \\'
        if part == 2:
            L.append('')
        L += [r'\begin{landscape}', r'\scriptsize', r'\setlength{\tabcolsep}{3pt}',
              r'\begin{longtable}{l' + 'r' * len(cols) + '}',
              rf'\caption{{Error on CEC 2017 at $D = {D}$, part {part} of 2.}}\label{{{lab}}}\\',
              r'\hline', head, r'\hline', r'\endfirsthead', r'\hline', head, r'\hline', r'\endhead',
              r'\hline', r'\endfoot']
        for fid in FUNCS:
            cells = []
            for a in cols:
                e = E[(D, fid, a)]
                m, s = float(np.mean(e)), float(np.std(e, ddof=1))
                txt = f"{sci(m)} ({sci(s)})"
                if m == best[fid]:
                    txt = r'\textbf{' + txt + '}'
                if a != 'PEO':
                    sg = S[(D, fid, a)]
                    txt += r'\phantom{$^{+}$}' if sg == '=' else ('$^{+}$' if sg == '+' else '$^{-}$')
                cells.append(txt)
            L.append(f"F{fid} & " + ' & '.join(cells) + r' \\')
        L += [r'\end{longtable}', r'\end{landscape}']
    return '\n'.join(L) + '\n'


def cec_summary(S, rk):
    algs = sorted(CEC_ALGS, key=lambda a: rk[30]['rank'][a])
    L = [r'\begin{table}[!htbp]', r'\centering', r'\footnotesize', r'\setlength{\tabcolsep}{4pt}',
         r'\caption{Ranks and paired comparisons on CEC 2017.}', r'\label{tab:cec_summary}',
         r'\begin{tabular}{l' + 'rrc' * len(DIMS) + '}', r'\hline',
         ' & ' + ' & '.join(rf'\multicolumn{{3}}{{c}}{{$D = {D}$}}' for D in DIMS) + r' \\',
         'Algorithm & ' + ' & '.join([r'Rank & Adj. $p$ & $+/=/-$'] * len(DIMS)) + r' \\', r'\hline']
    for a in algs:
        row = [a]
        for D in DIMS:
            row.append(f"{rk[D]['rank'][a]:.2f}")
            if a == 'PEO':
                row += ['', '']
            else:
                s = [S[(D, fid, a)] for fid in FUNCS]
                row += [sci(rk[D]['adj'][a]), f"{s.count('+')}/{s.count('=')}/{s.count('-')}"]
        L.append(' & '.join(row) + r' \\')
    L += [r'\hline', r'\end{tabular}', r'\end{table}']
    return '\n'.join(L) + '\n'


# ==============================================================================
#  ENGINEERING TABLES
# ==============================================================================
def eng_table(cells, p, idx):
    from pgm_engineering import paired_wilcoxon
    cap, names, xd, fd = ENG_FMT[p]
    nv = len(names)
    L = [r'\begin{table}[t]', r'\centering', r'\scriptsize', r'\setlength{\tabcolsep}{3pt}',
         rf'\caption{{{cap}}}', rf'\label{{tab:eng_p{idx}}}',
         r'\begin{tabular}{l' + 'r' * nv + '|rrrrrrc}', r'\hline',
         'Algorithm & ' + ' & '.join(names) + r' & Best & Mean & Worst & Std & Median & FR & Sign \\',
         r'\hline']
    peo = cells['PEO'][p]
    for a in ENG_ROWS:
        c = cells[a][p]
        xs = [f"{v:.{d}f}" for v, d in zip(c['best_x'], xd)]
        st = [f"{c[k]:.{fd}f}" for k in ('best', 'mean', 'worst')] + [sci(c['std'])] + [f"{c['median']:.{fd}f}"]
        fr = f"{100 * c['n_feasible'] / c['n_runs']:.0f}"
        sg = '' if a == 'PEO' else f"${paired_wilcoxon(peo, c)[0]}$"
        L.append(' & '.join([a] + xs + st + [fr, sg]) + r' \\')
    L += [r'\hline', r'\end{tabular}', r'\end{table}']
    return '\n'.join(L)


# ==============================================================================
#  FIGURE 1
# ==============================================================================
def sign_step_figure():
    """ตำแหน่งใหม่จากสมการปรับตำแหน่งของ EO เมื่อ gate ปิด (G = 0) ใน 2 มิติ
    C_new = C_eq + (C - C_eq) * F,  F = a1 * sign * (exp(-lambda t) - 1),  a1 = 2, t = 0.6"""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rng = np.random.default_rng(20261102)
    C, Ceq, t, a1, n = np.array([1.0, 0.6]), np.zeros(2), 0.6, 2.0, 1500
    lam = rng.random((n, 2))
    base = np.exp(-lam * t) - 1.0
    s_ind = np.sign(rng.random((n, 2)) - 0.5)
    s_shared = np.repeat(np.sign(rng.random((n, 1)) - 0.5), 2, axis=1)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    for ax, s, title in ((axes[0], s_ind, 'EO: one sign per dimension'),
                         (axes[1], s_shared, 'PEO: one sign for all dimensions')):
        X = Ceq + (C - Ceq) * (a1 * s * base)
        ax.axhline(0, color='0.75', lw=0.8, zorder=0)
        ax.axvline(0, color='0.75', lw=0.8, zorder=0)
        ax.scatter(X[:, 0], X[:, 1], s=4, color='#4c72b0', alpha=0.45, lw=0)
        ax.scatter([Ceq[0]], [Ceq[1]], marker='*', s=260, color='#c44e52', zorder=3, label=r'$\mathbf{C}_{eq}$')
        ax.scatter([C[0]], [C[1]], s=80, color='black', zorder=3, label=r'$\mathbf{C}$')
        ax.set_title(title, fontsize=13)
        ax.set_xlabel(r'$x_1$', fontsize=13)
        ax.set_xlim(-1.0, 1.15)
        ax.set_ylim(-0.6, 0.75)
    axes[0].set_ylabel(r'$x_2$', fontsize=13)
    axes[0].legend(loc='lower right', fontsize=11, frameon=False)
    fig.tight_layout()
    os.makedirs(FIG, exist_ok=True)
    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(FIG, f'sign_step.{ext}'), dpi=300)
    plt.close(fig)
    print(f"  wrote {os.path.join(FIG, 'sign_step.pdf')}, .png")


# ==============================================================================
#  MAIN
# ==============================================================================
def main():
    print(f"make_peo_extra {VERSION}")
    runs = cec_runs()
    save(runs, os.path.join(DER, 'cec17_runs.json'))
    cells = eng_cells()
    save(eng_raw(cells), os.path.join(DER, 'eng_raw.json'))
    save(sens_nfe(), os.path.join(DER, 'sens_nfe.json'))
    print(f"  wrote {DER}/cec17_runs.json, eng_raw.json, sens_nfe.json")
    E, S = cec_stats(runs)
    rk = cec_ranks(E)
    for D in DIMS:
        write(f'cec_d{D}.tex', cec_table(E, S, D))
    write('cec_summary.tex', cec_summary(S, rk))
    for i, p in enumerate(PROBLEMS, 1):
        write(f'eng_p{i}.tex', eng_table(cells, p, i))
    sign_step_figure()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
