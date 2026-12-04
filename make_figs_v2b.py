"""Redraw three figures of the Elsevier version with the paper's terminology.

Reads only existing results (no new runs):
  results/peo/peo_latest.json            path rows (EO -> PEO, one change at a time)
  results/peo/traces/*.json              per-cell traces, potential selector (v1)
  results/peo2/traces/*BdtsM50.json      per-cell traces, discounted Thompson sampling
  paper_v2/check_values.json             the 29 cells

Writes paper_v2/figures/{path,arms,payoff}.pdf and .png
"""
import os, json, glob, warnings
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams['pdf.fonttype'] = 42
plt.rcParams['ps.fonttype'] = 42

FIG = os.path.join('paper_v2', 'figures')
os.makedirs(FIG, exist_ok=True)
CELLS = [tuple(c.split('|')) for c in
         json.load(open(os.path.join('paper_v2', 'check_values.json'), encoding='utf-8'))['cells']]
POOL = [r'$C_{eq1}$', r'$C_{eq2}$', r'$C_{eq3}$', r'$C_{eq4}$', r'$C_{eq,ave}$']
U = (np.arange(20) + 0.5) / 20


def trace(root, f, D, lab, dts):
    pat = f'{root}/traces/EO__{f}__{D}__{lab}__*.json'
    hits = [h for h in glob.glob(pat) if h.endswith('BdtsM50.json') == dts]
    if len(hits) != 1:
        raise SystemExit(f'{pat} (dts={dts}): {len(hits)} files')
    return json.load(open(hits[0], encoding='utf-8'))


def rates(root, lab, point, dts=False):
    kn, ki = {'sign': ('cs_n', 'cs_i'), 'gate': ('cg_n', 'cg_i'), 'pool': ('cp_n', 'cp_i')}[point]
    shares, pays = [], []
    for f, D in CELLS:
        S = {k: np.asarray(v, float) for k, v in trace(root, f, D, lab, dts)['sums'].items()}
        n = S['n']
        with np.errstate(invalid='ignore', divide='ignore'):
            if point == 'sign':
                share = np.stack([1 - S['spos'] / n, S['spos'] / n], axis=1)
            elif point == 'gate':
                share = np.stack([1 - S['gon'] / n, S['gon'] / n], axis=1)
            else:
                share = S['pool'] / n[:, None]
            pays.append(S[ki] / S[kn])
        shares.append(share)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        return np.nanmean(np.stack(shares), 0), np.nanmean(np.stack(pays), 0)


def save(fig, name):
    p = os.path.join(FIG, name + '.pdf')
    fig.savefig(p)
    fig.savefig(p.replace('.pdf', '.png'), dpi=200)
    plt.close(fig)


def fig_path():
    rows = json.load(open('results/peo/peo_latest.json', encoding='utf-8'))['path']
    labs = ['EO', 'Shared sign,\nno learning', 'Learned\nshared sign', 'Gate + sign', 'PEO']
    cols = ['#555555', '#8E44AD', '#E67E22', '#27AE60', '#C0392B']
    cums = [1.0] + [r[4] for r in rows]
    fig, ax = plt.subplots(figsize=(6.8, 3.0))
    ax.bar(range(5), cums, color=cols, width=0.62, alpha=0.9)
    for i, r in enumerate(rows):
        ax.annotate('', xy=(i + 1, cums[i + 1]), xytext=(i, cums[i]),
                    arrowprops=dict(arrowstyle='->', color='0.3', lw=0.8))
        ax.text(i + 1, cums[i + 1] + 0.08,
                f"step $\\times${r[3]:.3f}\n{r[5]*100:.1f}% of log-speedup\nW/T/L {r[7]}",
                ha='center', va='bottom', fontsize=7)
    ax.set_xticks(range(5))
    ax.set_xticklabels(labs, fontsize=8)
    ax.set_ylabel('Cumulative speedup over EO\n(geometric mean, 29 cells)', fontsize=8)
    ax.set_ylim(0, max(cums) * 1.42)
    ax.axhline(1.0, color='0.5', lw=0.8, ls='--')
    ax.tick_params(labelsize=8)
    fig.tight_layout()
    save(fig, 'path')


def fig_arms():
    s_d, _ = rates('results/peo2', 'gate+sign+pool', 'sign', dts=True)
    s_p, _ = rates('results/peo', 'gate+sign+pool', 'sign')
    g_d, _ = rates('results/peo2', 'gate+sign+pool', 'gate', dts=True)
    g_p, _ = rates('results/peo', 'gate+sign+pool', 'gate')
    p_d, _ = rates('results/peo2', 'gate+sign+pool', 'pool', dts=True)
    p_p, _ = rates('results/peo', 'gate+sign+pool', 'pool')
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 4.8))
    for ax, d, p, ttl, ref in [(axes[0, 0], s_d[:, 1], s_p[:, 1], r'sign: share of $+1$ (cross $C_{eq}$)', 0.5),
                               (axes[0, 1], g_d[:, 1], g_p[:, 1], 'gate: share open', 0.5)]:
        ax.plot(U, d, color='#C0392B', lw=1.6, label='Discounted Thompson sampling')
        ax.plot(U, p, color='#E39A8F', lw=1.2, ls='--', label='Potential selector (PEO)')
        ax.axhline(ref, color='0.5', lw=0.7, ls=':')
        ax.set_title(ttl, fontsize=9)
    pc = plt.cm.viridis(np.linspace(0, 0.9, 5))
    for ax, a, ttl in [(axes[1, 0], p_d, r'pool, discounted Thompson sampling'),
                       (axes[1, 1], p_p, r'pool, potential selector (PEO)')]:
        for k in range(5):
            ax.plot(U, a[:, k], color=pc[k], lw=(1.6 if k == 4 else 1.0), label=POOL[k])
        ax.axhline(0.2, color='0.5', lw=0.7, ls=':')
        ax.set_title(ttl + r': share of each $C_{eq}$', fontsize=9)
    for ax in axes.ravel():
        ax.set_xlabel('Fraction of run elapsed', fontsize=8)
        ax.set_ylim(0, 1)
        ax.grid(alpha=0.25)
        ax.tick_params(labelsize=7)
        ax.legend(frameon=False, fontsize=7, ncol=(1 if ax in axes[0] else 2))
    axes[0, 0].set_ylabel('Share of decisions', fontsize=8)
    axes[1, 0].set_ylabel('Share of decisions', fontsize=8)
    fig.tight_layout()
    save(fig, 'arms')


def fig_payoff():
    fig, axes = plt.subplots(1, 3, figsize=(7.6, 2.8))
    spec = [('sign', 'sign~frozen', axes[0], ['approach ($-1$)', 'cross ($+1$)'], ['#2E86C1', '#C0392B']),
            ('gate', 'baseline', axes[1], ['closed', 'open'], ['#2E86C1', '#C0392B']),
            ('pool', 'baseline', axes[2], POOL, list(plt.cm.viridis(np.linspace(0, 0.9, 5))))]
    for point, ref, ax, arms, cols in spec:
        _, r0 = rates('results/peo', ref, point)
        _, r1 = rates('results/peo', 'gate+sign+pool', point)
        for k, arm in enumerate(arms):
            ax.plot(U, r0[:, k], color=cols[k], lw=1.3, label=arm)
            ax.plot(U, r1[:, k], color=cols[k], lw=0.9, ls='--')
        ax.set_title(point, fontsize=9)
        ax.set_xlabel('Fraction of run elapsed', fontsize=8)
        ax.grid(alpha=0.25)
        ax.tick_params(labelsize=7)
        ax.legend(frameon=False, fontsize=6.5)
    axes[0].set_ylabel('Improvement rate of the arm', fontsize=8)
    fig.tight_layout()
    save(fig, 'payoff')


if __name__ == '__main__':
    fig_path()
    fig_arms()
    fig_payoff()
    print('done:', sorted(os.listdir(FIG)))
