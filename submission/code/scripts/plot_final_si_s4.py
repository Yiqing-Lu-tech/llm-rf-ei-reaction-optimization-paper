from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
figs = Path(__file__).resolve().parents[2] / 'fig'
temp = figs
raw = pd.read_csv(figs / 'model_downstream_and_qwen_raw_metrics.csv')
qwen = raw[raw.model_label.isin([f'Qwen2.5 {s}' for s in ['7B','14B','32B','72B']])].drop_duplicates()
by_round = qwen.groupby(['model_label', 'dataset', 'round']).auc_percentile.agg(['mean','sem','size']).reset_index()
assert by_round['size'].eq(20).all()
labels = {'edbo_aryl': ('Buchwald–Hartwig', '#E07A5F'), 'edbo_direct': ('Direct arylation', '#2A9D8F'),
          'edbo_direct_ext': ('Direct arylation (extended)', '#6C5B9B')}
fig, axes = plt.subplots(2, 2, figsize=(12, 7.8), sharex=True, sharey=True)
for ax, scale in zip(axes.flat, ['7B','14B','32B','72B']):
    for dataset, (label, color) in labels.items():
        q = by_round[(by_round.model_label == f'Qwen2.5 {scale}') & (by_round.dataset == dataset)].sort_values('round')
        assert q['round'].tolist() == list(range(1, 41))
        r, y, sem = (q[c].to_numpy() for c in ['round','mean','sem'])
        ax.plot(r, y, color=color, linewidth=1.9, label=label)
        ax.fill_between(r, y-sem, y+sem, color=color, alpha=.14, linewidth=0)
    ax.set_title(f'Qwen2.5 {scale}', fontsize=11, pad=7)
    ax.set(xlim=(1, 40), ylim=(0, 103), xticks=[1, 10, 20, 30, 40])
    ax.spines[['top','right']].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis='y', color='#D7DEE8', linewidth=.75)
for ax in axes[1]: ax.set_xlabel('Optimization round')
for ax in axes[:,0]: ax.set_ylabel(r'AUC$_{1:t}$ percentile')
fig.subplots_adjust(left=.085, bottom=.08, right=.985, top=.83, hspace=.23, wspace=.10)
fig.legend(*axes[0,0].get_legend_handles_labels(), loc='upper center', bbox_to_anchor=(.5,.934), ncol=3, frameon=False)
fig.suptitle('Qwen2.5 scale comparison by reaction dataset', fontsize=14, y=.98)
s4 = temp / 'figure_s4.png'
fig.savefig(s4, dpi=420, facecolor='white')
plt.close(fig)

