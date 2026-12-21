from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'submission' / 'fig'
DATASETS = ['edbo_aryl', 'edbo_direct', 'edbo_direct_ext']
DATASET_LABELS = {
    'edbo_aryl': 'Buchwald–Hartwig',
    'edbo_direct': 'Direct arylation',
    'edbo_direct_ext': 'Direct arylation (extended)',
}
DATASET_COLORS = {
    'edbo_aryl': '#E07A5F',
    'edbo_direct': '#2A9D8F',
    'edbo_direct_ext': '#6C5B9B',
}
MODELS = ['Kimi K2.6', 'Intern-S1', 'GLM-5.2', 'MiniMax-M2.5', 'DeepSeek V4 Flash', 'Qwen2.5 32B']
METRICS = [
    ('first_query', 'First-query percentile'),
    ('auc10', r'AUC$_{1:10}$ percentile'),
    ('auc40', r'AUC$_{1:40}$ percentile'),
    ('final_best', 'Final best percentile'),
]

df = pd.read_csv(OUT / 'model_downstream_by_dataset_summary.csv')
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'pdf.fonttype': 42, 'ps.fonttype': 42})
fig, axes = plt.subplots(3, 4, figsize=(15.0, 9.2), sharey=True, layout=None)
x = np.arange(len(MODELS), dtype=float)
short = ['Kimi', 'Intern', 'GLM', 'MiniMax', 'DeepSeek', 'Qwen']
for r, dataset in enumerate(DATASETS):
    for c, (metric, title) in enumerate(METRICS):
        ax = axes[r, c]
        q = df[(df.dataset == dataset) & (df.metric == metric)].set_index('model').loc[MODELS].reset_index()
        y = q['mean'].to_numpy(float)
        e = q['sem'].to_numpy(float)
        ax.bar(x, y, width=0.68, color=DATASET_COLORS[dataset], alpha=0.88, edgecolor='white', linewidth=0.6)
        ax.errorbar(x, y, yerr=e, fmt='none', ecolor='#263238', capsize=2.4, linewidth=0.8, zorder=3)
        if r == 0:
            ax.set_title(title, fontsize=10.5, pad=8)
        if c == 0:
            ax.set_ylabel(DATASET_LABELS[dataset] + '\nPercentile', fontsize=9.2)
        ax.set_ylim(0, 103)
        ax.set_xticks(x)
        ax.set_xticklabels(short, rotation=42, ha='right', fontsize=7.2)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.grid(axis='y', color='#D7DEE8', linewidth=0.75, alpha=0.85)
        ax.set_axisbelow(True)
        ax.tick_params(labelsize=8)
fig.subplots_adjust(left=.085, right=.99, bottom=.09, top=.83, wspace=.15, hspace=.55)
handles = [plt.Rectangle((0, 0), 1, 1, color=DATASET_COLORS[d]) for d in DATASETS]
fig.legend(handles, [DATASET_LABELS[d] for d in DATASETS], loc='upper center', bbox_to_anchor=(0.5, .93), ncol=3, frameon=False, fontsize=8.7)
fig.suptitle('Downstream optimization performance by model and reaction dataset', fontsize=14, y=.98)
for ext in ('png', 'pdf', 'svg'):
    fig.savefig(OUT / f'fig_model_downstream_by_dataset_12bars.{ext}', dpi=420, bbox_inches='tight')
plt.close(fig)
print('Wrote dataset-colored 12-bar figure to', OUT)
