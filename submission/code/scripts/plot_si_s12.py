from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from make_revised_manuscript_figures import all_traj, endpoint_values, GROUPS, GROUP_COLORS, LABEL, style, clean

FIG = Path(__file__).resolve().parents[2] / 'fig'

def main():
    style()
    trajectories = all_traj()
    fig, axes = plt.subplots(2, 3, figsize=(16, 4.8), layout='constrained')
    for col, (group, tasks) in enumerate(GROUPS.items()):
        for row, (metric, title) in enumerate([('t95','Rounds earlier to the 95th percentile'),
                                               ('best','Final best difference (percentile points)')]):
            ax = axes[row, col]
            for i, (ds, v) in enumerate(endpoint_values(trajectories, tasks, metric)):
                ax.scatter(v, i + np.random.default_rng(i + col*11).normal(0,.035,len(v)),
                           s=15, color=GROUP_COLORS[group], alpha=.72, linewidths=0)
                ax.errorbar(np.mean(v), i, xerr=np.std(v,ddof=1)/np.sqrt(len(v)), fmt='o',
                            color='#24223A', markersize=4, capsize=2)
            ax.axvline(0, color='#667085', linestyle='--', linewidth=.8)
            ax.set_yticks(range(len(tasks)), [LABEL[ds] for ds in tasks])
            ax.invert_yaxis()
            ax.set_xlabel(title)
            ax.set_title(group if row == 0 else '')
            clean(ax, 'x')
    fig.savefig(FIG/'figS12_endpoints_regenerated.png', dpi=320, facecolor='white')
    plt.close(fig)

if __name__ == '__main__':
    main()
