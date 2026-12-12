"""Regenerate the paper's AP figure from the recorded results, without fitting models."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--results', default='final_results')
    parser.add_argument('--output', default='final_results/ap_comparison.pdf')
    args = parser.parse_args()
    root = Path(args.results)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    order = ['M1', 'M4', 'Forest', 'kNN']
    labels = ['M1 logistic (baseline)', 'M4 logistic', 'M4 random forest', 'M4 kNN']
    colors = ['#536174', '#137E83', '#30475E', '#727C89']
    fig, axes = plt.subplots(1, 2, figsize=(8.7, 4.05), sharey=True, sharex=True)
    for ax, period, title in zip(axes, ['validation', 'test'], ['Sep–Oct validation', 'Nov–Dec test']):
        tab = pd.read_csv(root / f'{period}_AP.csv').set_index('model').loc[order]
        prevalence = float(tab.prevalence.iloc[0])
        ax.axvline(prevalence, linestyle='--', color='#98733F', lw=1.3)
        for j, (name, color) in enumerate(zip(order, colors)):
            row = tab.loc[name]
            ax.errorbar(row.AP, j, xerr=[[row.AP-row.low], [row.high-row.AP]], fmt='o', color=color,
                        capsize=3.5, markersize=5.2, linewidth=1.3, zorder=3)
        ax.set_title(f'{title} (rate {prevalence:.3f})', fontsize=10.8)
        ax.set_xlabel('Average precision (95% day-bootstrap CI)', fontsize=9)
        ax.set_xlim(.18, .41)
        ax.set_xticks(np.arange(.20, .401, .05))
        ax.grid(axis='x', color='#e6e6e6', linewidth=.75)
        ax.tick_params(axis='both', labelsize=9)
        ax.set_yticks(range(len(order)), labels=labels)
    axes[0].invert_yaxis()
    fig.text(.5,.035,'Dashed line: delay rate = AP of a constant score',ha='center',fontsize=9)
    fig.subplots_adjust(left=.25, right=.98, bottom=.20, top=.88, wspace=.16)
    fig.savefig(output, bbox_inches='tight')
    fig.savefig(output.with_suffix('.png'), dpi=220, bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    main()
