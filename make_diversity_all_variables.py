from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import make_prior_ablation_and_diversity_figures as base


def cumulative_variable_counts(frame: pd.DataFrame, fields: list[str]) -> pd.DataFrame:
    rows = []
    for seed, seed_df in frame.groupby("seed", sort=True):
        seen = {field: set() for field in fields}
        for _, item in seed_df.sort_values("round").iterrows():
            condition = item["condition"]
            for field in fields:
                value = condition.get(field)
                if value is not None:
                    seen[field].add(str(value))
            rows.append({
                "seed": int(seed),
                "round": int(item["round"]),
                "unique_variable_levels": sum(len(values) for values in seen.values()),
            })
    return pd.DataFrame(rows)


def main() -> None:
    base.setup_style()
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), sharey=True, constrained_layout=True)
    summary_rows = []
    detail_rows = []
    for ax, dataset in zip(axes, base.DATASETS):
        sample = base.load_method_trajectories(base.RF_DECAY["RF–EI"], dataset)
        fields = list(sample.iloc[0]["condition"].keys())
        raw = pd.read_csv(base.RAW_FILES[dataset])
        total_levels = int(sum(raw[field].nunique(dropna=True) for field in fields))
        field_label = ", ".join(field.replace("_SMILES", "").replace("_", " ") for field in fields)
        for method, root in base.RF_DECAY.items():
            df = base.load_method_trajectories(root, dataset)
            counts = cumulative_variable_counts(df, fields)
            q = base.aggregate_curve(counts, "unique_variable_levels")
            ax.fill_between(q["round"], q["mean"] - q["sem"], q["mean"] + q["sem"],
                            color=base.LIGHT[method], alpha=0.22, linewidth=0)
            ax.plot(q["round"], q["mean"], color=base.COLORS[method], linewidth=2.35, label=method)
            for _, row in q.iterrows():
                summary_rows.append({"dataset": dataset, "method": method, **row.to_dict()})
            counts["dataset"] = dataset
            counts["method"] = method
            detail_rows.extend(counts.to_dict("records"))
        ax.axhline(total_levels, color="#9AA4AF", linestyle="--", linewidth=0.9)
        ax.text(0.02, 0.96, f"Variables: {field_label}\nTotal available levels: {total_levels}",
                transform=ax.transAxes, va="top", ha="left", fontsize=8.2, color="#59636F")
        ax.set_title(base.LABELS[dataset])
        ax.set_xlim(1, 40)
        ax.set_xticks([1, 5, 10, 20, 30, 40])
        ax.set_xlabel("Optimization round")
        base.clean(ax)
    axes[0].set_ylabel("Cumulative unique variable levels")
    axes[-1].legend(frameon=False, loc="lower right", fontsize=9)
    fig.suptitle("Exploration diversity during active querying", fontsize=16, y=1.03)
    base.save(fig, "figS11_exploration_diversity_components")
    pd.DataFrame(summary_rows).to_csv(base.OUT / "figS11_exploration_diversity_components.csv", index=False)
    pd.DataFrame(detail_rows).to_csv(base.OUT / "figS11_exploration_diversity_components_by_seed.csv", index=False)
    print("Updated diversity figure with all candidate variables:")
    print(base.FIG / "figS11_exploration_diversity_components.png")


if __name__ == "__main__":
    main()
