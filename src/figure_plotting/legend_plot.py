from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from matplotlib.patches import Rectangle


def create_legend_figure(results_file_path: str, save_path: str):
    results = pd.read_csv(results_file_path)
    results["Model"] = results["Model"].apply(lambda x: x.split("_")[0])

    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["Arial"]
    sns.set_theme(style="whitegrid", font="Arial")

    fig = plt.figure(figsize=(8, 0.5))

    models = ["RF", "XGB", "DNN", "DT", "FIGS", "GLM", "GAM"]
    colors = [
        (223 / 255, 223 / 255, 32 / 255, 1),  # 11: Yellow (RF)
        (32 / 255, 223 / 255, 32 / 255, 1),  # 12: Green (XGB)
        (32 / 255, 223 / 255, 223 / 255, 1),  # 13: Cyan (DNN)
        (223 / 255, 156 / 255, 32 / 255, 1),  # 16: Orange (DT)
        (112 / 255, 16 / 255, 112 / 255, 1),  # 17: Purple (FIGS)
        (223 / 255, 32 / 255, 223 / 255, 1),  # 15: Magenta (GLM)
        (32 / 255, 32 / 255, 223 / 255, 1),  # 14: Blue (GAM)
    ]

    legend_elements = [
        Rectangle(
            (0, 0), 1, 1, facecolor=color, edgecolor="black", linewidth=0.5, label=model
        )
        for model, color in zip(models, colors)
    ]

    with sns.axes_style("whitegrid"):
        fig.legend(
            handles=legend_elements,
            ncol=1,
            loc="center",
            fontsize=12,
            frameon=False,
            handlelength=1,
            handleheight=1,
            handletextpad=0.5,
            borderpad=0,
            labelspacing=0.5,
        )

    plt.savefig(
        save_path, format="svg", bbox_inches="tight", dpi=1000, transparent=False
    )
    print(f"\nLegend saved to {save_path}")

    plt.close()


def main():
    results_file_path = str(Path("./results/resilience_results.csv"))
    legend_file_path = str(Path("./results/figures/legend.svg"))
    create_legend_figure(results_file_path, legend_file_path)


if __name__ == "__main__":
    main()
