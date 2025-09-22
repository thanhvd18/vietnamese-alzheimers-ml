from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def convert_models(results: pd.DataFrame) -> pd.DataFrame:
    results["Model"] = results["Model"].apply(lambda x: x.split("_")[0])
    return results


def plot_resilience(results_file_path: str, save_path: str):
    results = pd.read_csv(results_file_path)
    results = convert_models(results=results)

    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["Arial"]
    sns.set_theme(style="whitegrid", font="Arial")

    plt.figure(figsize=(5, 5))

    # ax = sns.lineplot(
    #     data=results,
    #     x="Worst Sample Ratio",
    #     y="AUC",
    #     hue="Model",
    #     style="Model",
    #     markers=True,
    #     dashes=False,
    #     linewidth=2.5,
    #     markersize=8,
    # )

    # test remove some values in the results
    results = results[results["Worst Sample Ratio"] != 0.1]
    results = results[results["Worst Sample Ratio"] != 0.2]
    results = results[results["Worst Sample Ratio"] != 0.3]
    results = results[results["Worst Sample Ratio"] != 0.4]
    # results = results[results["Worst Sample Ratio"] != 0.5]
    results = results[results["Worst Sample Ratio"] != 0.6]
    # results = results[results["Worst Sample Ratio"] != 0.7]
    results = results[results["Worst Sample Ratio"] != 0.8]
    # results = results[results["Worst Sample Ratio"] != 0.9]
    results = results[results["Worst Sample Ratio"] != 1.0]

    desired_order = ["RF", "XGB", "DNN", "DT", "FIGS", "GLM", "GAM"]
    order_mapping = {model: i for i, model in enumerate(desired_order)}
    results["order"] = results["Model"].map(order_mapping)
    df_sorted = results.sort_values("order").drop("order", axis=1)

    colors = [
        (255 / 255, 255 / 255, 0, 1),  # 11: Yellow (RF)
        (0, 255 / 255, 0, 1),  # 12: Green (XGB)
        (0, 255 / 255, 255 / 255, 1),  # 13: Cyan (DNN)
        (255 / 255, 165 / 255, 0, 1),  # 16: Orange (DT)
        (128 / 255, 0, 128 / 255, 1),  # 17: Purple (FIGS)
        (255 / 255, 0, 255 / 255, 1),  # 15: Magenta (GLM)
        (0, 0, 255 / 255, 1),  # 14: Blue (GAM)
    ]
    model_color_map = {model: color for model, color in zip(desired_order, colors)}

    ax = sns.boxplot(
        data=df_sorted,
        x="Worst Sample Ratio",
        y="AUC",
        hue="Model",
        width=0.8,
        palette=model_color_map,
    )

    ax.set_ylabel(
        "AUC",
        fontsize=24,
    )
    ax.set_xlabel(
        "Worst Sample Ratio\n(b)",
        fontsize=24,
    )

    plt.xticks(fontsize=24)
    plt.yticks(fontsize=24)

    plt.legend(
        title="Model",
        fontsize=12,
        title_fontsize=12,
        ncol=2,
        loc="lower right",
    )

    # Remove labels
    # plt.xlabel("")
    # plt.ylabel("")
    plt.legend().remove()

    plt.tight_layout()

    plt.savefig(save_path, format="svg", bbox_inches="tight", dpi=1000)
    print(f"\nPlot saved to {save_path}")

    # plt.show()
    plt.close()

    return save_path


def main():
    results_file_path = str(Path("./results/resilience_results.csv"))
    resilience_result_file_path = str(Path("./results/figures/resilience.svg"))
    plot_resilience(results_file_path, resilience_result_file_path)


if __name__ == "__main__":
    main()
