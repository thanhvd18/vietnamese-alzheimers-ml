import itertools
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def plot_bandwidth(results_file_path: str, save_path: str):
    results = None
    with open(results_file_path, "r", encoding="utf-8") as f:
        results = json.load(f)
    results = dict(results)

    all_bandwidths = []
    model_names = []
    correctness = []

    for model in results.keys():
        oof_predictions = results[model]["y_pred_proba_by_fold"]
        oof_predictions = np.array(list(itertools.chain.from_iterable(oof_predictions)))
        # predict proba returns 2 values (each for a class, there are 2 classes)
        # therefore we only take one value here
        oof_predictions = oof_predictions[:, 1]
        predictions = results[model]["y_pred_by_fold"]
        predictions = np.array(list(itertools.chain.from_iterable(predictions)))
        labels = results[model]["y_true_by_fold"]
        labels = np.array(list(itertools.chain.from_iterable(labels)))

        correct_oof_predictions = []
        incorrect_oof_predictions = []

        for i in range(len(predictions)):
            if predictions[i] == labels[i]:
                correct_oof_predictions.append(oof_predictions[i])
            else:
                incorrect_oof_predictions.append(oof_predictions[i])

        correct_oof_predictions = np.array(correct_oof_predictions)
        incorrect_oof_predictions = np.array(incorrect_oof_predictions)

        print(
            f"{model} made {len(correct_oof_predictions)} correct and {len(incorrect_oof_predictions)} incorrect predictions."
        )

        correct_bandwidths = np.sqrt(
            correct_oof_predictions * (1 - correct_oof_predictions)
        )
        all_bandwidths.extend(correct_bandwidths)
        model_names.extend([model] * len(correct_bandwidths))
        correctness.extend(["Correct"] * len(correct_bandwidths))

        incorrect_bandwidths = np.sqrt(
            incorrect_oof_predictions * (1 - incorrect_oof_predictions)
        )
        all_bandwidths.extend(incorrect_bandwidths)
        model_names.extend([model] * len(incorrect_bandwidths))
        correctness.extend(["Incorrect"] * len(incorrect_bandwidths))

    df_plot = pd.DataFrame(
        {
            "Model": model_names,
            "Bandwidth": all_bandwidths,
            "Correctness": correctness,
        }
    )

    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["Arial"]
    sns.set_theme(style="whitegrid", font="Arial")

    plt.figure(figsize=(5, 5))

    desired_order = ["RF", "XGB", "DNN", "DT", "FIGS", "GLM", "GAM"]
    order_mapping = {model: i for i, model in enumerate(desired_order)}
    df_plot["order"] = df_plot["Model"].map(order_mapping)
    df_sorted = df_plot.sort_values("order").drop("order", axis=1)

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
        x="Correctness",
        y="Bandwidth",
        hue="Model",
        data=df_sorted,
        width=0.6,
        palette=model_color_map,
    )

    ax.set_ylabel(
        "Prediction interval bandwidth",  # ($\sqrt{\hat{p}(1-\hat{p})}$)
        fontsize=24,
    )
    ax.set_xlabel(
        "Prediction Correctness\n(c)",
        fontsize=24,
    )

    plt.xticks(fontsize=24, rotation=0)
    plt.yticks(fontsize=24)
    ax.yaxis.get_label().set_position((0, 0.4))

    plt.legend().remove()

    plt.tight_layout()

    plt.savefig(save_path, format="svg", bbox_inches="tight", dpi=1000)
    print(f"\nPlot saved to {save_path}")

    # plt.show()
    plt.close()

    return save_path


def plot_bandwidth_four_groups(
    results_file_path: str, save_path: str, pred: int, label: int
):
    results = None
    with open(results_file_path, "r", encoding="utf-8") as f:
        results = json.load(f)
    results = dict(results)

    all_bandwidths = []
    model_names = []

    for model in results.keys():
        oof_predictions = results[model]["y_pred_proba_by_fold"]
        oof_predictions = np.array(list(itertools.chain.from_iterable(oof_predictions)))
        # predict proba returns 2 values (each for a class, there are 2 classes)
        # therefore we only take one value here
        oof_predictions = oof_predictions[:, 1]
        predictions = results[model]["y_pred_by_fold"]
        predictions = np.array(list(itertools.chain.from_iterable(predictions)))
        labels = results[model]["y_true_by_fold"]
        labels = np.array(list(itertools.chain.from_iterable(labels)))
        filtered_oof_predictions = []
        for i in range(len(predictions)):
            if predictions[i] == pred and labels[i] == label:
                filtered_oof_predictions.append(oof_predictions[i])
        filtered_oof_predictions = np.array(filtered_oof_predictions)
        print(model, len(filtered_oof_predictions))
        bandwidths = np.sqrt(filtered_oof_predictions * (1 - filtered_oof_predictions))

        all_bandwidths.extend(bandwidths)
        model_names.extend([model] * len(bandwidths))

    df_plot = pd.DataFrame(
        {
            "Model": model_names,
            "Bandwidth": all_bandwidths,
        }
    )

    plt.rcParams.update(
        {
            "text.usetex": True,
            "font.family": "Computer Modern",
        }
    )

    sns.set_theme(style="whitegrid", font="Computer Modern")

    plt.figure(figsize=(6, 5))

    desired_order = ["RF", "XGB", "DNN", "DT", "FIGS", "GLM", "GAM"]
    order_mapping = {model: i for i, model in enumerate(desired_order)}
    df_plot["order"] = df_plot["Model"].map(order_mapping)
    df_sorted = df_plot.sort_values("order").drop("order", axis=1)

    ax = sns.boxplot(
        x="Model",
        y="Bandwidth",
        hue="Model",
        data=df_sorted,
        width=0.6,
    )

    ax.set_ylabel(
        "Prediction interval bandwidth ($\sqrt{\hat{p}(1-\hat{p})}$)",
        fontsize=24,
    )
    ax.set_xlabel(
        "Model",
        fontsize=24,
    )

    # Remove labels
    # plt.xlabel("")
    # plt.ylabel("")
    # plt.legend().remove()

    plt.xticks(fontsize=24)
    plt.yticks(fontsize=24)

    plt.tight_layout()

    plt.savefig(save_path, format="svg", bbox_inches="tight", dpi=1000)
    print(f"\nPlot saved to {save_path}")

    plt.close()

    return save_path


def main():
    results_file_path = str(Path("./results/results.json"))
    plot_bandwidth(
        results_file_path,
        str(Path("./results/figures/reliability.svg")),
    )
    # plot_bandwidth_four_groups(
    #     results_file_path,
    #     str(Path("./results/figures/reliability_true_positive.svg")),
    #     1,
    #     1,
    # )
    # plot_bandwidth_four_groups(
    #     results_file_path,
    #     str(Path("./results/figures/reliability_true_negative.svg")),
    #     0,
    #     0,
    # )
    # plot_bandwidth_four_groups(
    #     results_file_path,
    #     str(Path("./results/figures/reliability_false_positive.svg")),
    #     1,
    #     0,
    # )
    # plot_bandwidth_four_groups(
    #     results_file_path,
    #     str(Path("./results/figures/reliability_false_negative.svg")),
    #     0,
    #     1,
    # )


if __name__ == "__main__":
    main()
