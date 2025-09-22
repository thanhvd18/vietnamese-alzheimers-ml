import os
import time
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from tqdm import tqdm
from tqdm.auto import trange


def plot_pdp(data_file_paths: list[str], figure_file_path: str) -> str:
    plt.figure(figsize=(6, 6))

    plt.xlabel("")
    plt.ylabel("")
    plt.title("")

    # Remove the ticks and tick labels from both axes.
    # plt.xticks([])
    # plt.yticks([])

    # To make it even cleaner for a paper, we can remove the box around the plot.
    # ax = plt.gca()  # Get current axes
    # ax.spines["top"].set_visible(False)
    # ax.spines["right"].set_visible(False)
    # ax.spines["bottom"].set_visible(False)
    # ax.spines["left"].set_visible(False)

    for file_path in data_file_paths:
        df = pd.read_csv(file_path)
        x_data = df.iloc[:, 1]
        y_data = df.iloc[:, 2]
        plt.plot(x_data, y_data)

    plt.tight_layout()
    plt.savefig(figure_file_path, format="png", dpi=1000)
    plt.close()


def get_model_fold_and_features(filename: str) -> tuple[str, str, int]:
    temp = filename.split(".")
    temp_ = temp[0].split("_fold_")
    feature_name = temp[1]
    model_name = temp_[0]
    fold = temp_[1]
    return (model_name, fold, feature_name)


def main():
    DATA_DIR = Path("./results/figures_data/pdp")
    FIGURE_DIR = Path("./results/figures/pdp")
    FEATURE_LIST = [
        "right hippocampus_gm",
        "optic chiasm_gm",
        "brain stem_gm",
        "left hippocampus_gm",
        "left lateral ventricle_gm",
        "right smc supplementary motor cortex_gm",
    ]

    feature_list = FEATURE_LIST

    models = {}

    for root, _, files in os.walk(DATA_DIR):
        for filename in files:
            model_name, fold, feature_name = get_model_fold_and_features(filename)

            if model_name not in models:
                models[model_name] = {}

            if feature_name not in models[model_name]:
                models[model_name][feature_name] = []

            models[model_name][feature_name].append(os.path.join(root, filename))

    model_list = list(models.keys())

    for i in trange(len(model_list), desc="PDP for models"):
        model = model_list[i]
        # feature_list = list(models[model].keys())

        # if len(feature_list) != 256:
        #     continue
        # if any([len(models[model][feature]) != 5 for feature in feature_list]):
        #     continue

        for j in trange(len(feature_list), desc="PDP for features", leave=False):
            feature = feature_list[j]
            figure_path = os.path.join(FIGURE_DIR, f"{model}.{feature}.png")
            # if os.path.isfile(figure_path):
            #     continue
            plot_pdp(
                models[model][feature],
                os.path.join(
                    FIGURE_DIR,
                    f"{model}.{feature}.png",
                ),
            )


if __name__ == "__main__":
    main()
    # iteration = 0
    # while True:
    #     print(f"Iteration #{iteration}")
    #     iteration += 1
    #     main()
    #     time.sleep(60)
