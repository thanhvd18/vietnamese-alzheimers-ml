import os
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from tqdm.auto import trange

plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = ["cmr10"]
plt.rc("axes", unicode_minus=False)


def map_feature_name(s: str) -> str:
    map = {
        "brain stem_gm": "brain stem\ngm\n",
        "cerebellar vermal lobules i-v_gm": "cvl\ni-v\ngm",
        "left hippocampus_gm": "left\nhippocampus\ngm",
        "left lateral ventricle_gm": "left lateral\nventricle\ngm",
        "optic chiasm_gm": "optic chiasm\ngm\n",
        "right hippocampus_gm": "right\nhippocampus\ngm",
        "right lateral ventricle_gm": "right lateral\nventricle\ngm",
        "right smc supplementary motor cortex_gm": "right\nsmc\ngm",
    }
    return map[s]


def plot_shape_functions(
    data_file_paths: list[str],
    train_data_points: list[tuple[float, float, int, int]],
    test_data_points: list[tuple[float, float, int, int]],
    figure_file_path: str,
) -> str:
    plt.figure(figsize=(5, 2.5))

    plt.xlabel("")
    plt.ylabel("")
    plt.title("")

    # plt.xlabel("other\nfeatures\n", fontsize=70)
    # plt.ylabel("Effect", fontsize=16)
    # plt.xlabel(
    #     map_feature_name(
    #         os.path.basename(figure_file_path)
    #         .replace("GAM_fold_0", "")
    #         .replace(".svg", "")
    #         .replace(".", "")
    #     ),
    #     fontsize=70,
    # )
    # plt.title(
    #     os.path.basename(figure_file_path)
    #     .replace("GAM_fold_0", "")
    #     .replace(".svg", "")
    #     .replace(".", "")
    #     .replace("_", " ")
    #     + "\nShape Function Plot",
    #     fontsize=16,
    # )
    plt.tick_params(axis="both", labelsize=50)

    # Remove the ticks and tick labels from both axes.
    plt.xticks([])
    plt.yticks([])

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
        plt.plot(x_data, y_data, color="black", linewidth=2, zorder=0)
        ax = plt.gca()
        ax.set_ylim([-0.2, 0.2])

    plt.scatter([], [], c="red", marker="^", s=100, label="AD")
    plt.scatter([], [], c="blue", marker="o", s=100, label="CN")

    # Plot the actual data points
    for x, y, label, _ in train_data_points:
        if label == 1:
            plt.scatter(x, y, c="red", marker="^", s=100, alpha=0.7, zorder=1)
        else:
            plt.scatter(x, y, c="blue", marker="o", s=100, alpha=0.7, zorder=1)

    for x, y, label, _ in test_data_points:
        # ax = plt.gca()
        # x_lim = ax.get_xlim()
        # y_lim = ax.get_ylim()
        # x_fraction = (x - x_lim[0]) / (x_lim[1] - x_lim[0])
        # y_fraction = (y - y_lim[0]) / (y_lim[1] - y_lim[0])
        if label == 1:
            plt.scatter(
                x,
                y,
                c="red",
                marker="*",
                s=300,
                alpha=0.7,
                zorder=2,
            )
            # plt.axhline(
            #     y=y,
            #     xmax=x_fraction,
            #     color="red",
            #     linestyle="--",
            #     alpha=0.7,
            #     linewidth=6,
            # )
            # plt.axvline(
            #     x=x,
            #     ymax=y_fraction,
            #     color="red",
            #     linestyle="--",
            #     alpha=0.7,
            #     linewidth=6,
            # )
        else:
            plt.scatter(
                x,
                y,
                c="blue",
                marker="*",
                s=300,
                alpha=0.7,
                zorder=2,
            )
            # plt.axhline(
            #     y=y,
            #     xmax=x_fraction,
            #     color="blue",
            #     linestyle="--",
            #     alpha=0.7,
            #     linewidth=6,
            # )
            # plt.axvline(
            #     x=x,
            #     ymax=y_fraction,
            #     color="blue",
            #     linestyle="--",
            #     alpha=0.7,
            #     linewidth=6,
            # )

    plt.legend(frameon=False, fontsize=16)
    plt.tight_layout()
    plt.legend().remove()
    # plt.show()
    plt.savefig(
        figure_file_path.replace(".svg", ".no_axes.svg"), format="svg", dpi=1000
    )
    plt.close()

    data_points_df = pd.DataFrame(
        train_data_points, columns=["Feature Value", "Effect", "Label", "Pred"]
    )
    csv_file_path = figure_file_path.replace(".svg", ".training_data_points.csv")
    data_points_df.to_csv(csv_file_path, index=False)

    data_points_df = pd.DataFrame(
        test_data_points, columns=["Feature Value", "Effect", "Label", "Pred"]
    )
    csv_file_path = figure_file_path.replace(".svg", ".test_data_points.csv")
    data_points_df.to_csv(csv_file_path, index=False)


def get_model_fold_and_features(filename: str) -> tuple[str, str, int]:
    temp = filename.split(".")
    temp_ = temp[0].split("_fold_")
    feature_name = temp[1]
    model_name = temp_[0]
    fold = temp_[1]
    return (model_name, fold, feature_name)


def main():
    DATA_DIR = str(Path("./results/figures_data/shape_functions"))
    FIGURE_DIR = str(Path("./results/figures/shape_functions"))
    FIGURE_DIR = str(Path("./results/paper_figures"))
    FEATURE_LIST = [
        "left lateral ventricle_gm",
        "right hippocampus_gm",
        "optic chiasm_gm",
        "right smc supplementary motor cortex_gm",
        "right lateral ventricle_gm",
        "cerebellar vermal lobules i-v_gm",
    ]

    feature_list = FEATURE_LIST

    models = {}

    for root, _, files in os.walk(DATA_DIR):
        for filename in files:
            model_name, fold, feature_name = get_model_fold_and_features(filename)
            if int(fold) != 0:
                continue

            if model_name not in models:
                models[model_name] = {}

            if feature_name not in models[model_name]:
                models[model_name][feature_name] = []

            models[model_name][feature_name].append(os.path.join(root, filename))

    model_list = list(models.keys())

    for i in trange(len(model_list), desc="Shape function plot for models"):
        model = model_list[i]
        if FEATURE_LIST is None:
            feature_list = list(models[model].keys())

        # if len(feature_list) != 256:
        #     continue
        # if any([len(models[model][feature]) != 5 for feature in feature_list]):
        #     continue

        SAMPLE_DATA_DIR = "D:/Neuro/duongoku/IKBMAD_SOICT2025/results/figures_data/gam"
        TRAIN_SAMPLE_DATA_FILES = []
        TEST_SAMPLE_DATA_FILES = [
            {
                "path": "D:/Neuro/duongoku/IKBMAD_SOICT2025/results/figures_data/gam/GAM_fold_0.test_sample_14.label_1.pred_1.csv",
                "label": 1,
                "pred": 1,
            }
        ]
        TRAIN_SAMPLE_DATA = []
        TEST_SAMPLE_DATA = []

        for f in os.listdir(SAMPLE_DATA_DIR):
            full_path = os.path.join(SAMPLE_DATA_DIR, f)
            if not os.path.isfile(full_path):
                continue
            if "train_sample_" not in f or "GAM_fold_0" not in f:
                continue
            TRAIN_SAMPLE_DATA_FILES.append(
                {
                    "path": full_path,
                    "label": int(f.split(".")[2].split("_")[1]),
                    "pred": int(f.split(".")[3].split("_")[1]),
                }
            )

        for j in range(len(TRAIN_SAMPLE_DATA_FILES)):
            df = pd.read_csv(TRAIN_SAMPLE_DATA_FILES[j]["path"])
            TRAIN_SAMPLE_DATA.append(
                {
                    "data": df,
                    "label": TRAIN_SAMPLE_DATA_FILES[j]["label"],
                    "pred": TRAIN_SAMPLE_DATA_FILES[j]["pred"],
                }
            )

        for j in range(len(TEST_SAMPLE_DATA_FILES)):
            df = pd.read_csv(TEST_SAMPLE_DATA_FILES[j]["path"])
            TEST_SAMPLE_DATA.append(
                {
                    "data": df,
                    "label": TEST_SAMPLE_DATA_FILES[j]["label"],
                    "pred": TEST_SAMPLE_DATA_FILES[j]["pred"],
                }
            )

        for j in trange(
            len(feature_list), desc="Shape function plot for features", leave=False
        ):
            feature = feature_list[j]
            figure_path = os.path.join(FIGURE_DIR, f"{model}_fold_0.{feature}.svg")

            # x, y, label, pred
            train_data_points = []
            test_data_points = []

            for k in range(len(TRAIN_SAMPLE_DATA)):
                df = TRAIN_SAMPLE_DATA[k]["data"]
                x = df.loc[df["Feature Name"] == feature]["Feature Value"]
                y = df.loc[df["Feature Name"] == feature]["Effect"]
                label = TRAIN_SAMPLE_DATA[k]["label"]
                pred = TRAIN_SAMPLE_DATA[k]["pred"]
                train_data_points.append((x.iloc[0], y.iloc[0], label, pred))

            for k in range(len(TEST_SAMPLE_DATA)):
                df = TEST_SAMPLE_DATA[k]["data"]
                x = df.loc[df["Feature Name"] == feature]["Feature Value"]
                y = df.loc[df["Feature Name"] == feature]["Effect"]
                label = TEST_SAMPLE_DATA[k]["label"]
                pred = TEST_SAMPLE_DATA[k]["pred"]
                test_data_points.append((x.iloc[0], y.iloc[0], label, pred))

            plot_shape_functions(
                models[model][feature],
                train_data_points,
                test_data_points,
                os.path.join(figure_path),
            )


if __name__ == "__main__":
    main()
