from pathlib import Path

import numpy as np
import pandas as pd


def remove_matter_suffix(s: str) -> str:
    return s.replace("_wm", "").replace("_gm", "")


def reduce_data(input_file_path: str, output_file_path: str) -> str:
    df = pd.read_csv(input_file_path)
    indices_to_drop = []
    for i, row in df.iterrows():
        region_name = remove_matter_suffix(row["Feature Name"])
        for j, temp_row in df.iterrows():
            temp_region_name = remove_matter_suffix(temp_row["Feature Name"])
            if (
                region_name == temp_region_name
                and row["Feature Name"] != temp_row["Feature Name"]
            ):
                if abs(row["mean_importance"]) < abs(temp_row["mean_importance"]):
                    indices_to_drop.append(i)
                else:
                    indices_to_drop.append(j)
                break
    df = df.drop(indices_to_drop)
    df["Feature Name"] = df["Feature Name"].apply(remove_matter_suffix)
    df.to_csv(output_file_path, index=False)
    return output_file_path


def process_data(input_file_path: str, output_file_path: str) -> str:
    df = pd.read_csv(input_file_path)
    df["mean_importance"] = np.abs(df["Effect"])

    df = df.sort_values(by=["mean_importance"], ascending=False)
    df.to_csv(output_file_path, index=False)
    return output_file_path


def main():
    # GAM
    inputs = [
        [
            Path(
                "./results/figures_data/gam/GAM_fold_0.test_sample_0.label_0.pred_0.csv"
            ),
            Path("./results/local_sample_mris/processed.GAM_fold_0.test_sample_0.csv"),
            Path("./results/local_sample_mris/reduced.GAM_fold_0.test_sample_0.csv"),
        ],
        [
            Path(
                "./results/figures_data/gam/GAM_fold_0.test_sample_7.label_0.pred_1.csv"
            ),
            Path("./results/local_sample_mris/processed.GAM_fold_0.test_sample_7.csv"),
            Path("./results/local_sample_mris/reduced.GAM_fold_0.test_sample_7.csv"),
        ],
        [
            Path(
                "./results/figures_data/gam/GAM_fold_0.test_sample_12.label_1.pred_0.csv"
            ),
            Path("./results/local_sample_mris/processed.GAM_fold_0.test_sample_12.csv"),
            Path("./results/local_sample_mris/reduced.GAM_fold_0.test_sample_12.csv"),
        ],
        [
            Path(
                "./results/figures_data/gam/GAM_fold_0.test_sample_14.label_1.pred_1.csv"
            ),
            Path("./results/local_sample_mris/processed.GAM_fold_0.test_sample_14.csv"),
            Path("./results/local_sample_mris/reduced.GAM_fold_0.test_sample_14.csv"),
        ],
    ]

    # GLM
    inputs.extend(
        [
            [
                Path(
                    "./results/figures_data/glm/GLM_fold_0.test_sample_0.label_0.pred_0.csv"
                ),
                Path(
                    "./results/local_sample_mris/processed.GLM_fold_0.test_sample_0.csv"
                ),
                Path(
                    "./results/local_sample_mris/reduced.GLM_fold_0.test_sample_0.csv"
                ),
            ],
            [
                Path(
                    "./results/figures_data/glm/GLM_fold_0.test_sample_7.label_0.pred_0.csv"
                ),
                Path(
                    "./results/local_sample_mris/processed.GLM_fold_0.test_sample_7.csv"
                ),
                Path(
                    "./results/local_sample_mris/reduced.GLM_fold_0.test_sample_7.csv"
                ),
            ],
            [
                Path(
                    "./results/figures_data/glm/GLM_fold_0.test_sample_12.label_1.pred_1.csv"
                ),
                Path(
                    "./results/local_sample_mris/processed.GLM_fold_0.test_sample_12.csv"
                ),
                Path(
                    "./results/local_sample_mris/reduced.GLM_fold_0.test_sample_12.csv"
                ),
            ],
            [
                Path(
                    "./results/figures_data/glm/GLM_fold_0.test_sample_14.label_1.pred_1.csv"
                ),
                Path(
                    "./results/local_sample_mris/processed.GLM_fold_0.test_sample_14.csv"
                ),
                Path(
                    "./results/local_sample_mris/reduced.GLM_fold_0.test_sample_14.csv"
                ),
            ],
        ]
    )

    for input in inputs:
        input_file = input[0]
        processed_file = input[1]
        reduced_file = input[2]
        process_data(input_file, processed_file)
        reduce_data(processed_file, reduced_file)


if __name__ == "__main__":
    main()
