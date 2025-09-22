from pathlib import Path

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
    fold_columns = []
    for c in list(df.columns):
        if "fold" in c and "importance" in c:
            fold_columns.append(c)

    df["mean_importance"] = df[fold_columns].mean(axis=1)
    df["std_importance"] = df[fold_columns].std(axis=1)

    df = df.sort_values(by=["mean_importance"], ascending=False)
    df.to_csv(output_file_path, index=False)
    return output_file_path


def process_data_for_coefficient(input_file_path: str, output_file_path: str) -> str:
    df = pd.read_csv(input_file_path)
    fold_columns = []
    for c in list(df.columns):
        if "fold" in c and "coefficient" in c:
            fold_columns.append(c)

    df["mean_coefficient"] = df[fold_columns].mean(axis=1)
    df["abs_mean_coefficient"] = df[fold_columns].abs().mean(axis=1)
    df["std_coefficient"] = df[fold_columns].std(axis=1)
    df["n_positive"] = (df[fold_columns] > 0).sum(axis=1)
    df["n_negative"] = (df[fold_columns] < 0).sum(axis=1)

    df = df.sort_values(by=["abs_mean_coefficient"], ascending=False)
    df.to_csv(output_file_path, index=False)
    return output_file_path


def main():
    inputs = [
        [
            Path("./results/glm_importance.csv"),
            Path("./results/processed_glm_importance.csv"),
            Path("./results/reduced_glm_importance.csv"),
        ],
        [
            Path("./results/gam_importance.csv"),
            Path("./results/processed_gam_importance.csv"),
            Path("./results/reduced_gam_importance.csv"),
        ],
        [
            Path("./results/RF_importance.csv"),
            Path("./results/processed_RF_importance.csv"),
            Path("./results/reduced_RF_importance.csv"),
        ],
        [
            Path("./results/XGB_importance.csv"),
            Path("./results/processed_XGB_importance.csv"),
            Path("./results/reduced_XGB_importance.csv"),
        ],
        [
            Path("./results/DNN_importance.csv"),
            Path("./results/processed_DNN_importance.csv"),
            Path("./results/reduced_DNN_importance.csv"),
        ],
    ]

    for input in inputs:
        input_file = input[0]
        processed_file = input[1]
        reduced_file = input[2]
        process_data(input_file, processed_file)
        reduce_data(processed_file, reduced_file)

    print("Done!")


if __name__ == "__main__":
    main()
