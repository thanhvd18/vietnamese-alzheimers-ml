import os

import numpy as np
import pandas as pd
from IPython.display import clear_output
from piml import Experiment
from tqdm import tqdm

from src.directories import ROOT_FIGURE_DATA_DIR


def plot_gam_shape_functions(
    experiments: list[Experiment],
    stratified_folds: list[(pd.DataFrame, pd.DataFrame)],
    scalers: list,
    replace_previous_results: bool,
    feature_names: list[str] | None,
) -> list[str]:

    model = "GAM"

    result_files = []

    for fold_index in tqdm(range(len(stratified_folds)), desc="Processing folds"):
        exp = experiments[fold_index]
        fold_model_name = f"{model}_fold_{fold_index}"

        if feature_names is None:
            fnames = exp.get_feature_names()
        else:
            fnames = feature_names

        for feature_name in tqdm(
            fnames, desc=f"Processing features (fold {fold_index})", leave=False
        ):
            file_name = f"{fold_model_name}.{feature_name}.csv"
            file_path = os.path.join(ROOT_FIGURE_DATA_DIR, "shape_functions", file_name)

            if not replace_previous_results and os.path.isfile(file_path):
                clear_output()
                continue

            return_data = exp.model_interpret(
                model=fold_model_name,
                show="global_effect_plot",
                uni_feature=feature_name,
                use_test=False,
                original_scale=True,
                figsize=(5, 4),
                return_data=True,
            ).data
            clear_output()

            fname = return_data.columns[0]
            scaled_values = np.array(return_data[fname]).reshape(1, -1)
            scaler = scalers[fold_index][fname]
            original_values = scaler.inverse_transform(scaled_values)[0]
            return_data[fname] = original_values

            return_data.to_csv(file_path)
            result_files.append(file_path)

    return result_files
