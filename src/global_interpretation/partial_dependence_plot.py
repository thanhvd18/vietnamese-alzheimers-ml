import os

import pandas as pd
from IPython.display import clear_output
from piml import Experiment

from src.directories import ROOT_FIGURE_DATA_DIR
from src.preprocessing import rescale_data


def plot_pdp(
    experiments: list[Experiment],
    stratified_folds: list[(pd.DataFrame, pd.DataFrame)],
    model: str,
    replace_previous_results: bool,
) -> list[str]:
    result_files = []
    for fold_index in range(len(stratified_folds)):
        exp = experiments[fold_index]
        fold_model_name = f"{model}_fold_{fold_index}"

        for feature_name in exp.get_feature_names():
            file_name = f"{fold_model_name}.{feature_name}.csv"
            file_path = os.path.join(ROOT_FIGURE_DATA_DIR, "pdp", file_name)
            if not replace_previous_results and os.path.isfile(file_path):
                clear_output()
                continue

            clear_output()
            return_data = exp.model_explain(
                model=fold_model_name,
                show="pdp",
                uni_feature=feature_name,
                use_test=False,
                grid_size=50,
                original_scale=True,
                figsize=(5, 4),
                return_data=True,
            ).data

            return_data = rescale_data(exp=exp, data=return_data)
            return_data.to_csv(file_path)
            result_files.append(file_path)
    return result_files
