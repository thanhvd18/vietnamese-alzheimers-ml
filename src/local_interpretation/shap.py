import os

import pandas as pd
from IPython.display import clear_output
from piml import Experiment

from src.directories import ROOT_FIGURE_DATA_DIR


def get_shap_importance(
    experiments: list[Experiment],
    stratified_folds: list[(pd.DataFrame, pd.DataFrame)],
    model: str,
    replace_previous_results: bool,
) -> list[str]:
    result_files = []

    for fold_index in range(len(stratified_folds)):
        exp = experiments[fold_index]
        fold_model_name = f"{model}_fold_{fold_index}"

        fnames = exp.get_feature_names()
        train_x = exp.get_raw_data().test_x

        train_y = exp.get_raw_data().test_y[:, 0]
        pred_y = exp.get_model(fold_model_name).predict(train_x)

        for idx in range(len(train_x)):
            file_name = f"{fold_model_name}"
            file_name += f".test_sample_{idx}"
            file_name += f".label_{int(train_y[idx])}"
            file_name += f".pred_{int(pred_y[idx])}"
            file_name += ".csv"
            file_path = os.path.join(ROOT_FIGURE_DATA_DIR, "shap", file_name)

            if not replace_previous_results and os.path.isfile(file_path):
                clear_output()
                continue

            clear_output()
            return_data = exp.model_explain(
                model=fold_model_name,
                show="shap_waterfall",
                use_test=True,
                sample_id=idx,
                centered=False,
                original_scale=True,
                figsize=(5, 4),
                return_data=True,
            ).data

            for index, row in return_data.iterrows():
                fidx = fnames.index(row["Feature Name"])
                return_data["Feature Value"][index] = train_x[idx, fidx]

            return_data.to_csv(file_path, index=False)
            result_files.append(file_path)

    return result_files
