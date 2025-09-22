import os

import pandas as pd
from IPython.display import clear_output
from piml import Experiment
from tqdm import tqdm

from src.directories import ROOT_FIGURE_DATA_DIR


def get_local_tree(
    experiments: list[Experiment],
    stratified_folds: list[(pd.DataFrame, pd.DataFrame)],
    scaler: list,
    model: str,
    replace_previous_results: bool,
    use_test: bool,
    fold: int,
    samples: list[int],
) -> list[str]:
    result_files = []

    for fold_index in tqdm(range(len(stratified_folds)), desc="Processing folds"):
        if fold_index != fold and fold is not None:
            continue
        exp = experiments[fold_index]
        fold_model_name = f"{model}_fold_{fold_index}"

        fnames = exp.get_feature_names()

        if use_test:
            X = exp.get_raw_data().test_x
            y = exp.get_raw_data().test_y[:, 0]
        else:
            X = exp.get_raw_data().train_x
            y = exp.get_raw_data().train_y[:, 0]

        pred_y = exp.get_model(fold_model_name).predict(X)

        for idx in samples:
            file_name = f"{fold_model_name}"
            file_name += f".test_sample_{idx}"
            file_name += f".label_{int(y[idx])}"
            file_name += f".pred_{int(pred_y[idx])}"
            file_name += ".csv"
            file_path = os.path.join(ROOT_FIGURE_DATA_DIR, "tree", file_name)

            if not replace_previous_results and os.path.isfile(file_path):
                clear_output()
                continue

            return_data = exp.model_interpret(
                model=fold_model_name,
                show="tree_local",
                use_test=use_test,
                sample_id=idx,
                centered=False,
                original_scale=True,
                figsize=(16, 6),
                return_data=True,
            ).data
            clear_output()

            for index, row in return_data.iterrows():
                if row["feature"] >= 0:
                    fname = fnames[row["feature"]]
                    return_data["feature"][index] = fname

                return_data["threshold"][index] = scaler[fold_index][
                    fname
                ].inverse_transform([[return_data["threshold"][index]]])[0][0]

            return_data.to_csv(file_path, index=False)
            result_files.append(file_path)

    return result_files
