import os

import pandas as pd
from IPython.display import clear_output
from piml import Experiment
from tqdm import tqdm

from src.directories import ROOT_FIGURE_DATA_DIR


def get_local_importance(
    experiments: list[Experiment],
    stratified_folds: list[(pd.DataFrame, pd.DataFrame)],
    scalers: list,
    model: str,
    replace_previous_results: bool,
    use_test: bool,
    fold: int | None = None,
    samples: list | None = None,
) -> list[str]:
    result_files = []

    LOCAL_FIGURE_DATA_DIR = os.path.join(ROOT_FIGURE_DATA_DIR, model.lower())

    for fold_index in tqdm(range(len(stratified_folds)), desc="Processing folds"):
        if fold_index != fold and fold is not None:
            continue
        exp = experiments[fold_index]
        fold_model_name = f"{model}_fold_{fold_index}"

        if use_test:
            X = exp.get_raw_data().test_x
            y = exp.get_raw_data().test_y[:, 0]
        else:
            X = exp.get_raw_data().train_x
            y = exp.get_raw_data().train_y[:, 0]

        pred_y = exp.get_model(fold_model_name).predict(X)

        if samples is None:
            samples = list(range(len(X)))

        text = "test" if use_test else "train"

        for idx in samples:
            print(
                f"Processing fold_{fold_index}: {text}_sample_{idx}/{len(samples)} {text} samples"
            )
            prefix = f"{fold_model_name}"
            prefix += f".{text}_sample_{idx}"
            file_name = f"{prefix}.label_{int(y[idx])}"
            file_name += f".pred_{int(pred_y[idx])}"
            file_name += ".csv"
            file_path = os.path.join(LOCAL_FIGURE_DATA_DIR, file_name)

            if not replace_previous_results and os.path.isfile(file_path):
                clear_output()
                continue

            for root, _, files in os.walk(LOCAL_FIGURE_DATA_DIR):
                for temp_file in files:
                    if temp_file.startswith(prefix):
                        os.remove(os.path.join(root, temp_file))

            return_data = exp.model_interpret(
                model=fold_model_name,
                show="local_fi",
                use_test=use_test,
                sample_id=idx,
                centered=False,
                original_scale=True,
                figsize=(5, 6),
                return_data=True,
            ).data
            clear_output()

            for index, _ in return_data.iterrows():
                return_data["Feature Value"][index] = scalers[fold_index][
                    return_data["Feature Name"][index]
                ].inverse_transform([[return_data["Feature Value"][index]]])[0][0]

            return_data.to_csv(file_path, index=False)
            result_files.append(file_path)

    return result_files
