import os

import pandas as pd
from IPython.display import clear_output
from piml import Experiment
from tqdm import tqdm

from src.directories import ROOT_RESULT_DIR
from src.model import TREE_BASED_MODELS


def global_interpret_tree_based_models(
    experiments: list[Experiment],
    stratified_folds: list[(pd.DataFrame, pd.DataFrame)],
    model: str,
) -> list[str]:
    result_files = []
    for fold_index in tqdm(range(len(stratified_folds)), desc="Processing folds"):
        exp = experiments[fold_index]
        fold_model_name = f"{model}_fold_{fold_index}"

        print(fold_model_name)

        tree_indices = [None]
        if model == "FIGS":
            print(f"FIGS has {exp.get_model(fold_model_name).estimator.n_tree_} trees.")
            tree_indices = list(range(exp.get_model(fold_model_name).estimator.n_tree_))

        for tree_idx in tree_indices:

            return_data = exp.model_interpret(
                model=fold_model_name,
                show="tree_global",
                tree_idx=tree_idx,
                root=0,
                original_scale=True,
                figsize=(16, 10),
                return_data=True,
            )
            clear_output()

            figure_file_name = f"{fold_model_name}.svg"
            if tree_idx is not None:
                figure_file_name = f"{fold_model_name}_tree_{tree_idx}.svg"
            return_data.figure.savefig(
                os.path.join(
                    ROOT_RESULT_DIR,
                    "figures",
                    figure_file_name,
                ),
                dpi=1000,
                format="svg",
            )

            data_file_name = f"{fold_model_name}.csv"
            if tree_idx is not None:
                data_file_name = f"{fold_model_name}_tree_{tree_idx}.csv"

            fnames = exp.get_feature_names()
            temp_features = [
                fnames[f] if f > -1 else "None" for f in return_data.data["feature"]
            ]
            return_data.data["feature"] = temp_features

            fpath = os.path.join(
                ROOT_RESULT_DIR,
                "figures_data/tree",
                data_file_name,
            )

            return_data.data.to_csv(fpath, index=False)

            result_files.append(fpath)

    return result_files
