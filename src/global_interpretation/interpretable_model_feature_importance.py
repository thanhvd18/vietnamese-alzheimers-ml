import os

import pandas as pd
from IPython.display import clear_output
from piml import Experiment
from tqdm import tqdm

from src.directories import ROOT_RESULT_DIR


def get_global_feature_importance(
    experiments: list[Experiment],
    stratified_folds: list[(pd.DataFrame, pd.DataFrame)],
    model: str,
) -> pd.DataFrame:
    importance_df = None
    fold_columns = []

    for fold_index in tqdm(range(len(stratified_folds)), desc="Processing folds"):
        exp = experiments[fold_index]
        fold_model_name = f"{model}_fold_{fold_index}"
        return_data = exp.model_interpret(
            model=fold_model_name,
            show="global_fi",
            figsize=(5, 4),
            return_data=True,
        ).data
        clear_output()
        fold_column_name = f"fold_{fold_index}_importance"
        return_data = return_data.rename(columns={"Importance": fold_column_name})
        fold_columns.append(fold_column_name)
        if importance_df is None:
            importance_df = return_data
        else:
            importance_df = importance_df.join(
                return_data.set_index("Feature Name"),
                on="Feature Name",
            )

    importance_df.to_csv(
        os.path.join(
            ROOT_RESULT_DIR,
            "figures_data",
            model.lower(),
            f"{model}_global_importance.csv",
        ),
        index=False,
    )

    return importance_df
