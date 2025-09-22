import os

import numpy as np
import pandas as pd
from IPython.display import clear_output
from piml import Experiment
from tqdm import tqdm
from sklearn.metrics import roc_auc_score

from src.directories import ROOT_RESULT_DIR


def get_permutation_feature_importance(
    experiments: list[Experiment],
    stratified_folds: list[(pd.DataFrame, pd.DataFrame)],
    model: str,
) -> pd.DataFrame:
    importance_df = None
    fold_columns = []

    for fold_index in range(len(stratified_folds)):
        exp = experiments[fold_index]
        fold_model_name = f"{model}_fold_{fold_index}"
        return_data = exp.model_explain(
            model=fold_model_name,
            show="pfi",
            n_repeats=50,
            figsize=(12, 3),
            return_data=True,
        ).data
        fold_column_name = f"fold_{fold_index}_importance"
        clear_output()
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
        os.path.join(ROOT_RESULT_DIR, f"{model}_importance.csv"),
        index=False,
    )

    return importance_df


def remove_left_right_wm_gm(s: str):
    s = s.replace("_wm", "").replace("_gm", "")
    s = s.replace("right ", "").replace("left ", "")
    return s


def get_grouped_permutation_feature_importance(
    experiments: list[Experiment],
    stratified_folds: list[(pd.DataFrame, pd.DataFrame)],
    model: str,
    n_repeats: int = 50,
) -> pd.DataFrame:
    np.random.seed(42)
    importance_df = None
    for fold_index in tqdm(range(len(stratified_folds)), desc="Processing folds"):
        exp = experiments[fold_index]
        fold_model_name = f"{model}_fold_{fold_index}"
        feature_names = exp.get_feature_names()

        X = exp.get_raw_data().train_x
        y = exp.get_raw_data().train_y

        group_names = []
        for feature_name in feature_names:
            group_name = remove_left_right_wm_gm(feature_name)
            if group_name not in group_names:
                group_names.append(group_name)

        if importance_df is None:
            importance_df = pd.DataFrame({"Feature Group Name": group_names})

        feature_groups = {}
        for group_name in group_names:
            feature_groups[group_name] = [f for f in feature_names if group_name in f]

        baseline_auc = roc_auc_score(
            y, exp.get_model(fold_model_name).predict_proba(X)[:, 1]
        )
        # print(f"Baseline AUC for {fold_model_name}: {baseline_auc}")
        group_importances = {}

        for group_name, group_cols in feature_groups.items():
            if not group_cols:
                continue
            importances = []
            for _ in range(n_repeats):
                X_perm = X.copy()
                for col in group_cols:
                    col_idx = feature_names.index(col)
                    X_perm[:, col_idx] = np.random.permutation(X_perm[:, col_idx])
                perm_auc = roc_auc_score(
                    y, exp.get_model(fold_model_name).predict_proba(X_perm)[:, 1]
                )
                importance = baseline_auc - perm_auc
                importances.append(importance)
            group_importances[group_name] = np.mean(importances)

        group_importances = dict(
            sorted(group_importances.items(), key=lambda item: item[1], reverse=True)
        )

        importance_scores = [group_importances[name] for name in group_names]
        fold_column_name = f"fold_{fold_index}_importance"

        importance_df[fold_column_name] = importance_scores

    importance_df.to_csv(
        os.path.join(ROOT_RESULT_DIR, f"left_right_wm_gm_{model}_importance.csv"),
        index=False,
    )

    return importance_df
