import os

import numpy as np
import pandas as pd
from IPython.display import clear_output
from piml import Experiment

from src.directories import ROOT_RESULT_DIR
from src.model import MODELS
from src.preprocessing import RANDOM_STATE


def evaluate_robustness(
    experiments: list[Experiment], stratified_folds: list[(pd.DataFrame, pd.DataFrame)]
) -> pd.DataFrame:

    robustness_results = None

    for fold_index in range(len(stratified_folds)):
        compare_models = []
        exp = experiments[fold_index]
        for model in MODELS:
            fold_model_name = f'{model["name"]}_fold_{fold_index}'
            compare_models.append(fold_model_name)

        np.random.seed(RANDOM_STATE)
        return_data = exp.model_compare(
            models=compare_models,
            show="robustness_perf",
            figsize=(6, 5),
            return_data=True,
        ).data
        clear_output()

        if robustness_results is None:
            robustness_results = return_data
        else:
            robustness_results = pd.concat([robustness_results, return_data])

        robustness_results.to_csv(
            os.path.join(ROOT_RESULT_DIR, "robustness_results.csv"),
            index=False,
        )

    return robustness_results


def evaluate_resilience(
    experiments: list[Experiment], stratified_folds: list[(pd.DataFrame, pd.DataFrame)]
) -> pd.DataFrame:
    resilience_results = None

    for fold_index in range(len(stratified_folds)):
        compare_models = []
        exp = experiments[fold_index]
        for model in MODELS:
            fold_model_name = f'{model["name"]}_fold_{fold_index}'
            compare_models.append(fold_model_name)

        return_data = exp.model_compare(
            models=compare_models,
            show="resilience_perf",
            resilience_method="worst-sample",
            immu_feature=None,
            metric="AUC",
            figsize=(6, 5),
            return_data=True,
        ).data
        clear_output()

        if resilience_results is None:
            resilience_results = return_data
        else:
            resilience_results = pd.concat([resilience_results, return_data])

        resilience_results.to_csv(
            os.path.join(ROOT_RESULT_DIR, "resilience_results.csv"),
            index=False,
        )

    return resilience_results
