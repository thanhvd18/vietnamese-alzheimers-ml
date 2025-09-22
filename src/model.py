import json
import os
import traceback

import pandas as pd
from IPython.display import clear_output
from piml import Experiment
from piml.models import FIGSClassifier, GAMClassifier, GLMClassifier, TreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.neural_network import MLPClassifier
from xgboost import XGBClassifier

from src.directories import ROOT_CACHE_MODEL_DIR, ROOT_RESULT_DIR
from src.preprocessing import RANDOM_STATE


def CustomGAMClassifier():
    return GAMClassifier(n_splines=5, spline_order=3)


def CustomGLMClassifier():
    return GLMClassifier(solver="liblinear", random_state=RANDOM_STATE)


def CustomFIGSClassifier():
    return FIGSClassifier(max_depth=3, random_state=RANDOM_STATE)


def CustomDTClassifier():
    return TreeClassifier(max_depth=3, random_state=RANDOM_STATE)


def CustomRFClassifier():
    return RandomForestClassifier(random_state=RANDOM_STATE)


def CustomXGBClassifier():
    return XGBClassifier(random_state=RANDOM_STATE)


def CustomDNNClassifier():
    return MLPClassifier(random_state=RANDOM_STATE)


def load_model(exp: Experiment, model_name: str, fold: int, directory: str):
    return False
    file_path = os.path.join(directory, f"{model_name}_fold_{fold}.pkl")
    if os.path.exists(file_path):
        pipeline = exp.make_pipeline(model=file_path)
        try:
            exp.register(pipeline, f"{model_name}_fold_{fold}")
            return True
        except:
            print(f"Error when loading {model_name} model!")
            if "GAM" not in model_name:
                print(traceback.format_exc())
            else:
                print("If it's GAM then please kindly ignore this error.")
                print("GAMClassifier can't be loaded with PiML Toolbox.")
                print("It will be trained again.")
            return False
    return False


MODELS = [
    {"name": "RF", "model": CustomRFClassifier},
    {"name": "XGB", "model": CustomXGBClassifier},
    {"name": "DNN", "model": CustomDNNClassifier},
    {"name": "DT", "model": CustomDTClassifier},
    {"name": "FIGS", "model": CustomFIGSClassifier},
    {"name": "GLM", "model": CustomGLMClassifier},
    {"name": "GAM", "model": CustomGAMClassifier},
]

GLM_BASED_MODELS = ["GLM", "GAM"]
TREE_BASED_MODELS = ["DT", "FIGS"]
BLACK_BOX_MODELS = ["RF", "XGB", "DNN"]


def train_models(
    df: pd.DataFrame,
    experiments: list[Experiment],
    stratified_folds: list[(pd.DataFrame, pd.DataFrame)],
    models: list = MODELS,
) -> dict:
    results = {}

    for model in models:
        model_results = {
            "y_true_by_fold": [],
            "y_pred_by_fold": [],
            "y_pred_proba_by_fold": [],
            "accuracy_by_fold": [],
            "auc_by_fold": [],
            "f1_by_fold": [],
            "confusion_matrix_by_fold": [],
        }

        for fold_index in range(len(stratified_folds)):
            train_index = stratified_folds[fold_index][0]
            test_index = stratified_folds[fold_index][1]

            # print(f"Training sample count: {df.iloc[train_index].shape[0]}")
            # print(f"Test sample count: {df.iloc[test_index].shape[0]}")
            # print(
            #     f"Feature count: {df.shape[1] - 1}"
            # )  # One column is the target "is_ad"
            exp = experiments[fold_index]

            fold_model_name = f'{model["name"]}_fold_{fold_index}'

            print(f"Current model: {fold_model_name}")

            if not load_model(
                exp=exp,
                model_name=model["name"],
                fold=fold_index,
                directory=ROOT_CACHE_MODEL_DIR,
            ):
                exp.model_train(
                    model=model["model"](),
                    name=fold_model_name,
                )
                if "GAM" not in fold_model_name:
                    exp.model_save(
                        fold_model_name,
                        os.path.join(
                            ROOT_CACHE_MODEL_DIR,
                            f"{fold_model_name}.pkl",
                        ),
                    )

            test_result = exp.model_diagnose(
                model=fold_model_name,
                show="accuracy_table",
                return_data=True,
            )
            test_accuracy_from_piml = float(test_result.data["ACC"]["Test"])
            y_pred = exp.get_model(fold_model_name).predict(
                df.iloc[test_index].drop("is_ad", axis=1)
            )
            y_pred_proba = exp.get_model(fold_model_name).predict_proba(
                df.iloc[test_index].drop("is_ad", axis=1)
            )
            y_true_candidate = [
                label  # The encoded label consists of 0 and 1, same as original label
                for label in df.iloc[test_index]["is_ad"].to_list()
            ]
            y_true = (
                y_true_candidate
                if round(accuracy_score(y_true_candidate, y_pred), 2)
                == round(test_accuracy_from_piml, 2)
                else [1 - label for label in y_true_candidate]
            )
            # I had to do the steps above because the label encoding process
            # of piml is probably hidden, I couldn't find it.
            # Here the label only has two values, so I tested both case
            # and compared the accuracy with the accuracy from piml to check.

            test_accuracy = accuracy_score(y_true, y_pred)
            test_confusion_matrix = confusion_matrix(y_true, y_pred)

            model_results["y_true_by_fold"].append(y_true)
            model_results["y_pred_by_fold"].append(y_pred.tolist())
            model_results["y_pred_proba_by_fold"].append(y_pred_proba.tolist())
            model_results["accuracy_by_fold"].append(test_accuracy)
            model_results["f1_by_fold"].append(float(test_result.data["F1"]["Test"]))
            model_results["auc_by_fold"].append(float(test_result.data["AUC"]["Test"]))
            model_results["confusion_matrix_by_fold"].append(
                test_confusion_matrix.tolist()
            )

            clear_output()

        results[model["name"]] = model_results

    with open(
        os.path.join(ROOT_RESULT_DIR, "results.json"),
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(results, f, ensure_ascii=False)

    return results
