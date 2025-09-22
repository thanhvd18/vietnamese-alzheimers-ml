import itertools
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score


def join_lists(list_of_lists: list[list]) -> list:
    return list(itertools.chain.from_iterable(list_of_lists))


def calculate_performance(results_file_path: str):
    results = None
    with open(results_file_path, "r", encoding="utf-8") as f:
        results = json.load(f)
    results = dict(results)

    table_str = ""
    for model in results.keys():
        table_str += model + " & "
        y_true = join_lists(results[model]["y_true_by_fold"])
        y_pred = join_lists(results[model]["y_pred_by_fold"])
        y_pred_proba = join_lists(results[model]["y_pred_proba_by_fold"])
        accuracy = round(accuracy_score(y_true, y_pred) * 100, 1)
        f1 = round(f1_score(y_true, y_pred) * 100, 1)
        auc = round(roc_auc_score(y_true, np.array(y_pred_proba)[:, 1]) * 100, 1)
        table_str += f"{f1} & {accuracy} & {auc}\\\\\n"

    print(table_str)
    return table_str


def main():
    results_file_path = Path("./results/results.json")
    calculate_performance(results_file_path)


if __name__ == "__main__":
    main()
