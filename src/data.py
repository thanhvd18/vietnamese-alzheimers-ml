from typing import TypedDict

import numpy as np
import pandas as pd
from piml import Experiment
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import MinMaxScaler

from src.preprocessing import RANDOM_STATE, filter_data, simplify_feature_name


class GroupData(TypedDict):
    group_name: str
    data_file_paths: list[str]


def load_data(
    groups: list[GroupData],
) -> pd.DataFrame:
    data_frames = []
    for group in groups:
        for data_file_path in group["data_file_paths"]:
            temp = filter_data(pd.read_csv(data_file_path))
            temp["is_ad"] = group["is_ad"]
            data_frames.append(temp)

    df = pd.concat(data_frames, ignore_index=True)
    drop_cols = df.columns[(df == 0).any()].tolist()
    drop_cols.remove("is_ad")
    df = df.drop(columns=drop_cols)
    df = df.dropna(axis=1)
    df = df.rename(columns=simplify_feature_name)
    return df


def split_data(
    data: pd.DataFrame, kfold: int = 5
) -> list[(pd.DataFrame, pd.DataFrame)]:
    return_data = []
    skf = StratifiedKFold(
        n_splits=kfold,
        shuffle=True,
        random_state=RANDOM_STATE,
    )
    features = data.drop("is_ad", axis=1)
    labels = data[["is_ad"]]
    for i, (train_index, test_index) in enumerate(skf.split(features, labels)):
        return_data.append((train_index, test_index))
    return return_data


def get_experiments(df: pd.DataFrame):

    stratified_folds = split_data(data=df, kfold=5)

    experiments = []

    for fold_index in range(len(stratified_folds)):
        train_index = stratified_folds[fold_index][0]
        test_index = stratified_folds[fold_index][1]
        exp = Experiment()
        exp.data_loader(data=df, silent=True)
        exp.data_prepare(
            target="is_ad",
            task_type="classification",
            train_idx=train_index,
            test_idx=test_index,
            sample_weight=None,
            random_state=RANDOM_STATE,
            silent=True,
        )
        experiments.append(exp)

    return experiments, stratified_folds


def get_scalers(
    experiments: list[Experiment], stratified_folds: list[(pd.DataFrame, pd.DataFrame)]
):
    scalers = []

    for fold_index in range(len(stratified_folds)):
        scalers.append({})
        exp = experiments[fold_index]
        features = exp.get_feature_names()
        train_x = np.array(exp.get_raw_data().train_x)
        for i in range(len(features)):
            scaler = MinMaxScaler()
            scaler.fit(train_x[:, i].reshape(-1, 1))
            scalers[fold_index][features[i]] = scaler

    return scalers
