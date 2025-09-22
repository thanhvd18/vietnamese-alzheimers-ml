import re

import numpy as np
import pandas as pd
from piml import Experiment
from sklearn.preprocessing import MinMaxScaler

ROI_ABBREVIATIONS = [
    "ACgG",
    "AIns",
    "AOrG",
    "AnG",
    "CO",
    "Calc",
    "Cun",
    "Ent",
    "FO",
    "FRP",
    "FuG",
    "GRe",
    "IOG",
    "ITG",
    "Inf",
    "Inf",
    "LOrG",
    "LiG",
    "MCgG",
    "MFC",
    "MFG",
    "MOG",
    "MOrG",
    "MPoG",
    "MPrG",
    "MSFG",
    "MTG",
    "OCP",
    "OFuG",
    "OpIFG",
    "OrIFG",
    "PCgG",
    "PCu",
    "PHG",
    "PIns",
    "PO",
    "POrG",
    "PP",
    "PT",
    "PoG",
    "PrG",
    "SCA",
    "SFG",
    "SMC",
    "SMG",
    "SOG",
    "SPL",
    "STG",
    "TMP",
    "TTG",
    "TrIFG",
]

RANDOM_STATE = 42


def rescale_data(exp: Experiment, data: pd.DataFrame) -> pd.DataFrame:
    feature_name = data.columns[0]
    original_data = np.array(exp.get_raw_data().train_x)
    f_idx = exp.get_feature_names().index(feature_name)
    scaler = MinMaxScaler()
    scaler.fit(original_data[:, f_idx].reshape(-1, 1))
    temp_col = scaler.inverse_transform(data[feature_name].to_numpy().reshape(-1, 1))
    data[feature_name] = temp_col
    return data


def filter_data(data: pd.DataFrame) -> pd.DataFrame:
    data = data.drop(columns=["file"], errors="ignore")
    data = data[
        [column for column in data.columns if "neuromorphometrics" in column.lower()]
    ]
    data = data[[column for column in data.columns if ("csf" not in column.lower())]]

    return data


def simplify_feature_name(old_name: str) -> str:
    if old_name == "is_ad":
        return "is_ad"
    new_name = re.sub(r"neuromorphometrics_.*?_", "", old_name)
    new_name = new_name.replace("_Vgm", "_gm")
    new_name = new_name.replace("_Vwm", "_wm")
    for abbreviation in ROI_ABBREVIATIONS:
        new_name.replace(abbreviation, "")
    new_name = re.sub(r"\s+", " ", new_name)
    return new_name.lower().strip()
