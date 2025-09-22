from pathlib import Path
from typing import List

import nibabel as nib
import numpy as np
import pandas as pd
from nilearn import datasets, plotting

from src.preprocessing import simplify_feature_name


def get_reverse_simplify_feature_name_map(atlas_label: list[str]) -> str:
    return_data = {}
    for name in atlas_label:
        return_data[simplify_feature_name(name)] = name
    return return_data


def load_atlas(atlas_path: str) -> nib.Nifti1Image:
    """Load the atlas image from the given path or fallback to AAL atlas."""
    try:
        atlas_img = nib.load(atlas_path)
    except FileNotFoundError:
        print("Error: Neuromorphometrics atlas not found.")
        print("Using the AAL atlas for demonstration purposes.")
        aal = datasets.fetch_atlas_aal()
        atlas_img = nib.load(aal.maps)
    return atlas_img


def load_labels(label_path: str, atlas_data: np.ndarray) -> List[str]:
    """Load atlas labels from file or create dummy labels if not found."""
    atlas_labels = []
    try:
        if label_path.endswith(".csv"):
            df = pd.read_csv(label_path, sep=";")
            if "ROIid" not in df.columns or "ROIname" not in df.columns:
                raise ValueError("CSV must contain 'ROIid' and 'ROIname' columns.")
            max_id = df["ROIid"].max()
            atlas_labels = [""] * (int(max_id) + 1)
            for _, row in df.iterrows():
                roi_id = int(row["ROIid"])
                atlas_labels[roi_id] = row["ROIname"].strip()
        else:
            with open(label_path, "r") as f:
                atlas_labels = [line.strip() for line in f.readlines()]
    except (FileNotFoundError, pd.errors.EmptyDataError, ValueError) as e:
        print(f"Error loading labels from '{label_path}': {e}")
        print("Using dummy labels for demonstration purposes.")
        atlas_labels = [f"Region_{i}" for i in range(int(atlas_data.max()) + 1)]

    return atlas_labels


def create_importance_map(
    atlas_data: np.ndarray,
    atlas_labels: List[str],
    df: pd.DataFrame,
    f_col: str,
    fi_col: str,
    top_n: int,
) -> np.ndarray:
    """Map feature importance values to atlas regions and return the output array."""
    name_map = get_reverse_simplify_feature_name_map(atlas_labels)

    regions = []
    for _, row in df.iterrows():
        regions.append(
            {
                "name": name_map[row[f_col]],
                "importance": row[fi_col],
            }
        )
    regions = sorted(regions, key=lambda x: x["importance"], reverse=True)

    output_data = np.zeros_like(atlas_data)

    top_n = min(top_n, len(regions))

    for i in range(len(regions)):
        if i == top_n:
            break
        region_name = regions[i]["name"]
        try:
            region_index = atlas_labels.index(region_name)
            output_data[atlas_data == region_index] = (
                top_n - i
            )  # Use ranking as importance value
        except ValueError:
            print(f"Warning: Region '{region_name}' not found in atlas labels.")

    return output_data


def main(
    fi_file_path: str,
    f_col: str,
    fi_col: str,
    brain_atlas_path: str,
    brain_atlas_label_path: str,
    output_file_path: str,
    top_n: int,
) -> None:
    atlas_img = load_atlas(brain_atlas_path)
    atlas_data = atlas_img.get_fdata()
    feature_importance = pd.read_csv(fi_file_path)
    atlas_labels = load_labels(brain_atlas_label_path, atlas_data)
    output_data = create_importance_map(
        atlas_data=atlas_data,
        atlas_labels=atlas_labels,
        df=feature_importance,
        f_col=f_col,
        fi_col=fi_col,
        top_n=top_n,
    )
    output_img = nib.Nifti1Image(output_data, atlas_img.affine, atlas_img.header)
    nib.save(output_img, output_file_path.replace(".nii", f"_top_{top_n}.nii"))

    data_max = np.max(output_img.get_fdata())
    plotting.plot_stat_map(
        stat_map_img=output_img,
        display_mode="ortho",
        cut_coords=(-2, -20, -12),
        draw_cross=False,
        cmap="viridis",
        vmin=1,
        vmax=data_max,
        threshold=1,
        output_file=output_file_path.replace(".nii", f"_top_{top_n}.png"),
    )

    nii_file_path = output_file_path.replace(".nii", f"_top_{top_n}.nii")

    print(f"Successfully created and saved brain map to {nii_file_path}")


if __name__ == "__main__":
    brain_atlas_path = str(Path("./assets/neuromorphometrics.nii"))
    brain_atlas_label_path = str(Path("./assets/neuromorphometrics.csv"))

    inputs = [
        [
            str(Path("./results/reduced_glm_importance.csv")),
            str(Path("./results/figures/reduced_glm_importance.nii")),
        ],
        [
            str(Path("./results/reduced_gam_importance.csv")),
            str(Path("./results/figures/reduced_gam_importance.nii")),
        ],
        [
            str(Path("./results/reduced_RF_importance.csv")),
            str(Path("./results/figures/reduced_RF_importance.nii")),
        ],
        [
            str(Path("./results/reduced_XGB_importance.csv")),
            str(Path("./results/figures/reduced_XGB_importance.nii")),
        ],
        [
            str(Path("./results/reduced_DNN_importance.csv")),
            str(Path("./results/figures/reduced_DNN_importance.nii")),
        ],
    ]

    for input in inputs:
        for n in [10, 20, 30, 40, 50, 999]:
            main(
                fi_file_path=input[0],
                f_col="Feature Name",
                fi_col="mean_importance",
                output_file_path=input[1],
                brain_atlas_path=brain_atlas_path,
                brain_atlas_label_path=brain_atlas_label_path,
                top_n=n,
            )
