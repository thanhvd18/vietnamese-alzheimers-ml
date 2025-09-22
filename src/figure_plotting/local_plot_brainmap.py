import json
import os
import re
import shutil
from pathlib import Path
from typing import Dict, List, Optional

import ants
import nibabel as nib
import numpy as np
import pandas as pd
from nilearn import datasets, plotting

ROI_ABBREVIATIONS = str(Path("./assets/roi_abbreviations.json"))
with open(ROI_ABBREVIATIONS, "r", encoding="utf-8") as f:
    ROI_ABBREVIATIONS = json.load(f)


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
            # output_data[atlas_data == region_index] = (
            #     top_n - i
            # )  # Use ranking as importance value
            output_data[atlas_data == region_index] = regions[i]["importance"]
        except ValueError:
            print(f"Warning: Region '{region_name}' not found in atlas labels.")

    return output_data


def nib_to_ants(nib_img: nib.Nifti1Image):
    """Convert nibabel image to ANTs format"""
    # Get numpy array and affine matrix
    data = nib_img.get_fdata()
    affine = nib_img.affine

    # Calculate origin from affine matrix
    origin = tuple(np.dot(affine, [0, 0, 0, 1])[:3].tolist())

    # Get spacing and ensure it's a tuple
    spacing = tuple(nib_img.header.get_zooms()[:3])

    # Calculate direction matrix and convert to tuple of tuples
    direction = affine[:3, :3] / np.array(spacing)
    direction = tuple(tuple(row) for row in direction)

    # Convert to ANTs format
    ants_img = ants.from_numpy(
        data, origin=origin, spacing=spacing, direction=direction
    )
    return ants_img


def ants_to_nib(ants_img) -> nib.Nifti1Image:
    """Convert ANTs image to nibabel format"""
    # Get numpy array
    data = ants_img.numpy()

    # Create affine matrix from ANTs properties
    direction = np.array(ants_img.direction)
    spacing = np.array(ants_img.spacing)
    origin = np.array(ants_img.origin)

    # Build affine matrix
    affine = np.eye(4)
    affine[:3, :3] = direction * spacing
    affine[:3, 3] = origin

    return nib.Nifti1Image(data, affine)


def get_cache_path(sample_path: str) -> tuple[str, str]:
    """Generate cache paths for both warp and affine transforms"""
    sample_name = Path(sample_path).stem
    cache_dir = Path("./cache/registration")
    cache_dir.mkdir(parents=True, exist_ok=True)
    return (
        str(cache_dir / f"{sample_name}_warp.nii.gz"),
        str(cache_dir / f"{sample_name}_affine.mat"),
    )


def save_registration(reg_dict: Dict, cache_paths: tuple[str, str]) -> None:
    """Save both registration transforms to cache"""
    warp_path, affine_path = cache_paths
    shutil.copy2(reg_dict["fwdtransforms"][0], warp_path)
    shutil.copy2(reg_dict["fwdtransforms"][1], affine_path)


def load_registration(
    moving_img, fixed_img, cache_paths: tuple[str, str]
) -> Optional[Dict]:
    """Load cached registration or perform new registration"""
    warp_path, affine_path = cache_paths
    if os.path.exists(warp_path) and os.path.exists(affine_path):
        try:
            warped = ants.apply_transforms(
                fixed=fixed_img,
                moving=moving_img,
                transformlist=[warp_path, affine_path],
            )
            return {"warpedmovout": warped}
        except Exception as e:
            print(f"Failed to load cached registration: {e}")

    # Perform registration if cache doesn't exist or failed to load
    registration = ants.registration(
        fixed=fixed_img,
        moving=moving_img,
        type_of_transform="SyN",
        grad_step=0.1,
        flow_sigma=3,
        total_sigma=0,
        reg_iterations=(100, 70, 50, 20),
        verbose=True,
    )

    # Cache the registration
    save_registration(registration, cache_paths)
    return registration


def main(
    fi_file_path: str,
    f_col: str,
    fi_col: str,
    brain_atlas_path: str,
    brain_atlas_label_path: str,
    output_file_path: str,
    top_n: int,
    sample_nifti_path: str = None,
) -> None:

    # Load atlas
    atlas_img = load_atlas(brain_atlas_path)
    atlas_data = atlas_img.get_fdata()
    atlas_ants = nib_to_ants(atlas_img)

    feature_importance = pd.read_csv(fi_file_path)
    atlas_labels = load_labels(brain_atlas_label_path, atlas_data)

    if sample_nifti_path:
        # Load sample MRI
        sample_img = nib.load(sample_nifti_path)
        sample_ants = nib_to_ants(sample_img)

        # Use cached registration if available
        cache_path = get_cache_path(sample_nifti_path)
        registration = load_registration(atlas_ants, sample_ants, cache_path)

        registered_img = ants_to_nib(registration["warpedmovout"])
        base_img = sample_img
    else:
        base_img = atlas_img
        registered_img = atlas_img

    # Create importance map using registered atlas
    output_data = create_importance_map(
        atlas_data=registered_img.get_fdata(),
        atlas_labels=atlas_labels,
        df=feature_importance,
        f_col=f_col,
        fi_col=fi_col,
        top_n=top_n,
    )

    # Save results
    output_img = nib.Nifti1Image(output_data, base_img.affine, base_img.header)
    output_prefix = str(output_file_path).replace(".nii", f"_top_{top_n}")
    nib.save(output_img, f"{output_prefix}.nii")

    # Plot results
    data_max = np.max(output_data)
    data_min = np.min(output_data)
    if sample_nifti_path:
        plotting.plot_stat_map(
            stat_map_img=output_img,
            bg_img=sample_nifti_path,
            display_mode="y",
            cut_coords=[-15],
            draw_cross=False,
            cmap="viridis",
            vmin=data_min,
            vmax=data_max,
            # threshold=None,
            output_file=f"{output_prefix}.png",
            colorbar=True,
            alpha=0.5,
        )
    else:
        plotting.plot_stat_map(
            stat_map_img=output_img,
            display_mode="ortho",
            cut_coords=(-2, -20, -12),
            draw_cross=False,
            cmap="viridis",
            vmin=data_min,
            vmax=data_max,
            # threshold=None,
            output_file=f"{output_prefix}.png",
        )

    print(f"Successfully created and saved brain map.")


# Tạo hình có 4 hàng, mỗi hàng là một sample.
# Các cột là các slices, các slices quy định hai nhóm màu:
# vùng chung thì để màu đỏ, các vùng khác thì để màu khác nhau với từng mô hình.
# Thêm 2 hàng nữa là AD/CN group cho global. Tổng cộng 6 hàng.

if __name__ == "__main__":
    brain_atlas_path = str(Path("./assets/neuromorphometrics.nii"))
    brain_atlas_label_path = str(Path("./assets/neuromorphometrics.csv"))
    importance_folder = str(Path("./results/figures_data"))

    LOCAL_ROOT_DATA_DIR = str(Path("./results/local_sample_mris"))

    MODELS = ["GAM", "GLM"]
    SAMPLES = [
        [
            "fold_0.test_sample_14",
            str(Path("./results/local_sample_mris/skull_tripped_sample_14_ad_tp.nii")),
        ],
        [
            "fold_0.test_sample_12",
            str(Path("./results/local_sample_mris/skull_tripped_sample_12_ad_fn.nii")),
        ],
        [
            "fold_0.test_sample_0",
            str(Path("./results/local_sample_mris/skull_tripped_sample_0_cn_tn.nii")),
        ],
        [
            "fold_0.test_sample_7",
            str(Path("./results/local_sample_mris/skull_tripped_sample_7_cn_fp.nii")),
        ],
    ]

    # sample 0 common region: right hippocampus,

    for model in MODELS:
        for sample in SAMPLES:
            main(
                fi_file_path=str(
                    Path(
                        os.path.join(
                            LOCAL_ROOT_DATA_DIR, f"reduced.{model}_{sample[0]}.csv"
                        )
                    )
                ),
                f_col="Feature Name",
                fi_col="mean_importance",
                output_file_path=str(
                    Path(
                        os.path.join(
                            LOCAL_ROOT_DATA_DIR, f"brainmap.{model}_{sample[0]}.nii"
                        )
                    )
                ),
                brain_atlas_path=brain_atlas_path,
                brain_atlas_label_path=brain_atlas_label_path,
                top_n=6,
                sample_nifti_path=sample[1],
            )
            # exit()
