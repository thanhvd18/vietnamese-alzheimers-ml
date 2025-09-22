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


def create_color_map(
    atlas_data: np.ndarray,
    atlas_labels: List[str],
    df: pd.DataFrame,
) -> np.ndarray:
    """Map feature importance values to atlas regions and return the output array."""
    name_map = get_reverse_simplify_feature_name_map(atlas_labels)

    models = df.columns

    region_colormap = {}

    output_data = {"COMMON": np.zeros_like(atlas_data)}

    for model_name in models:
        output_data[model_name] = np.zeros_like(atlas_data)
        c = df[model_name]
        for i in range(len(c)):
            if type(c[i]) is not str:
                continue
            name = name_map[
                simplify_feature_name(c[i]).replace("_gm", "").replace("_wm", "")
            ]
            if name not in region_colormap:
                region_colormap[name] = model_name
            else:
                region_colormap[name] = "COMMON"

    print(region_colormap)

    for region_name in region_colormap.keys():
        try:
            region_index = atlas_labels.index(region_name)
            output_data[region_colormap[region_name]][atlas_data == region_index] = 1
        except ValueError:
            print(f"Warning: Region '{region_name}' not found in atlas labels.")

    return output_data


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
    important_features_file_path: str,
    brain_atlas_path: str,
    brain_atlas_label_path: str,
    output_file_path: str,
    sample_nifti_path: str = None,
) -> None:

    # Load atlas
    atlas_img = load_atlas(brain_atlas_path)
    atlas_data = atlas_img.get_fdata()
    atlas_ants = nib_to_ants(atlas_img)

    feature_importance = pd.read_csv(important_features_file_path)
    atlas_labels = load_labels(brain_atlas_label_path, atlas_data)

    if sample_nifti_path != brain_atlas_path:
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
    output_data = create_color_map(
        atlas_data=registered_img.get_fdata(),
        atlas_labels=atlas_labels,
        df=feature_importance,
    )

    for individual in output_data.keys():
        output_img = nib.Nifti1Image(
            output_data[individual], base_img.affine, base_img.header
        )
        output_prefix = str(output_file_path).replace(".nii", f".{individual}.top_6")
        nib.save(output_img, f"{output_prefix}.nii")

    print(f"Successfully created and saved {len(list(output_data.keys()))} brain maps.")


if __name__ == "__main__":
    BRAIN_ATLAS_PATH = str(Path("./assets/neuromorphometrics.nii"))
    BRAIN_ATLAS_LABEL_PATH = str(Path("./assets/neuromorphometrics.csv"))
    LOCAL_ROOT_DATA_DIR = str(Path("./results/brain_maps"))

    SAMPLES = [
        [
            "fold_0.test_sample_0",  # CN 1 13/23
            str(Path("./results/brain_maps/skull_tripped_sample_0_cn_tn.aligned.nii")),
        ],
        [
            "fold_0.test_sample_7",  # CN 2 12/29
            str(Path("./results/brain_maps/skull_tripped_sample_7_cn_fp.aligned.nii")),
        ],
        [
            "fold_0.test_sample_12",  # AD 2 12/32
            str(Path("./results/brain_maps/skull_tripped_sample_12_ad_fn.aligned.nii")),
        ],
        [
            "fold_0.test_sample_14",  # AD 1 12/27
            str(Path("./results/brain_maps/skull_tripped_sample_14_ad_tp.aligned.nii")),
        ],
        [
            "global",  # GLOBAL 10/20
            BRAIN_ATLAS_PATH,
        ],
    ]

    for sample in SAMPLES:
        main(
            important_features_file_path=str(
                Path(os.path.join(LOCAL_ROOT_DATA_DIR, f"{sample[0]}.csv"))
            ),
            output_file_path=str(
                Path(
                    os.path.join(
                        LOCAL_ROOT_DATA_DIR,
                        f"brainmap.{sample[0]}.nii",
                    )
                )
            ),
            brain_atlas_path=BRAIN_ATLAS_PATH,
            brain_atlas_label_path=BRAIN_ATLAS_LABEL_PATH,
            sample_nifti_path=sample[1],
        )
