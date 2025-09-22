import os
from pathlib import Path

ROOT_DIR = str(Path(__file__).resolve().parent.parent)

ASSET_DIR = os.path.join(ROOT_DIR, "assets")

ROOT_CACHE_MODEL_DIR = os.path.join(ROOT_DIR, "cache", "models")
Path(ROOT_CACHE_MODEL_DIR).mkdir(parents=True, exist_ok=True)

ROOT_CACHE_REGISTRATION_DIR = os.path.join(ROOT_DIR, "cache", "registration")
Path(ROOT_CACHE_REGISTRATION_DIR).mkdir(parents=True, exist_ok=True)

ROOT_RESULT_DIR = os.path.join(ROOT_DIR, "results")
Path(ROOT_RESULT_DIR).mkdir(parents=True, exist_ok=True)

ROOT_FIGURE_DIR = os.path.join(ROOT_RESULT_DIR, "figures")
Path(ROOT_FIGURE_DIR).mkdir(parents=True, exist_ok=True)

ROOT_FIGURE_DATA_DIR = os.path.join(ROOT_RESULT_DIR, "figures_data")
Path(ROOT_FIGURE_DATA_DIR).mkdir(parents=True, exist_ok=True)

GAM_DATA_DIR = os.path.join(ROOT_FIGURE_DATA_DIR, "gam")
Path(GAM_DATA_DIR).mkdir(parents=True, exist_ok=True)

GLM_DATA_DIR = os.path.join(ROOT_FIGURE_DATA_DIR, "glm")
Path(GLM_DATA_DIR).mkdir(parents=True, exist_ok=True)

LIME_DATA_DIR = os.path.join(ROOT_FIGURE_DATA_DIR, "lime")
Path(LIME_DATA_DIR).mkdir(parents=True, exist_ok=True)

SHAP_DATA_DIR = os.path.join(ROOT_FIGURE_DATA_DIR, "shap")
Path(SHAP_DATA_DIR).mkdir(parents=True, exist_ok=True)

PDP_DATA_DIR = os.path.join(ROOT_FIGURE_DATA_DIR, "pdp")
Path(PDP_DATA_DIR).mkdir(parents=True, exist_ok=True)

TREE_DATA_DIR = os.path.join(ROOT_FIGURE_DATA_DIR, "tree")
Path(TREE_DATA_DIR).mkdir(parents=True, exist_ok=True)

SHAPE_FUNCTION_DATA_DIR = os.path.join(ROOT_FIGURE_DATA_DIR, "shape_functions")
Path(SHAPE_FUNCTION_DATA_DIR).mkdir(parents=True, exist_ok=True)

PDP_DIR = os.path.join(ROOT_FIGURE_DIR, "pdp")
Path(PDP_DIR).mkdir(parents=True, exist_ok=True)

SHAPE_FUNCTION_DIR = os.path.join(ROOT_FIGURE_DIR, "shape_functions")
Path(SHAPE_FUNCTION_DIR).mkdir(parents=True, exist_ok=True)
