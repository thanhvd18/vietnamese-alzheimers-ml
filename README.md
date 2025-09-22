# A Comparison of Machine Learning Methods for Alzheimer's Disease Classification in Vietnamese Patients

This repository contains code for applying and interpreting various machine learning models for Alzheimer's disease classification using neuromorphometrics features.

## Models

The following models were analyzed:

-   Black-box models:
    -   Random Forest (RF)
    -   XGBoost (XGB)
    -   Deep Neural Network (DNN)
-   Interpretable models:
    -   Decision Tree (DT)
    -   Fast Interpretable Greedy-Tree Sums (FIGS)
    -   Generalized Linear Model (GLM)
    -   Generalized Additive Model (GAM)

## Requirements

-   Python 3.10.11
-   Operating System: Windows 11

## Installation

1. Clone the repository:

```bash
git clone https://github.com/thanhvd18/vietnamese-alzheimers-ml.git
cd vietnamese-alzheimers-ml
```

2. Create and activate virtual environment:

**On Linux:**

```bash
python -m venv venv
source venv/bin/activate
```

**On Windows:**

```bash
python -m venv venv
.\venv\Scripts\activate
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

## Usage

The experiments are performed using jupyter notebooks. Each notebook corresponds to a figure or table from our paper.

1. Model performance comparison:

```bash
jupyter notebook ./notebook/table2.ipynb
```

2. Model robustness, resilience, reliability comparison:

```bash
jupyter notebook ./notebook/fig2.ipynb
```

3. Model interpretation:

```bash
jupyter notebook ./notebook/fig3.ipynb
jupyter notebook ./notebook/fig4.ipynb
```

## Datasets

The study used neuromorphometrics features from Vietnamese patients collected from two medical facilities in Ho Chi Minh City, Vietnam: the April 30th Hospital and the University Medical Center of the University of Medicine and Pharmacy. Due to privacy and ethical restrictions, the original dataset is not publicly available.

To use the code in this repository, you will need to prepare your own dataset in the same format as the example data file `data/example.csv`.

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
