# T4Vr1-B6: Parkinson's severity regression with MLPRegressor

Programming for Data Science mini-project (Theme T4 Health, Group G1, Variant Vr1).

**Task:** predict `total_UPDRS` (Parkinson's severity) from voice measures, age and sex.
**Model:** MLPRegressor (baseline: DummyRegressor, mean).
**Reference protocol:** train/test split by patient, 5-fold GroupKFold by patient on the training patients for tuning.
**Authors:** <your name(s)>

## Dataset

Parkinsons Telemonitoring. Tsanas, A., Little, M. (2009). UCI Machine Learning Repository.
DOI: 10.24432/C5ZS3N, https://archive.ics.uci.edu/dataset/189 (CC BY 4.0).
Reference paper: Tsanas et al. (2010), IEEE Trans. Biomed. Eng. 57(4), 884-893.

42 patients, 5,875 voice recordings. This dataset is for teaching purposes only and has no clinical value.

## Project structure

    data/raw/parkinsons_updrs.data   original dataset (untouched)
    data/dataset_clean.csv           cleaned data with split_ref (train/test) and patient columns
    notebooks/T4Vr1-B6_project.ipynb main notebook
    results/results.csv              one row per experiment
    results/cv_results_tuning.csv    full GridSearchCV results
    results/figures/                 figures used in the report
    report/                          Word report
    slides/                          presentation
    requirements.txt                 pinned package versions

## How to reproduce

1. Clone the repository and open the folder in a terminal.
2. Create and activate a virtual environment:

       python -m venv .venv
       source .venv/bin/activate        # Mac/Linux
       .venv\Scripts\Activate.ps1       # Windows PowerShell

3. Install the packages:

       pip install -r requirements.txt

4. Make sure `data/raw/parkinsons_updrs.data` exists (download from the UCI link above if it is missing).
5. Open `notebooks/T4Vr1-B6_project.ipynb`, select the `.venv` kernel, and use **Run All**.
   The full run takes a few minutes (hyperparameter tuning is the slowest step).

All paths are relative, and `random_state=42` is used everywhere. Running the notebook recreates
`data/dataset_clean.csv` and `results/results.csv` from scratch (the old results file is deleted
at the start of each run).

## Experiments

Baseline, hyperparameter tuning (learning_rate_init x hidden_layer_sizes), scaling vs no scaling,
two split experiments (70/30 hold-out by patient over 10 seeds; train younger / test older),
and an ablation without the shimmer measures.