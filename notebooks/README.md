# Notebooks (Team 14, MSc ML group project)

| Notebook | What it does |
|---|---|
| `Team14_Week2_FeatureEngineering.ipynb` | Variance and correlation analysis, engineering trials, two feature-selection methods, PCA and t-SNE, the Week 2 pipeline |
| `Team14_Week3_Modelling.ipynb` | Baseline, Random Forest, SVM and XGBoost (early stopping) inside the pipeline, tuning, all metrics, confusion matrix, SHAP, horizon test T0/T1/T2 |
| `Team14_Week4_Ablation_ErrorAnalysis.ipynb` | Ablation study and error analysis for the technical report |

Run from this folder, in order (Week 2, 3, 4), with Python 3 and the packages in
`../requirements.txt` plus `xgboost` and `seaborn`. All splits and folds use
`random_state = 42`.

- `data/data.csv` is the UCI dataset 697, *Predict Students' Dropout and
  Academic Success* (Realinho et al., 2022), CC BY 4.0. The Week 2 and 3
  notebooks download it if the file is missing.
- `features.py` is written by the Week 2 and 3 notebooks; a copy is included.
- `models/t1_best_pipeline.joblib` is the Week 3 best model, used by the Week 4
  notebook and the app.
- `code_labels.json` maps category codes to the UCI labels.
