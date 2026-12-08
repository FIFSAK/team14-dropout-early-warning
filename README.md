# Student dropout early warning (Team 14)

Streamlit app for the MSc ML group project. It loads the Week 3 T1 pipeline
(`models/t1_best_pipeline.joblib`, a tuned Random Forest) and shows a
prediction with a SHAP explanation grouped by original field.

Files: `app.py` (the app), `features.py` (engineering module the pipeline
needs), `code_labels.json` (UCI labels for category codes),
`models/app_config.json` (form fields, defaults, examples),
`requirements.txt` (scikit-learn pinned to 1.9.0, the training version).

Notebooks for Weeks 2 to 4 (feature engineering, modelling, ablation and error
analysis) are in `notebooks/`, with the data and the run order in
`notebooks/README.md`.

Run locally:

    pip install -r requirements.txt
    streamlit run app.py

Live app: https://team14-dropout.streamlit.app (backup: `backup_demo.html`).

Deploy on Streamlit Community Cloud: push this folder to a public GitHub
repository, then at share.streamlit.io choose "Create app", select the
repository, branch `main`, main file `app.py`, and deploy.
