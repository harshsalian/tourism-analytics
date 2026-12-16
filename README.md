# Tourism Experience Analytics

Streamlit dashboard for the tourism dataset: visitor analytics, rating prediction (regression),
travel-companion prediction (classification) and attraction recommendations.

## Pages
Overview, Explore, Predict, Recommend, Insights, Model lab.

## Run locally
    pip install -r requirements.txt
    streamlit run app.py

## Re-train (optional)
Cleaned data and trained models are already included. To rebuild everything from `data/raw`:

    python train_models.py     # cleans data, trains + compares models, evaluates recommenders (~3 min)

## Deploy on Streamlit Community Cloud
1. Push this whole folder to a GitHub repository (keep the folder structure).
2. Go to share.streamlit.io, click **Create app**, pick the repo and branch.
3. Main file path: `app.py`. Under Advanced settings choose Python 3.12.
4. Click **Deploy**.

If the saved model file was built with a different scikit-learn version, the app retrains the two
deployed models automatically on first load (about a minute).

## Structure
    app.py                 navigation, filters, page routing
    train_models.py        data prep + model training + evaluation
    src/data_prep.py       cleaning and merging
    src/ml.py              regression + classification
    src/recsys.py          recommender engines + offline evaluation
    src/theme.py           colours, fonts, CSS, chart template
    src/views/             one file per page
    data/raw, data/processed, artifacts
