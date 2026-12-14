# Real-time-Predective-maintenance-dashboard

A Streamlit dashboard that estimates machine failure risk from live sensor inputs using a trained Gradient Boosting Classifier.

## Run locally

```powershell
python -m pip install -r requirements.txt
streamlit run streamlit_app.py
```

Keep `model.pkl` in the project directory; the app loads it relative to `streamlit_app.py`.
