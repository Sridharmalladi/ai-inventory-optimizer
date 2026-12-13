# AI Inventory Optimizer

A Streamlit dashboard for exploring retail sales, forecasting demand, and testing stock allocations. It uses the included sample data and model to show category and seasonal patterns alongside an inventory recommendation.

## Run locally

```sh
pip install -r requirements.txt
streamlit run streamlit_app/inventory_dashboard.py
```

The dashboard reads `data/processed_data/final_model_data.csv` and `models/xgb_model.pkl`. The forecasting and optimization code lives in `src/`.
