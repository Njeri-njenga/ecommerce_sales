# E-commerce Sales Forecasting

This repository contains a small end-to-end example for integrating e-commerce sales data, training a daily revenue forecasting model, and exposing a simple web interface for making predictions from CSV uploads.

Contents
- `data/` — source CSVs (customers, products, sales)
- `notebooks/ecommerce_sales_prediction.ipynb` — exploratory notebook with feature engineering and model experiments
- `train_predict.py` — script to train the pipeline, evaluate, save metrics, and persist the model
- `integrated/` — outputs created by training: `integrated_dataset.csv`, `sales_model.joblib`
- `figures/` — generated plots (e.g., actual_vs_predicted.png)
- `app/` — FastAPI application providing upload UI and prediction endpoints
- `run_server.py` — helper to start the FastAPI app from the project root
- `requirements.txt` — Python dependencies

Quick overview
------------
The pipeline aggregates order-level sales into daily revenue, builds lag and calendar features (lag 1, 7, 14; day-of-week; month), trains a `GradientBoostingRegressor` in a scikit-learn `Pipeline`, and saves the trained pipeline to `integrated/sales_model.joblib`.

Setup (Windows / PowerShell)
---------------------------
1. Create and activate a virtual environment (if you don't have one):

```powershell
cd C:\Users\user\Downloads\ecommerce_sales_ml_project
python -m venv .venv
.\.venv\Scripts\Activate.ps1    # or use the batch activation below if PowerShell blocks scripts
```

If Activate.ps1 is blocked by policy, use:

```powershell
cmd /c ".venv\Scripts\activate.bat"
```

2. Install requirements:

```powershell
pip install -r requirements.txt
```

Note: `python-multipart` is listed in `requirements.txt` and is required for form/file uploads in FastAPI.

Train the model
---------------
Run the training script to build the integrated dataset, train the model, evaluate, and save outputs:

```powershell
python train_predict.py
```

Outputs:
- `integrated/sales_model.joblib` — trained sklearn pipeline (used by the web app)
- `integrated/integrated_dataset.csv` — cleaned & aggregated dataset
- `figures/actual_vs_predicted.png` — model performance plot

Notebook
--------
- `notebooks/ecommerce_sales_prediction.ipynb` contains EDA, feature engineering, and a model training cell. It was used to prototype the pipeline and evaluate MAE/RMSE.

Run the web app (local)
----------------------
Recommended: use the provided helper so import paths and environment are correct:

```powershell
cd C:\Users\user\Downloads\ecommerce_sales_ml_project
.\.venv\Scripts\Activate.ps1
python run_server.py
```

Then open the homepage in your browser:

- http://127.0.0.1:8000/  — simple upload form (accepts raw sales CSV)
- http://127.0.0.1:8000/docs — FastAPI interactive docs

API endpoints
-------------
- `POST /predict/from_sales_csv` — Accepts a raw order-level CSV with columns `order_date, quantity, unit_price`. The server will aggregate to daily revenue, compute lag features (1,7,14) and calendar features, then return per-day predictions as JSON or a downloadable CSV if `?download=true` is provided.
- `POST /predict/from_csv` — Accepts a CSV with precomputed features: `avg_price, lag_rev_1, lag_rev_7, lag_rev_14, dow, month` and returns predictions.
- `GET /health` — returns `{"status":"ok","model_loaded":true/false}`.

Examples
--------
Upload raw sales CSV and get JSON:

```powershell
curl -X POST "http://127.0.0.1:8000/predict/from_sales_csv" -F "file=@C:\path\to\sales.csv"
```

Download CSV of daily predictions:

```powershell
curl -X POST "http://127.0.0.1:8000/predict/from_sales_csv?download=true" -F "file=@C:\path\to\sales.csv" -o daily_predictions.csv
```

Input CSV requirements
----------------------
- Raw sales CSV (for `/predict/from_sales_csv`): must include `order_date` (parseable), `quantity` (numeric), and `unit_price` (numeric). To compute `lag_rev_14` you need at least ~15 days of history.
- Feature CSV (for `/predict/from_csv`): must include `avg_price, lag_rev_1, lag_rev_7, lag_rev_14, dow, month`.

Troubleshooting
---------------
- ModuleNotFoundError: If uvicorn cannot import `app.main:app`, run uvicorn from the project root or use the provided `run_server.py`.
- PowerShell activation errors: if `.venv\Scripts\Activate.ps1` is blocked, use the batch activation shown above.
- Fortran / MKL crashes during development reload: the uvicorn reloader can sometimes cause native-library crashes (Fortran/MKL) when subprocesses are restarted. `run_server.py` sets `reload=False` by default to avoid this; if you need `--reload`, run uvicorn manually but expect possible instability.

Next steps / Improvements
------------------------
- Add Dockerfile + docker-compose for reproducible deployment.
- Add a scheduled scoring job (daily) that loads recent sales, produces forecasts and stores them in a database.
- Add hyperparameter tuning and model monitoring (drift detection, retraining triggers).
- Expand endpoints to support: forecast for next N days, product-level forecasting, authentication and rate-limiting.

License
-------
MIT License — feel free to adapt and extend this project.

Contact
-------
If you want help with Dockerizing, CI, or adding monitoring, open an issue or ask and I can implement next steps.
