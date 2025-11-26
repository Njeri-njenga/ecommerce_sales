from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse, HTMLResponse, StreamingResponse
import pandas as pd
import io, os
import joblib

app = FastAPI(title="E-commerce Sales Prediction API", version="1.0.0")

MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "integrated", "sales_model.joblib")
model = joblib.load(MODEL_PATH) if os.path.exists(MODEL_PATH) else None

@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": model is not None}


@app.get("/")
def homepage():
        html = """
        <html>
            <head>
                <title>E-commerce Sales Prediction</title>
            </head>
            <body>
                <h1>Upload CSV to get predictions</h1>
                    <form action="/predict/from_sales_csv?download=true" enctype="multipart/form-data" method="post">
                                <input name="file" type="file" accept=".csv">
                                <input type="submit" value="Upload & Predict">
                            </form>
                            <p>Upload raw order-level CSV with columns: <code>order_date, quantity, unit_price</code>. The server will aggregate to daily and compute lag/calendar features automatically.</p>
            </body>
        </html>
        """
        return HTMLResponse(content=html)

@app.post("/predict/from_csv")
async def predict_from_csv(file: UploadFile = File(...), download: bool = False):
    if model is None:
        raise HTTPException(status_code=500, detail="Model not loaded. Train it first.")
    content = await file.read()
    df = pd.read_csv(io.BytesIO(content))
    required = ['avg_price','lag_rev_1','lag_rev_7','lag_rev_14','dow','month']
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise HTTPException(status_code=400, detail=f"Missing columns: {missing}")
    preds = model.predict(df[required])
    # Return CSV attachment when download is True (useful for the HTML form); otherwise JSON
    if download:
        out = df.copy()
        out['prediction'] = preds
        csv_bytes = out.to_csv(index=False).encode('utf-8')
        return StreamingResponse(io.BytesIO(csv_bytes), media_type='text/csv', headers={
            'Content-Disposition': 'attachment; filename="predictions.csv"'
        })
    return JSONResponse({"predictions": preds.tolist()})


@app.post("/predict/from_sales_csv")
async def predict_from_sales_csv(file: UploadFile = File(...), download: bool = False):
    """
    Accept a raw order-level sales CSV and compute daily aggregates + lag/calendar features
    before predicting. Expected input columns: order_date, quantity, unit_price.
    Returns per-day predictions for the days where lag features are available.
    """
    if model is None:
        raise HTTPException(status_code=500, detail="Model not loaded. Train it first.")
    content = await file.read()
    sales = pd.read_csv(io.BytesIO(content))
    required_sales = ['order_date', 'quantity', 'unit_price']
    missing = [c for c in required_sales if c not in sales.columns]
    if missing:
        raise HTTPException(status_code=400, detail=f"Missing sales columns: {missing}")

    # Parse dates and compute revenue
    sales['order_date'] = pd.to_datetime(sales['order_date'])
    sales['revenue'] = sales['quantity'] * sales['unit_price']

    # Aggregate to daily
    daily = sales.groupby('order_date').agg(
        total_qty=('quantity', 'sum'),
        total_rev=('revenue', 'sum'),
        avg_price=('unit_price', 'mean'),
    ).reset_index()

    # Create lag and calendar features
    for lag in [1, 7, 14]:
        daily[f'lag_rev_{lag}'] = daily['total_rev'].shift(lag)
    daily['dow'] = daily['order_date'].dt.weekday
    daily['month'] = daily['order_date'].dt.month
    daily = daily.dropna()

    if daily.empty:
        raise HTTPException(status_code=400, detail='Not enough history to compute lag features (need >= 15 days).')

    required = ['avg_price','lag_rev_1','lag_rev_7','lag_rev_14','dow','month']
    preds = model.predict(daily[required])

    out = daily[['order_date']].copy()
    out['prediction'] = preds

    if download:
        csv_bytes = out.to_csv(index=False).encode('utf-8')
        return StreamingResponse(io.BytesIO(csv_bytes), media_type='text/csv', headers={
            'Content-Disposition': 'attachment; filename="daily_predictions.csv"'
        })

    # Return JSON serializable results
    results = [{'order_date': d.strftime('%Y-%m-%d'), 'prediction': float(p)} for d,p in zip(out['order_date'], out['prediction'])]
    return JSONResponse({'predictions': results})
