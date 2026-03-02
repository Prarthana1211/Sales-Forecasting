# 📈 Sales Forecasting System

A machine learning project that predicts future retail sales using ARIMA and LSTM (MLP) models on the Superstore Sales dataset.

---

## 📁 Project Structure

```
Sales-Forecasting/
├── train.csv                        # Dataset (Superstore Sales)
├── sales_forecast.py                # Main forecasting script
├── sales_forecasting_results.png    # Output: Visualization dashboard
├── forecast_results.csv             # Output: Test predictions vs actual
├── future_forecast_6months.csv      # Output: 6-month future forecast
└── README.md                        # This file
```

---

## 📊 Dataset

- **Source:** Superstore Sales Dataset (Kaggle)
- **Records:** 9,800 transactions
- **Date Range:** January 2015 – December 2018
- **Key Column Used:** `Order Date`, `Sales`
- **Aggregation:** Daily transactions → Monthly total sales (48 data points)

---

## ⚙️ Installation

Make sure you have Python 3.8+ installed, then run:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

---

## ▶️ How to Run

1. Clone or download this repository
2. Place `train.csv` in the same folder as `sales_forecast.py`
3. Open a terminal in that folder and run:

```bash
python sales_forecast.py
```

---

## 🤖 Models Used

### 1. ARIMA (AutoRegressive Integrated Moving Average)
- Uses a rolling moving average window of 4 months
- Estimates linear trend from the last 12 months of data
- Best suited for small datasets with clear trends

### 2. LSTM / MLP Neural Network
- Implemented using `sklearn.neural_network.MLPRegressor`
- Architecture: Input → 64 neurons → 32 neurons → Output
- Uses a lookback window of 3 months as input features
- Data normalized using `MinMaxScaler`

---

## 📏 Evaluation Metrics

| Metric | Formula | Description |
|--------|---------|-------------|
| MAPE | `mean(|actual - pred| / actual) × 100` | Percentage error |
| RMSE | `sqrt(mean((actual - pred)²))` | Error in original units |

### Results

| Model | MAPE | RMSE |
|-------|------|------|
| ARIMA | 27.34% | $28,020 |
| LSTM/MLP | 40.06% | $37,204 |

🏆 **ARIMA performed better** on this dataset due to limited data size (48 months).

---

## 📅 6-Month Future Forecast (Jan–Jun 2019)

| Month | Forecasted Sales |
|-------|-----------------|
| January 2019 | $97,275 |
| February 2019 | $100,056 |
| March 2019 | $105,708 |
| April 2019 | $102,650 |
| May 2019 | $107,555 |
| June 2019 | $110,125 |

---

## 📈 Output Visualizations

The script generates `sales_forecasting_results.png` with 5 panels:
1. Full historical monthly sales overview
2. ARIMA forecast vs actual values
3. LSTM forecast vs actual values
4. Model performance comparison (MAPE & RMSE bar chart)
5. 6-month future sales forecast with confidence band

---

## 🛠️ Technologies Used

- **Python 3.12**
- **Pandas** — Data loading and preprocessing
- **NumPy** — Numerical computations
- **Scikit-learn** — MLP model and metrics
- **Matplotlib / Seaborn** — Visualizations

---

## 👤 Author

**Prarthana Parida** — Sales Forecasting System Project