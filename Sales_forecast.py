import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from sklearn.preprocessing import MinMaxScaler
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_squared_error
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────
# 1. LOAD & PREPROCESS
# ─────────────────────────────────────────────
df = pd.read_csv('train.csv')   # <-- Make sure train.csv is in the same folder
df['Order Date'] = pd.to_datetime(df['Order Date'], dayfirst=True)
df = df.sort_values('Order Date')

# Aggregate to monthly total sales
monthly = df.resample('ME', on='Order Date')['Sales'].sum().reset_index()
monthly.columns = ['Date', 'Sales']

print(f"✅ Dataset loaded: {len(df)} rows")
print(f"📅 Date range: {df['Order Date'].min().date()} to {df['Order Date'].max().date()}")
print(f"📆 Monthly records: {len(monthly)}\n")

sales = monthly['Sales'].values
dates = monthly['Date'].values

# ─────────────────────────────────────────────
# 2. TRAIN/TEST SPLIT (80/20)
# ─────────────────────────────────────────────
split = int(len(sales) * 0.8)
train_sales = sales[:split]
test_sales  = sales[split:]
train_dates = dates[:split]
test_dates  = dates[split:]

print(f"🔀 Train size: {len(train_sales)} months | Test size: {len(test_sales)} months\n")

# ─────────────────────────────────────────────
# 3. MODEL A — ARIMA-STYLE (Moving Average + Trend)
# ─────────────────────────────────────────────
def arima_forecast(train, steps, window=3):
    history = list(train)
    preds = []
    if len(history) >= 6:
        trend = np.polyfit(range(len(history[-12:])), history[-12:], 1)[0]
    else:
        trend = 0
    for i in range(steps):
        ma = np.mean(history[-window:])
        pred = ma + trend
        preds.append(pred)
        history.append(pred)
    return np.array(preds)

arima_preds = arima_forecast(train_sales, len(test_sales), window=4)
print("✅ ARIMA model done")

# ─────────────────────────────────────────────
# 4. MODEL B — LSTM-STYLE (MLP Neural Network)
# ─────────────────────────────────────────────
LOOKBACK = 3

scaler = MinMaxScaler()
scaled = scaler.fit_transform(sales.reshape(-1, 1)).flatten()

def make_sequences(data, lookback):
    X, y = [], []
    for i in range(len(data) - lookback):
        X.append(data[i:i+lookback])
        y.append(data[i+lookback])
    return np.array(X), np.array(y)

X_all, y_all = make_sequences(scaled, LOOKBACK)
split_seq = split - LOOKBACK

X_train, y_train = X_all[:split_seq], y_all[:split_seq]
X_test,  y_test  = X_all[split_seq:], y_all[split_seq:]

mlp = MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=500, random_state=42,
                   learning_rate_init=0.001, early_stopping=True)
mlp.fit(X_train, y_train)

lstm_preds_scaled = mlp.predict(X_test)
lstm_preds = scaler.inverse_transform(lstm_preds_scaled.reshape(-1, 1)).flatten()
print("✅ LSTM/MLP model done\n")

# Align lengths
min_len = min(len(test_sales), len(lstm_preds), len(arima_preds))
test_sales_  = test_sales[:min_len]
arima_preds_ = arima_preds[:min_len]
lstm_preds_  = lstm_preds[:min_len]
test_dates_  = test_dates[:min_len]

# ─────────────────────────────────────────────
# 5. EVALUATION METRICS
# ─────────────────────────────────────────────
def mape(actual, predicted):
    mask = actual != 0
    return np.mean(np.abs((actual[mask] - predicted[mask]) / actual[mask])) * 100

def rmse(actual, predicted):
    return np.sqrt(mean_squared_error(actual, predicted))

arima_mape = mape(test_sales_, arima_preds_)
arima_rmse = rmse(test_sales_, arima_preds_)
lstm_mape  = mape(test_sales_, lstm_preds_)
lstm_rmse  = rmse(test_sales_, lstm_preds_)

print("=" * 45)
print("          📊 MODEL EVALUATION RESULTS")
print("=" * 45)
print(f"  ARIMA  →  MAPE: {arima_mape:.2f}%  |  RMSE: ${arima_rmse:,.2f}")
print(f"  LSTM   →  MAPE: {lstm_mape:.2f}%  |  RMSE: ${lstm_rmse:,.2f}")
print("=" * 45)
winner = "ARIMA" if arima_mape < lstm_mape else "LSTM"
print(f"  🏆 Best Model: {winner}")
print("=" * 45 + "\n")

# ─────────────────────────────────────────────
# 6. FUTURE FORECAST (next 6 months)
# ─────────────────────────────────────────────
future_arima = arima_forecast(sales, 6, window=4)
future_dates = pd.date_range(monthly['Date'].iloc[-1] + pd.DateOffset(months=1), periods=6, freq='ME')

print("📅 6-Month Future Forecast:")
print("-" * 30)
for d, v in zip(future_dates, future_arima):
    print(f"  {d.strftime('%B %Y')}:  ${v:,.2f}")
print()

# ─────────────────────────────────────────────
# 7. VISUALIZATIONS
# ─────────────────────────────────────────────
sns.set_style("whitegrid")
fig = plt.figure(figsize=(18, 20))
fig.patch.set_facecolor('#0f1117')
gs = gridspec.GridSpec(3, 2, figure=fig, hspace=0.45, wspace=0.35)

DARK   = '#0f1117'
CARD   = '#1a1d27'
BLUE   = '#4f8ef7'
GREEN  = '#2ecc71'
ORANGE = '#f39c12'
WHITE  = '#ffffff'
GRAY   = '#8892a4'

def style_ax(ax, title):
    ax.set_facecolor(CARD)
    ax.set_title(title, color=WHITE, fontsize=13, fontweight='bold', pad=12)
    ax.tick_params(colors=GRAY, labelsize=9)
    ax.xaxis.label.set_color(GRAY)
    ax.yaxis.label.set_color(GRAY)
    for spine in ax.spines.values():
        spine.set_edgecolor('#2a2d3a')

# Plot 1: Full Historical Sales
ax1 = fig.add_subplot(gs[0, :])
ax1.fill_between(monthly['Date'], monthly['Sales'], alpha=0.15, color=BLUE)
ax1.plot(monthly['Date'], monthly['Sales'], color=BLUE, linewidth=2, label='Monthly Sales')
ax1.axvline(monthly['Date'].iloc[split], color=ORANGE, linestyle='--', linewidth=1.5, label='Train/Test Split')
style_ax(ax1, '📈 Monthly Sales Overview')
ax1.set_ylabel('Sales ($)', color=GRAY)
ax1.legend(facecolor=CARD, edgecolor='#2a2d3a', labelcolor=WHITE, fontsize=9)

# Plot 2: ARIMA Predictions vs Actual
ax2 = fig.add_subplot(gs[1, 0])
ax2.plot(test_dates_, test_sales_, color=WHITE, linewidth=2, label='Actual', marker='o', markersize=5)
ax2.plot(test_dates_, arima_preds_, color=ORANGE, linewidth=2, linestyle='--',
         label=f'ARIMA (MAPE={arima_mape:.1f}%)', marker='s', markersize=5)
style_ax(ax2, '🔶 ARIMA Forecast vs Actual')
ax2.set_ylabel('Sales ($)', color=GRAY)
ax2.legend(facecolor=CARD, edgecolor='#2a2d3a', labelcolor=WHITE, fontsize=8)

# Plot 3: LSTM Predictions vs Actual
ax3 = fig.add_subplot(gs[1, 1])
ax3.plot(test_dates_, test_sales_, color=WHITE, linewidth=2, label='Actual', marker='o', markersize=5)
ax3.plot(test_dates_, lstm_preds_, color=GREEN, linewidth=2, linestyle='--',
         label=f'LSTM/MLP (MAPE={lstm_mape:.1f}%)', marker='s', markersize=5)
style_ax(ax3, '🟢 LSTM Forecast vs Actual')
ax3.set_ylabel('Sales ($)', color=GRAY)
ax3.legend(facecolor=CARD, edgecolor='#2a2d3a', labelcolor=WHITE, fontsize=8)

# Plot 4: Metrics Comparison Bar Chart
ax4 = fig.add_subplot(gs[2, 0])
metrics = ['MAPE (%)', 'RMSE (x1000)']
arima_vals = [arima_mape, arima_rmse / 1000]
lstm_vals  = [lstm_mape,  lstm_rmse / 1000]
x = np.arange(len(metrics))
w = 0.3
ax4.bar(x - w/2, arima_vals, w, label='ARIMA', color=ORANGE, alpha=0.85)
ax4.bar(x + w/2, lstm_vals,  w, label='LSTM',  color=GREEN,  alpha=0.85)
ax4.set_xticks(x)
ax4.set_xticklabels(metrics, color=GRAY)
style_ax(ax4, '📊 Model Performance Comparison')
ax4.legend(facecolor=CARD, edgecolor='#2a2d3a', labelcolor=WHITE, fontsize=9)
for bar in ax4.patches:
    ax4.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
             f'{bar.get_height():.1f}', ha='center', va='bottom', color=WHITE, fontsize=8)

# Plot 5: 6-Month Future Forecast
ax5 = fig.add_subplot(gs[2, 1])
ax5.plot(monthly['Date'].iloc[-12:], monthly['Sales'].iloc[-12:], color=WHITE, linewidth=2, label='Historical')
ax5.plot(future_dates, future_arima, color=BLUE, linewidth=2, linestyle='--',
         marker='D', markersize=7, label='6-Month Forecast')
ax5.fill_between(future_dates, future_arima * 0.85, future_arima * 1.15,
                 alpha=0.15, color=BLUE, label='Confidence Band')
style_ax(ax5, '🔮 6-Month Future Sales Forecast')
ax5.set_ylabel('Sales ($)', color=GRAY)
ax5.legend(facecolor=CARD, edgecolor='#2a2d3a', labelcolor=WHITE, fontsize=8)

fig.suptitle('Sales Forecasting System — Superstore Dataset',
             color=WHITE, fontsize=16, fontweight='bold', y=0.98)

plt.savefig('sales_forecasting_results.png', dpi=150, bbox_inches='tight', facecolor=DARK)
print("✅ Chart saved as: sales_forecasting_results.png")

# ─────────────────────────────────────────────
# 8. SAVE RESULTS TO CSV
# ─────────────────────────────────────────────
results = pd.DataFrame({
    'Date': test_dates_,
    'Actual_Sales': test_sales_,
    'ARIMA_Predicted': arima_preds_.round(2),
    'LSTM_Predicted': lstm_preds_.round(2),
    'ARIMA_Error_%': np.abs((test_sales_ - arima_preds_) / test_sales_ * 100).round(2),
    'LSTM_Error_%': np.abs((test_sales_ - lstm_preds_) / test_sales_ * 100).round(2)
})
results.to_csv('forecast_results.csv', index=False)
print("✅ Test results saved as: forecast_results.csv")

future_df = pd.DataFrame({
    'Date': future_dates,
    'Forecasted_Sales': future_arima.round(2)
})
future_df.to_csv('future_forecast_6months.csv', index=False)
print("✅ Future forecast saved as: future_forecast_6months.csv")
print("\n🎉 All done!")