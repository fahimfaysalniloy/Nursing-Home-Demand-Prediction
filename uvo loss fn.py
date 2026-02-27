# -*- coding: utf-8 -*-
"""
Created on Fri Jan 16 13:01:29 2026

@author: ffa189
"""


# -*- coding: utf-8 -*-
"""
Final Research Pipeline: Multi-Model Nursing Hour Prediction
Optimized for Publication Standards (600 DPI, No Titles)
Renamed HGCEN to CNN-LSTM
"""

# =================================================================
# SECTION -1: ENVIRONMENT SETUP (DEPENDENCIES)
# =================================================================


# =================================================================
# SECTION 0: GLOBAL IMPORTS AND SYSTEM SETUP
# =================================================================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import random
import os
import pmdarima as pm
from pathlib import Path
from prophet import Prophet
from xgboost import XGBRegressor
from IPython.display import display
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import mean_absolute_error, mean_squared_error, mean_absolute_percentage_error
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Conv1D, Input, Embedding, Flatten, Concatenate
from tensorflow.keras import backend as K
import tensorflow as tf

# =================================================================
# NEW: CUSTOM OPERATIONAL STAFFING LOSS FUNCTION
# =================================================================
def asymmetric_staffing_loss(y_true, y_pred):
    """
    Custom Loss for Staffing Optimization.
    C_u (Underage Cost): Penalty for understaffing (Actual > Predicted)
    C_o (Overage Cost): Penalty for overstaffing (Predicted > Actual)
    """
    # Standard values for nursing home context: 
    # Understaffing is usually more critical due to safety/regulations.
    C_u = 3.0 
    C_o = 1.0
    
    error = (y_true - y_pred)
    
    # If error > 0: Understaffed (penalize by C_u)
    # If error < 0: Overstaffed (penalize by C_o)
    loss = tf.where(error > 0, C_u * tf.square(error), C_o * tf.square(error))
    
    return tf.reduce_mean(loss)

# --- CONFIGURATION ---
USE_RANDOM_TRAINING = True  # Mode selection
MANUAL_TRAIN_LIST = ["105421", "555745", "365433", "395589", "335182"] 
TEST_BATCH_LIST = ["425095", "335182", "555745","165499","335027"] 

target_count = 30
min_days = 1090
window = 7

# =================================================================
# SECTION 1: DATA LOADING AND PRELIMINARY INSPECTION
# =================================================================
root_path = 'Nursing Hour Prediction(All Data)'
csv_files = list(Path(root_path).glob('**/*.csv'))
df_list = [pd.read_csv(f, encoding='latin1') for f in csv_files]
final_df = pd.concat(df_list, ignore_index=True)

# Global Clean for Provider IDs
final_df['PROVNUM'] = final_df['PROVNUM'].astype(str).str.replace(r'\.0$', '', regex=True)

# =================================================================
# SECTION 2: ROBUST PROVIDER SELECTION
# =================================================================
robust_prov_nums = []
sampled_data_list = []

if USE_RANDOM_TRAINING:
    all_unique_provs = final_df["PROVNUM"].unique().tolist()
    random.seed(42)
    random.shuffle(all_unique_provs)
    for prov in all_unique_provs:
        if len(robust_prov_nums) >= target_count: break
        temp_df = final_df[final_df["PROVNUM"] == prov].copy()
        if len(temp_df) >= min_days:
            temp_df["WorkDate"] = pd.to_datetime(temp_df["WorkDate"], format="%Y%m%d")
            temp_df = temp_df.sort_values("WorkDate")
            sampled_data_list.append(temp_df)
            robust_prov_nums.append(prov)
else:
    for prov in MANUAL_TRAIN_LIST:
        temp_df = final_df[final_df["PROVNUM"] == prov].copy()
        if len(temp_df) >= min_days:
            temp_df["WorkDate"] = pd.to_datetime(temp_df["WorkDate"], format="%Y%m%d")
            temp_df = temp_df.sort_values("WorkDate")
            sampled_data_list.append(temp_df)
            robust_prov_nums.append(prov)

# =================================================================
# SECTION 3 & 4: FEATURE ENGINEERING AND SCALING
# =================================================================
df_clean = pd.concat(sampled_data_list, ignore_index=True)
df_clean['dow_sin'] = np.sin(2 * np.pi * df_clean['WorkDate'].dt.dayofweek / 7)
df_clean['dow_cos'] = np.cos(2 * np.pi * df_clean['WorkDate'].dt.dayofweek / 7)

features = ['Hrs_CNA', 'MDScensus', 'dow_sin', 'dow_cos']
prov_le = LabelEncoder()
df_clean['PROV_ID'] = prov_le.fit_transform(df_clean['PROVNUM'])

scalers = {}
for p in robust_prov_nums:
    p_mask = df_clean["PROVNUM"] == p
    s = StandardScaler()
    df_clean.loc[p_mask, features] = s.fit_transform(df_clean.loc[p_mask, features].astype(float))
    scalers[p] = s

# =================================================================
# SECTION 5: TIME-SERIES WINDOWING
# =================================================================
X_ts, X_prov, y = [], [], []
for p_id in df_clean['PROV_ID'].unique():
    subset = df_clean[df_clean['PROV_ID'] == p_id][features].values
    for i in range(window, len(subset)):
        X_ts.append(subset[i-window:i]); X_prov.append(p_id); y.append(subset[i, 0])

X_ts, X_prov, y = np.array(X_ts), np.array(X_prov), np.array(y)
split_idx = int(0.9 * len(y))

# =================================================================
# SECTION 6 & 7: CNN-LSTM ARCHITECTURE AND TRAINING
# =================================================================
ts_in = layers.Input(shape=(window, len(features)), name='Time_Series_Input')
x = layers.Conv1D(32, kernel_size=3, padding='same', activation='relu')(ts_in)
x = layers.LSTM(64, return_sequences=True)(x)
x = layers.LSTM(32)(x)
prov_in = layers.Input(shape=(1,), name='Provider_ID_Input')
emb = layers.Embedding(input_dim=len(robust_prov_nums), output_dim=8)(prov_in)
merged = layers.Concatenate()([x, layers.Flatten()(emb)])
output = layers.Dense(1)(layers.Dense(64, activation='relu')(merged))

model = keras.Model(inputs=[ts_in, prov_in], outputs=output)
model.summary()
model.compile(optimizer='adam', loss=asymmetric_staffing_loss, metrics=['mae'])
model.fit([X_ts[:split_idx], X_prov[:split_idx]], y[:split_idx], validation_split=0.15, 
          epochs=50, batch_size=32, verbose=0, callbacks=[keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True)])

# =================================================================
# SECTION 8: CNN-LSTM EVALUATION HELPER (FIXED)
# =================================================================
def backtest_cnn_lstm(final_df, model, prov_le, target_prov, window=7):
    chosen_prov = str(target_prov).replace('.0', '')
    p_data = final_df[final_df["PROVNUM"] == chosen_prov].copy()
    p_data["WorkDate"] = pd.to_datetime(p_data["WorkDate"], format="%Y%m%d")
    p_data = p_data.sort_values("WorkDate")
    p_data['dow_sin'] = np.sin(2 * np.pi * p_data['WorkDate'].dt.dayofweek / 7)
    p_data['dow_cos'] = np.cos(2 * np.pi * p_data['WorkDate'].dt.dayofweek / 7)
    
    split_idx = int(0.9 * len(p_data))
    train_df, test_df = p_data.iloc[:split_idx].copy(), p_data.iloc[split_idx:].copy()

    local_scaler = StandardScaler()
    local_scaler.fit(train_df[features])
    full_scaled = local_scaler.transform(p_data[features])

    X_val_ts = np.array([full_scaled[i-window:i] for i in range(split_idx, len(full_scaled))]).astype('float32')
    try: p_id = prov_le.transform([chosen_prov])[0]
    except: p_id = 0
    
    y_pred_scaled = model.predict([X_val_ts, np.full((len(X_val_ts), 1), p_id)], verbose=0)

    def to_hrs(scaled_vals):
        dummy = np.zeros((len(scaled_vals), len(features)))
        dummy[:, 0] = scaled_vals.flatten()
        return local_scaler.inverse_transform(dummy)[:, 0]

    actuals = test_df['Hrs_CNA'].values
    predictions = to_hrs(y_pred_scaled)

    mae = mean_absolute_error(actuals, predictions)
    rmse = np.sqrt(mean_squared_error(actuals, predictions))
    mape = mean_absolute_percentage_error(actuals, predictions) * 100
    
    return mae, rmse, mape, actuals, predictions

# =================================================================
# SECTION 10 & 11: BASELINE HELPERS (FIXED)
# =================================================================
def run_sarima_comparison(final_df, target_prov):
    prov_str = str(target_prov).replace('.0', '')
    p_data = final_df[final_df["PROVNUM"] == prov_str].copy()
    p_data = p_data.sort_values("WorkDate")
    series = p_data['Hrs_CNA'].values
    split_idx = int(0.9 * len(series))
    test_series = series[split_idx:]
    
    sarima_model = pm.auto_arima(series[:split_idx], seasonal=True, m=7, suppress_warnings=True)
    sarima_pred = sarima_model.predict(n_periods=len(test_series))
    
    return mean_absolute_error(test_series, sarima_pred), np.sqrt(mean_squared_error(test_series, sarima_pred)), \
           mean_absolute_percentage_error(test_series, sarima_pred)*100, sarima_pred

def run_ml_baselines(final_df, target_prov, window=7):
    prov_str = str(target_prov).replace('.0', '')
    p_data = final_df[final_df["PROVNUM"] == prov_str].copy()
    p_data['dow_sin'] = np.sin(2 * np.pi * pd.to_datetime(p_data['WorkDate']).dt.dayofweek / 7)
    p_data['dow_cos'] = np.cos(2 * np.pi * pd.to_datetime(p_data['WorkDate']).dt.dayofweek / 7)
    for i in range(1, window + 1): p_data[f'lag_{i}'] = p_data['Hrs_CNA'].shift(i)
    p_data = p_data.dropna()
    split_idx = int(0.9 * len(p_data))
    train, test = p_data.iloc[:split_idx], p_data.iloc[split_idx:]
    
    m_p = Prophet(daily_seasonality=False).fit(train[['WorkDate', 'Hrs_CNA']].rename(columns={'WorkDate': 'ds', 'Hrs_CNA': 'y'}))
    p_preds = m_p.predict(test[['WorkDate']].rename(columns={'WorkDate': 'ds'}))['yhat'].values
    
    xgb_feats = [f'lag_{i}' for i in range(1, window + 1)] + ['MDScensus', 'dow_sin', 'dow_cos']
    m_x = XGBRegressor().fit(train[xgb_feats], train['Hrs_CNA'])
    x_preds = m_x.predict(test[xgb_feats])

    return (mean_absolute_error(test['Hrs_CNA'], p_preds), np.sqrt(mean_squared_error(test['Hrs_CNA'], p_preds)), mean_absolute_percentage_error(test['Hrs_CNA'], p_preds)*100, p_preds), \
           (mean_absolute_error(test['Hrs_CNA'], x_preds), np.sqrt(mean_squared_error(test['Hrs_CNA'], x_preds)), mean_absolute_percentage_error(test['Hrs_CNA'], x_preds)*100, x_preds)

def run_local_lstm(final_df, target_prov, window=7):
    prov_str = str(target_prov).replace('.0', '')
    p_data = final_df[final_df["PROVNUM"] == prov_str].copy()
    split_idx = int(0.9 * len(p_data))
    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(p_data.iloc[:split_idx][['Hrs_CNA', 'MDScensus']])
    test_scaled = scaler.transform(p_data.iloc[split_idx:][['Hrs_CNA', 'MDScensus']])
    full = np.vstack([train_scaled, test_scaled])
    X, y = [], []
    for i in range(window, len(full)): X.append(full[i-window:i]); y.append(full[i, 0])
    X, y = np.array(X), np.array(y)
    
    lm = Sequential([LSTM(50, activation='relu', input_shape=(window, 2)), Dense(1)])
    lm.compile(optimizer='adam', loss='mse')
    lm.fit(X[:split_idx-window], y[:split_idx-window], epochs=20, batch_size=16, verbose=0)
    
    ps = lm.predict(X[split_idx-window:], verbose=0)
    dummy = np.zeros((len(ps), 2)); dummy[:, 0] = ps.flatten()
    final_preds = scaler.inverse_transform(dummy)[:, 0]
    actuals = p_data.iloc[split_idx:]['Hrs_CNA'].values
    
    return mean_absolute_error(actuals, final_preds), np.sqrt(mean_squared_error(actuals, final_preds)), \
           mean_absolute_percentage_error(actuals, final_preds)*100, final_preds

# =================================================================
# SECTION 12: AUTOMATED STRUCTURED LOCAL FILE SAVING (NO EXCEL REQ)
# =================================================================

# INPUT EXPERIMENT NAME HERE
experiment_name = "Rnd 30 tr rnd tst nlf1 wind 7"

# Create the Local Experiment Directory in the current working directory
experiment_root = os.path.join(os.getcwd(), experiment_name)
os.makedirs(experiment_root, exist_ok=True)

print(f"📂 Local Experiment Directory: {experiment_root}")

for current_prov in TEST_BATCH_LIST:
    print(f"\n🚀 Processing Batch: {current_prov}")
    
    # 1. Create a specific sub-folder for the current testing provider locally
    prov_folder = os.path.join(experiment_root, str(current_prov))
    os.makedirs(prov_folder, exist_ok=True)
    
    # 2. Run all models and capture predictions
    h_mae, h_rmse, h_mape, h_actuals, h_preds = backtest_cnn_lstm(final_df, model, prov_le, current_prov)
    s_mae, s_rmse, s_mape, s_preds = run_sarima_comparison(final_df, current_prov)
    (p_mae, p_rmse, p_mape, p_preds), (x_mae, x_rmse, x_mape, x_preds) = run_ml_baselines(final_df, current_prov, window)
    l_mae, l_rmse, l_mape, l_preds = run_local_lstm(final_df, current_prov, window)

    h_len = len(h_actuals)
    model_predictions = {
        "SARIMA": (s_preds[-h_len:], '#3498db', s_mae, s_rmse, s_mape),
        "Prophet": (p_preds[-h_len:], '#9b59b6', p_mae, p_rmse, p_mape),
        "XGBoost": (x_preds[-h_len:], '#27ae60', x_mae, x_rmse, x_mape),
        "LSTM": (l_preds[-h_len:], '#f1c40f', l_mae, l_rmse, l_mape),
        "CNN-LSTM": (h_preds, '#e74c3c', h_mae, h_rmse, h_mape)
    }

    # 3. Save INDIVIDUAL plots in the local provider folder
    for name, (preds, color, m_mae, m_rmse, m_mape) in model_predictions.items():
        plt.figure(figsize=(10, 6), dpi=600)
        plt.plot(h_actuals, color='#2c3e50', label='Actual Ground Truth', linewidth=2)
        plt.plot(preds, color=color, label=f'{name} Prediction', linewidth=2, marker='s', markersize=4, markevery=10)
        
        # Metrics box on individual plot
        stats_text = f'MAE: {m_mae:.2f}\nRMSE: {m_rmse:.2f}\nMAPE: {m_mape:.2f}%'
        plt.gca().text(0.02, 0.95, stats_text, transform=plt.gca().transAxes, verticalalignment='top', 
                       bbox=dict(boxstyle='round,pad=0.5', facecolor='white', alpha=0.9, edgecolor='#dcdde1'))
        
        plt.xlabel("Days", fontweight='bold'); plt.ylabel("CNA Hours", fontweight='bold'); plt.legend(); plt.grid(True, alpha=0.3)
        
        # Save locally
        plt.savefig(os.path.join(prov_folder, f"{current_prov}_{name}_individual.png"), bbox_inches='tight')
        plt.show()

    # 4. Save MASTER OVERLAP plot in the local provider folder
    plt.figure(figsize=(14, 8), dpi=600)
    plt.plot(h_actuals, color='#2c3e50', label='Actual Ground Truth', linewidth=3, zorder=5)
    for name, (preds, color, _, _, _) in model_predictions.items():
        ls = '-' if "LSTM" in name else '--'
        plt.plot(preds, color=color, label=name, linestyle=ls, linewidth=2)
    
    plt.xlabel("Days", fontweight='bold'); plt.ylabel("CNA Hours", fontweight='bold'); plt.legend(ncol=2); plt.grid(True, alpha=0.3)
    
    # Save locally
    plt.savefig(os.path.join(prov_folder, f"{current_prov}_master_overlap.png"), bbox_inches='tight')
    plt.show()

    # 5. Save METRICS as CSV file (Modified to bypass openpyxl dependency)
    res = pd.DataFrame({
        "Model": ["SARIMA", "Prophet", "XGBoost", "LSTM", "CNN-LSTM"],
        "MAE": [s_mae, p_mae, x_mae, l_mae, h_mae],
        "RMSE": [s_rmse, p_rmse, x_rmse, l_rmse, h_rmse],
        "MAPE (%)": [f"{s_mape:.2f}%", f"{p_mape:.2f}%", f"{x_mape:.2f}%", f"{l_mape:.2f}%", f"{h_mape:.2f}%"]
    })
    
    # Changed extension to .csv and used .to_csv()
    csv_path = os.path.join(prov_folder, f"{current_prov}_metrics.csv")
    res.to_csv(csv_path, index=False)
    
    print(f"✅ Data for {current_prov} saved locally to: {prov_folder}")
    display(res)

print(f"\n🏆 Batch Processing Complete. All results are saved in: {experiment_root}")




