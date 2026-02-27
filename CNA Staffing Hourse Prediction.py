import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
import random
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.utils import shuffle
from sklearn.metrics import mean_squared_error, mean_absolute_percentage_error, mean_absolute_error

# Model Imports
from statsmodels.tsa.statespace.sarimax import SARIMAX
from xgboost import XGBRegressor
from prophet import Prophet
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv1D, LSTM, Dense, Dropout, MaxPooling1D
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

# --- 1. CONFIGURATION ---
root_path = 'Nursing Hour Prediction(All Data)'
window_size = 30
prediction_days = 1 

# Load Data
csv_files = list(Path(root_path).glob('**/*.csv'))
df_list = [pd.read_csv(f, encoding='latin1') for f in csv_files]
final_df = pd.concat(df_list, ignore_index=True)

# FIXED: Perform string cleaning ONCE globally to save memory
print("Cleaning Provider IDs...")
final_df["PROVNUM"] = (
    final_df["PROVNUM"]
    .astype(str)
    .str.replace(r'\.0$', '', regex=True)
)

final_df = final_df[['PROVNUM', 'WorkDate', 'Hrs_CNA', 'MDScensus']].copy()

#INPUT HERE ---------------------------------------------------------
training_providers = [
    "415012"
]
testing_providers = [
    "415012","415039","415129","415062","415033","415078","415071","425088","425095","425391"
]
#INPUT ENDS----------------------------------------------------------

def check_data_availability(df, prov_list, min_days=1090):
    for prov in prov_list:
        count = len(df[df["PROVNUM"].astype(str).str.replace(r'\.0$', '', regex=True) == str(prov)])
        if count < min_days:
            print(f"❌ NOTIFICATION: Provider {prov} only has {count} days. Minimum {min_days} required. Stopping.")
            return False
    return True

def calculate_metrics(actual, pred):
    mae = mean_absolute_error(actual, pred)
    rmse = np.sqrt(mean_squared_error(actual, pred))
    mape = mean_absolute_percentage_error(actual, pred) * 100
    return mae, rmse, mape

# =================================================================
# PHASE 1: TRAINING STAGE
# =================================================================
if check_data_availability(final_df, training_providers):
    X_train_list, y_train_list = [], []
    train_scalers = {}

    for prov in training_providers:
        p_data = final_df[final_df["PROVNUM"].astype(str).str.replace(r'\.0$', '', regex=True) == str(prov)].copy()
        p_data["WorkDate"] = pd.to_datetime(p_data["WorkDate"], format="%Y%m%d")
        p_data = p_data.sort_values("WorkDate")
        
        split_idx = int(0.9 * len(p_data))
        train_df = p_data.iloc[:split_idx]
        
        scaler = StandardScaler()
        train_values = scaler.fit_transform(train_df[['Hrs_CNA', 'MDScensus']])
        train_scalers[prov] = scaler
        
        for i in range(window_size, len(train_values) - prediction_days + 1):
            X_train_list.append(train_values[i-window_size:i])
            y_train_list.append(train_values[i + prediction_days - 1, 0])

    X_train, y_train = np.array(X_train_list), np.array(y_train_list)
    X_train_shuff, y_train_shuff = shuffle(X_train, y_train, random_state=42)

    print("🚀 Training Deep Learning & Machine Learning Models...")

    cnn_lstm = Sequential([
        Conv1D(filters=64, kernel_size=3, activation='relu', input_shape=(window_size, 2)),
        MaxPooling1D(pool_size=2),
        Dropout(0.2),
        LSTM(64, activation='tanh', return_sequences=False),
        Dropout(0.2),
        Dense(32, activation='relu'),
        Dense(prediction_days)
    ])
    cnn_lstm.compile(optimizer='adam', loss='mse')
    
    lr_reducer = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=0.00001, verbose=0)
    early_stop = EarlyStopping(monitor='val_loss', patience=7, restore_best_weights=True)

    history = cnn_lstm.fit(
        X_train_shuff, y_train_shuff, 
        epochs=50, batch_size=32, validation_split=0.15, 
        callbacks=[early_stop, lr_reducer], verbose=1
    )

    # Loss curve plot (Internal validation)
    plt.figure(figsize=(8, 5))
    plt.plot(history.history['loss'], label='Train Loss', color='blue')
    plt.plot(history.history['val_loss'], label='Val Loss', color='red')
    plt.xlabel('Epochs')
    plt.ylabel('MSE Loss')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.show()

    vanilla_lstm = Sequential([
        LSTM(64, activation='tanh', input_shape=(window_size, 2)),
        Dropout(0.2),
        Dense(1)
    ])
    vanilla_lstm.compile(optimizer='adam', loss='mse')
    vanilla_lstm.fit(X_train_shuff, y_train_shuff, epochs=20, batch_size=32, verbose=0)

    xgb_model = XGBRegressor(n_estimators=100)
    xgb_model.fit(X_train.reshape(X_train.shape[0], -1), y_train)

# =================================================================
# PHASE 2: TESTING STAGE
# =================================================================
if check_data_availability(final_df, testing_providers):
    for test_prov in testing_providers:
        # Create folder for plots
        prov_folder = str(test_prov)
        if not os.path.exists(prov_folder):
            os.makedirs(prov_folder)

        print(f"\n{'='*30}\nTESTING PHASE: PROVIDER {test_prov}\n{'='*30}")
        
        p_data = final_df[final_df["PROVNUM"].astype(str).str.replace(r'\.0$', '', regex=True) == str(test_prov)].copy()
        p_data["WorkDate"] = pd.to_datetime(p_data["WorkDate"], format="%Y%m%d")
        p_data = p_data.sort_values("WorkDate")
        split_idx = int(0.9 * len(p_data))
        
        test_data_all = p_data.iloc[split_idx - window_size:].copy()
        scaler = train_scalers.get(test_prov, list(train_scalers.values())[0])
        test_values = scaler.transform(test_data_all[['Hrs_CNA', 'MDScensus']])
        
        X_test = np.array([test_values[i-window_size:i] for i in range(window_size, len(test_values))])
        y_actual = p_data.iloc[split_idx:]['Hrs_CNA'].values
        
        preds_data = {}

        def inv_scale(p):
            dummy = np.zeros((len(p), 2))
            dummy[:, 0] = p.flatten()
            return scaler.inverse_transform(dummy)[:, 0]

        preds_data['CNN-LSTM'] = inv_scale(cnn_lstm.predict(X_test, verbose=0))
        preds_data['Vanilla LSTM'] = inv_scale(vanilla_lstm.predict(X_test, verbose=0))
        preds_data['XGBoost'] = inv_scale(xgb_model.predict(X_test.reshape(X_test.shape[0], -1)))

        df_proph = p_data.iloc[:split_idx][['WorkDate', 'Hrs_CNA']].rename(columns={'WorkDate':'ds', 'Hrs_CNA':'y'})
        m_prophet = Prophet(daily_seasonality=True).fit(df_proph)
        preds_data['Prophet'] = m_prophet.predict(m_prophet.make_future_dataframe(periods=len(y_actual)))['yhat'].iloc[-len(y_actual):].values

        history_series = p_data.iloc[:split_idx]['Hrs_CNA'].values
        preds_data['SARIMA'] = SARIMAX(history_series, order=(1,1,1), seasonal_order=(0,1,1,7)).fit(disp=False).forecast(steps=len(y_actual))

        # --- INDIVIDUAL PLOTS ---
        metrics_log = []
        colors = ['#d62728', '#1f77b4', '#2ca02c', '#ff7f0e', '#9467bd'] # Publication Palette
        
        

        for (name, pred_val), color in zip(preds_data.items(), colors):
            mae, rmse, mape = calculate_metrics(y_actual, pred_val)
            metrics_log.append({"Model": name, "MAE": mae, "RMSE": rmse, "MAPE": mape})
            
            plt.figure(figsize=(12, 6), dpi=300)
            plt.plot(y_actual, label='Actual', color='black', linewidth=1.5, alpha=0.7)
            plt.plot(pred_val, label=f'Predicted ({name})', color=color, marker='s', 
                     markersize=4, markevery=10, linestyle='--', linewidth=1.5)
            
            # Text box for metrics
            metric_text = f'MAE: {mae:.2f}\nRMSE: {rmse:.2f}\nMAPE: {mape:.2f}%'
            plt.gca().text(0.02, 0.95, metric_text, transform=plt.gca().transAxes, fontsize=12,
                           verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
            
            plt.xlabel('Days', fontsize=12, fontweight='bold')
            plt.ylabel('CNA_Hours', fontsize=12, fontweight='bold')
            plt.legend(loc='upper right', fontsize=10)
            plt.grid(True, linestyle=':', alpha=0.6)
            plt.tight_layout()
            plt.savefig(os.path.join(prov_folder, f"{name}.png"))
            plt.show()

        # --- MASTER OVERLAP PLOT ---
        plt.figure(figsize=(15, 8), dpi=300)
        plt.plot(y_actual, label='Actual (Ground Truth)', color='black', linewidth=2.5, alpha=0.6)
        for (name, pred_val), color in zip(preds_data.items(), colors):
            plt.plot(pred_val, label=name, color=color, linestyle='--', 
                     marker='s', markersize=3, markevery=15, alpha=0.9)
        
        plt.xlabel('Days', fontsize=14, fontweight='bold')
        plt.ylabel('CNA_Hours', fontsize=14, fontweight='bold')
        plt.legend(loc='upper right', fontsize=12, frameon=True)
        plt.grid(True, linestyle='--', alpha=0.5)
        plt.tight_layout()
        plt.savefig(os.path.join(prov_folder, "Master Overlap Comparison.png"))
        plt.show()
        
        # --- CNN_LSTM, XGBoost, and Actual Overlap Plot ---
        plt.figure(figsize=(15, 8), dpi=600) # Higher DPI for extra clarity
        
        # 1. Plot Ground Truth
        plt.plot(y_actual, label='Actual (Ground Truth)', color='black', linewidth=2.5, alpha=0.6)
        
        # 2. Extract and Plot specific models from preds_data
        # CNN-LSTM (Red)
        if 'CNN-LSTM' in preds_data:
            plt.plot(preds_data['CNN-LSTM'], label='CNN-LSTM', color='#d62728', 
                     linestyle='-', marker='s', markersize=4, markevery=12, alpha=0.9)
        
        # XGBoost (Green)
        if 'XGBoost' in preds_data:
            plt.plot(preds_data['XGBoost'], label='XGBoost', color='#2ca02c', 
                     linestyle='-', marker='s', markersize=4, markevery=12, alpha=0.9)

        # Aesthetics and Axis Labels
        plt.xlabel('Days', fontsize=14, fontweight='bold')
        plt.ylabel('CNA_Hours', fontsize=14, fontweight='bold')
        plt.legend(loc='upper right', fontsize=12, frameon=True)
        plt.grid(True, linestyle='--', alpha=0.5)
        plt.tight_layout()
        
        # Save without title as requested
        plt.savefig(os.path.join(prov_folder, "CNN_LSTM_XGBoost_Comparison.png"), dpi=600)
        plt.show()

        # --- Final Performance Metrics & Saving ---
        results_df = pd.DataFrame(metrics_log).sort_values(by="MAE")
        output_dir = "Metrices Calculation"
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
        
        file_path = os.path.join(output_dir, f"{test_prov}.csv")
        results_df.to_csv(file_path, index=False)
        
        print(f"\n✅ Metrics for {test_prov} saved to: {file_path}")
        from IPython.display import display
        display(results_df)  