import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import GradientBoostingRegressor, GradientBoostingClassifier
from sklearn.metrics import r2_score, mean_absolute_error, accuracy_score

st.set_page_config(
    page_title="EV Thermal Runaway Early Warning System",
    page_icon="🔋",
    layout="wide"
)

st.title("🔋 Sistem Peringatan Dini Thermal Runaway Pengisian Baterai EV")
st.markdown(
    "**Pemodelan Hybrid *First Principle* Termo-Elektrik & *Gradient Boosting*** | "
    "**Penyusun:** Farid Azhar (NPM: 2506564121) — S2 Manajemen Keselamatan Proses, Universitas Indonesia"
)

URL_CSV = "https://raw.githubusercontent.com/elzebrejv87/tugas-ADKP-EV-Battery-Charging/refs/heads/main/EV_Battery_Charging_TR_Dataset_with_Notes.csv"

def add_first_principle_features(data: pd.DataFrame) -> pd.DataFrame:
    df_feat = data.copy()
    df_feat['Joule_Heating_W'] = (df_feat['ChargeCurrent_A'] ** 2) * (df_feat['InternalResistance_mOhm'] / 1000.0)
    df_feat['DeltaT_Ambient_C'] = df_feat['MaxTemp_C'] - df_feat['AmbientTemp_C']
    df_feat['Cell_Temp_Spread_C'] = df_feat['MaxTemp_C'] - df_feat['MinTemp_C']
    df_feat['Voltage_Error_V'] = np.abs(df_feat['PackVoltage_V'] - df_feat['DemandVoltage_V'])
    df_feat['Current_Error_A'] = np.abs(df_feat['ChargeCurrent_A'] - df_feat['DemandCurrent_A'])
    df_feat['Thermal_Pressure_Index'] = (df_feat['MaxTemp_C'] / 60.0) * (df_feat['Pressure_kPa'] / 101.325)
    df_feat['Moisture_Int'] = df_feat['MoistureDetected'].astype(int)
    return df_feat

@st.cache_data
def load_data():
    raw_df = pd.read_csv(URL_CSV)
    return add_first_principle_features(raw_df)

@st.cache_resource
def train_models(df_processed: pd.DataFrame):
    drop_cols = ['Timestamp', 'ChargerID', 'CellID', 'TR_Probability', 'EventFlag', 'Notes']
    X = df_processed.drop(columns=drop_cols)
    y_reg = df_processed['TR_Probability']
    y_clf = df_processed['EventFlag']

    cat_cols = ['ChargingStage', 'BMS_Status']
    num_cols = [c for c in X.columns if c not in cat_cols]

    preprocessor = ColumnTransformer([
        ('num', StandardScaler(), num_cols),
        ('cat', OneHotEncoder(drop='first', sparse_output=False), cat_cols)
    ])

    X_train, X_test, y_train_r, y_test_r, y_train_c, y_test_c = train_test_split(
        X, y_reg, y_clf, test_size=0.20, random_state=42, stratify=y_clf
    )

    reg_pipe = Pipeline([
        ('prep', preprocessor),
        ('model', GradientBoostingRegressor(n_estimators=200, random_state=42))
    ])
    reg_pipe.fit(X_train, y_train_r)
    pred_r = reg_pipe.predict(X_test)

    clf_pipe = Pipeline([
        ('prep', preprocessor),
        ('model', GradientBoostingClassifier(n_estimators=200, random_state=42))
    ])
    clf_pipe.fit(X_train, y_train_c)
    pred_c = clf_pipe.predict(X_test)

    metrics = {
        'r2': r2_score(y_test_r, pred_r),
        'mae': mean_absolute_error(y_test_r, pred_r),
        'acc': accuracy_score(y_test_c, pred_c)
    }
    return reg_pipe, clf_pipe, metrics, X.columns.tolist()

df = load_data()
reg_model, clf_model, metrics, feature_cols = train_models(df)

# --- METRIK RINGKASAN MODEL ---
col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Sampel Data", f"{len(df)} baris")
col2.metric("Test R² (TR Probability)", f"{metrics['r2']:.4f}")
col3.metric("Test MAE", f"{metrics['mae']:.4f}")
col4.metric("Akurasi Klasifikasi Bahaya", f"{metrics['acc']*100:.1f}%")

st.divider()

# --- TAB NAVIGASI ---
tab1, tab2 = st.tabs(["🎛️ Simulator Prediksi What-If (Real-Time)", "📊 Eksplorasi Dataset & Zona Bahaya"])

with tab1:
    st.subheader("Simulasi Parameter Operasi Pengisian EV")
    st.write("Geser parameter sensor di bawah ini untuk memprediksi probabilitas *thermal runaway* dan rekomendasi proteksi BMS secara langsung.")

    c1, c2, c3 = st.columns(3)
    with c1:
        max_temp = st.slider("Suhu Maksimum Sel — MaxTemp (°C)", 25.0, 85.0, 58.0, 0.5)
        min_temp = st.slider("Suhu Minimum Sel — MinTemp (°C)", 20.0, float(max_temp), min(54.0, float(max_temp)), 0.5)
        ambient_temp = st.slider("Suhu Lingkungan (°C)", 20.0, 40.0, 27.0, 0.5)
        soc = st.slider("State of Charge — SOC (%)", 0.0, 100.0, 75.0, 1.0)
        soh = st.slider("State of Health — SOH (%)", 75.0, 100.0, 90.0, 0.5)

    with c2:
        charge_current = st.slider("Arus Pengisian — ChargeCurrent (A)", 0.0, 125.0, 75.0, 1.0)
        demand_current = st.number_input("Demand Current (A)", 0.0, 130.0, float(charge_current), 1.0)
        pack_voltage = st.slider("Tegangan Pack — PackVoltage (V)", 295.0, 405.0, 350.0, 1.0)
        demand_voltage = st.number_input("Demand Voltage (V)", 295.0, 405.0, float(pack_voltage), 1.0)
        cell_voltage = st.slider("Tegangan Sel — CellVoltage (V)", 3.50, 4.25, 3.95, 0.01)

    with c3:
        internal_res = st.slider("Resistansi Internal — R_int (mΩ)", 1.0, 16.0, 8.5, 0.1)
        pressure = st.slider("Tekanan Internal Sel — Pressure (kPa)", 90.0, 125.0, 108.0, 0.5)
        vibration = st.slider("Getaran Mekanis — Vibration (mg)", 0.0, 50.0, 20.0, 0.5)
        charging_stage = st.selectbox("Tahap Pengisian (ChargingStage)", df['ChargingStage'].unique())
        bms_status = st.selectbox("Status Awal BMS (BMS_Status)", ['OK', 'Warning', 'Critical'])
        moisture = st.checkbox("Terdeteksi Kelembapan (MoistureDetected)", value=False)

    avg_temp = (max_temp + min_temp) / 2.0
    charge_power = (pack_voltage * charge_current) / 1000.0

    input_raw = pd.DataFrame([{
        'ChargingStage': charging_stage,
        'PackVoltage_V': pack_voltage,
        'CellVoltage_V': cell_voltage,
        'DemandVoltage_V': demand_voltage,
        'ChargeCurrent_A': charge_current,
        'DemandCurrent_A': demand_current,
        'SOC_%': soc,
        'MaxTemp_C': max_temp,
        'MinTemp_C': min_temp,
        'AvgTemp_C': avg_temp,
        'AmbientTemp_C': ambient_temp,
        'InternalResistance_mOhm': internal_res,
        'StateOfHealth_%': soh,
        'VibrationLevel_mg': vibration,
        'MoistureDetected': moisture,
        'BMS_Status': bms_status,
        'ChargePower_kW': charge_power,
        'Pressure_kPa': pressure
    }])

    input_feat = add_first_principle_features(input_raw)[feature_cols]
    pred_prob = float(np.clip(reg_model.predict(input_feat)[0], 0.0, 1.0))
    pred_flag = clf_model.predict(input_feat)[0]

    st.markdown("### Hasil Prediksi & Parameter *First Principle*")
    r1, r2, r3, r4 = st.columns(4)
    r1.metric("Probabilitas Thermal Runaway", f"{pred_prob*100:.1f}%")
    r2.metric("Status Peringatan (EventFlag)", pred_flag)
    r3.metric("Panas Joule (I²·R_int)", f"{input_feat['Joule_Heating_W'].iloc[0]:.2f} W")
    r4.metric("Gradien Termal (ΔT_amb)", f"{input_feat['DeltaT_Ambient_C'].iloc[0]:.1f} °C")

    rekomendasi = {
        'Watch': "✅ **OPERASI NORMAL (Watch):** Parameter dalam batas aman. Lanjutkan pemantauan telemetri BMS rutin.",
        'Warning': "⚠️ **PERINGATAN DINI (Warning):** Terdeteksi peningkatan suhu/SOC. Aktifkan pendinginan cairan maksimum dan turunkan arus pengisian (*current derating*).",
        'Alarm': "🚨 **ALARM PROTEKSI (Alarm):** Stres termal-barometrik tinggi! Batasi daya pengisian secara ketat dan siapkan isolasi modul baterai.",
        'Runaway': "🔥 **BAHAYA KRITIS THERMAL RUNAWAY (Runaway):** Segera buka kontaktor utama (*emergency trip*), putus suplai daya, dan aktifkan sistem pemadam kebakaran!"
    }
    if pred_flag == 'Runaway':
        st.error(rekomendasi[pred_flag])
    elif pred_flag in ['Alarm', 'Warning']:
        st.warning(rekomendasi[pred_flag])
    else:
        st.success(rekomendasi[pred_flag])

with tab2:
    st.subheader("Distribusi Zona Risiko & Data Telemetri")
    filter_flag = st.multiselect(
        "Filter Tingkat Bahaya (EventFlag):",
        options=['Watch', 'Warning', 'Alarm', 'Runaway'],
        default=['Watch', 'Warning', 'Alarm', 'Runaway']
    )
    df_filtered = df[df['EventFlag'].isin(filter_flag)]

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    palette_flags = {'Watch': '#2ca02c', 'Warning': '#ffbf00', 'Alarm': '#ff7f0e', 'Runaway': '#d62728'}

    for flag in ['Watch', 'Warning', 'Alarm', 'Runaway']:
        if flag in filter_flag:
            sub = df_filtered[df_filtered['EventFlag'] == flag]
            axes[0].scatter(sub['MaxTemp_C'], sub['SOC_%'], label=flag, color=palette_flags[flag], alpha=0.8, s=40)
    axes[0].axvline(60, color='red', linestyle='--', label='Batas Kritis 60 °C')
    axes[0].set_title("Peta Zona Bahaya: MaxTemp (°C) vs SOC (%)")
    axes[0].set_xlabel("Suhu Maksimum Sel (°C)")
    axes[0].set_ylabel("SOC (%)")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    sns.boxplot(data=df_filtered, x='EventFlag', y='Joule_Heating_W',
                order=[f for f in ['Watch', 'Warning', 'Alarm', 'Runaway'] if f in filter_flag],
                palette=palette_flags, ax=axes[1])
    axes[1].set_title("Pembangkitan Panas Internal (P_Joule = I²·R_int)")
    axes[1].set_xlabel("Kelas Tingkat Bahaya")
    axes[1].set_ylabel("Panas Joule (Watt)")
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    st.pyplot(fig)
    st.dataframe(df_filtered.head(20), use_container_width=True)
