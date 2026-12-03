import os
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
from sklearn.metrics import r2_score, mean_absolute_error, accuracy_score, confusion_matrix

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

LOCAL_CSV = "EV_Battery_Charging_TR_Dataset_with_Notes.csv"
RAW_URLS = [
    "https://raw.githubusercontent.com/elzebrejv87/Farid-Azhar-2506564121_UAS-ADKP-Safety-Process/main/EV_Battery_Charging_TR_Dataset_with_Notes.csv",
    "https://raw.githubusercontent.com/elzebrejv87/Farid-Azhar-2506564121_UAS-ADKP-Safety-Process/main/EV_Battery_Charging_TR_Dataset_with_Notes.csv",
]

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
    if os.path.exists(LOCAL_CSV):
        raw_df = pd.read_csv(LOCAL_CSV)
        return add_first_principle_features(raw_df)

    last_err = None
    for url in RAW_URLS:
        try:
            raw_df = pd.read_csv(url)
            return add_first_principle_features(raw_df)
        except Exception as exc:
            last_err = exc
    raise RuntimeError(f"Gagal memuat dataset CSV. Pastikan '{LOCAL_CSV}' ada di repository. Detail: {last_err}")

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

    ohe_names = list(reg_pipe.named_steps['prep'].named_transformers_['cat'].get_feature_names_out(cat_cols))
    all_feature_names = num_cols + ohe_names
    importances = pd.Series(reg_pipe.named_steps['model'].feature_importances_, index=all_feature_names).sort_values(ascending=False)

    eval_data = {
        'r2': r2_score(y_test_r, pred_r),
        'mae': mean_absolute_error(y_test_r, pred_r),
        'acc': accuracy_score(y_test_c, pred_c),
        'y_test_r': y_test_r,
        'y_pred_r': pred_r,
        'y_test_c': y_test_c,
        'y_pred_c': pred_c,
        'importances': importances
    }
    return reg_pipe, clf_pipe, eval_data, X.columns.tolist()

df = load_data()
reg_model, clf_model, eval_data, feature_cols = train_models(df)

# --- METRIK RINGKASAN MODEL ---
col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Sampel Data", f"{len(df)} baris")
col2.metric("Test R² (TR Probability)", f"{eval_data['r2']:.4f}")
col3.metric("Test MAE", f"{eval_data['mae']:.4f}")
col4.metric("Akurasi Klasifikasi Bahaya", f"{eval_data['acc']*100:.1f}%")

st.divider()

# --- 3 TAB NAVIGASI LENGKAP DENGAN GRAFIK ---
tab1, tab2, tab3 = st.tabs([
    "🎛️ Simulator Prediksi What-If (Real-Time)",
    "📊 Eksplorasi & Zona Bahaya",
    "📈 Evaluasi Model & Feature Importance"
])

order_flags = ['Watch', 'Warning', 'Alarm', 'Runaway']
palette_flags = {'Watch': '#2ca02c', 'Warning': '#ffbf00', 'Alarm': '#ff7f0e', 'Runaway': '#d62728'}

with tab1:
    st.subheader("Simulasi Parameter Operasi Pengisian EV")
    st.write("Geser parameter sensor di bawah ini untuk memprediksi probabilitas *thermal runaway* dan melihat posisi titik operasi pada peta bahaya secara langsung.")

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

    # Grafik Posisi Simulasi Real-Time di Atas Peta Risiko
    fig_sim, ax_sim = plt.subplots(1, 2, figsize=(13, 4.3))
    for flag in order_flags:
        sub = df[df['EventFlag'] == flag]
        ax_sim[0].scatter(sub['MaxTemp_C'], sub['SOC_%'], label=flag, color=palette_flags[flag], alpha=0.35, s=28)
    ax_sim[0].scatter([max_temp], [soc], color='black', marker='*', s=280, zorder=10, label='Titik Simulasi Anda')
    ax_sim[0].axvline(60, color='red', linestyle='--', linewidth=1.1, label='Ambang Termal 60 °C')
    ax_sim[0].set_title("Posisi Titik Simulasi pada Peta Bahaya (MaxTemp vs SOC)", fontweight='bold')
    ax_sim[0].set_xlabel("Suhu Maksimum Sel (°C)")
    ax_sim[0].set_ylabel("SOC (%)")
    ax_sim[0].legend(loc='lower right', fontsize=8, ncol=2)
    ax_sim[0].grid(True, alpha=0.3)

    # Gauge Bar Probabilitas Thermal Runaway
    bar_color = palette_flags.get(pred_flag, '#1f77b4')
    ax_sim[1].barh(['TR Probability'], [pred_prob * 100], color=bar_color, edgecolor='black', height=0.45)
    ax_sim[1].axvline(40, color='#ffbf00', linestyle='--', linewidth=1.3, label='Warning (40%)')
    ax_sim[1].axvline(70, color='#ff7f0e', linestyle='--', linewidth=1.3, label='Alarm (70%)')
    ax_sim[1].axvline(90, color='#d62728', linestyle='--', linewidth=1.3, label='Runaway (90%)')
    ax_sim[1].set_xlim(0, 105)
    ax_sim[1].text(min(pred_prob * 100 + 2, 92), 0, f"{pred_prob*100:.1f}% ({pred_flag})", va='center', fontweight='bold', fontsize=11)
    ax_sim[1].set_title("Indikator Ambang Probabilitas Thermal Runaway (%)", fontweight='bold')
    ax_sim[1].set_xlabel("Probabilitas (%)")
    ax_sim[1].legend(loc='lower right', fontsize=8.5)
    ax_sim[1].grid(True, alpha=0.3)

    plt.tight_layout()
    st.pyplot(fig_sim)

with tab2:
    st.subheader("Distribusi Zona Risiko & Rezim Thermal Runaway")
    filter_flag = st.multiselect(
        "Filter Tingkat Bahaya (EventFlag):",
        options=order_flags,
        default=order_flags
    )
    df_filtered = df[df['EventFlag'].isin(filter_flag)]

    fig_exp, axes_exp = plt.subplots(2, 2, figsize=(13, 9))

    counts = df_filtered['EventFlag'].value_counts().reindex([f for f in order_flags if f in filter_flag])
    axes_exp[0, 0].bar(counts.index, counts.values, color=[palette_flags[k] for k in counts.index], edgecolor='black')
    axes_exp[0, 0].set_title("A. Distribusi Kelas Tingkat Bahaya (EventFlag)", fontweight='bold')
    axes_exp[0, 0].set_ylabel("Jumlah Sampel")
    axes_exp[0, 0].grid(True, alpha=0.3)

    for flag in order_flags:
        if flag in filter_flag:
            sub = df_filtered[df_filtered['EventFlag'] == flag]
            axes_exp[0, 1].scatter(sub['MaxTemp_C'], sub['SOC_%'], label=flag, color=palette_flags[flag], alpha=0.8, s=38)
    axes_exp[0, 1].axvline(60, color='red', linestyle='--', label='Batas Kritis 60 °C')
    axes_exp[0, 1].set_title("B. Peta Zona Bahaya: MaxTemp (°C) vs SOC (%)", fontweight='bold')
    axes_exp[0, 1].set_xlabel("Suhu Maksimum Sel (°C)")
    axes_exp[0, 1].set_ylabel("SOC (%)")
    axes_exp[0, 1].legend(fontsize=8.5)
    axes_exp[0, 1].grid(True, alpha=0.3)

    sns.regplot(
        data=df_filtered, x='MaxTemp_C', y='TR_Probability',
        scatter_kws={'alpha': 0.45, 'color': '#1f77b4', 's': 28},
        line_kws={'color': '#d62728', 'linewidth': 2}, ax=axes_exp[1, 0]
    )
    axes_exp[1, 0].axhline(0.90, color='#d62728', linestyle=':', label='Runaway (0,90)')
    axes_exp[1, 0].axhline(0.70, color='#ff7f0e', linestyle=':', label='Alarm (0,70)')
    axes_exp[1, 0].set_title("C. Regresi MaxTemp (°C) vs TR_Probability", fontweight='bold')
    axes_exp[1, 0].set_xlabel("Suhu Maksimum Sel (°C)")
    axes_exp[1, 0].set_ylabel("TR_Probability")
    axes_exp[1, 0].legend(fontsize=8.5)
    axes_exp[1, 0].grid(True, alpha=0.3)

    sns.boxplot(
        data=df_filtered, x='EventFlag', y='Joule_Heating_W',
        order=[f for f in order_flags if f in filter_flag],
        palette=palette_flags, ax=axes_exp[1, 1]
    )
    axes_exp[1, 1].set_title("D. Pembangkitan Panas Joule (I²·R_int) per Kelas", fontweight='bold')
    axes_exp[1, 1].set_xlabel("Kelas Tingkat Bahaya")
    axes_exp[1, 1].set_ylabel("Panas Joule (Watt)")
    axes_exp[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()
    st.pyplot(fig_exp)
    st.dataframe(df_filtered.head(20), use_container_width=True)

with tab3:
    st.subheader("Evaluasi Kinerja Model Hybrid First Principle + Gradient Boosting")
    fig_eval, axes_eval = plt.subplots(1, 3, figsize=(15, 4.8))

    # 1. Actual vs Predicted
    axes_eval[0].scatter(eval_data['y_test_r'], eval_data['y_pred_r'], color='#1f77b4', alpha=0.75, edgecolor='black', linewidth=0.4)
    axes_eval[0].plot([0.2, 1.02], [0.2, 1.02], 'r--', linewidth=1.5, label='Ideal (y = x)')
    axes_eval[0].set_title(f"1. Aktual vs Prediksi TR_Probability\n(R² = {eval_data['r2']:.4f} | MAE = {eval_data['mae']:.4f})", fontweight='bold', fontsize=10)
    axes_eval[0].set_xlabel("TR_Probability Aktual")
    axes_eval[0].set_ylabel("TR_Probability Prediksi")
    axes_eval[0].legend()
    axes_eval[0].grid(True, alpha=0.3)

    # 2. Top 10 Feature Importance
    top10 = eval_data['importances'].head(10)[::-1]
    colors_imp = ['#d62728' if ('DeltaT' in f or 'Joule' in f or 'Thermal' in f or 'Moisture_Int' in f) else '#1f77b4' for f in top10.index]
    axes_eval[1].barh(top10.index, top10.values * 100, color=colors_imp, edgecolor='black', linewidth=0.5)
    axes_eval[1].set_title("2. Top 10 Feature Importance (%)\n(Merah = Fitur First Principle)", fontweight='bold', fontsize=10)
    axes_eval[1].set_xlabel("Kontribusi (%)")
    axes_eval[1].grid(True, alpha=0.3)

    # 3. Confusion Matrix
    cm = confusion_matrix(eval_data['y_test_c'], eval_data['y_pred_c'], labels=order_flags)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=order_flags, yticklabels=order_flags, cbar=False, ax=axes_eval[2])
    axes_eval[2].set_title(f"3. Confusion Matrix Klasifikasi\n(Akurasi Uji = {eval_data['acc']*100:.1f}%)", fontweight='bold', fontsize=10)
    axes_eval[2].set_xlabel("Prediksi Model")
    axes_eval[2].set_ylabel("Kelas Aktual")

    plt.tight_layout()
    st.pyplot(fig_eval)
