# Prediksi Risiko & Sistem Peringatan Dini *Thermal Runaway* pada Pengisian Baterai EV

**Pemodelan Hybrid *First Principle* Termo-Elektrik & *Gradient Boosting* untuk Keselamatan Proses Sistem Penyimpanan Energi**

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/elzebrejv87/Farid-Azhar-2506564121_UAS-ADKP-Safety-Process/blob/main/ADKP_EV.ipynb)
[![Open Dashboard](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://tugas-adkp-ev-battery-charging-clyejzep3mcvilnb8de8ru.streamlit.app)

- **Penyusun:** Farid Azhar (NPM: 2506564121)
- **Program Studi:** Manajemen Keselamatan Proses — S2 Teknik Kimia, Universitas Indonesia
- **Mata Kuliah:** Analisa Data dan Keselamatan Proses (ADKP)

> [!CAUTION]
> **Disclaimer Keselamatan Proses:** Model ini merupakan prototipe komputasi untuk tujuan akademik dan *early-warning screening* berdasarkan dataset publik (500 sampel). Hasil prediksi tidak menggantikan pengujian fisik/eksperimental (seperti pengujian propagasi *thermal runaway* sesuai UL 9540A / IEC 62619), *HAZOP/LOPA*, maupun penetapan batas aman proteksi akhir tanpa verifikasi rekayasa lanjutan.

## Daftar Isi

- [1. Latar Belakang & Tujuan Proyek](#1-latar-belakang--tujuan-proyek)
- [2. Dataset, Parameter Input & Eksplorasi Data](#2-dataset-parameter-input--eksplorasi-data)
- [3. Formulasi *First Principle* & Metodologi](#3-formulasi-first-principle--metodologi)
- [4. Hasil Evaluasi Model](#4-hasil-evaluasi-model)
- [5. Keterbatasan & Rekomendasi Validasi](#5-keterbatasan--rekomendasi-validasi)
- [6. Cara Menjalankan di Google Colab](#6-cara-menjalankan-di-google-colab)
- [7. Struktur Repository](#7-struktur-repository)
- [8. Referensi](#8-referensi)

---

## 1. Latar Belakang & Tujuan Proyek

Pengisian cepat (*fast charging*) pada sistem baterai kendaraan listrik (*Electric Vehicle* / EV) dan sistem penyimpanan energi baterai (*Battery Energy Storage System* / BESS) memiliki risiko tinggi mengalami **kegagalan termal berantai (*thermal runaway*)**. Peningkatan resistansi internal sel, arus pengisian berlebih, tingginya *State of Charge* (SOC), serta kebocoran kelembapan dapat memicu reaksi eksotermik dekomposisi lapisan *Solid Electrolyte Interphase* (SEI), kenaikan tekanan internal sel, *venting* gas beracun/mudah terbakar, hingga kebakaran.

Proyek ini membangun sistem pemodelan prediktif berbasis **pendekatan hybrid (*First Principle Engineering* + *Machine Learning*)** menggunakan dataset terbuka dari **Kaggle** untuk:
1. **Mengkuantifikasi probabilitas *thermal runaway* (`TR_Probability`)** secara kontinu menggunakan model regresi (*Ridge*, *Random Forest*, dan *Gradient Boosting*).
2. **Mengklasifikasikan tingkat peringatan dini bahaya (`EventFlag`: `Watch`, `Warning`, `Alarm`, `Runaway`)** sebagai dasar intervensi *Battery Management System* (BMS) dan sistem proteksi keselamatan proses.
3. **Mengidentifikasi faktor fisika-kimia paling dominan** yang memicu eskalasi risiko *thermal runaway*.

---

## 2. Dataset, Parameter Input & Eksplorasi Data

- **Sumber Data:** Dataset terbuka dari platform **Kaggle** — [*EV Battery Charging & Thermal Runaway Dataset*](https://www.kaggle.com/datasets/zara2099/ev-battery-charging-and-thermal-runaway-dataset) (file: `EV_Battery_Charging_TR_Dataset_with_Notes.csv`), bersifat publik dan non-rahasia (*non-confidential*).
- **Ukuran & Kelengkapan:** **500 baris × 24 kolom** (`0,09 MB`), lengkap tanpa nilai kosong (*missing values*).
- **Cakupan Sistem:** 10 unit pengisi daya (`CH1`–`CH10`), 50 sel baterai (`CELL1`–`CELL50`), mencakup 4 tahap pengisian (`Handshake`, `Parameter_Config`, `Recharge`, `End_Of_Charge`).

### Parameter Input Utama & Makna Fisika-Kimia

| Variabel / Fitur | Satuan / Tipe | Peran & Makna Keselamatan Proses |
| :--- | :---: | :--- |
| `SOC_%` | `%` | *State of Charge*; tingkat pengisian energi tersimpan yang memengaruhi cadangan energi termal/kimia saat terjadi gangguan. |
| `MaxTemp_C` & `MinTemp_C` | `°C` | Suhu maksimum dan minimum sel; indikator eskalasi panas menuju dekomposisi eksotermik dan *thermal runaway*. |
| `AmbientTemp_C` | `°C` | Suhu lingkungan sekitar; menentukan gradien pelepasan panas sel ke lingkungan. |
| `InternalResistance_mOhm` | `mΩ` | Resistansi internal sel; kenaikan nilai menandakan degradasi/penuaan dan memicu pemanasan Joule lebih besar. |
| `ChargingCurrent_A` & `Voltage_V` | `A`, `V` | Arus dan tegangan pengisian; menentukan laju daya listrik dan beban termal selama proses pengisian. |
| `InternalPressure_kPa` | `kPa` | Tekanan internal sel; meningkat akibat akumulasi gas dekomposisi sebelum *venting*/ruptur. |
| `ChargingStage` & `BMS_Status` | Kategorik | Tahap pengisian dan status kontrol BMS yang mencerminkan kondisi operasi saat observasi. |

### Distribusi Kelas Bahaya (`EventFlag`)

| Kelas Bahaya | Jumlah Sampel | Proporsi | Rentang `TR_Probability` | Rata-rata `MaxTemp_C` | Tindakan Pengendalian Keselamatan |
| :--- | ---: | ---: | :---: | :---: | :--- |
| **Watch** | 24 | 4,8% | $0{,}247 - 0{,}392$ | $31{,}24\text{ }^\circ\text{C}$ | Operasi normal; pemantauan telemetri BMS berkelanjutan. |
| **Warning** | 145 | 29,0% | $0{,}406 - 0{,}698$ | $42{,}89\text{ }^\circ\text{C}$ | Peningkatan suhu/SOC; aktivasi pendinginan aktif & *current derating*. |
| **Alarm** | 179 | 35,8% | $0{,}700 - 0{,}899$ | $54{,}31\text{ }^\circ\text{C}$ | Pemanasan kritis / anomali resistansi; isolasi modul & peringatan operator. |
| **Runaway** | 152 | 30,4% | $0{,}902 - 1{,}000$ | $63{,}99\text{ }^\circ\text{C}$ | Bahaya *thermal runaway* akut; pemutusan kontaktor darurat (*emergency trip*) & aktivasi pemadam. |

![Analisis Eksplorasi Keselamatan Proses & Rezim Thermal Runaway](Images/ev_tr_exploration_analysis.png)

---

## 3. Formulasi *First Principle* & Metodologi

### A. Rekayasa Fitur Fisika-Termal (*First Principle Feature Engineering*)
Sebelum melatih model *machine learning*, diturunkan parameter fisik yang merepresentasikan mekanisme pembangkitan panas dan stres mekanis sel baterai:

1. **Pembangkitan Panas Joule Internal (*Joule Heating Power*):**
   $$P_{\text{Joule}} = I_{\text{charge}}^2 \cdot R_{\text{internal}} \quad [\text{Watt}]$$
2. **Gradien Termal terhadap Lingkungan ($\Delta T_{\text{amb}}$):**
   $$\Delta T_{\text{amb}} = T_{\max} - T_{\text{ambient}} \quad [^\circ\text{C}]$$
3. **Ketidakseragaman Suhu Internal Sel ($\Delta T_{\text{cell}}$):**
   $$\Delta T_{\text{cell}} = T_{\max} - T_{\min} \quad [^\circ\text{C}]$$
4. **Indeks Stres Termo-Barometrik Ternormalisasi ($I_{TP}$):**
   $$I_{TP} = \left(\frac{T_{\max}}{60{,}0\text{ }^\circ\text{C}}\right) \times \left(\frac{P_{\text{internal}}}{101{,}325\text{ kPa}}\right)$$

### B. Arsitektur Pemodelan *Machine Learning*
- **Pencegahan *Data Leakage*:** Kolom identitas (`Timestamp`, `ChargerID`, `CellID`) serta catatan pasca-insiden (`Notes`) dikeluarkan dari fitur pelatihan.
- **Pra-pemrosesan:** Fitur numerik distandarkan menggunakan `StandardScaler`, sedangkan fitur kategorik (`ChargingStage`, `BMS_Status`) dikodekan menggunakan `OneHotEncoder`.
- **Pembagian Data & Validasi:** Data dibagi secara *stratified* (**80% data latih**, **20% data uji**) dan dievaluasi dengan **5-Fold Cross-Validation**.

---

## 4. Hasil Evaluasi Model

### A. Kinerja Regresi (`TR_Probability`)

| Model Regresi | 5-Fold CV $R^2$ | Test $R^2$ | Test MAE | Test RMSE |
| :--- | :---: | :---: | :---: | :---: |
| Ridge Regression ($\alpha = 1{,}0$) | 0,9499 | 0,9592 | 0,0293 | 0,0382 |
| Random Forest Regressor | 0,9708 | 0,9752 | 0,0225 | 0,0298 |
| **Gradient Boosting Regressor** | **0,9740** | **0,9798** | **0,0206** | **0,0269** |

### B. Kinerja Klasifikasi Tingkat Bahaya (`EventFlag`)

| Model Klasifikasi | 5-Fold CV Accuracy | Test Accuracy | Precision (`Runaway`) | Recall (`Runaway`) | F1-Score (`Runaway`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Random Forest Classifier | 80,25% | 81,00% | 0,88 | 0,93 | 0,90 |
| **Gradient Boosting Classifier** | **85,25%** | **87,00%** | **0,90** | **0,93** | **0,92** |

### C. Temuan Utama & Kontribusi Fitur
- **Akurasi Prediksi Tinggi:** *Gradient Boosting Regressor* mampu memprediksi probabilitas *thermal runaway* dengan **$R^2 = 0{,}9798$** dan galat rata-rata absolut hanya **$0{,}0206$** (2,06%).
- **Peran Kunci Fitur *First Principle*:** Berdasarkan analisis *feature importance*, **SOC (`SOC_%`, 43,5%)**, **gradien suhu lingkungan (`DeltaT_Ambient_C`, 15,0%)**, dan **indeks stres termo-barometrik (`Thermal_Pressure_Index`, 13,7%)** menyumbang lebih dari **72%** daya prediksi model.
- **Keandalan Deteksi Kritis:** Pada kelas bahaya tertinggi (`Runaway`), model klasifikasi mencapai **Recall 93,3%** (28 dari 30 kejadian *runaway* pada data uji berhasil dideteksi tanpa lolos ke kelas rendah).

![Evaluasi Model Hybrid First Principle + Gradient Boosting](Images/ev_tr_model_evaluation.png)

---

## 5. Keterbatasan & Rekomendasi Validasi

### Keterbatasan Analisis
1. **Ukuran Sampel Terbatas (500 Baris):** Dataset publik dari Kaggle ini memiliki 500 observasi dengan kelas minoritas `Watch` sebanyak 24 sampel (4,8%), sehingga kinerja klasifikasi pada kelas `Watch` masih sensitif terhadap variasi sampel uji.
2. **Data Snapshot Non-Sekuensial:** Meskipun memiliki kolom `Timestamp`, nilai suhu dan arus antar-baris berasal dari kombinasi beberapa unit *charger* dan sel (`CH1`–`CH10`, `CELL1`–`CELL50`), sehingga laju perubahan terhadap waktu ($dT/dt$) diwakili oleh gradien spasial/termal (`DeltaT_Ambient_C` dan `Cell_Temp_Spread_C`).

### Rekomendasi Validasi Lanjutan
- **Validasi Deret Waktu Kontinu:** Menguji model pada data *time-series* beresolusi tinggi per sel untuk mengevaluasi laju kenaikan suhu ($dT/dt$) dan *lead time* peringatan dini sebelum *thermal runaway*.
- **Kalibrasi Ambang Batas Proteksi:** Mengkalibrasi ambang batas `TR_Probability` dan `EventFlag` dengan parameter kimia sel spesifik, data uji termal skala sel/modul, serta aturan *safety interlock* BMS di lapangan.

---

## 6. Cara Menjalankan di Google Colab

1. Klik tombol biru **Open in Colab** di bagian atas halaman ini untuk membuka [`ADKP_EV.ipynb`](ADKP_EV.ipynb).
2. Dataset otomatis dibaca dari repositori ini melalui perintah:
   ```python
   import pandas as pd

   url = "[https://raw.githubusercontent.com/elzebrejv87/Farid-Azhar-2506564121_UAS-ADKP-Safety-Process/main/EV_Battery_Charging_TR_Dataset_with_Notes.csv](https://raw.githubusercontent.com/elzebrejv87/Farid-Azhar-2506564121_UAS-ADKP-Safety-Process/main/EV_Battery_Charging_TR_Dataset_with_Notes.csv)"
   df = pd.read_csv(url)
3. Pilih Runtime → Run all untuk menjalankan seluruh tahapan pra-pemrosesan, pelatihan model, evaluasi, dan visualisasi grafik secara berurutan tanpa bergantung pada path lokal.

---

## 7. Struktur Repository
```
├── ADKP_EV.ipynb                                    # Notebook utama Google Colab (kode + hasil + grafik)
├── EV_Battery_Charging_TR_Dataset_with_Notes.csv    # Dataset publik Kaggle (500 baris x 24 kolom)
├── Images/                                          # Folder grafik hasil visualisasi untuk README
│   ├── ev_tr_exploration_analysis.png
│   └── ev_tr_model_evaluation.png
├── app.py                                           # Aplikasi dashboard interaktif Streamlit
├── requirements.txt                                 # Daftar dependensi pustaka Python
└── README.md                                        # Dokumentasi lengkap model & panduan eksekusi
```
---

## 8. Referensi
Literatur & Standar Keselamatan Proses :
1. zara2099 (2025) EV Battery Charging & Thermal Runaway Dataset [Dataset]. Kaggle. Tersedia di: https://www.kaggle.com/datasets/zara2099/ev-battery-charging-and-thermal-runaway-dataset (Diakses: 3 Desember 2026).
2. Feng, X., Ouyang, M., Liu, X., Lu, L., Xia, Y., & He, X. (2018) 'Thermal runaway mechanism of lithium ion battery for electric vehicles: A review', Energy Storage Materials, 10, pp. 246–267.
3. Friedman, J. H. (2001) 'Greedy function approximation: A gradient boosting machine', The Annals of Statistics, 29(5), pp. 1189–1232.
4. UL 9540A / NFPA 855 (2023) Standard for Test Method for Evaluating Thermal Runaway Fire Propagation in Battery Energy Storage Systems.
5. Center for Chemical Process Safety (CCPS) (2017) Guidelines for Safe Automation of Chemical Processes. 2nd edn. New York: AIChE / John Wiley & Sons.

Dokumentasi Pustaka Python & Platform
1. Pedregosa, F. et al. (2011) Scikit-learn: Machine Learning in Python. Dokumentasi resmi: https://scikit-learn.org/stable/
2. McKinney, W. (2010) pandas: Data Structures for Statistical Computing in Python. Dokumentasi resmi: https://pandas.pydata.org/
3. Harris, C. R. et al. (2020) Array programming with NumPy. Dokumentasi resmi: https://numpy.org/doc/
4. Hunter, J. D. (2007) Matplotlib: A 2D Graphics Environment. Dokumentasi resmi: https://matplotlib.org/
5. Streamlit Inc. Streamlit Documentation. Tersedia di: https://docs.streamlit.io/
