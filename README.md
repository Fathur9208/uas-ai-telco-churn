# UAS AI - Prediksi Churn Pelanggan Telecomunikasi

Kelompok: 4 anggota  
Tema: Machine Learning Dasar (klasifikasi biner)  
Deployment: Streamlit

## Struktur Folder
```
├── app.py                      # Aplikasi Streamlit
├── generate_data.py            # (Opsional) Generator data sintetik jika tidak pakai data asli
├── requirements.txt            # Dependensi Python
├── README.md                   # Panduan ini
├── data/
│   └── telco_churn.csv         # Dataset asli dari Kaggle (sudah disediakan)
├── model/
│   ├── churn_model.pkl         # Model Random Forest (hasil notebook)
│   ├── scaler.pkl              # Scaler (hasil notebook)
│   └── model_columns.pkl       # Daftar kolom fitur (hasil notebook)
├── monitoring/
│   └── predictions.csv         # Log prediksi (hasil runtime app)
└── notebooks/
    └── UAS_Churn_Prediction.ipynb
```

## Langkah Menjalankan (untuk semua anggota)

1. **Instal dependensi**
   ```bash
   pip install -r requirements.txt
   ```

2. **Siapkan dataset**
   Pastikan file `data/telco_churn.csv` sudah tersedia (dataset asli Telco Customer Churn dari Kaggle).  
   Jika belum, unduh dari: https://www.kaggle.com/datasets/blastchar/telco-customer-churn  
   lalu rename jadi `telco_churn.csv` dan pindahkan ke folder `data/`.

3. **Jalankan notebook pelatihan**
   Buka `notebooks/UAS_Churn_Prediction.ipynb` di Jupyter/VS Code, jalankan semua sel.  
   Notebook akan melatih **Logistic Regression (baseline)** dan **Random Forest (model utama)**, lalu menyimpan file ke folder `model/`.

4. **Jalankan Streamlit**
   ```bash
   streamlit run app.py
   ```
   Buka `http://localhost:8501` di browser.

## Pembagian Tugas (4 Anggota)

| Anggota | Nama | Bagian | Tanggung Jawab di Video |
|---------|------|--------|------------------------|
| 1 | Fathurrahman Pahmiputra | Problem Statement & Data Collecting | Jelaskan masalah churn, sumber data Kaggle, dan lisensi dataset. |
| 2 | M.Anis Fathin | EDA & Preprocessing | Tunjukkan visualisasi distribusi data, missing value, encoding, scaling. |
| 3 | Aqila Ruqayyah | Model Training (Baseline + Utama) | Bandingkan baseline vs Random Forest, jelaskan pemilihan model akhir. |
| 4 | Fadhlurrahman Alaudin | Evaluasi, Analisis Kesalahan, Deployment & Monitoring | Tunjukkan metrik evaluasi, kasus prediksi benar & salah, demo Streamlit, monitoring mini, batasan & etika. |

## File yang Dikumpulkan
- Notebook `.ipynb` yang bisa dijalankan ulang.
- PDF berisi link video YouTube (unlisted) / Google Drive, dan link demo sistem (Streamlit Cloud / lokal).
- Zip bernama: `UAS_AI_Kelompok<nomor>_ChurnPrediction.zip`
