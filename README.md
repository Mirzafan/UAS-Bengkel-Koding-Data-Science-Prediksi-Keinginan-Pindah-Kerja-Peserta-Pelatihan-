# Capstone Project UAS Bengkel Koding Data Science (Ganjil 2026/2027)
## Prediksi Keinginan Pindah Kerja Peserta Pelatihan Data Science

Proyek ini membangun dan mendeploy model *Machine Learning* untuk memprediksi apakah peserta pelatihan Data Science berniat mencari pekerjaan baru (`ingin_pindah_kerja`: `1` = ingin pindah kerja, `0` = tidak ingin pindah kerja), menggunakan alur **data splitting 80:10:10 sebelum preprocessing**, **encoding sebelum analisis korelasi & uji ANOVA**, **penanganan multikolinearitas dengan regularisasi**, serta **evaluasi 9 model**.

### 📁 Struktur Proyek
- `UAS_Bengkel_Koding_Data_Science.ipynb` — Notebook lengkap: EDA, split **80:10:10 sebelum preprocessing** (`20.000` train / `2.500` validation / `2.500` test), **encoding sebelum korelasi** (mengungkap `r=0.9759` antara gaji & pengalaman serta `r=0.9623` antara jam & modul), **uji ANOVA F-test**, **regularisasi ElasticNet/L1/L2 & pohon**, 9 model (3 kategori × 3 skenario), *Feature Importance* 15 fitur per kategori, serta ekspor model terbaik.
- `app.py` — Aplikasi web interaktif **Streamlit** dengan form **15 fitur signifikan hasil ANOVA**, perbandingan **9 model** (Validation & Test), **Feature Importance lengkap 15 fitur** per kategori & skenario, tabel uji ANOVA, dan ringkasan split 80:10:10.
- `models/best_model_pipeline.joblib` — *Pipeline* model terbaik (`ColumnTransformer` preprocessing + `VotingClassifier` ter-tuning).
- `models/model_metadata.json` — Metadata hasil 9 model (Val & Test), *best parameters*, skor ANOVA, korelasi multikolinearitas, dan *Feature Importance* seluruh kategori & skenario.
- `UAS_DS_BENGKOD.csv` — Dataset awal (25.000 baris × 27 kolom).
- `requirements.txt` — Daftar dependensi Python untuk deployment ke Streamlit Cloud.

### 🧪 Ringkasan Metodologi & Hasil Utama
1. **Split 80:10:10 Sebelum Preprocessing**: `20.000` Train mentah (dideduplikasi menjadi `16.134` baris unik), `2.500` Validation, `2.500` Held-Out Test.
2. **Encoding Sebelum Korelasi + ANOVA + Regularisasi**:
   - Mengungkap multikolinearitas tinggi `estimasi_gaji_bulanan_juta` vs `lama_pengalaman_thn` (`r = 0.9759`) dan `jam_pelatihan` vs `jumlah_modul_selesai` (`r = 0.9623`).
   - Uji ANOVA menangkap fitur signifikan termasuk `pendidikan` (non-monoton, *One-Hot Encoded*) dan `status_kuliah`, menghasilkan **15 fitur bersih bebas *leakage***.
   - Multikolinearitas dikendalikan dengan **Regularisasi ElasticNet/L1/L2** (*Logistic Regression*) dan regularisasi struktur pohon (*Random Forest* & *Decision Tree*).
3. **Model Terbaik (berdasarkan Validation F1)**: **Voting Classifier (`LR ElasticNet + KNN + DT`)** hasil tuning dengan **Val F1 = `0.6835`**, **Test F1 = `0.7129`**, dan **Test Accuracy = `84.92%`**.

### 🚀 Menjalankan Aplikasi Secara Lokal
```bash
pip install -r requirements.txt
streamlit run app.py
```

### ☁️ Deployment ke Streamlit Cloud
1. Unggah seluruh isi repositori ini (termasuk folder `models/`, `UAS_DS_BENGKOD.csv`, dan `requirements.txt`) ke GitHub.
2. Buka [share.streamlit.io](https://share.streamlit.io/), hubungkan ke repositori GitHub Anda.
3. Pilih branch utama dan set **Main file path** ke `app.py`, lalu klik **Deploy**.
