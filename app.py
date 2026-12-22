import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

st.set_page_config(
    page_title="Prediksi Keinginan Pindah Kerja — UAS Bengkel Koding",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "best_model_pipeline.joblib"
META_PATH = BASE_DIR / "models" / "model_metadata.json"
DATA_PATH = BASE_DIR / "UAS_DS_BENGKOD.csv"


@st.cache_resource
def load_model_and_meta():
    model = joblib.load(MODEL_PATH)
    with open(META_PATH, "r", encoding="utf-8") as f:
        meta = json.load(f)
    return model, meta


@st.cache_data
def load_eda_summary():
    if not DATA_PATH.exists():
        return None
    df = pd.read_csv(DATA_PATH)
    missing_pct = (df.isna().mean() * 100).round(2)
    missing_pct = missing_pct[missing_pct > 0].sort_values(ascending=True)

    df_clean = df.drop(columns=["id_peserta"]).drop_duplicates().copy()
    df_clean.loc[df_clean["indeks_pembangunan_kota"] > 1, "indeks_pembangunan_kota"] /= 10.0
    df_clean.loc[(df_clean["jam_pelatihan"] < 0) | (df_clean["jam_pelatihan"] > 350), "jam_pelatihan"] = np.nan

    sat_by_target = df_clean[
        ["skor_kepuasan_kerja", "persentase_kenaikan_gaji", "estimasi_gaji_bulanan_juta", "ingin_pindah_kerja"]
    ].dropna()
    return {
        "missing_pct": missing_pct,
        "sat_by_target": sat_by_target,
    }


DISPLAY_MAPS = {
    "jenis_kelamin": {"laki-laki": "Laki-laki", "perempuan": "Perempuan", "lainnya": "Lainnya"},
    "pengalaman_relevan": {"ada": "Ada", "tidak ada": "Tidak Ada"},
    "status_kuliah": {
        "tidak kuliah": "Tidak Kuliah",
        "kuliah paruh waktu": "Kuliah Paruh Waktu",
        "kuliah penuh waktu": "Kuliah Penuh Waktu",
    },
    "pendidikan": {"sd": "SD", "sma": "SMA", "s1": "S1", "s2": "S2", "s3": "S3"},
    "jurusan": {
        "stem": "STEM (Sains, Teknologi, Teknik, Matematika)",
        "bisnis": "Bisnis",
        "humaniora": "Humaniora",
        "seni": "Seni",
        "lainnya": "Lainnya",
        "tanpa jurusan": "Tanpa Jurusan",
    },
    "tipe_perusahaan": {
        "swasta (pt)": "Swasta (PT)",
        "startup berpendanaan": "Startup Berpendanaan",
        "sektor publik": "Sektor Publik",
        "startup tahap awal": "Startup Tahap Awal",
        "lsm": "LSM",
        "lainnya": "Lainnya",
    },
    "jeda_pindah_kerja_thn": {
        "belum pernah": "Belum Pernah",
        "1": "1 Tahun",
        "2": "2 Tahun",
        "3": "3 Tahun",
        "4": "4 Tahun",
        ">4": "> 4 Tahun",
    },
}

PRESETS = {
    "Default (Profil Seimbang)": {
        "indeks_pembangunan_kota": 0.85,
        "jenis_kelamin": "laki-laki",
        "pengalaman_relevan": "ada",
        "status_kuliah": "tidak kuliah",
        "pendidikan": "s1",
        "jurusan": "stem",
        "lama_pengalaman_thn": "5",
        "ukuran_perusahaan": "100-500",
        "tipe_perusahaan": "swasta (pt)",
        "jeda_pindah_kerja_thn": "1",
        "jam_pelatihan": 48.0,
        "jumlah_modul_selesai": 6,
        "skor_kepuasan_kerja": 65.0,
        "persentase_kenaikan_gaji": 10.0,
        "estimasi_gaji_bulanan_juta": 15.0,
    },
    "Contoh: Berpotensi Pindah Kerja": {
        "indeks_pembangunan_kota": 0.58,
        "jenis_kelamin": "laki-laki",
        "pengalaman_relevan": "tidak ada",
        "status_kuliah": "kuliah penuh waktu",
        "pendidikan": "s1",
        "jurusan": "stem",
        "lama_pengalaman_thn": "2",
        "ukuran_perusahaan": "<10",
        "tipe_perusahaan": "startup tahap awal",
        "jeda_pindah_kerja_thn": "1",
        "jam_pelatihan": 35.0,
        "jumlah_modul_selesai": 4,
        "skor_kepuasan_kerja": 36.0,
        "persentase_kenaikan_gaji": 2.0,
        "estimasi_gaji_bulanan_juta": 7.5,
    },
    "Contoh: Cenderung Bertahan (Loyal)": {
        "indeks_pembangunan_kota": 0.92,
        "jenis_kelamin": "perempuan",
        "pengalaman_relevan": "ada",
        "status_kuliah": "tidak kuliah",
        "pendidikan": "s2",
        "jurusan": "stem",
        "lama_pengalaman_thn": "14",
        "ukuran_perusahaan": "1000-4999",
        "tipe_perusahaan": "swasta (pt)",
        "jeda_pindah_kerja_thn": ">4",
        "jam_pelatihan": 110.0,
        "jumlah_modul_selesai": 14,
        "skor_kepuasan_kerja": 86.0,
        "persentase_kenaikan_gaji": 17.5,
        "estimasi_gaji_bulanan_juta": 30.0,
    },
}


def init_form_state(preset_name: str):
    for k, v in PRESETS[preset_name].items():
        st.session_state[f"inp_{k}"] = v


def main():
    if not MODEL_PATH.exists() or not META_PATH.exists():
        st.error(
            "File model (`models/best_model_pipeline.joblib`) atau metadata (`models/model_metadata.json`) "
            "belum ditemukan. Jalankan notebook `UAS_Bengkel_Koding_Data_Science.ipynb` terlebih dahulu."
        )
        st.stop()

    model, meta = load_model_and_meta()
    ord_map = dict(zip(meta["ord_cols"], meta["ord_categories"]))

    if "inp_indeks_pembangunan_kota" not in st.session_state:
        init_form_state("Default (Profil Seimbang)")

    # Sidebar
    with st.sidebar:
        st.markdown(
            "**Nama :** Muhammad Mirza Fanani  \n"
            "**NIM :** A11.2023.15073"
        )
        st.markdown("---")
        st.title("🎓 Bengkel Koding DS")
        st.caption("Capstone Project UAS Ganjil 2026/2027")
        st.markdown("---")
        st.subheader("Informasi Model Aktif")
        st.success(f"**Model Terbaik:** {meta['best_model_name']}")
        stats = meta["dataset_stats"]
        st.metric("Split 80:10:10", "Train / Val / Test", f"{stats['train_clean_rows']:,} / {stats['val_rows']:,} / {stats['test_rows']:,}")
        st.metric("Fitur Terpilih (ANOVA)", f"{stats['selected_features_count']} fitur", "Bebas data leakage")

        best_row = max(
            [r for r in meta["results_table"] if r["Skenario"] == "3. Hyperparameter Tuning"],
            key=lambda x: x["Val_F1"],
        )
        st.metric("Val F1 / Test F1", f"{best_row['Val_F1']:.4f} / {best_row['Test_F1']:.4f}")
        st.metric("Test Accuracy", f"{best_row['Test_Accuracy']:.4f}")
        st.markdown("---")
        st.info(
            "Pipeline menggunakan **Split 80:10:10 sebelum preprocessing**, **uji ANOVA**, "
            "dan **regularisasi ElasticNet/Pohon** untuk menangani multikolinearitas tinggi "
            f"(gaji–pengalaman `r={stats['corr_gaji_pengalaman']}`, jam–modul `r={stats['corr_jam_modul']}`)."
        )

    st.title("📊 Prediksi Keinginan Pindah Kerja Peserta Pelatihan")
    st.markdown(
        "Aplikasi *Machine Learning* untuk memprediksi apakah peserta pelatihan Data Science "
        "berpotensi mencari pekerjaan baru (`ingin_pindah_kerja`) berdasarkan **15 fitur signifikan hasil uji ANOVA** "
        "dengan regularisasi multikolinearitas dan *Pipeline* anti-*leakage*."
    )

    tab_pred, tab_eval, tab_eda = st.tabs([
        "🔮 Prediksi Peserta (15 Fitur)",
        "📈 Perbandingan 9 Model, Feature Importance & ANOVA",
        "🔍 Split 80:10:10, Korelasi & Kualitas Data",
    ])

    # ==========================================================================
    # TAB 1: PREDIKSI (15 FITUR SIGNIFIKAN REKOMENDASI ANOVA)
    # ==========================================================================
    with tab_pred:
        st.subheader("Simulasi Profil Cepat (Preset)")
        preset_cols = st.columns(len(PRESETS))
        for idx, pname in enumerate(PRESETS):
            if preset_cols[idx].button(pname, use_container_width=True):
                init_form_state(pname)
                st.rerun()

        st.markdown("---")
        with st.form("prediction_form"):
            col1, col2, col3 = st.columns(3)

            with col1:
                st.markdown("#### 👤 Demografi & Pendidikan")
                indeks_kota = st.slider(
                    "Indeks Pembangunan Kota (0–1)",
                    min_value=0.40,
                    max_value=1.00,
                    step=0.01,
                    key="inp_indeks_pembangunan_kota",
                )
                jenis_kelamin = st.selectbox(
                    "Jenis Kelamin",
                    options=meta["nom_categories"]["jenis_kelamin"],
                    format_func=lambda x: DISPLAY_MAPS["jenis_kelamin"].get(x, x.title()),
                    key="inp_jenis_kelamin",
                )
                pendidikan = st.selectbox(
                    "Jenjang Pendidikan",
                    options=sorted(meta["nom_categories"]["pendidikan"], key=lambda x: ["sd", "sma", "s1", "s2", "s3"].index(x)),
                    format_func=lambda x: DISPLAY_MAPS["pendidikan"].get(x, x.upper()),
                    key="inp_pendidikan",
                )
                jurusan = st.selectbox(
                    "Bidang Jurusan",
                    options=meta["nom_categories"]["jurusan"],
                    format_func=lambda x: DISPLAY_MAPS["jurusan"].get(x, x.title()),
                    key="inp_jurusan",
                )
                status_kuliah = st.selectbox(
                    "Status Perkuliahan",
                    options=meta["nom_categories"]["status_kuliah"],
                    format_func=lambda x: DISPLAY_MAPS["status_kuliah"].get(x, x.title()),
                    key="inp_status_kuliah",
                )

            with col2:
                st.markdown("#### 💼 Pengalaman & Perusahaan")
                pengalaman_relevan = st.selectbox(
                    "Pengalaman Kerja Relevan",
                    options=meta["nom_categories"]["pengalaman_relevan"],
                    format_func=lambda x: DISPLAY_MAPS["pengalaman_relevan"].get(x, x.title()),
                    key="inp_pengalaman_relevan",
                )
                lama_pengalaman = st.selectbox(
                    "Total Lama Pengalaman Kerja (Tahun)",
                    options=ord_map["lama_pengalaman_thn"],
                    key="inp_lama_pengalaman_thn",
                )
                ukuran_perusahaan = st.selectbox(
                    "Ukuran Perusahaan Saat Ini (Karyawan)",
                    options=ord_map["ukuran_perusahaan"],
                    key="inp_ukuran_perusahaan",
                )
                tipe_perusahaan = st.selectbox(
                    "Tipe Perusahaan Saat Ini",
                    options=meta["nom_categories"]["tipe_perusahaan"],
                    format_func=lambda x: DISPLAY_MAPS["tipe_perusahaan"].get(x, x.title()),
                    key="inp_tipe_perusahaan",
                )
                jeda_pindah = st.selectbox(
                    "Jeda Pindah Kerja Sebelumnya",
                    options=ord_map["jeda_pindah_kerja_thn"],
                    format_func=lambda x: DISPLAY_MAPS["jeda_pindah_kerja_thn"].get(x, x),
                    key="inp_jeda_pindah_kerja_thn",
                )

            with col3:
                st.markdown("#### 📚 Pelatihan & Kompensasi")
                jam_pelatihan = st.number_input(
                    "Total Jam Pelatihan",
                    min_value=0.0,
                    max_value=350.0,
                    step=1.0,
                    key="inp_jam_pelatihan",
                )
                jumlah_modul = st.number_input(
                    "Jumlah Modul Selesai",
                    min_value=0,
                    max_value=50,
                    step=1,
                    key="inp_jumlah_modul_selesai",
                )
                skor_kepuasan = st.slider(
                    "Skor Kepuasan Kerja Saat Ini (30–90)",
                    min_value=30.0,
                    max_value=90.0,
                    step=0.5,
                    key="inp_skor_kepuasan_kerja",
                )
                kenaikan_gaji = st.slider(
                    "Persentase Kenaikan Gaji (%)",
                    min_value=0.0,
                    max_value=20.0,
                    step=0.5,
                    key="inp_persentase_kenaikan_gaji",
                )
                estimasi_gaji = st.number_input(
                    "Estimasi Gaji Bulanan (Juta Rupiah)",
                    min_value=0.0,
                    max_value=60.0,
                    step=0.5,
                    key="inp_estimasi_gaji_bulanan_juta",
                )

            submitted = st.form_submit_button("🔍 Prediksi Keinginan Pindah Kerja", type="primary", use_container_width=True)

        if submitted:
            row_dict = {
                "indeks_pembangunan_kota": float(indeks_kota),
                "skor_kepuasan_kerja": float(skor_kepuasan),
                "persentase_kenaikan_gaji": float(kenaikan_gaji),
                "lama_pengalaman_thn": lama_pengalaman,
                "estimasi_gaji_bulanan_juta": float(estimasi_gaji),
                "status_kuliah": status_kuliah,
                "pengalaman_relevan": pengalaman_relevan,
                "pendidikan": pendidikan,
                "jeda_pindah_kerja_thn": jeda_pindah,
                "ukuran_perusahaan": ukuran_perusahaan,
                "jenis_kelamin": jenis_kelamin,
                "tipe_perusahaan": tipe_perusahaan,
                "jumlah_modul_selesai": int(jumlah_modul),
                "jurusan": jurusan,
                "jam_pelatihan": float(jam_pelatihan),
            }
            input_data = pd.DataFrame([[row_dict[c] for c in meta["features"]]], columns=meta["features"])

            pred = int(model.predict(input_data)[0])
            proba = model.predict_proba(input_data)[0]
            prob_stay, prob_leave = float(proba[0]), float(proba[1])

            st.markdown("### 🎯 Hasil Prediksi")
            res_c1, res_c2, res_c3 = st.columns([1.4, 1, 1])
            with res_c1:
                if pred == 1:
                    st.error("⚠️ **Prediksi: INGIN PINDAH KERJA (Kelas 1)**\n\nPeserta berpotensi tinggi sedang mencari pekerjaan baru di luar perusahaan.")
                else:
                    st.success("✅ **Prediksi: TIDAK INGIN PINDAH KERJA (Kelas 0)**\n\nPeserta cenderung bertahan dan potensial untuk direkrut pasca pelatihan.")
            with res_c2:
                st.metric("Probabilitas Pindah Kerja (1)", f"{prob_leave * 100:.2f}%")
                st.progress(prob_leave)
            with res_c3:
                st.metric("Probabilitas Bertahan (0)", f"{prob_stay * 100:.2f}%")
                st.progress(prob_stay)

            with st.expander("💡 Interpretasi & Rekomendasi Rekrutmen", expanded=True):
                if pred == 1:
                    st.markdown(
                        "- **Faktor Risiko Utama**: Skor kepuasan kerja rendah, indeks pembangunan kota asal relatif rendah, "
                        "kenaikan gaji kecil, atau status masih kuliah penuh waktu cenderung mendorong niat pindah.\n"
                        "- **Saran Tindak Lanjut**: Evaluasi penawaran kompensasi/jalur karier apabila peserta berprestasi, "
                        "atau alokasikan prioritas rekrutmen ke kandidat dengan probabilitas bertahan lebih tinggi."
                    )
                else:
                    st.markdown(
                        "- **Indikator Positif**: Kombinasi kepuasan kerja, kenaikan gaji, ukuran perusahaan, dan pengalaman "
                        "menunjukkan peserta memiliki risiko *turnover* rendah.\n"
                        "- **Saran Tindak Lanjut**: Prioritaskan peserta ini untuk jalur *talent pooling* dan penawaran kontrak penuh waktu."
                    )

        with st.expander("📖 Penjelasan 15 Fitur Terpilih (Hasil Uji ANOVA & Penanganan Multikolinearitas)"):
            st.markdown(
                """
                - **Mengapa 15 fitur ini dipilih?** Seluruh fitur lolos uji **ANOVA F-test (`p < 0.05`)** setelah *encoding* pada `X_train`, termasuk `pendidikan` (`pendidikan_s1` F=`117.60`, bersifat non-monoton sehingga di-*encode* dengan `OneHotEncoder`), `status_kuliah` (F=`367.74`), dan `jenis_kelamin`.
                - **Bagaimana menangani korelasi tinggi Gaji–Pengalaman (`r = 0.9759`) & Jam–Modul (`r = 0.9623`)?** Kedua pasangan tetap dipertahankan agar tidak kehilangan informasi halus, dan dikendalikan memakai **Regularisasi (ElasticNet L1+L2 pada Logistic Regression serta pembatasan kompleksitas pohon pada Random Forest & Decision Tree)**.
                - **11 fitur yang dihapus**: `sudah_ajukan_resign` & `akses_lamaran_linkedin` (*data leakage*), `id_peserta`, `tanggal_daftar`, `kode_departemen_asal`, `kode_kota` (ID/kode acak/redundan), serta 5 fitur *noise* (`kegiatan_ekstrakurikuler`, `sertifikasi_it`, `sumber_info`, `jarak_rumah_ke_kantor_km`, `skor_tes_awal`).
                """
            )

    # ==========================================================================
    # TAB 2: PERBANDINGAN 9 MODEL, FEATURE IMPORTANCE (15 FITUR) & ANOVA
    # ==========================================================================
    with tab_eval:
        st.subheader("Perbandingan Performa 9 Model (Validation 10% & Test 10%)")
        res_df = pd.DataFrame(meta["results_table"])
        st.dataframe(res_df, use_container_width=True, hide_index=True)

        metric_choice = st.selectbox(
            "Pilih Metrik untuk Visualisasi Perbandingan 9 Model:",
            options=["Test_F1", "Test_Accuracy", "Val_F1", "Val_Accuracy", "Test_Precision", "Test_Recall"],
            index=0,
        )

        fig, ax = plt.subplots(figsize=(9.5, 4.2))
        sns.barplot(data=res_df, x="Kategori Model", y=metric_choice, hue="Skenario", ax=ax)
        ax.set_title(f"Perbandingan {metric_choice} pada 9 Model", fontweight="bold")
        ax.set_ylim(0, 1.05)
        for c in ax.containers:
            ax.bar_label(c, fmt="%.3f", fontsize=8, padding=2)
        plt.tight_layout()
        st.pyplot(fig)

        st.info(
            f"Berdasarkan **Validation Set (10%)** sebelum evaluasi akhir, **{meta['best_model_name']} (Skenario 3)** "
            f"terpilih sebagai model terbaik dengan **Val F1 = {best_row['Val_F1']:.4f}** dan **Test F1 = {best_row['Test_F1']:.4f}** "
            f"(**Test Accuracy = {best_row['Test_Accuracy']:.4f}**, **Test Recall = {best_row['Test_Recall']:.4f}**)."
        )

        st.markdown("---")
        st.subheader("Feature Importance Lengkap (15 Fitur) per Kategori Model & Skenario")
        fi_by_scen = meta.get("feature_importances_by_scenario", {})
        if fi_by_scen:
            scen_options = list(fi_by_scen.keys())
            default_idx = scen_options.index("3. Hyperparameter Tuning") if "3. Hyperparameter Tuning" in scen_options else 0
            selected_scen = st.selectbox(
                "Pilih Skenario untuk Melihat Feature Importance Ketiga Kategori Model:",
                options=scen_options,
                index=default_idx,
            )

            scen_data = fi_by_scen[selected_scen]
            fig_fi3, axes_fi3 = plt.subplots(1, 3, figsize=(16.5, 5.5))
            colors_cat = ["#3b82f6", "#10b981", "#f59e0b"]

            summary_table = {}
            for idx, (cat_name, cat_info) in enumerate(scen_data.items()):
                top_list = cat_info["top_features"]
                sub_df = pd.DataFrame(top_list).sort_values("Importance", ascending=True)
                ax_c = axes_fi3[idx]
                bars = ax_c.barh(sub_df["Fitur"], sub_df["Importance"], color=colors_cat[idx % 3])
                ax_c.bar_label(bars, fmt="%.4f", padding=3, fontsize=7.5)
                max_val = max(float(sub_df["Importance"].max()), 0.01)
                ax_c.set_xlim(0, max_val * 1.28)
                ax_c.set_title(f"{cat_name}\n({cat_info['model_name']})", fontsize=10, fontweight="bold")
                ax_c.set_xlabel("Penurunan F1 (Importance)")

                summary_table[f"{cat_name} ({cat_info['model_name']})"] = [
                    f"{item['Rank']}. {item['Fitur']} ({item['Importance']:.4f})"
                    for item in top_list
                ]

            plt.tight_layout()
            st.pyplot(fig_fi3)
            st.dataframe(pd.DataFrame(summary_table), use_container_width=True, hide_index=True)

        st.markdown("---")
        c_left, c_right = st.columns([1, 1.2])
        with c_left:
            st.subheader(f"Confusion Matrix Model Terbaik ({meta['best_model_name']})")
            cm = np.array(meta["best_confusion_matrix"])
            fig_cm, ax_cm = plt.subplots(figsize=(4.4, 3.5))
            sns.heatmap(
                cm,
                annot=True,
                fmt="d",
                cmap="Blues",
                cbar=False,
                xticklabels=["Pred 0", "Pred 1"],
                yticklabels=["Aktual 0", "Aktual 1"],
                ax=ax_cm,
            )
            ax_cm.set_xlabel("Prediksi")
            ax_cm.set_ylabel("Aktual")
            plt.tight_layout()
            st.pyplot(fig_cm)
            st.markdown("**Best Hyperparameters:**")
            st.json(meta["best_params"])

        with c_right:
            st.subheader("Hasil Uji ANOVA F-Test Pasca-Encoding (Top 20)")
            if "anova_top20" in meta:
                st.dataframe(pd.DataFrame(meta["anova_top20"]), use_container_width=True, hide_index=True)

    # ==========================================================================
    # TAB 3: SPLIT 80:10:10, KORELASI PASCA-ENCODING & KUALITAS DATA
    # ==========================================================================
    with tab_eda:
        st.subheader("Alur Split 80:10:10 Sebelum Preprocessing & Kualitas Data")
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Dataset Mentah", f"{stats['raw_rows']:,}")
        k2.metric("Train (80% -> Bersih)", f"{stats['train_clean_rows']:,}", f"-{stats['duplicate_rows_removed_in_train']:,} duplikat")
        k3.metric("Validation (10%)", f"{stats['val_rows']:,}")
        k4.metric("Test (10%)", f"{stats['test_rows']:,}")

        st.markdown(
            f"""
            **Perbaikan Metodologi Anti-Leakage yang Diterapkan:**
            1. **Split 80:10:10 Dilakukan Sebelum Preprocessing**: Dataset mentah (`25.000` baris) langsung dipecah menjadi `20.000` Train, `2.500` Validation, dan `2.500` Test sebelum pembersihan, deduplikasi, imputasi, encoding, atau scaling.
            2. **Encoding Sebelum Analisis Korelasi**: Kolom teks/ordinal (`lama_pengalaman_thn`, `ukuran_perusahaan`, `pendidikan`, dll.) di-*encode* lebih dulu pada `Train`, baru dihitung matriks korelasinya. Hasilnya mengungkap multikolinearitas tinggi: **`estimasi_gaji_bulanan_juta` vs `lama_pengalaman_thn` (`r = {stats['corr_gaji_pengalaman']}`)** dan **`jam_pelatihan` vs `jumlah_modul_selesai` (`r = {stats['corr_jam_modul']}`)**, serta pembuktian fitur *data leakage*.
            3. **Uji ANOVA + Regularisasi**: Uji `f_classif` memastikan fitur non-monoton seperti `pendidikan_s1` (`F = 117.60`) dan `status_kuliah` (`F = 367.74`) tidak tertinggal, sedangkan multikolinearitas ditangani dengan **Regularisasi ElasticNet/L1/L2** dan pembatasan kompleksitas pohon.
            """
        )

        eda = load_eda_summary()
        if eda is not None:
            e1, e2 = st.columns(2)
            with e1:
                st.markdown("#### Persentase Missing Values (Dataset Mentah)")
                fig_m, ax_m = plt.subplots(figsize=(6.5, 4.5))
                eda["missing_pct"].plot(kind="barh", color="#457b9d", ax=ax_m)
                ax_m.set_xlabel("Missing (%)")
                plt.tight_layout()
                st.pyplot(fig_m)

            with e2:
                st.markdown("#### Distribusi Skor Kepuasan Kerja vs Target")
                fig_s, ax_s = plt.subplots(figsize=(6.5, 4.5))
                sns.boxplot(
                    data=eda["sat_by_target"],
                    x="ingin_pindah_kerja",
                    y="skor_kepuasan_kerja",
                    hue="ingin_pindah_kerja",
                    palette=["#4C72B0", "#DD8452"],
                    legend=False,
                    ax=ax_s,
                )
                ax_s.set_xticks([0, 1])
                ax_s.set_xticklabels(["0 (Tidak Pindah)", "1 (Ingin Pindah)"])
                ax_s.set_xlabel("Target")
                ax_s.set_ylabel("Skor Kepuasan Kerja")
                plt.tight_layout()
                st.pyplot(fig_s)


if __name__ == "__main__":
    main()
