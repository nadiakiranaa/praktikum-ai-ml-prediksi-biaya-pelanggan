# Prediksi Total Biaya Pelanggan Telekomunikasi

Praktikum Modul 1, mata kuliah **Kecerdasan Buatan dan Machine Learning 2026**, Departemen Teknologi Informasi, Institut Teknologi Sepuluh Nopember (ITS).

Proyek ini memprediksi **Total_Biaya** pelanggan sebuah perusahaan telekomunikasi (Golden Dragon Telecom) menggunakan pendekatan *supervised learning* (regresi). Notebook dikerjakan di Kaggle sebagai bagian dari kompetisi kelas.

## Dataset

Dataset berasal dari kompetisi kelas di Kaggle dan **tidak disertakan** di repositori ini.

| Item | Keterangan |
| :--- | :--- |
| Data latih | 700 baris |
| Data uji | 300 baris |
| Target | `Total_Biaya` (min 0,58, maks 253,8, median 38,33; skewness 1,08) |
| Fitur numerik | `Lama_Berlangganan`, `Biaya_Bulanan`, `Jumlah_Layanan`, `Kompleksitas_Layanan` |
| Fitur kategorikal | `Gender`, `Memiliki_Pasangan`, `Tanggungan`, `Layanan_Internet`, `Keamanan_Online`, `Dukungan_Teknis`, `Jenis_Kontrak`, `Metode_Pembayaran` |

## Alur Pengerjaan

### 1. EDA dan Preprocessing
- Eksplorasi tipe data, distribusi, outlier (boxplot), dan korelasi fitur numerik.
- Missing value ditemukan di empat kolom (sekitar 20 sampai 31 persen):
  - `Lama_Berlangganan` dan `Biaya_Bulanan` diisi dengan **median** karena distribusinya miring ke kanan.
  - `Layanan_Internet` dan `Jenis_Kontrak` diisi dengan **modus** karena bersifat kategorikal.
- Fitur kategorikal diubah dengan **Label Encoding**.
- **StandardScaler** hanya dipakai untuk Linear Regression.
- Pembagian data: 80 persen latih dan 20 persen validasi (`random_state=42`).

### 2. Analisis Fitur Penting
Menggunakan **Mutual Information** dan **Korelasi Spearman**, karena keduanya tidak mengasumsikan hubungan linear. Fitur teratas: `Lama_Berlangganan`, `Kompleksitas_Layanan`, dan `Jumlah_Layanan`.

### 3. Perbandingan Model
| Model | Pendekatan |
| :--- | :--- |
| Linear Regression | Baseline |
| Random Forest | Ensemble bagging (200 pohon, `max_depth=10`) |
| Gradient Boosting | Ensemble boosting (300 estimator, `learning_rate=0.05`, `max_depth=5`) |

Metrik evaluasi: **MAPE** (*Mean Absolute Percentage Error*).

### 4. Interpretasi Model (SHAP)
`TreeExplainer` dipakai pada model Gradient Boosting untuk melihat pengaruh fitur secara global (bar dan summary plot) dan lokal (waterfall plot). Pada feature importance Gradient Boosting, fitur terpenting adalah `Kompleksitas_Layanan` (sekitar 0,57) dan `Lama_Berlangganan` (sekitar 0,28).

### 5. Analisis Error
Actual vs Predicted, residual plot, distribusi residual, dan rata-rata error per rentang `Total_Biaya`.

## Hasil

| Model | MAPE Train | MAPE Validasi |
| :--- | :---: | :---: |
| Random Forest | 0,589 | 1,303 |
| Gradient Boosting | 0,326 | 1,317 |
| Linear Regression | 3,067 | 3,667 |

Catatan: nilai MAPE dari scikit-learn berbentuk pecahan (1,30 setara sekitar 130 persen).

Random Forest dan Gradient Boosting memberi hasil yang hampir sama dan jauh lebih baik daripada Linear Regression. Pada notebook, Gradient Boosting dipilih untuk tahap interpretasi SHAP, meskipun MAPE validasi Random Forest sedikit lebih rendah.

### Temuan dari analisis error
Persentase error sangat bergantung pada besar biaya:

| Rentang Total_Biaya | Rata-rata % error |
| :--- | :---: |
| 0 - 20 | 339,8 |
| 20 - 50 | 40,0 |
| 50 - 100 | 29,4 |
| 100 - 200 | 14,1 |
| 200+ | 4,9 |

Model cukup akurat pada biaya besar, tetapi lemah pada biaya kecil karena selisih kecil pun menghasilkan persentase error yang besar. Perbaikan yang bisa dicoba: transformasi log pada target, penanganan outlier tambahan, dan *feature engineering*.

## Cara Membuka
Notebook (`prediksi-biaya-pelanggan.ipynb`) bisa dibaca langsung di GitHub beserta grafik dan hasilnya. Untuk menjalankan ulang, dibutuhkan akses ke dataset kompetisi kelas di Kaggle.

## Tools
Python, pandas, NumPy, scikit-learn, SHAP, matplotlib, seaborn, Kaggle Notebook

## Penulis
Nadia Kirana Afifah Prahandita, Teknologi Informasi ITS
