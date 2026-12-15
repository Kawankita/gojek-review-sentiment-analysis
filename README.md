# 💬 Analisis Sentimen Ulasan Aplikasi Gojek — TF-IDF + SVM

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.x-f7931e.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

Proyek **Natural Language Processing (NLP)** berbahasa Indonesia untuk mengklasifikasikan sentimen ulasan pengguna aplikasi **Gojek** di Google Play menjadi **Positif** dan **Negatif**. Teks diproses dengan **Sastrawi** (stopword removal & stemming), diekstraksi fiturnya dengan **TF-IDF**, lalu diklasifikasikan menggunakan **Support Vector Machine (SVM)**.

> Notebook asli: `NLP.ipynb` (di repo ini: `gojek_review_sentiment_svm.ipynb`).

---

## ✨ Fitur

- **Dataset publik Kaggle**: [`dewanakretarta/gojek-playstore-reviews`](https://www.kaggle.com/datasets/dewanakretarta/gojek-playstore-reviews), diunduh otomatis via `kagglehub` (2.000 ulasan pertama).
- **Pelabelan sentimen berbasis rating**:
  - rating < 3 → `Negatif`
  - rating > 3 → `Positif`
  - rating = 3 → `Netral` (dibuang agar klasifikasi biner)
- **Preprocessing Bahasa Indonesia**:
  1. Lowercase
  2. Hapus karakter non-alfabet & URL
  3. Stopword removal (Sastrawi)
  4. Stemming (Sastrawi)
- **Ekstraksi fitur TF-IDF** (`max_features=5000`).
- **SVM linear** (`C=1.0`) dengan evaluasi:
  - Akurasi training, testing, dan selisih (gap)
  - Classification report (precision, recall, F1)
  - Confusion matrix
  - **5-fold cross-validation**
- **Kurva akurasi per epoch** menggunakan `SGDClassifier` (hinge loss, 50 iterasi, `warm_start=True`).
- **Prediksi dengan tingkat keyakinan** (`probability=True`) untuk 5 contoh ulasan data uji.

---

## 📁 Struktur Repository

```
gojek-review-sentiment-analysis/
├── gojek_review_sentiment_svm.ipynb   # Notebook utama (Colab/Jupyter)
├── requirements.txt
├── .gitignore
└── LICENSE
```

---

## ⚙️ Alur Notebook

| Sel | Isi |
|-----|-----|
| 1 | Memuat dataset via `kagglehub.load_dataset` (2000 baris) |
| 2 | Instalasi dependensi |
| 3 | End-to-end pipeline: pelabelan → preprocessing Sastrawi → split 80/20 → TF-IDF → SVM → evaluasi |
| 4 | Perbandingan akurasi training/testing, gap, dan 5-fold cross-validation |
| 5 | Simulasi training per epoch dengan `SGDClassifier` + grafik akurasi |
| 6 | Latih ulang `SVC(probability=True)` untuk skor keyakinan |
| 7 | Prediksi 5 sampel ulasan dengan label aktual, prediksi, dan confidence |

---

## 🚀 Cara Menjalankan

1. Clone repo:
   ```bash
   git clone https://github.com/Kawankita/gojek-review-sentiment-analysis.git
   cd gojek-review-sentiment-analysis
   ```
2. Install dependensi:
   ```bash
   pip install -r requirements.txt
   ```
3. Siapkan kredensial Kaggle untuk `kagglehub` (file `kaggle.json` dari *Kaggle → Account → Create New API Token*, letakkan di `~/.kaggle/kaggle.json`).
4. Buka notebook di Jupyter/Colab, jalankan sel berurutan. Dataset akan otomatis diunduh.

---

## 📦 Kebutuhan

Lihat `requirements.txt`. Library utama: `pandas`, `numpy`, `scikit-learn`, `Sastrawi`, `kagglehub`, `matplotlib`, `seaborn`.

---

## 📄 Lisensi

MIT © 2026 Rizky Afriansyah
