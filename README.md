# 🌾 Dashboard Prediksi Produksi Padi (Streamlit)

Fitur:
- Upload **banyak file** CSV/XLSX dan digabung otomatis.
- **Peta interaktif** (Folium) dengan MarkerCluster.
- **Grafik** (Plotly): histogram dan scatter vs target.
- **Prediksi batch** memakai model sklearn `.pkl` **atau** latih cepat RandomForest dari data yang diupload.
- **Form prediksi manual**: isi fitur → keluar hasil prediksi.
- Download hasil sebagai CSV.

## Cara Menjalankan
```bash
# 1) Buat virtual env (opsional)
python -m venv .venv
.venv\Scripts\activate  # Windows

# 2) Install dependencies
pip install -r requirements.txt

# 3) Jalankan
streamlit run app.py
```

## Catatan
- Jika punya model bawaan dari notebook (`prediksi_padi.ipynb`), ekspor dulu sebagai `.pkl` (joblib/sklearn) lalu upload di sidebar.
- Jika belum, aktifkan opsi **Latih model cepat** di sidebar, pilih target & fitur numerik, lalu latih.
- Untuk peta, pastikan ada kolom **latitude** dan **longitude** (atau pilih kolom yang sesuai di tab Data).