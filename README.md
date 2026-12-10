# HydroGeo Analyzer

Prototype aplikasi analisis hidrogeologi berbasis Python + Streamlit.

## 1. Persiapan
Disarankan menggunakan Python 3.10–3.12.

Buka folder project ini di VS Code, lalu buka terminal.

Buat virtual environment:

### Windows
```bash
py -m venv .venv
.venv\Scripts\activate
```

Install dependency:
```bash
pip install -r requirements.txt
```

Jalankan aplikasi:
```bash
streamlit run app.py
```

Aplikasi akan terbuka di browser pada alamat lokal yang ditampilkan terminal.

## 2. Fitur
- Dashboard ringkasan dataset.
- Database sumur: edit, import CSV/XLSX, template, dan export.
- Perhitungan hydraulic head = ground elevation - depth to water.
- Peta interpolasi kontur dengan IDW, linear, atau nearest.
- Visualisasi indikatif arah aliran dari gradien hydraulic head.
- Pumping test: grafik drawdown dan estimasi slope Cooper-Jacob jika input memenuhi syarat.
- Statistik deskriptif, Pearson/Spearman, regresi linear, dan K-Means.
- Perbandingan kualitas air dan hubungan EC-TDS.
- Ekspor CSV.

## 3. Format data sumur
Kolom wajib:
- `Well_ID`
- `X`
- `Y`
- `Ground_Elevation_m`
- `Depth_to_Water_m`

Kolom opsional:
- `Well_Depth_m`
- `Lithology`
- `pH`
- `EC_uScm`
- `TDS_mgL`
- `Temperature_C`

Gunakan sistem koordinat proyeksi dengan satuan meter untuk X dan Y (misalnya UTM zona yang sesuai), bukan latitude/longitude derajat, untuk analisis jarak dan interpolasi.

## 4. Format data pumping test
Kolom:
- `Well_ID`
- `Time_min`
- `Discharge_Ls`
- `Drawdown_m`
- `Phase` (opsional: Pumping / Recovery)

Untuk analisis Cooper-Jacob, data harus memenuhi asumsi metode. Gunakan data dari sumur observasi, debit konstan, satuan konsisten, dan pilih segmen straight-line yang sesuai. Aplikasi ini belum menggantikan evaluasi hidrogeologis oleh pengguna.

## 5. Catatan ilmiah
- Dataset bawaan adalah data sintetis untuk demo, bukan data lapangan.
- IDW/linear/nearest adalah interpolasi, bukan pengukuran aktual.
- Arah aliran yang ditampilkan merupakan estimasi berdasarkan gradien head dan asumsi media isotropik/homogen.
- Cooper-Jacob hanya dapat digunakan jika asumsi dan data pengamatan terpenuhi.
- Estimasi K membutuhkan T dan ketebalan jenuh akuifer yang sesuai.
- Korelasi tidak membuktikan sebab-akibat.
- K-Means merupakan pengelompokan eksploratif, bukan klasifikasi hidrogeologi otomatis.

## 6. Batasan versi prototype
Data disimpan di session aplikasi selama aplikasi berjalan. Belum ada database permanen, login multi-user, PDF report generator, atau sinkronisasi cloud.
