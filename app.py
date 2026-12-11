# ==============================================================================
# PROYEK AKHIR: TEKNOLOGI INFORMASI DAN MANAJEMEN DATA (TIMD)
# Judul Aplikasi : HydroGeo Analyzer — Groundwater & Hydrogeology Suite
# Deskripsi      : Aplikasi terpadu hidrogeologi lapangan: input sumur & mata air,
#                  peta kontur muka air tanah (hydraulic head) & vektor aliran,
#                  model 3D muka air tanah & akuifer, hidrokimia (Diagram Piper),
#                  analisis pumping test (Cooper-Jacob), dan sintesis laporan.
# ==============================================================================

import base64
import math
import os
import re
import unicodedata
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st
import streamlit.components.v1 as components

# Pastikan semua grafik Plotly memakai tema terang dengan teks gelap tajam
pio.templates.default = "plotly_white"

FILE_SUMUR_LOKAL = "data_sumur_mandiri.csv"
FILE_PUMPING_LOKAL = "data_pumping_mandiri.csv"


# ==============================================================================
# TAHAP 1: AKUISISI, PEMBANGKITAN DATASET CONTOH & PENYIMPANAN DATA LOKAL
# ==============================================================================

def buat_dataset_contoh_hydro(seed=42):
    """Membentuk dataset contoh hidrogeologi Cekungan Jatinangor (20 titik & data pumping test)."""
    rng = np.random.default_rng(seed)
    jumlah = 20
    kode = [f"BH-{i:02d}" if i <= 16 else f"SP-{i-16:02d}" for i in range(1, jumlah + 1)]
    jenis_titik = ["Sumur Bor" if i <= 10 else ("Sumur Gali" if i <= 16 else "Mata Air") for i in range(1, jumlah + 1)]

    x = np.array([
        200, 450, 720, 980, 1250,
        240, 520, 810, 1100, 1380,
        300, 610, 920, 1220, 1480,
        400, 750, 1050, 1320, 1550
    ], dtype=float)
    y = np.array([
        1400, 1450, 1380, 1420, 1350,
        1080, 1120, 1050, 1090, 1020,
        740, 780, 710, 760, 690,
        380, 420, 350, 400, 320
    ], dtype=float)

    elevasi = np.round(745 + 0.032 * y - 0.014 * x + rng.normal(0, 2.2, jumlah), 1)
    dtw = np.round(np.clip(4.0 + 0.011 * y + rng.normal(0, 0.8, jumlah), 0.2, 24.0), 2)
    for i in range(16, jumlah):
        dtw[i] = 0.0

    akuifer = [
        "Endapan Vulkanik Muda (Tak Tertekan)" if y[i] > 950 else "Endapan Danau & Aluvial (Semi-Tertekan)"
        for i in range(jumlah)
    ]

    ph = np.round(np.clip(6.8 + 0.0004 * (1500 - y) + rng.normal(0, 0.2, jumlah), 6.2, 8.3), 2)
    tds = np.round(145 + 0.16 * (1500 - y) + rng.normal(0, 18, jumlah), 0)
    ec = np.round(tds * 1.54, 0)
    suhu = np.round(24.5 + 0.0015 * (1500 - y) + rng.normal(0, 0.4, jumlah), 1)

    ca = np.round(28 + 0.022 * (1500 - y) + rng.normal(0, 3, jumlah), 1)
    mg = np.round(11 + 0.009 * (1500 - y) + rng.normal(0, 1.5, jumlah), 1)
    na = np.round(18 + 0.035 * (1500 - y) + rng.normal(0, 3.5, jumlah), 1)
    k = np.round(4.5 + 0.005 * (1500 - y) + rng.normal(0, 0.8, jumlah), 1)
    hco3 = np.round(135 + 0.11 * (1500 - y) + rng.normal(0, 12, jumlah), 1)
    so4 = np.round(16 + 0.025 * (1500 - y) + rng.normal(0, 3, jumlah), 1)
    cl = np.round(14 + 0.038 * (1500 - y) + rng.normal(0, 4, jumlah), 1)

    df_sumur = pd.DataFrame({
        "Kode_Titik": kode,
        "Jenis_Titik": jenis_titik,
        "X": x,
        "Y": y,
        "Elevasi_mdpl": elevasi,
        "Kedalaman_MAT_m": dtw,
        "Sistem_Akuifer": akuifer,
        "pH": ph,
        "TDS_mgL": tds,
        "EC_uScm": ec,
        "Suhu_C": suhu,
        "Ca_mgL": ca,
        "Mg_mgL": mg,
        "Na_mgL": na,
        "K_mgL": k,
        "HCO3_mgL": hco3,
        "SO4_mgL": so4,
        "Cl_mgL": cl,
        "Catatan": ["Pengukuran musim kemarau, kondisi sumur aktif" for _ in range(jumlah)]
    })

    waktu_menit = np.array([1, 2, 3, 5, 8, 12, 20, 30, 45, 60, 90, 120, 180, 240, 360, 480], dtype=float)
    drawdown_m = np.round(0.42 + 1.18 * np.log10(waktu_menit) + rng.normal(0, 0.03, len(waktu_menit)), 2)
    df_pumping = pd.DataFrame({
        "Waktu_Menit": waktu_menit,
        "Drawdown_m": drawdown_m
    })

    return df_sumur, df_pumping


def muat_atau_inisialisasi_data_mandiri():
    """Memuat data input lapangan mandiri dari CSV lokal atau membuat templat awal."""
    if os.path.exists(FILE_SUMUR_LOKAL) and os.path.exists(FILE_PUMPING_LOKAL):
        try:
            df_s = pd.read_csv(FILE_SUMUR_LOKAL)
            df_p = pd.read_csv(FILE_PUMPING_LOKAL)
            if len(df_s) > 0 and len(df_p) > 0:
                return df_s, df_p
        except Exception:
            pass

    df_s_init = pd.DataFrame([
        {
            "Kode_Titik": "BH-01", "Jenis_Titik": "Sumur Bor", "X": 300.0, "Y": 1200.0,
            "Elevasi_mdpl": 768.0, "Kedalaman_MAT_m": 12.5, "Sistem_Akuifer": "Endapan Vulkanik Muda",
            "pH": 7.0, "TDS_mgL": 185.0, "EC_uScm": 285.0, "Suhu_C": 24.8,
            "Ca_mgL": 34.0, "Mg_mgL": 12.0, "Na_mgL": 22.0, "K_mgL": 5.0,
            "HCO3_mgL": 165.0, "SO4_mgL": 20.0, "Cl_mgL": 18.0, "Catatan": "Sumur warga di lereng atas"
        },
        {
            "Kode_Titik": "BH-02", "Jenis_Titik": "Sumur Gali", "X": 650.0, "Y": 850.0,
            "Elevasi_mdpl": 752.0, "Kedalaman_MAT_m": 8.2, "Sistem_Akuifer": "Endapan Vulkanik Muda",
            "pH": 7.2, "TDS_mgL": 240.0, "EC_uScm": 370.0, "Suhu_C": 25.4,
            "Ca_mgL": 42.0, "Mg_mgL": 15.0, "Na_mgL": 35.0, "K_mgL": 7.0,
            "HCO3_mgL": 210.0, "SO4_mgL": 28.0, "Cl_mgL": 32.0, "Catatan": "Zona transisi lereng tengah"
        },
        {
            "Kode_Titik": "SP-01", "Jenis_Titik": "Mata Air", "X": 980.0, "Y": 480.0,
            "Elevasi_mdpl": 736.0, "Kedalaman_MAT_m": 0.0, "Sistem_Akuifer": "Endapan Aluvial",
            "pH": 7.4, "TDS_mgL": 310.0, "EC_uScm": 480.0, "Suhu_C": 26.1,
            "Ca_mgL": 48.0, "Mg_mgL": 18.0, "Na_mgL": 52.0, "K_mgL": 9.0,
            "HCO3_mgL": 245.0, "SO4_mgL": 38.0, "Cl_mgL": 54.0, "Catatan": "Mata air depresi lembah selatan"
        }
    ])

    df_p_init = pd.DataFrame({
        "Waktu_Menit": [1.0, 2.0, 5.0, 10.0, 20.0, 40.0, 60.0, 120.0, 240.0],
        "Drawdown_m": [0.38, 0.72, 1.18, 1.54, 1.91, 2.27, 2.48, 2.84, 3.20]
    })
    return df_s_init, df_p_init


def simpan_data_hydro_ke_disk(df_s, df_p):
    """Menyimpan perubahan data sumur dan pumping test ke berkas CSV lokal."""
    df_s.to_csv(FILE_SUMUR_LOKAL, index=False)
    df_p.to_csv(FILE_PUMPING_LOKAL, index=False)


# ==============================================================================
# TAHAP 2: CLEANING DATA, STANDARDISASI KOLOM & KONVERSI PARAMETER HIDROKIMIA
# ==============================================================================

def _normalisasi_nama_kolom(value):
    """Menyeragamkan teks nama kolom agar tahan terhadap perbedaan kapitalisasi dan spasi."""
    value = unicodedata.normalize("NFKD", str(value))
    value = "".join(char for char in value if not unicodedata.combining(char))
    return re.sub(r"[^a-z0-9]+", "", value.lower())


def _petakan_alias_kolom(frame, aliases):
    """Mencocokkan variasi nama kolom CSV pengguna ke nama kolom standar aplikasi."""
    if frame is None:
        return pd.DataFrame()
    result = frame.copy()
    lookup = {_normalisasi_nama_kolom(name): canonical for canonical, names in aliases.items() for name in [canonical] + names}
    result.columns = [lookup.get(_normalisasi_nama_kolom(col), str(col).strip()) for col in result.columns]
    return result.loc[:, ~result.columns.duplicated()].copy()


def bersihkan_dan_hitung_hidrogeologi(df_raw):
    """Membersihkan data sumur, menghitung Hydraulic Head, meq/L, CBE%, dan fasies air."""
    aliases = {
        "Kode_Titik": ["kode", "sumur", "id", "stasiun", "lp"],
        "Jenis_Titik": ["jenis", "tipe", "type"],
        "X": ["easting", "koordinat x"],
        "Y": ["northing", "koordinat y"],
        "Elevasi_mdpl": ["elevasi", "elevation", "z"],
        "Kedalaman_MAT_m": ["dtw", "depth to water", "kedalaman mat", "muka air tanah"],
        "Sistem_Akuifer": ["akuifer", "aquifer", "satuan"],
        "pH": ["ph"],
        "TDS_mgL": ["tds", "tds mgl"],
        "EC_uScm": ["ec", "dhl", "conductivity"],
        "Suhu_C": ["suhu", "temp", "temperature"],
        "Ca_mgL": ["ca", "kalsium"],
        "Mg_mgL": ["mg", "magnesium"],
        "Na_mgL": ["na", "natrium"],
        "K_mgL": ["k", "kalium"],
        "HCO3_mgL": ["hco3", "bikarbonat"],
        "SO4_mgL": ["so4", "sulfat"],
        "Cl_mgL": ["cl", "klorida"],
        "Catatan": ["deskripsi", "keterangan", "notes"]
    }
    df = _petakan_alias_kolom(df_raw, aliases)
    wajib = {"Kode_Titik", "X", "Y", "Elevasi_mdpl", "Kedalaman_MAT_m"}
    kurang = wajib - set(df.columns)
    if kurang:
        raise ValueError(f"Kolom wajib hidrogeologi tidak ditemukan: {', '.join(sorted(kurang))}")

    defaults_num = {
        "pH": 7.0, "TDS_mgL": 200.0, "EC_uScm": 310.0, "Suhu_C": 25.0,
        "Ca_mgL": 30.0, "Mg_mgL": 10.0, "Na_mgL": 25.0, "K_mgL": 5.0,
        "HCO3_mgL": 150.0, "SO4_mgL": 20.0, "Cl_mgL": 20.0
    }
    for col, val in defaults_num.items():
        if col not in df:
            df[col] = val
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(val)

    for col, val in [("Jenis_Titik", "Sumur Bor"), ("Sistem_Akuifer", "Akuifer Bebas"), ("Catatan", "-")]:
        if col not in df:
            df[col] = val
        df[col] = df[col].fillna(val).astype(str).str.strip()

    for col in ["X", "Y", "Elevasi_mdpl", "Kedalaman_MAT_m"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["Kode_Titik", "X", "Y", "Elevasi_mdpl", "Kedalaman_MAT_m"]).copy()
    df["Kode_Titik"] = df["Kode_Titik"].astype(str).str.strip().str.upper()
    df = df.drop_duplicates("Kode_Titik", keep="last").reset_index(drop=True)

    # Hydraulic Head (Elevasi Muka Air Tanah = Elevasi Tanah - Kedalaman MAT)
    df["Head_MAT_mdpl"] = (df["Elevasi_mdpl"] - df["Kedalaman_MAT_m"]).round(2)

    # Konversi Hidrokimia mg/L -> meq/L
    df["Ca_meq"] = df["Ca_mgL"] / 20.04
    df["Mg_meq"] = df["Mg_mgL"] / 12.15
    df["Na_meq"] = df["Na_mgL"] / 22.99
    df["K_meq"] = df["K_mgL"] / 39.10
    df["HCO3_meq"] = df["HCO3_mgL"] / 61.02
    df["SO4_meq"] = df["SO4_mgL"] / 48.03
    df["Cl_meq"] = df["Cl_mgL"] / 35.45

    df["Total_Kation_meq"] = df["Ca_meq"] + df["Mg_meq"] + df["Na_meq"] + df["K_meq"]
    df["Total_Anion_meq"] = df["HCO3_meq"] + df["SO4_meq"] + df["Cl_meq"]

    denom = (df["Total_Kation_meq"] + df["Total_Anion_meq"]).replace(0, np.nan)
    df["CBE_Persen"] = (((df["Total_Kation_meq"] - df["Total_Anion_meq"]) / denom) * 100.0).fillna(0.0).round(2)

    kat_sum = df["Total_Kation_meq"].replace(0, 1.0)
    ani_sum = df["Total_Anion_meq"].replace(0, 1.0)
    df["Pct_Ca"] = (df["Ca_meq"] / kat_sum) * 100.0
    df["Pct_Mg"] = (df["Mg_meq"] / kat_sum) * 100.0
    df["Pct_NaK"] = ((df["Na_meq"] + df["K_meq"]) / kat_sum) * 100.0

    df["Pct_HCO3"] = (df["HCO3_meq"] / ani_sum) * 100.0
    df["Pct_SO4"] = (df["SO4_meq"] / ani_sum) * 100.0
    df["Pct_Cl"] = (df["Cl_meq"] / ani_sum) * 100.0

    fasies_list = []
    for _, r in df.iterrows():
        dom_kat = max([("Ca", r["Pct_Ca"]), ("Mg", r["Pct_Mg"]), ("Na+K", r["Pct_NaK"])], key=lambda item: item[1])[0]
        dom_ani = max([("HCO3", r["Pct_HCO3"]), ("SO4", r["Pct_SO4"]), ("Cl", r["Pct_Cl"])], key=lambda item: item[1])[0]
        fasies_list.append(f"Tipe {dom_kat}-{dom_ani}")
    df["Fasies_Hidrokimia"] = fasies_list

    status_mutu = []
    for _, r in df.iterrows():
        if (6.5 <= r["pH"] <= 8.5) and (r["TDS_mgL"] <= 500) and (r["Cl_mgL"] <= 250):
            status_mutu.append("Layak / Memenuhi Baku Mutu")
        elif r["TDS_mgL"] <= 1000:
            status_mutu.append("Perlu Pengolahan Ringan")
        else:
            status_mutu.append("Payau / Melebihi Ambang")
    df["Status_Kualitas_Air"] = status_mutu

    return df


# ==============================================================================
# TAHAP 3: ANALISIS HIDROGEOLOGI (INTERPOLASI ALIRAN DARCY & COOPER-JACOB)
# ==============================================================================

def hitung_grid_aliran_airtanah(df_sumur, resolusi=45):
    """Interpolasi IDW elevasi topografi, Hydraulic Head (MAT), serta gradien & arah aliran Darcy."""
    if len(df_sumur) < 3:
        return None
    pts = df_sumur[["X", "Y", "Elevasi_mdpl", "Head_MAT_mdpl"]].to_numpy(dtype=float)
    margin_x = max((pts[:, 0].max() - pts[:, 0].min()) * 0.12, 80.0)
    margin_y = max((pts[:, 1].max() - pts[:, 1].min()) * 0.12, 80.0)
    gx = np.linspace(pts[:, 0].min() - margin_x, pts[:, 0].max() + margin_x, resolusi)
    gy = np.linspace(pts[:, 1].min() - margin_y, pts[:, 1].max() + margin_y, resolusi)
    xx, yy = np.meshgrid(gx, gy)
    grid_xy = np.column_stack((xx.ravel(), yy.ravel()))

    dist_sq = np.sum((grid_xy[:, None, :] - pts[None, :, :2]) ** 2, axis=2)
    weights = 1.0 / np.maximum(dist_sq, 1e-2)
    w_sum = weights.sum(axis=1)

    zz_topo = ((weights @ pts[:, 2]) / w_sum).reshape(xx.shape)
    zz_head = ((weights @ pts[:, 3]) / w_sum).reshape(xx.shape)
    zz_head = np.minimum(zz_head, zz_topo)

    dh_dy, dh_dx = np.gradient(zz_head, gy[1] - gy[0], gx[1] - gx[0])
    vx = -dh_dx
    vy = -dh_dy
    mag = np.sqrt(vx**2 + vy**2)
    gradien_rata = float(np.mean(mag))
    arah_dominan = (math.degrees(math.atan2(float(np.mean(vx)), float(np.mean(vy)))) % 360)

    return {
        "gx": gx, "gy": gy, "xx": xx, "yy": yy,
        "zz_topo": zz_topo, "zz_head": zz_head,
        "vx": vx, "vy": vy, "mag": mag,
        "gradien_rata": round(gradien_rata, 5),
        "arah_aliran_deg": round(arah_dominan, 1)
    }


def analisis_pumping_cooper_jacob(df_pump, debit_m3_hari=450.0, tebal_akuifer_m=18.0, jarak_sumur_m=25.0):
    """Menghitung Transmisivitas (T), Konduktivitas (K), dan Storativitas (S) metode Cooper-Jacob."""
    df = df_pump.copy()
    df["Waktu_Menit"] = pd.to_numeric(df["Waktu_Menit"], errors="coerce")
    df["Drawdown_m"] = pd.to_numeric(df["Drawdown_m"], errors="coerce")
    df = df[(df["Waktu_Menit"] > 0) & df["Drawdown_m"].notna()].sort_values("Waktu_Menit").reset_index(drop=True)
    if len(df) < 3:
        return None

    log_t = np.log10(df["Waktu_Menit"].to_numpy())
    s_val = df["Drawdown_m"].to_numpy()
    slope, intercept = np.polyfit(log_t, s_val, 1)
    delta_s = max(float(slope), 1e-4)

    transmisivitas = (2.3026 * float(debit_m3_hari)) / (4.0 * math.pi * delta_s)
    konduktivitas_k = transmisivitas / max(float(tebal_akuifer_m), 0.1)

    log_t0 = -intercept / delta_s
    t0_menit = 10.0 ** log_t0
    t0_hari = t0_menit / 1440.0
    storativitas = (2.25 * transmisivitas * t0_hari) / max(float(jarak_sumur_m) ** 2, 0.01)

    kelas_akuifer = (
        "Sangat Tinggi (Potensi Besar)" if transmisivitas >= 500 else
        "Tinggi (Potensi Baik)" if transmisivitas >= 100 else
        "Sedang (Potensi Menengah)" if transmisivitas >= 10 else
        "Rendah (Akuifer Lemah / Akuitard)"
    )

    df["Fit_Drawdown_m"] = intercept + slope * log_t
    return {
        "df_fit": df,
        "delta_s": round(delta_s, 3),
        "transmisivitas": round(transmisivitas, 2),
        "konduktivitas_k": round(konduktivitas_k, 3),
        "storativitas": float(f"{storativitas:.2e}"),
        "kelas_akuifer": kelas_akuifer
    }


def buat_narasi_hidrogeologi(df_sumur, info_aliran, hasil_pump):
    """Menyusun ringkasan interpretasi hidrogeologi otomatis dari seluruh parameter."""
    n_titik = len(df_sumur)
    head_max = df_sumur["Head_MAT_mdpl"].max()
    head_min = df_sumur["Head_MAT_mdpl"].min()
    fasies_dom = df_sumur["Fasies_Hidrokimia"].mode()[0] if not df_sumur.empty else "-"
    layak_pct = (df_sumur["Status_Kualitas_Air"] == "Layak / Memenuhi Baku Mutu").mean() * 100.0

    teks = [
        f"1. Inventarisasi Titik Hidrogeologi: Tercatat {n_titik} titik pengamatan lapangan dengan elevasi muka air tanah (hydraulic head) "
        f"berkisar antara {head_min:.1f} mdpl hingga {head_max:.1f} mdpl.",
    ]
    if info_aliran:
        teks.append(
            f"2. Sistem Aliran Airtanah (Hukum Darcy): Muka air tanah mengalir secara gravitasi menuju azimut N {info_aliran['arah_aliran_deg']}° E "
            f"dengan gradien hidraulik rata-rata sebesar {info_aliran['gradien_rata']} m/m."
        )
    teks.append(
        f"3. Karakteristik Hidrokimia & Kualitas Air: Fasies kimia airtanah didominasi oleh {fasies_dom} (penciri air meteorik muda / "
        f"interaksi batuan karbonat-vulkanik). Sebanyak {layak_pct:.0f}% titik pengamatan memenuhi baku mutu air bersih."
    )
    if hasil_pump:
        teks.append(
            f"4. Parameter Hidraulik Akuifer (Cooper-Jacob): Hasil uji pemompaan menghasilkan nilai Transmisivitas (T) sebesar "
            f"{hasil_pump['transmisivitas']} m²/hari dan Konduktivitas Hidraulik (K) sebesar {hasil_pump['konduktivitas_k']} m/hari "
            f"({hasil_pump['kelas_akuifer']})."
        )
    return "\n\n".join(teks)


# ==============================================================================
# TAHAP 4: ANTARMUKA VISUAL (TIPOGRAFI EDITORIAL, KONTRAS TINGGI & MODUL 2D/3D)
# ==============================================================================

LOGO_HYDRO_SVG = """
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 120 120">
  <defs>
    <linearGradient id="obsidianHydro" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="#081226"/>
      <stop offset="55%" stop-color="#11294D"/>
      <stop offset="100%" stop-color="#0E4D64"/>
    </linearGradient>
    <linearGradient id="waterGold" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="#38BDF8"/>
      <stop offset="60%" stop-color="#E2C275"/>
      <stop offset="100%" stop-color="#F8FAFC"/>
    </linearGradient>
  </defs>
  <rect width="120" height="120" rx="28" fill="url(#obsidianHydro)" stroke="#D4AF37" stroke-width="2.5"/>
  <path d="M60 22 C60 22 34 54 34 73 C34 87.5 45.6 99 60 99 C74.4 99 86 87.5 86 73 C86 54 60 22 60 22 Z" fill="url(#waterGold)" opacity="0.92"/>
  <path d="M42 74 Q51 66 60 74 T78 74" fill="none" stroke="#081226" stroke-width="3.5" stroke-linecap="round"/>
  <path d="M45 84 Q53 77 60 84 T75 84" fill="none" stroke="#081226" stroke-width="2.8" stroke-linecap="round"/>
</svg>
"""
FAVICON_URI = "data:image/svg+xml;base64," + base64.b64encode(LOGO_HYDRO_SVG.encode("utf-8")).decode("utf-8")

st.set_page_config(
    page_title="HydroGeo Analyzer | Groundwater & Aquifer Suite",
    page_icon=FAVICON_URI,
    layout="wide",
    initial_sidebar_state="collapsed"
)

if "modul_aktif" not in st.session_state:
    st.session_state.modul_aktif = "home"
if "scroll_ke_atas" not in st.session_state:
    st.session_state.scroll_ke_atas = False
if "mode_sumber" not in st.session_state:
    st.session_state.mode_sumber = "Data Contoh (Cekungan Jatinangor)"
if "df_sumur_mandiri" not in st.session_state or "df_pump_mandiri" not in st.session_state:
    s_init, p_init = muat_atau_inisialisasi_data_mandiri()
    st.session_state.df_sumur_mandiri = s_init
    st.session_state.df_pump_mandiri = p_init


def buka_modul(nama_modul):
    st.session_state.modul_aktif = nama_modul
    st.session_state.scroll_ke_atas = True


if st.session_state.scroll_ke_atas:
    components.html(
        """
        <script>
            window.parent.scrollTo({top: 0, left: 0, behavior: 'instant'});
            const mainSection = window.parent.document.querySelector('section.main');
            if (mainSection) { mainSection.scrollTop = 0; }
        </script>
        """,
        height=0
    )
    st.session_state.scroll_ke_atas = False


# CSS Terpadu: Tipografi Cinzel + DM Sans, Kanvas Champagne Sand, & Kontras Mutlak
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Cinzel:wght@600;700;800&family=DM+Sans:ital,opsz,wght@0,9..40,400;0,9..40,500;0,9..40,600;0,9..40,700;1,9..40,400&display=swap');

    html, body, [class*="css"] {
        font-family: 'DM Sans', -apple-system, BlinkMacSystemFont, sans-serif;
    }

    [data-testid="stSidebar"], [data-testid="collapsedControl"] {
        display: none !important;
    }

    header[data-testid="stHeader"] {
        background: transparent !important;
        height: 0px !important;
    }

    /* Kanvas Utama: Warm Champagne Sand */
    .stApp {
        background: linear-gradient(145deg, #F5F1E8 0%, #ECE5D8 52%, #E3D9C6 100%) !important;
        color: #081226 !important;
    }

    .block-container {
        padding-top: 1.75rem !important;
        padding-bottom: 2.8rem;
        max-width: 1360px;
    }

    h1, h2, h3, h4, h5 {
        font-family: 'Cinzel', Georgia, serif !important;
        color: #081226 !important;
        letter-spacing: 0.01em;
    }

    /* Label Widget Streamlit (Slider, Checkbox, Radio, Input) */
    label, [data-testid="stWidgetLabel"] p, [data-testid="stWidgetLabel"] div,
    .stSlider label, .stCheckbox label p, .stRadio label p, .stMarkdown p {
        color: #081226 !important;
        font-weight: 600;
    }

    /* Hero Banner Judul Aplikasi */
    .home-hero {
        background: linear-gradient(125deg, #081226 0%, #11294D 52%, #0E4D64 100%);
        border: 1.5px solid rgba(212, 175, 55, 0.65);
        border-top: 3.5px solid #D4AF37;
        padding: 1.65rem 2.1rem;
        border-radius: 18px;
        margin-bottom: 0.75rem;
        display: flex;
        align-items: center;
        gap: 1.6rem;
        box-shadow: 0 16px 34px -8px rgba(8, 18, 38, 0.28);
    }
    .home-hero-logo {
        width: 82px;
        height: 82px;
        flex-shrink: 0;
    }
    .home-hero h1 {
        font-family: 'Cinzel', Georgia, serif !important;
        font-size: 2.05rem !important;
        font-weight: 800 !important;
        background: linear-gradient(90deg, #FFFFFF 0%, #BAE6FD 55%, #F3E5AB 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin: 0 0 0.35rem 0 !important;
        letter-spacing: 0.02em;
    }
    .home-hero p {
        font-family: 'DM Sans', sans-serif !important;
        font-size: 0.94rem !important;
        color: #E2E8F0 !important;
        margin: 0 !important;
        line-height: 1.5;
        font-weight: 400 !important;
    }
    .hero-pill {
        display: inline-block;
        background: rgba(56, 189, 248, 0.16);
        border: 1px solid rgba(212, 175, 55, 0.7);
        color: #F3E5AB !important;
        font-size: 0.71rem;
        font-weight: 700;
        padding: 0.22rem 0.78rem;
        border-radius: 999px;
        margin-bottom: 0.55rem;
        letter-spacing: 0.08em;
    }

    /* Semua Expander: Header Obsidian Navy + Teks Emas Terang, Isi Warm Ivory + Teks Hitam */
    div[data-testid="stExpander"] {
        background: linear-gradient(135deg, #081226 0%, #11294D 60%, #0E4D64 100%) !important;
        border: 1.8px solid #D4AF37 !important;
        border-radius: 14px !important;
        box-shadow: 0 8px 20px rgba(8, 18, 38, 0.14) !important;
        margin-bottom: 0.65rem !important;
    }
    div[data-testid="stExpander"] > details > summary {
        padding: 0.72rem 1.2rem !important;
    }
    div[data-testid="stExpander"] > details > summary,
    div[data-testid="stExpander"] > details > summary *,
    div[data-testid="stExpander"] summary p,
    div[data-testid="stExpander"] summary span,
    div[data-testid="stExpander"] summary svg {
        color: #F3E5AB !important;
        fill: #F3E5AB !important;
        font-weight: 700 !important;
        font-size: 0.94rem !important;
    }
    div[data-testid="stExpander"] > details > summary:hover * {
        color: #FFFFFF !important;
        fill: #FFFFFF !important;
    }
    div[data-testid="stExpanderDetails"] {
        background: #FCFBF7 !important;
        border-top: 1.5px solid #D4AF37 !important;
        border-radius: 0 0 12px 12px !important;
        padding: 1rem 1.2rem !important;
    }
    div[data-testid="stExpanderDetails"] label,
    div[data-testid="stExpanderDetails"] p {
        color: #081226 !important;
    }
    /* Elemen gelap di dalam expander (kotak Upload & Dropdown) memakai teks terang */
    div[data-testid="stExpanderDetails"] [data-testid="stFileUploaderDropzone"] {
        background-color: #1E293B !important;
        border: 1.5px dashed #D4AF37 !important;
    }
    div[data-testid="stExpanderDetails"] [data-testid="stFileUploaderDropzone"] *,
    div[data-testid="stExpanderDetails"] [data-testid="stFileUploaderDropzone"] span,
    div[data-testid="stExpanderDetails"] [data-testid="stFileUploaderDropzone"] small {
        color: #F8FAFC !important;
    }
    div[data-testid="stExpanderDetails"] [data-testid="stFileUploaderDropzone"] button {
        background-color: #0E4D64 !important;
        color: #F3E5AB !important;
        border: 1px solid #D4AF37 !important;
    }
    div[data-testid="stExpanderDetails"] [data-baseweb="select"] span {
        color: #FFFFFF !important;
    }

    /* Kartu Menu Utama */
    .menu-card {
        position: relative;
        background: linear-gradient(180deg, #FCFBF7 0%, #F4EFE4 100%);
        border: 1.5px solid #D6C7A9;
        border-top: 4px solid #0E4D64;
        border-radius: 16px;
        padding: 1.55rem 1.15rem 1.1rem 1.15rem;
        text-align: center;
        box-shadow: 0 8px 22px rgba(8, 18, 38, 0.09);
        margin-bottom: 0.5rem;
        min-height: 235px;
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: center;
        transition: all 0.25s cubic-bezier(0.22, 1, 0.36, 1);
    }
    .menu-card:hover {
        transform: translateY(-6px);
        border-color: #D4AF37;
        border-top: 4px solid #D4AF37;
        background: linear-gradient(180deg, #FFFDF9 0%, #FBF3DB 100%);
        box-shadow: 0 18px 34px -6px rgba(8, 18, 38, 0.22), 0 0 0 3px rgba(212, 175, 55, 0.32);
    }
    .menu-badge-klik {
        position: absolute;
        top: 10px;
        right: 10px;
        background: linear-gradient(135deg, #081226 0%, #0E4D64 100%);
        color: #F3E5AB !important;
        border: 1px solid #D4AF37;
        font-size: 0.65rem;
        font-weight: 800;
        padding: 0.16rem 0.55rem;
        border-radius: 999px;
        letter-spacing: 0.05em;
    }
    .menu-card:hover .menu-badge-klik {
        background: linear-gradient(135deg, #D97706 0%, #B45309 100%);
        color: #FFFFFF !important;
    }
    .menu-icon-wrap {
        width: 66px;
        height: 66px;
        background: linear-gradient(135deg, #081226 0%, #0E4D64 100%);
        border: 2px solid #D4AF37;
        border-radius: 18px;
        display: flex;
        align-items: center;
        justify-content: center;
        margin-bottom: 0.85rem;
        box-shadow: 0 8px 16px rgba(8, 18, 38, 0.22);
    }
    .menu-title {
        font-family: 'Cinzel', Georgia, serif;
        font-size: 1.03rem;
        font-weight: 700;
        color: #081226 !important;
        margin-bottom: 0.35rem;
    }
    .menu-desc {
        font-family: 'DM Sans', sans-serif;
        font-size: 0.81rem;
        color: #475569 !important;
        line-height: 1.44;
    }

    /* Semua Tombol (Reguler, Submit Form, Download): Latar Obsidian Navy + Teks Putih Terang */
    .stButton > button,
    [data-testid="stFormSubmitButton"] button,
    .stDownloadButton > button {
        background: linear-gradient(135deg, #081226 0%, #0E4D64 100%) !important;
        color: #FFFFFF !important;
        border: 1.5px solid #D4AF37 !important;
        border-radius: 11px !important;
        font-family: 'DM Sans', sans-serif !important;
        font-weight: 700 !important;
        font-size: 0.85rem !important;
        padding: 0.55rem 1rem !important;
        box-shadow: 0 5px 14px rgba(8, 18, 38, 0.18);
        transition: all 0.22s ease !important;
    }
    .stButton > button *,
    [data-testid="stFormSubmitButton"] button *,
    .stDownloadButton > button * {
        color: #FFFFFF !important;
    }
    .stButton > button:hover,
    [data-testid="stFormSubmitButton"] button:hover,
    .stDownloadButton > button:hover {
        background: linear-gradient(135deg, #B45309 0%, #D97706 50%, #F59E0B 100%) !important;
        border-color: #081226 !important;
        transform: translateY(-2px);
    }

    /* Header Sub-Modul */
    .subpage-header {
        background: linear-gradient(125deg, #FCFBF7 0%, #F4EFE4 100%);
        border: 1.5px solid #D6C7A9;
        border-left: 6px solid #081226;
        border-right: 1.5px solid #D4AF37;
        padding: 0.95rem 1.35rem;
        border-radius: 12px;
        margin-bottom: 1.1rem;
        box-shadow: 0 4px 12px rgba(15, 23, 42, 0.05);
    }
    .subpage-title {
        font-family: 'Cinzel', Georgia, serif !important;
        font-size: 1.24rem !important;
        font-weight: 700 !important;
        color: #081226 !important;
        margin: 0 0 0.2rem 0 !important;
    }
    .subpage-sub {
        font-size: 0.83rem !important;
        color: #475569 !important;
        margin: 0 !important;
        font-weight: 400 !important;
    }

    /* Kartu KPI Metrik */
    [data-testid="stMetric"] {
        background: linear-gradient(180deg, #FCFBF7 0%, #F3EDE0 100%);
        border: 1px solid #D6C7A9;
        border-top: 3px solid #D4AF37;
        padding: 0.9rem 1.1rem;
        border-radius: 12px;
        box-shadow: 0 4px 12px rgba(8, 18, 38, 0.06);
    }
    [data-testid="stMetricLabel"] {
        font-size: 0.72rem;
        font-weight: 700;
        color: #475569 !important;
        text-transform: uppercase;
        letter-spacing: 0.04em;
    }
    [data-testid="stMetricValue"] {
        font-size: 1.38rem;
        font-weight: 800;
        color: #081226 !important;
    }

    /* Kotak Info & Kotak Laporan */
    [data-testid="stAlert"] {
        background-color: #0F294A !important;
        border: 1px solid #D4AF37 !important;
    }
    [data-testid="stAlert"] p, [data-testid="stAlert"] li, [data-testid="stAlert"] strong {
        color: #F8FAFC !important;
    }
    .hydro-box {
        background: linear-gradient(135deg, #FCFBF7 0%, #F4EFE4 100%);
        border: 1.5px solid #D6C7A9;
        border-left: 6px solid #081226;
        padding: 1.25rem 1.45rem;
        border-radius: 12px;
        font-size: 0.93rem;
        color: #081226 !important;
        line-height: 1.7;
    }

    /* Paksa semua teks SVG di grafik Plotly berwarna gelap tajam */
    .js-plotly-plot .plotly text,
    .js-plotly-plot .plotly .gtitle,
    .js-plotly-plot .plotly .xtitle,
    .js-plotly-plot .plotly .ytitle,
    .js-plotly-plot .plotly .cbtitle text,
    .js-plotly-plot .plotly .cbtick text,
    .js-plotly-plot .plotly .xtick text,
    .js-plotly-plot .plotly .ytick text,
    .js-plotly-plot .plotly .legendtext {
        fill: #081226 !important;
    }

    .bottom-nav-divider {
        margin-top: 2rem;
        padding-top: 1.1rem;
        border-top: 1.5px solid #D6C7A9;
    }
</style>
""", unsafe_allow_html=True)

IKON_HYDRO = {
    "input_sumur": """<svg width="34" height="34" viewBox="0 0 48 48" fill="none">
        <rect x="9" y="6" width="30" height="36" rx="5" fill="#0E4D64" stroke="#D4AF37" stroke-width="2.2"/>
        <path d="M24 14 C24 14 17 23 17 28 C17 31.8 20.1 35 24 35 C27.9 35 31 31.8 31 28 C31 23 24 14 24 14 Z" fill="#38BDF8"/>
        <circle cx="33" cy="33" r="6.5" fill="#10B981" stroke="#FFFFFF" stroke-width="1.6"/>
        <path d="M33 30V36M30 33H36" stroke="#FFFFFF" stroke-width="2" stroke-linecap="round"/>
    </svg>""",
    "model_3d_mat": """<svg width="34" height="34" viewBox="0 0 48 48" fill="none">
        <polygon points="24,6 40,15 40,33 24,42 8,33 8,15" fill="#0E4D64" stroke="#D4AF37" stroke-width="2.2"/>
        <polyline points="8,15 24,24 40,15" fill="none" stroke="#FFFFFF" stroke-width="2"/>
        <polygon points="8,24 24,33 40,24 24,16" fill="#38BDF8" opacity="0.65"/>
        <line x1="24" y1="24" x2="24" y2="42" stroke="#FBBF24" stroke-width="2.2"/>
    </svg>""",
    "peta_aliran": """<svg width="34" height="34" viewBox="0 0 48 48" fill="none">
        <path d="M6 12L18 8L30 14L42 10V36L30 40L18 34L6 38V12Z" fill="#BAE6FD" stroke="#FFFFFF" stroke-width="2.2"/>
        <path d="M12 20 Q24 15 36 22" fill="none" stroke="#081226" stroke-width="2.4"/>
        <polygon points="37,22 31,18 32,25" fill="#E11D48"/>
        <path d="M12 30 Q24 25 36 32" fill="none" stroke="#081226" stroke-width="2.4"/>
    </svg>""",
    "hidrokimia": """<svg width="34" height="34" viewBox="0 0 48 48" fill="none">
        <polygon points="24,6 42,38 6,38" fill="#0E4D64" stroke="#D4AF37" stroke-width="2.2"/>
        <circle cx="24" cy="24" r="4" fill="#38BDF8"/>
        <circle cx="18" cy="32" r="3.5" fill="#FBBF24"/>
        <circle cx="30" cy="31" r="3.5" fill="#34D399"/>
    </svg>""",
    "pumping": """<svg width="34" height="34" viewBox="0 0 48 48" fill="none">
        <rect x="8" y="8" width="32" height="32" rx="6" fill="#0E4D64" stroke="#E2E8F0" stroke-width="2"/>
        <polyline points="12,16 20,24 28,30 38,35" fill="none" stroke="#FBBF24" stroke-width="3" stroke-linecap="round"/>
        <circle cx="20" cy="24" r="3" fill="#38BDF8"/>
        <circle cx="28" cy="30" r="3" fill="#38BDF8"/>
    </svg>""",
    "laporan_hydro": """<svg width="34" height="34" viewBox="0 0 48 48" fill="none">
        <path d="M12 6H30L38 14V42H12V6Z" fill="#F8FAFC" stroke="#D4AF37" stroke-width="2.2"/>
        <line x1="17" y1="20" x2="32" y2="20" stroke="#081226" stroke-width="2.4"/>
        <line x1="17" y1="27" x2="32" y2="27" stroke="#0E4D64" stroke-width="2.2"/>
        <line x1="17" y1="34" x2="26" y2="34" stroke="#0E4D64" stroke-width="2.2"/>
    </svg>"""
}


def render_header_modul(judul_modul, subjudul_modul):
    st.markdown(f"""
    <div class="subpage-header">
        <p class="subpage-title">{judul_modul}</p>
        <p class="subpage-sub">{subjudul_modul}</p>
    </div>
    """, unsafe_allow_html=True)


def render_tombol_kembali_bawah():
    st.markdown("<div class='bottom-nav-divider'></div>", unsafe_allow_html=True)
    col_l, col_mid, col_r = st.columns([1.5, 2, 1.5])
    with col_mid:
        st.button(
            "← Kembali ke Beranda Menu HydroGeo",
            key=f"back_bottom_{st.session_state.modul_aktif}",
            on_click=buka_modul,
            args=("home",),
            use_container_width=True
        )


# ==============================================================================
# BAGIAN KONTROL UTAMA: HERO BANNER JUDUL & BAR SUMBER DATA (KLIK UNTUK BUKA)
# ==============================================================================

df_sumur_default, df_pump_default = buat_dataset_contoh_hydro()

if st.session_state.modul_aktif == "home":
    st.markdown(f"""
    <div class="home-hero">
        <div class="home-hero-logo">{LOGO_HYDRO_SVG}</div>
        <div>
            <span class="hero-pill">ENTERPRISE HYDROGEOLOGY &amp; GROUNDWATER MODELING SUITE</span>
            <h1>HydroGeo Analyzer</h1>
            <p>Platform terpadu pemetaan muka air tanah (water table), pemodelan akuifer 3D interaktif, analisis hidrokimia Diagram Piper, dan uji pemompaan Cooper-Jacob.</p>
        </div>
    </div>
    """, unsafe_allow_html=True)

with st.expander(f"🗄️ ATUR SUMBER DATA & FILTER AKUIFER  |  Aktif: {st.session_state.mode_sumber}  (Klik untuk Buka/Tutup)", expanded=False):
    c_src, c_flt1, c_flt2 = st.columns([1.3, 1, 1], gap="medium")

    with c_src:
        opsi_sumber = [
            "Data Contoh (Cekungan Jatinangor)",
            "Data Input Lapangan Mandiri",
            "Unggah File CSV/Excel"
        ]
        idx_s = opsi_sumber.index(st.session_state.mode_sumber) if st.session_state.mode_sumber in opsi_sumber else 0
        sumber_data = st.radio("1. Pilih Sumber Dataset:", opsi_sumber, index=idx_s, key="radio_sumber_utama")
        st.session_state.mode_sumber = sumber_data

    df_s_mentah, df_p_mentah = df_sumur_default, df_pump_default
    if sumber_data == "Data Input Lapangan Mandiri":
        df_s_mentah = st.session_state.df_sumur_mandiri
        df_p_mentah = st.session_state.df_pump_mandiri
    elif sumber_data == "Unggah File CSV/Excel":
        u1, u2 = st.columns(2)
        f_s = u1.file_uploader("Unggah Data Sumur & Hidrokimia (CSV/XLSX)", type=["csv", "xlsx"], key="up_sumur")
        f_p = u2.file_uploader("Unggah Data Pumping Test (Opsional)", type=["csv", "xlsx"], key="up_pump")
        try:
            if f_s is not None:
                df_s_mentah = pd.read_csv(f_s) if f_s.name.endswith(".csv") else pd.read_excel(f_s)
            if f_p is not None:
                df_p_mentah = pd.read_csv(f_p) if f_p.name.endswith(".csv") else pd.read_excel(f_p)
        except Exception as err:
            st.error(f"Gagal membaca file: {err}")
            st.stop()

    try:
        df_sumur_bersih = bersihkan_dan_hitung_hidrogeologi(df_s_mentah)
    except ValueError as err_v:
        st.error(f"Validasi Kolom Gagal: {err_v}")
        st.stop()

    with c_flt1:
        semua_akuifer = sorted(df_sumur_bersih["Sistem_Akuifer"].unique().tolist())
        pilih_akuifer = st.multiselect("2. Filter Sistem Akuifer:", semua_akuifer, default=semua_akuifer, key="flt_akuifer")

    with c_flt2:
        semua_jenis_titik = sorted(df_sumur_bersih["Jenis_Titik"].unique().tolist())
        pilih_jenis_titik = st.multiselect("3. Filter Jenis Titik Air:", semua_jenis_titik, default=semua_jenis_titik, key="flt_jenis")

df_sumur_filt = df_sumur_bersih[
    (df_sumur_bersih["Sistem_Akuifer"].isin(pilih_akuifer)) &
    (df_sumur_bersih["Jenis_Titik"].isin(pilih_jenis_titik))
].copy()


# ==============================================================================
# ROUTING HALAMAN UTAMA (BERANDA SUPER-APP & 6 MODUL ANALISIS HIDROGEOLOGI)
# ==============================================================================

if st.session_state.modul_aktif == "home":
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Titik Sumur & Mata Air", f"{len(df_sumur_filt)} Titik", f"Mode: {st.session_state.mode_sumber.split(' (')[0]}")
    if not df_sumur_filt.empty:
        m2.metric("Elevasi MAT (Head)", f"{df_sumur_filt['Head_MAT_mdpl'].min():.1f}–{df_sumur_filt['Head_MAT_mdpl'].max():.1f} mdpl", f"DTW Rata² {df_sumur_filt['Kedalaman_MAT_m'].mean():.1f} m")
        m3.metric("TDS & pH Rata-Rata", f"{df_sumur_filt['TDS_mgL'].mean():.0f} mg/L", f"pH {df_sumur_filt['pH'].mean():.2f}")
        fas_mode = df_sumur_filt["Fasies_Hidrokimia"].mode()[0]
        m4.metric("Fasies Hidrokimia", fas_mode, f"{(df_sumur_filt['Status_Kualitas_Air']=='Layak / Memenuhi Baku Mutu').sum()} Titik Layak")

    st.markdown("### Pilih Layanan Analisis Hidrogeologi (Klik Salah Satu Kartu Modul)")

    daftar_menu = [
        ("input_sumur", "Input Sumur & Mata Air", "Catat & simpan koordinat sumur/mata air, elevasi, kedalaman MAT, pH, TDS, dan ion kimia lalu langsung olah.", "Buka Buku Sumur →"),
        ("model_3d_mat", "Model 3D Muka Air Tanah", "Visualisasi 3D permukaan topografi, bidang water table di bawah tanah, tiang sumur, dan arah aliran 360°.", "Buka Tampilan 3D →"),
        ("peta_aliran", "Peta Kontur MAT & Aliran", "Peta kontur hydraulic head (mdpl), kedalaman muka air tanah, dan vektor arah aliran airtanah Darcy.", "Buka Peta Aliran →"),
        ("hidrokimia", "Hidrokimia & Diagram Piper", "Konversi meq/L, uji keseimbangan ion (CBE%), Diagram Piper trilinear, dan evaluasi baku mutu air.", "Buka Hidrokimia →"),
        ("pumping", "Uji Pemompaan (Pumping Test)", "Perhitungan Transmisivitas (T), Konduktivitas Hidraulik (K), dan Storativitas (S) Cooper-Jacob.", "Buka Pumping Test →"),
        ("laporan_hydro", "Sintesis & Ekspor Laporan", "Kesimpulan hidrogeologi regional otomatis dalam bahasa Indonesia dan unduh laporan/data bersih.", "Buka Laporan →"),
    ]

    for baris in range(2):
        cols = st.columns(3, gap="large")
        for kolom_idx in range(3):
            idx = baris * 3 + kolom_idx
            kode, judul, deskripsi, label_tombol = daftar_menu[idx]
            with cols[kolom_idx]:
                st.markdown(f"""
                <div class="menu-card">
                    <span class="menu-badge-klik">KLIK MODUL ↗</span>
                    <div class="menu-icon-wrap">{IKON_HYDRO[kode]}</div>
                    <div class="menu-title">{judul}</div>
                    <div class="menu-desc">{deskripsi}</div>
                </div>
                """, unsafe_allow_html=True)
                st.button(label_tombol, key=f"btn_{kode}", on_click=buka_modul, args=(kode,), use_container_width=True)


# --- MODUL 1: INPUT SUMUR, MATA AIR & HIDROKIMIA ---
elif st.session_state.modul_aktif == "input_sumur":
    render_header_modul(
        "Buku Lapangan Hidrogeologi — Input, Simpan & Olah Langsung",
        "Catat data sumur bor, sumur gali, atau mata air beserta elevasi, kedalaman muka air tanah, dan parameter kualitas air"
    )

    tab_in, tab_olah = st.tabs([
        "1. Formulir Input & Tabel Data Sumur Tersimpan",
        "2. Olah Langsung Peta Muka Air Tanah & Hidrokimia"
    ])

    with tab_in:
        c_form, c_tbl = st.columns([1.05, 1.35], gap="large")
        with c_form:
            st.markdown("##### Tambah Titik Sumur / Mata Air Baru")
            with st.form("form_hydro_lapangan", clear_on_submit=False):
                f1, f2 = st.columns(2)
                urutan_next = len(st.session_state.df_sumur_mandiri) + 1
                in_kode = f1.text_input("Kode Titik (BH / SW / SP):", value=f"BH-{urutan_next:02d}")
                in_jenis = f2.selectbox("Jenis Titik Air:", ["Sumur Bor", "Sumur Gali", "Mata Air"])

                c1, c2 = st.columns(2)
                in_x = c1.number_input("Koordinat Easting / X (m):", value=350.0 + urutan_next * 150.0, step=10.0)
                in_y = c2.number_input("Koordinat Northing / Y (m):", value=1100.0 - urutan_next * 120.0, step=10.0)

                h1, h2 = st.columns(2)
                in_elev = h1.number_input("Elevasi Permukaan (mdpl):", value=755.0, step=1.0)
                in_dtw = h2.number_input("Kedalaman Muka Air Tanah / DTW (m):", min_value=0.0, value=9.5, step=0.2)

                in_akuifer = st.text_input("Sistem Akuifer / Formasi:", value="Endapan Vulkanik Muda")

                st.markdown("**Parameter Fisika-Kimia Lapangan**")
                k1, k2, k3 = st.columns(3)
                in_ph = k1.number_input("pH Air:", min_value=0.0, max_value=14.0, value=7.1, step=0.1)
                in_tds = k2.number_input("TDS (mg/L):", min_value=0.0, value=230.0, step=10.0)
                in_suhu = k3.number_input("Suhu (°C):", value=25.2, step=0.2)

                with st.expander("Parameter Ion Utama (mg/L) — Opsional untuk Diagram Piper"):
                    i1, i2, i3, i4 = st.columns(4)
                    in_ca = i1.number_input("Ca²⁺ (mg/L):", value=38.0)
                    in_mg = i2.number_input("Mg²⁺ (mg/L):", value=14.0)
                    in_na = i3.number_input("Na⁺ (mg/L):", value=28.0)
                    in_k = i4.number_input("K⁺ (mg/L):", value=6.0)
                    a1, a2, a3 = st.columns(3)
                    in_hco3 = a1.number_input("HCO₃⁻ (mg/L):", value=185.0)
                    in_so4 = a2.number_input("SO₄²⁻ (mg/L):", value=24.0)
                    in_cl = a3.number_input("Cl⁻ (mg/L):", value=22.0)

                in_catatan = st.text_input("Catatan Lapangan:", value="Pengukuran langsung di lapangan")
                klik_simpan = st.form_submit_button("Simpan ke Buku Hidrogeologi & Aktifkan", use_container_width=True)

            if klik_simpan:
                kode_ok = in_kode.strip().upper()
                if not kode_ok:
                    st.error("Kode titik air tidak boleh kosong.")
                else:
                    df_baru = st.session_state.df_sumur_mandiri.copy()
                    row_baru = {
                        "Kode_Titik": kode_ok, "Jenis_Titik": in_jenis,
                        "X": float(in_x), "Y": float(in_y),
                        "Elevasi_mdpl": float(in_elev), "Kedalaman_MAT_m": float(in_dtw),
                        "Sistem_Akuifer": in_akuifer.strip() or "Akuifer Bebas",
                        "pH": float(in_ph), "TDS_mgL": float(in_tds), "EC_uScm": round(float(in_tds) * 1.54, 1),
                        "Suhu_C": float(in_suhu),
                        "Ca_mgL": float(in_ca), "Mg_mgL": float(in_mg), "Na_mgL": float(in_na), "K_mgL": float(in_k),
                        "HCO3_mgL": float(in_hco3), "SO4_mgL": float(in_so4), "Cl_mgL": float(in_cl),
                        "Catatan": in_catatan.strip() or "-"
                    }
                    if kode_ok in df_baru["Kode_Titik"].values:
                        df_baru.loc[df_baru["Kode_Titik"] == kode_ok, list(row_baru.keys())] = list(row_baru.values())
                    else:
                        df_baru = pd.concat([df_baru, pd.DataFrame([row_baru])], ignore_index=True)

                    st.session_state.df_sumur_mandiri = df_baru
                    st.session_state.mode_sumber = "Data Input Lapangan Mandiri"
                    simpan_data_hydro_ke_disk(df_baru, st.session_state.df_pump_mandiri)
                    head_hitung = float(in_elev) - float(in_dtw)
                    st.success(f"Titik **{kode_ok}** (Head MAT = **{head_hitung:.1f} mdpl**, TDS = {in_tds} mg/L) berhasil disimpan!")
                    st.rerun()

        with c_tbl:
            st.markdown("##### Tabel Titik Sumur & Mata Air Tersimpan (Dapat Diedit Langsung)")
            df_edit = st.data_editor(
                st.session_state.df_sumur_mandiri,
                num_rows="dynamic",
                use_container_width=True,
                height=360,
                key="editor_sumur_mandiri"
            )
            b1, b2 = st.columns(2)
            if b1.button("Simpan Perubahan Tabel", use_container_width=True):
                st.session_state.df_sumur_mandiri = df_edit
                st.session_state.mode_sumber = "Data Input Lapangan Mandiri"
                simpan_data_hydro_ke_disk(df_edit, st.session_state.df_pump_mandiri)
                st.success("Perubahan tabel berhasil disimpan!")
                st.rerun()
            b2.download_button(
                "Unduh CSV Data Sumur",
                df_edit.to_csv(index=False).encode("utf-8"),
                "Data_Sumur_Hidrogeologi.csv",
                "text/csv",
                use_container_width=True
            )

    with tab_olah:
        df_olah = bersihkan_dan_hitung_hidrogeologi(st.session_state.df_sumur_mandiri)
        if len(df_olah) < 3:
            st.warning("Tambahkan minimal 3 titik sumur/mata air untuk membentuk kontur muka air tanah.")
        else:
            info_al = hitung_grid_aliran_airtanah(df_olah, resolusi=40)
            om1, om2, om3, om4 = st.columns(4)
            om1.metric("Jumlah Titik", f"{len(df_olah)} Titik")
            om2.metric("Arah Aliran Airtanah", f"N {info_al['arah_aliran_deg']}° E", f"Gradien {info_al['gradien_rata']}")
            om3.metric("Head Tertinggi", f"{df_olah['Head_MAT_mdpl'].max():.1f} mdpl")
            om4.metric("Head Terendah", f"{df_olah['Head_MAT_mdpl'].min():.1f} mdpl")

            fig_l = go.Figure()
            fig_l.add_trace(go.Contour(
                x=info_al["gx"], y=info_al["gy"], z=info_al["zz_head"],
                colorscale="Blues", contours=dict(showlabels=True, labelfont=dict(size=10, color="#081226")),
                colorbar=dict(title=dict(text="Head MAT (mdpl)", font=dict(color="#081226")), tickfont=dict(color="#081226"))
            ))
            fig_l.add_trace(go.Scatter(
                x=df_olah["X"], y=df_olah["Y"], mode="markers+text",
                text=df_olah["Kode_Titik"], textposition="top center",
                marker=dict(size=10, color="#E11D48", line=dict(width=1.5, color="#FFFFFF")),
                name="Titik Sumur"
            ))
            fig_l.update_layout(
                title=dict(text="Peta Kontur Muka Air Tanah (Hydraulic Head) Hasil Input Lapangan", font=dict(color="#081226")),
                font=dict(color="#081226"),
                xaxis_title="Easting / X (m)", yaxis_title="Northing / Y (m)",
                yaxis=dict(scaleanchor="x", scaleratio=1), height=480, plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF"
            )
            st.plotly_chart(fig_l, use_container_width=True)

    render_tombol_kembali_bawah()


# --- MODUL 2: MODEL 3D MUKA AIR TANAH & AKUIFER INTERAKTIF ---
elif st.session_state.modul_aktif == "model_3d_mat":
    render_header_modul(
        "Model 3D Muka Air Tanah (Water Table) & Akuifer Interaktif",
        "Putar 360°, zoom, dan inspeksi permukaan topografi di atas bidang muka air tanah bawah permukaan serta kolom sumur"
    )

    if len(df_sumur_filt) < 3:
        st.warning("Minimal diperlukan 3 titik sumur/mata air pada filter untuk membangun model 3D.")
    else:
        c_ctrl3d, c_viz3d = st.columns([1, 2.7], gap="large")
        with c_ctrl3d:
            st.markdown("##### Pengaturan Visual 3D")
            ve_hydro = st.slider("Vertical Exaggeration (VE):", 1.0, 15.0, 6.0, 0.5)
            opasitas_tanah = st.slider("Transparansi Permukaan Tanah:", 0.15, 0.85, 0.42, 0.05)
            opasitas_air = st.slider("Opasitas Bidang Muka Air Tanah:", 0.50, 1.0, 0.90, 0.05)
            tampil_tiang_sumur = st.checkbox("Tampilkan Kolom Sumur (Boreholes)", value=True)
            tampil_panah_aliran = st.checkbox("Tampilkan Vektor Aliran Airtanah", value=True)

            st.info(
                "**Kontrol Mouse 3D:**\n"
                "- **Klik Kiri + Geser:** Putar 360°\n"
                "- **Scroll Roda:** Zoom In / Out\n"
                "- **Klik Kanan + Geser:** Geser (Pan)"
            )

        with c_viz3d:
            grid3d = hitung_grid_aliran_airtanah(df_sumur_filt, resolusi=45)
            if grid3d is not None:
                xx, yy = grid3d["xx"], grid3d["yy"]
                zz_topo, zz_head = grid3d["zz_topo"], grid3d["zz_head"]

                fig3d = go.Figure()

                fig3d.add_trace(go.Surface(
                    x=xx, y=yy, z=zz_topo,
                    colorscale=[[0, "#A7F3D0"], [0.5, "#FDE68A"], [1, "#D97706"]],
                    opacity=opasitas_tanah,
                    showscale=False,
                    name="Permukaan Topografi",
                    hovertemplate="Topografi<br>X: %{x:.0f} m<br>Y: %{y:.0f} m<br>Elevasi: %{z:.1f} mdpl<extra></extra>"
                ))

                fig3d.add_trace(go.Surface(
                    x=xx, y=yy, z=zz_head,
                    colorscale="Blues",
                    opacity=opasitas_air,
                    colorbar=dict(
                        title=dict(text="Head MAT (mdpl)", font=dict(color="#081226")),
                        tickfont=dict(color="#081226"),
                        len=0.6
                    ),
                    name="Muka Air Tanah (Water Table)",
                    hovertemplate="Muka Air Tanah<br>X: %{x:.0f} m<br>Y: %{y:.0f} m<br>Head: %{z:.1f} mdpl<extra></extra>"
                ))

                if tampil_tiang_sumur:
                    bx, by, bz = [], [], []
                    for _, r in df_sumur_filt.iterrows():
                        bx.extend([r["X"], r["X"], None])
                        by.extend([r["Y"], r["Y"], None])
                        bz.extend([r["Elevasi_mdpl"], r["Head_MAT_mdpl"], None])
                    fig3d.add_trace(go.Scatter3d(
                        x=bx, y=by, z=bz,
                        mode="lines",
                        line=dict(color="#081226", width=5),
                        name="Kedalaman MAT (DTW)"
                    ))

                fig3d.add_trace(go.Scatter3d(
                    x=df_sumur_filt["X"], y=df_sumur_filt["Y"], z=df_sumur_filt["Elevasi_mdpl"] + 0.5,
                    mode="markers+text",
                    text=df_sumur_filt["Kode_Titik"],
                    textposition="top center",
                    textfont=dict(size=10, color="#081226"),
                    marker=dict(size=5.5, color="#E11D48", line=dict(width=1.2, color="#FFFFFF")),
                    name="Mulut Sumur / Mata Air"
                ))

                fig3d.add_trace(go.Scatter3d(
                    x=df_sumur_filt["X"], y=df_sumur_filt["Y"], z=df_sumur_filt["Head_MAT_mdpl"],
                    mode="markers",
                    marker=dict(size=5.5, color="#0284C7", symbol="diamond"),
                    customdata=df_sumur_filt[["Kode_Titik", "Kedalaman_MAT_m", "TDS_mgL", "Fasies_Hidrokimia"]],
                    hovertemplate=(
                        "<b>%{customdata[0]}</b><br>"
                        "Head MAT: %{z:.1f} mdpl (DTW: %{customdata[1]} m)<br>"
                        "TDS: %{customdata[2]} mg/L | %{customdata[3]}<extra></extra>"
                    ),
                    name="Titik Muka Air Tanah"
                ))

                if tampil_panah_aliran:
                    step = 6
                    sub_x = xx[::step, ::step]
                    sub_y = yy[::step, ::step]
                    sub_z = zz_head[::step, ::step] + 0.4
                    sub_vx = grid3d["vx"][::step, ::step]
                    sub_vy = grid3d["vy"][::step, ::step]
                    norm = np.maximum(np.sqrt(sub_vx**2 + sub_vy**2), 1e-6)
                    skala_panah = max((xx.max() - xx.min()) * 0.055, 45.0)

                    ax_l, ay_l, az_l = [], [], []
                    for i in range(sub_x.shape[0]):
                        for j in range(sub_x.shape[1]):
                            x0, y0, z0 = sub_x[i, j], sub_y[i, j], sub_z[i, j]
                            x1 = x0 + (sub_vx[i, j] / norm[i, j]) * skala_panah
                            y1 = y0 + (sub_vy[i, j] / norm[i, j]) * skala_panah
                            ax_l.extend([x0, x1, None])
                            ay_l.extend([y0, y1, None])
                            az_l.extend([z0, z0, None])
                    fig3d.add_trace(go.Scatter3d(
                        x=ax_l, y=ay_l, z=az_l,
                        mode="lines",
                        line=dict(color="#D97706", width=4),
                        name="Vektor Aliran Airtanah"
                    ))

                bentang_xy = max(xx.max() - xx.min(), 400.0)
                z_span = max(zz_topo.max() - zz_head.min(), 20.0)
                aspect_z = np.clip((z_span / bentang_xy) * ve_hydro, 0.25, 1.5)

                fig3d.update_layout(
                    title=dict(text="Model 3D Topografi & Bidang Muka Air Tanah (Putar 360°)", font=dict(size=15, color="#081226")),
                    font=dict(color="#081226"),
                    scene=dict(
                        xaxis=dict(title=dict(text="Easting / X (m)", font=dict(color="#081226")), tickfont=dict(color="#081226"), gridcolor="#CBD5E1"),
                        yaxis=dict(title=dict(text="Northing / Y (m)", font=dict(color="#081226")), tickfont=dict(color="#081226"), gridcolor="#CBD5E1"),
                        zaxis=dict(title=dict(text="Elevasi (mdpl)", font=dict(color="#081226")), tickfont=dict(color="#081226"), gridcolor="#CBD5E1"),
                        aspectmode="manual",
                        aspectratio=dict(x=1.15, y=1.15, z=float(aspect_z)),
                        bgcolor="#F8FAFC",
                        camera=dict(eye=dict(x=1.45, y=-1.45, z=0.95))
                    ),
                    paper_bgcolor="#FFFFFF",
                    margin=dict(l=10, r=10, t=48, b=15),
                    height=610,
                    legend=dict(orientation="h", y=-0.06, font=dict(size=11, color="#081226"))
                )
                st.plotly_chart(fig3d, use_container_width=True)

    render_tombol_kembali_bawah()


# --- MODUL 3: PETA KONTUR MUKA AIR TANAH & ARAH ALIRAN DARCY ---
elif st.session_state.modul_aktif == "peta_aliran":
    render_header_modul(
        "Peta Kontur Muka Air Tanah (Hydraulic Head) & Arah Aliran Airtanah",
        "Analisis jaringan aliran airtanah (Flow Net) berdasarkan Hukum Darcy dari zona imbuhan (recharge) ke lepasan (discharge)"
    )

    if len(df_sumur_filt) < 3:
        st.warning("Minimal diperlukan 3 titik sumur/mata air untuk interpolasi kontur.")
    else:
        grid_aliran = hitung_grid_aliran_airtanah(df_sumur_filt, resolusi=55)
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Arah Aliran Dominan", f"N {grid_aliran['arah_aliran_deg']}° E")
        k2.metric("Gradien Hidraulik (i)", f"{grid_aliran['gradien_rata']} m/m")
        k3.metric("Head Maksimum (Recharge)", f"{df_sumur_filt['Head_MAT_mdpl'].max():.1f} mdpl")
        k4.metric("Head Minimum (Discharge)", f"{df_sumur_filt['Head_MAT_mdpl'].min():.1f} mdpl")

        jenis_kontur = st.radio(
            "Pilih Variabel Peta Kontur:",
            ["Elevasi Muka Air Tanah / Hydraulic Head (mdpl)", "Kedalaman Muka Air Tanah / Depth to Water (m)", "Sebaran TDS (mg/L)"],
            horizontal=True
        )

        fig_peta = go.Figure()

        if jenis_kontur == "Elevasi Muka Air Tanah / Hydraulic Head (mdpl)":
            fig_peta.add_trace(go.Contour(
                x=grid_aliran["gx"], y=grid_aliran["gy"], z=grid_aliran["zz_head"],
                colorscale="Blues",
                contours=dict(showlabels=True, labelfont=dict(size=10, color="#081226")),
                colorbar=dict(title=dict(text="Head (mdpl)", font=dict(color="#081226")), tickfont=dict(color="#081226"))
            ))
            step = 5
            xx, yy = grid_aliran["xx"][::step, ::step], grid_aliran["yy"][::step, ::step]
            vx, vy = grid_aliran["vx"][::step, ::step], grid_aliran["vy"][::step, ::step]
            norm = np.maximum(np.sqrt(vx**2 + vy**2), 1e-6)
            panjang = max((grid_aliran["gx"].max() - grid_aliran["gx"].min()) * 0.045, 35.0)
            for i in range(xx.shape[0]):
                for j in range(xx.shape[1]):
                    x0, y0 = xx[i, j], yy[i, j]
                    x1 = x0 + (vx[i, j] / norm[i, j]) * panjang
                    y1 = y0 + (vy[i, j] / norm[i, j]) * panjang
                    fig_peta.add_annotation(
                        x=x1, y=y1, ax=x0, ay=y0,
                        xref="x", yref="y", axref="x", ayref="y",
                        showarrow=True, arrowhead=2, arrowsize=1.1, arrowwidth=1.6, arrowcolor="#D97706"
                    )
        elif jenis_kontur == "Kedalaman Muka Air Tanah / Depth to Water (m)":
            zz_dtw = grid_aliran["zz_topo"] - grid_aliran["zz_head"]
            fig_peta.add_trace(go.Contour(
                x=grid_aliran["gx"], y=grid_aliran["gy"], z=zz_dtw,
                colorscale="Tealgrn",
                contours=dict(showlabels=True, labelfont=dict(size=10, color="#081226")),
                colorbar=dict(title=dict(text="DTW (m)", font=dict(color="#081226")), tickfont=dict(color="#081226"))
            ))
        else:
            pts = df_sumur_filt[["X", "Y", "TDS_mgL"]].to_numpy(dtype=float)
            grid_xy = np.column_stack((grid_aliran["xx"].ravel(), grid_aliran["yy"].ravel()))
            dist_sq = np.sum((grid_xy[:, None, :] - pts[None, :, :2]) ** 2, axis=2)
            w = 1.0 / np.maximum(dist_sq, 1e-2)
            zz_tds = ((w @ pts[:, 2]) / w.sum(axis=1)).reshape(grid_aliran["xx"].shape)
            fig_peta.add_trace(go.Contour(
                x=grid_aliran["gx"], y=grid_aliran["gy"], z=zz_tds,
                colorscale="YlOrRd",
                contours=dict(showlabels=True, labelfont=dict(size=10, color="#081226")),
                colorbar=dict(title=dict(text="TDS (mg/L)", font=dict(color="#081226")), tickfont=dict(color="#081226"))
            ))

        fig_peta.add_trace(go.Scatter(
            x=df_sumur_filt["X"], y=df_sumur_filt["Y"],
            mode="markers+text",
            text=df_sumur_filt["Kode_Titik"],
            textposition="top center",
            textfont=dict(size=10, color="#081226"),
            marker=dict(size=10, color="#E11D48", line=dict(width=1.5, color="#FFFFFF")),
            customdata=df_sumur_filt[["Jenis_Titik", "Elevasi_mdpl", "Kedalaman_MAT_m", "Head_MAT_mdpl", "TDS_mgL"]],
            hovertemplate=(
                "<b>%{text}</b> (%{customdata[0]})<br>"
                "Elevasi: %{customdata[1]} mdpl | DTW: %{customdata[2]} m<br>"
                "Head MAT: %{customdata[3]} mdpl | TDS: %{customdata[4]} mg/L<extra></extra>"
            ),
            name="Titik Pengamatan"
        ))

        fig_peta.update_layout(
            title=dict(text=f"Peta Hidrogeologi — {jenis_kontur}", font=dict(size=15, color="#081226")),
            font=dict(color="#081226"),
            xaxis=dict(title=dict(text="Easting / X (m)", font=dict(color="#081226")), tickfont=dict(color="#081226")),
            yaxis=dict(title=dict(text="Northing / Y (m)", font=dict(color="#081226")), tickfont=dict(color="#081226"), scaleanchor="x", scaleratio=1),
            plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF", height=560
        )
        st.plotly_chart(fig_peta, use_container_width=True)

    render_tombol_kembali_bawah()


# --- MODUL 4: HIDROKIMIA & DIAGRAM PIPER ---
elif st.session_state.modul_aktif == "hidrokimia":
    render_header_modul(
        "Analisis Hidrokimia Airtanah & Diagram Piper",
        "Penentuan fasies hidrokimia (meq/L), uji keseimbangan ion (Charge Balance Error), dan evaluasi kelayakan air minum"
    )

    c1, c2 = st.columns([1.25, 1], gap="large")
    with c1:
        fig_piper = go.Figure()

        h = math.sqrt(3) / 2.0
        fig_piper.add_trace(go.Scatter(
            x=[0, 1, 0.5, 0], y=[0, 0, h, 0], mode="lines",
            line=dict(color="#081226", width=2), showlegend=False, hoverinfo="skip"
        ))
        off_x = 1.2
        fig_piper.add_trace(go.Scatter(
            x=[off_x, off_x + 1, off_x + 0.5, off_x], y=[0, 0, h, 0], mode="lines",
            line=dict(color="#081226", width=2), showlegend=False, hoverinfo="skip"
        ))
        dx_c = 1.1
        dy_b = 0.18
        fig_piper.add_trace(go.Scatter(
            x=[dx_c, dx_c + 0.5, dx_c, dx_c - 0.5, dx_c],
            y=[dy_b, dy_b + h, dy_b + 2 * h, dy_b + h, dy_b],
            mode="lines", line=dict(color="#0E4D64", width=2.2), showlegend=False, hoverinfo="skip"
        ))

        kat_x, kat_y, ani_x, ani_y, dia_x, dia_y = [], [], [], [], [], []
        for _, r in df_sumur_filt.iterrows():
            mg_p = r["Pct_Mg"] / 100.0
            nak_p = r["Pct_NaK"] / 100.0
            so4_p = r["Pct_SO4"] / 100.0
            cl_p = r["Pct_Cl"] / 100.0

            kx = nak_p + 0.5 * mg_p
            ky = mg_p * h
            kat_x.append(kx)
            kat_y.append(ky)

            ax = off_x + cl_p + 0.5 * so4_p
            ay = so4_p * h
            ani_x.append(ax)
            ani_y.append(ay)

            u = nak_p + mg_p
            v = so4_p + cl_p
            px_d = dx_c + 0.5 * (v - u)
            py_d = dy_b + h * (u + v)
            dia_x.append(px_d)
            dia_y.append(py_d)

        fig_piper.add_trace(go.Scatter(
            x=kat_x, y=kat_y, mode="markers", name="Kation",
            text=df_sumur_filt["Kode_Titik"],
            marker=dict(size=8, color="#1D4ED8", line=dict(width=1, color="#FFFFFF"))
        ))
        fig_piper.add_trace(go.Scatter(
            x=ani_x, y=ani_y, mode="markers", name="Anion",
            text=df_sumur_filt["Kode_Titik"],
            marker=dict(size=8, color="#0D9488", line=dict(width=1, color="#FFFFFF"))
        ))
        fig_piper.add_trace(go.Scatter(
            x=dia_x, y=dia_y, mode="markers+text", name="Fasies Air (Diamond)",
            text=df_sumur_filt["Kode_Titik"], textposition="top center", textfont=dict(size=9, color="#081226"),
            marker=dict(size=10, color="#E11D48", symbol="diamond", line=dict(width=1.2, color="#FFFFFF"))
        ))

        anotasi = [
            ("Ca²⁺", 0, -0.08), ("Na⁺ + K⁺", 1, -0.08), ("Mg²⁺", 0.5, h + 0.07),
            ("HCO₃⁻", off_x, -0.08), ("Cl⁻", off_x + 1, -0.08), ("SO₄²⁻", off_x + 0.5, h + 0.07),
            ("SO₄²⁻ + Cl⁻", dx_c, dy_b + 2 * h + 0.08), ("Ca²⁺ + Mg²⁺", dx_c, dy_b - 0.08)
        ]
        for txt, ax_p, ay_p in anotasi:
            fig_piper.add_annotation(x=ax_p, y=ay_p, text=f"<b>{txt}</b>", showarrow=False, font=dict(size=11, color="#081226"))

        fig_piper.update_layout(
            title=dict(text="Diagram Trilinear Piper — Klasifikasi Fasies Hidrokimia", font=dict(size=15, color="#081226")),
            font=dict(color="#081226"),
            xaxis=dict(range=[-0.15, 2.35], visible=False, scaleanchor="y", scaleratio=1),
            yaxis=dict(range=[-0.18, 2.1], visible=False),
            plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF", height=540,
            legend=dict(orientation="h", y=-0.05, font=dict(color="#081226"))
        )
        st.plotly_chart(fig_piper, use_container_width=True)

    with c2:
        st.markdown("##### Evaluasi Baku Mutu & Fasies Hidrokimia")
        fig_tds = px.bar(
            df_sumur_filt.sort_values("TDS_mgL", ascending=False),
            x="Kode_Titik", y="TDS_mgL", color="Fasies_Hidrokimia",
            title="Perbandingan TDS (mg/L) & Fasies per Titik",
            color_discrete_sequence=["#0E4D64", "#1D4ED8", "#D97706", "#E11D48"]
        )
        fig_tds.add_hline(y=500, line_dash="dash", line_color="#E11D48", annotation_text="Ambang Air Minum (500 mg/L)")
        fig_tds.update_layout(height=280, plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF", font=dict(color="#081226"))
        st.plotly_chart(fig_tds, use_container_width=True)

        tabel_kimia = df_sumur_filt[[
            "Kode_Titik", "pH", "TDS_mgL", "CBE_Persen", "Fasies_Hidrokimia", "Status_Kualitas_Air"
        ]]
        st.dataframe(tabel_kimia, use_container_width=True, hide_index=True, height=230)

    render_tombol_kembali_bawah()


# --- MODUL 5: UJI PEMOMPAAN (PUMPING TEST COOPER-JACOB) ---
elif st.session_state.modul_aktif == "pumping":
    render_header_modul(
        "Analisis Uji Pemompaan (Pumping Test — Metode Cooper-Jacob)",
        "Penentuan Transmisivitas (T), Konduktivitas Hidraulik (K), dan Storativitas (S) dari kurva drawdown vs log waktu"
    )

    col_param, col_grafik = st.columns([1, 1.8], gap="large")
    with col_param:
        st.markdown("##### Parameter Uji Sumur")
        debit_q = st.number_input("Debit Pemompaan Q (m³/hari):", min_value=1.0, value=450.0, step=10.0)
        tebal_b = st.number_input("Ketebalan Jenuh Akuifer b (m):", min_value=0.5, value=18.0, step=1.0)
        jarak_r = st.number_input("Jarak Sumur Pantau r (m):", min_value=0.1, value=25.0, step=1.0)

        st.markdown("##### Data Drawdown Lapangan (Dapat Diedit)")
        df_pump_edit = st.data_editor(
            df_p_mentah,
            num_rows="dynamic",
            use_container_width=True,
            height=260,
            key="editor_pumping_test"
        )
        if st.button("Simpan Data Pumping Test", use_container_width=True):
            st.session_state.df_pump_mandiri = df_pump_edit
            simpan_data_hydro_ke_disk(st.session_state.df_sumur_mandiri, df_pump_edit)
            st.success("Data uji pemompaan tersimpan!")

    with col_grafik:
        hasil_p = analisis_pumping_cooper_jacob(df_pump_edit, debit_q, tebal_b, jarak_r)
        if hasil_p is None:
            st.warning("Minimal diperlukan 3 pasangan data Waktu (menit) dan Drawdown (m).")
        else:
            p1, p2, p3, p4 = st.columns(4)
            p1.metric("Transmisivitas (T)", f"{hasil_p['transmisivitas']} m²/hari")
            p2.metric("Konduktivitas (K)", f"{hasil_p['konduktivitas_k']} m/hari")
            p3.metric("Storativitas (S)", f"{hasil_p['storativitas']}")
            p4.metric("Delta-s (Δs)", f"{hasil_p['delta_s']} m/siklus", hasil_p["kelas_akuifer"].split(" (")[0])

            df_fit = hasil_p["df_fit"]
            fig_cj = go.Figure()
            fig_cj.add_trace(go.Scatter(
                x=df_fit["Waktu_Menit"], y=df_fit["Drawdown_m"],
                mode="markers", name="Data Lapangan (s)",
                marker=dict(size=10, color="#0E4D64", line=dict(width=1.5, color="#FFFFFF"))
            ))
            fig_cj.add_trace(go.Scatter(
                x=df_fit["Waktu_Menit"], y=df_fit["Fit_Drawdown_m"],
                mode="lines", name="Regresi Semi-Log Cooper-Jacob",
                line=dict(color="#E11D48", width=2.5, dash="dash")
            ))
            fig_cj.update_layout(
                title=dict(text="Kurva Semi-Log Cooper-Jacob (Drawdown vs Waktu Pemompaan)", font=dict(size=15, color="#081226")),
                font=dict(color="#081226"),
                xaxis=dict(title=dict(text="Waktu Pemompaan t (Menit — Skala Log)", font=dict(color="#081226")), tickfont=dict(color="#081226"), type="log", gridcolor="#E2E8F0"),
                yaxis=dict(title=dict(text="Penurunan Muka Air / Drawdown s (m)", font=dict(color="#081226")), tickfont=dict(color="#081226"), autorange="reversed", gridcolor="#E2E8F0"),
                plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF", height=440,
                legend=dict(font=dict(color="#081226"))
            )
            st.plotly_chart(fig_cj, use_container_width=True)

    render_tombol_kembali_bawah()


# --- MODUL 6: SINTESIS INTERPRETASI HIDROGEOLOGI & EKSPOR ---
elif st.session_state.modul_aktif == "laporan_hydro":
    render_header_modul(
        "Sintesis Interpretasi Hidrogeologi & Ekspor Laporan",
        "Kesimpulan terintegrasi sistem aliran airtanah, fasies hidrokimia, dan potensi akuifer"
    )
    info_aliran_final = hitung_grid_aliran_airtanah(df_sumur_bersih)
    hasil_pump_final = analisis_pumping_cooper_jacob(df_p_mentah)
    teks_hydro = buat_narasi_hidrogeologi(df_sumur_bersih, info_aliran_final, hasil_pump_final)

    st.markdown(f"<div class='hydro-box'>{teks_hydro.replace(chr(10)+chr(10), '<br><br>')}</div>", unsafe_allow_html=True)
    st.markdown("<div style='height: 1rem;'></div>", unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    c1.download_button("Unduh Laporan Hidrogeologi (.TXT)", teks_hydro, "Laporan_HydroGeo.txt", "text/plain")
    c2.download_button("Unduh Dataset Hidrogeologi Lengkap (.CSV)", df_sumur_bersih.to_csv(index=False).encode("utf-8"), "Data_HydroGeo_Lengkap.csv", "text/csv")

    render_tombol_kembali_bawah()