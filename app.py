
import io
import math
from datetime import datetime

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy.interpolate import griddata
from scipy.stats import linregress, pearsonr, spearmanr
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# ============================================================
# HYDROGEO ANALYZER | Hydrogeological data processing platform
# ============================================================

st.set_page_config(
    page_title="HydroGeo Analyzer",
    page_icon="💧",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------- Theme ----------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Manrope:wght@500;600;700;800&display=swap');
html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
.stApp { background: #F4F7FB; }
[data-testid="stSidebar"] { background: linear-gradient(180deg,#102B3F 0%,#173E52 100%); }
[data-testid="stSidebar"] * { color: #EAF4F8 !important; }
[data-testid="stSidebar"] .stRadio label { padding: 9px 12px; border-radius: 10px; }
[data-testid="stSidebar"] .stRadio label:hover { background: rgba(255,255,255,.09); }
.hero {
  background: linear-gradient(115deg,#102B3F 0%,#176078 65%,#1A8A8A 100%);
  padding: 27px 30px; border-radius: 20px; color: white; margin-bottom: 20px;
  box-shadow: 0 12px 30px rgba(16,43,63,.12);
}
.hero h1 { font-family: 'Manrope',sans-serif; font-size: 31px; margin: 0 0 5px 0; color: white; }
.hero p { margin: 0; color: #D2E8EF; font-size: 14px; }
.eyebrow { text-transform: uppercase; letter-spacing: 2px; font-size: 10px; font-weight: 800; color: #9DE3DD; margin-bottom: 8px; }
.section-title { font-family: 'Manrope',sans-serif; font-size: 20px; font-weight: 800; color: #17384B; margin: 10px 0 12px 0; }
.metric-card {
  background: white; border: 1px solid #E4EBF2; border-radius: 16px;
  padding: 17px 18px; box-shadow: 0 4px 14px rgba(24,57,77,.035); min-height: 108px;
}
.metric-label { color: #718397; font-size: 12px; font-weight: 600; }
.metric-value { color: #15384C; font-family: 'Manrope',sans-serif; font-size: 27px; font-weight: 800; margin-top: 6px; }
.metric-note { color: #8293A3; font-size: 11px; margin-top: 2px; }
.panel {
  background: white; border: 1px solid #E4EBF2; border-radius: 16px;
  padding: 18px 20px; box-shadow: 0 4px 14px rgba(24,57,77,.035);
}
.small-muted { color: #718397; font-size: 12px; }
div[data-testid="stDataFrame"] { border-radius: 12px; overflow: hidden; }
.stButton>button, .stDownloadButton>button {
  border-radius: 10px; font-weight: 700; border: 0; min-height: 40px;
}
.stButton>button[kind="primary"] { background: #147D83; }
hr { border-color: #E4EBF2; }
</style>
""", unsafe_allow_html=True)

# ---------- Demo data ----------
def demo_wells():
    rng = np.random.default_rng(17)
    n = 24
    x = np.array([0, 1, 2, 3, 4, 5] * 4, dtype=float) * 500 + 808000
    y = np.repeat(np.arange(4), 6).astype(float) * 450 + 9236500
    elev = 900 - (y - 9236500) / 450 * 3 + rng.normal(0, 2, n)
    depth = 4.2 + 0.35 * np.sin((x-808000)/900) + 0.25 * np.cos((y-9236500)/700) + rng.normal(0,.12,n)
    head = elev - depth
    lith = rng.choice(["Tuff", "Volcanic breccia", "Sand", "Sandy tuff"], n, p=[.35,.25,.2,.2])
    return pd.DataFrame({
        "Well_ID":[f"W-{i+1:02d}" for i in range(n)],
        "X":x, "Y":y, "Ground_Elevation_m":elev.round(2),
        "Depth_to_Water_m":depth.round(2), "Well_Depth_m":(depth+rng.uniform(8,22,n)).round(2),
        "Lithology":lith,
        "pH":rng.normal(7.1,.25,n).round(2),
        "EC_uScm":rng.normal(680,125,n).clip(250).round(0),
        "TDS_mgL":rng.normal(440,95,n).clip(120).round(0),
        "Temperature_C":rng.normal(25.5,1,n).round(1),
    })

def demo_pumping():
    rows=[]
    times=np.array([1,2,5,10,15,20,30,45,60,90,120,180,240],dtype=float)
    for wid, scale in [("W-03",1.0),("W-08",1.25),("W-15",.82)]:
        for t in times:
            s=scale*(0.025+0.075*np.log10(t+1)) + 0.002*np.sin(t/15)
            rows.append({"Well_ID":wid,"Time_min":t,"Discharge_Ls":2.0,"Drawdown_m":round(float(s),4),"Phase":"Pumping"})
    return pd.DataFrame(rows)

if "wells" not in st.session_state:
    st.session_state.wells = demo_wells()
if "pumping" not in st.session_state:
    st.session_state.pumping = demo_pumping()

wells = st.session_state.wells.copy()
pumping = st.session_state.pumping.copy()

# ---------- Helpers ----------
def metric(label, value, note=""):
    st.markdown(f"""<div class="metric-card"><div class="metric-label">{label}</div>
    <div class="metric-value">{value}</div><div class="metric-note">{note}</div></div>""", unsafe_allow_html=True)

def header(kicker, title, subtitle):
    st.markdown(f"""<div class="hero"><div class="eyebrow">{kicker}</div>
    <h1>{title}</h1><p>{subtitle}</p></div>""", unsafe_allow_html=True)

def get_valid_wells(df):
    needed = ["Well_ID","X","Y","Ground_Elevation_m","Depth_to_Water_m"]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        return pd.DataFrame(), missing
    out = df.copy()
    for c in ["X","Y","Ground_Elevation_m","Depth_to_Water_m"]:
        out[c] = pd.to_numeric(out[c], errors="coerce")
    out = out.dropna(subset=["X","Y","Ground_Elevation_m","Depth_to_Water_m"])
    out["Hydraulic_Head_m"] = out["Ground_Elevation_m"] - out["Depth_to_Water_m"]
    return out, []

def idw_grid(x, y, z, resolution=70, power=2):
    xi = np.linspace(np.min(x), np.max(x), resolution)
    yi = np.linspace(np.min(y), np.max(y), resolution)
    xx, yy = np.meshgrid(xi, yi)
    pts = np.column_stack([x, y])
    grid = np.zeros(xx.shape, dtype=float)
    for i in range(xx.shape[0]):
        for j in range(xx.shape[1]):
            d = np.sqrt((x-xx[i,j])**2 + (y-yy[i,j])**2)
            if np.any(d < 1e-9):
                grid[i,j] = z[np.argmin(d)]
            else:
                w = 1 / np.power(d, power)
                grid[i,j] = np.sum(w*z)/np.sum(w)
    return xx, yy, grid

def fmt(v, digits=2):
    try:
        return f"{float(v):,.{digits}f}"
    except Exception:
        return "—"

def make_csv(df):
    return df.to_csv(index=False).encode("utf-8")

# ---------- Sidebar ----------
with st.sidebar:
    st.markdown("## 💧 HydroGeo")
    st.caption("ANALYZER  ·  VERSION 1.0")
    st.markdown("---")
    page = st.radio(
        "NAVIGATION",
        ["Overview", "Data Management", "Groundwater Mapping", "Pumping Test",
         "Aquifer Statistics", "Water Quality", "Report & Export"],
        label_visibility="visible",
    )
    st.markdown("---")
    st.markdown("**CURRENT PROJECT**")
    st.markdown("📍 Hydrogeological Field Study")
    st.caption("Demo workspace · Editable dataset")
    st.markdown("---")
    st.caption("Built with Python · Streamlit · Plotly")

# ---------- Overview ----------
if page == "Overview":
    header("HYDROGEOLOGICAL INTELLIGENCE", "Understand your groundwater system.",
           "Satu workspace untuk mengelola data, menganalisis akuifer, dan memvisualisasikan kondisi air tanah.")
    valid, missing = get_valid_wells(wells)
    c1,c2,c3,c4 = st.columns(4)
    with c1: metric("MONITORING WELLS", f"{len(wells)}", "Total titik pada dataset")
    with c2: metric("VALID WATER-LEVEL DATA", f"{len(valid)}", "Memiliki koordinat dan data MAT")
    with c3: metric("LITHOLOGY GROUPS", f"{wells['Lithology'].nunique() if 'Lithology' in wells else 0}", "Jenis litologi tercatat")
    with c4: metric("PUMPING TEST RECORDS", f"{len(pumping)}", "Baris observasi pemompaan")
    st.markdown('<div class="section-title">Project workspace</div>', unsafe_allow_html=True)
    left,right = st.columns([1.35,1])
    with left:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.markdown("**Groundwater level distribution**")
        if len(valid) >= 3:
            fig=px.scatter(valid,x="X",y="Y",color="Hydraulic_Head_m",size="Depth_to_Water_m",
                           hover_name="Well_ID",color_continuous_scale="Tealgrn",
                           labels={"X":"Easting (m)","Y":"Northing (m)","Hydraulic_Head_m":"Head (m)"},
                           title="Monitoring well locations")
            fig.update_layout(height=330,margin=dict(l=10,r=10,t=45,b=10),paper_bgcolor="white",plot_bgcolor="white")
            st.plotly_chart(fig,use_container_width=True)
        else:
            st.info("Tambahkan minimal tiga data sumur valid untuk visualisasi.")
        st.markdown('</div>', unsafe_allow_html=True)
    with right:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.markdown("**Dataset health check**")
        completeness = 100*len(valid)/max(len(wells),1)
        st.progress(completeness/100)
        st.metric("Valid spatial records",f"{completeness:.1f}%")
        if missing:
            st.error("Kolom wajib tidak ditemukan: "+", ".join(missing))
        elif len(valid)<3:
            st.warning("Minimal 3 sumur valid diperlukan untuk analisis spasial.")
        else:
            st.success("Struktur data utama tersedia.")
        st.markdown("**Available analysis**")
        st.write("• Groundwater contour & flow direction")
        st.write("• Pumping-test drawdown analysis")
        st.write("• Correlation, regression & clustering")
        st.write("• Water-quality comparison")
        st.markdown('</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-title">Quick insights</div>', unsafe_allow_html=True)
    if len(valid):
        a,b,c=st.columns(3)
        with a: metric("MEAN HYDRAULIC HEAD",fmt(valid["Hydraulic_Head_m"].mean())+" m","Rata-rata elevasi MAT")
        with b: metric("MEAN DEPTH TO WATER",fmt(valid["Depth_to_Water_m"].mean())+" m","Dari permukaan tanah")
        with c: metric("HEAD RANGE",fmt(valid["Hydraulic_Head_m"].max()-valid["Hydraulic_Head_m"].min())+" m","Rentang head pada dataset")
    st.info("Dataset awal merupakan data sintetis untuk demonstrasi. Ganti dengan data lapangan melalui menu Data Management sebelum menggunakan hasil untuk interpretasi.")

# ---------- Data Management ----------
elif page == "Data Management":
    header("DATA WORKSPACE", "Manage your hydrogeological data.",
           "Import, periksa kualitas, edit, dan ekspor dataset sumur serta hasil pumping test.")
    tab1,tab2,tab3=st.tabs(["Well database","Import data","Pumping observations"])
    with tab1:
        st.markdown("**Well inventory**")
        st.caption("Kolom inti: Well_ID, X, Y, Ground_Elevation_m, Depth_to_Water_m. Kolom lain bersifat opsional.")
        edited=st.data_editor(wells,use_container_width=True,num_rows="dynamic",key="well_editor")
        if st.button("Save well database",type="primary"):
            st.session_state.wells=edited
            st.success("Perubahan database sumur disimpan pada sesi aplikasi ini.")
        st.download_button("Download well data CSV",make_csv(wells),"hydrogeo_wells.csv","text/csv")
    with tab2:
        up=st.file_uploader("Upload well dataset (.csv / .xlsx)",type=["csv","xlsx"],key="well_upload")
        if up:
            try:
                incoming=pd.read_csv(up) if up.name.lower().endswith(".csv") else pd.read_excel(up)
                st.write("Preview imported dataset")
                st.dataframe(incoming.head(10),use_container_width=True)
                mode=st.radio("Import mode",["Replace current dataset","Append to current dataset"],horizontal=True)
                if st.button("Import dataset",type="primary"):
                    st.session_state.wells = incoming if mode.startswith("Replace") else pd.concat([st.session_state.wells,incoming],ignore_index=True)
                    st.success(f"Imported {len(incoming)} rows.")
                    st.rerun()
            except Exception as e:
                st.error(f"File tidak dapat dibaca: {e}")
        st.markdown("**Template format**")
        template=pd.DataFrame(columns=["Well_ID","X","Y","Ground_Elevation_m","Depth_to_Water_m","Well_Depth_m","Lithology","pH","EC_uScm","TDS_mgL","Temperature_C"])
        st.download_button("Download well template",make_csv(template),"well_data_template.csv","text/csv")
    with tab3:
        st.markdown("**Pumping-test observation data**")
        st.caption("Satu baris merepresentasikan satu pengamatan pada waktu tertentu.")
        editedp=st.data_editor(pumping,use_container_width=True,num_rows="dynamic",key="pump_editor")
        if st.button("Save pumping observations",type="primary"):
            st.session_state.pumping=editedp
            st.success("Pumping observations disimpan pada sesi aplikasi ini.")
        pup=st.file_uploader("Upload pumping observations CSV",type=["csv"],key="pump_upload")
        if pup:
            try:
                incoming=pd.read_csv(pup)
                st.dataframe(incoming.head(),use_container_width=True)
                if st.button("Replace pumping dataset"):
                    st.session_state.pumping=incoming
                    st.success("Pumping dataset berhasil diganti.")
                    st.rerun()
            except Exception as e: st.error(str(e))
        st.download_button("Download pumping template",make_csv(pd.DataFrame(columns=["Well_ID","Time_min","Discharge_Ls","Drawdown_m","Phase"])),"pumping_template.csv","text/csv")

# ---------- Groundwater Mapping ----------
elif page == "Groundwater Mapping":
    header("SPATIAL ANALYSIS", "Map the groundwater surface.",
           "Hitung hydraulic head, buat interpolasi kontur, dan evaluasi pola gradien hidraulik.")
    valid, missing=get_valid_wells(wells)
    if len(valid)<3:
        st.warning("Diperlukan minimal tiga sumur valid dengan koordinat dan data muka air tanah.")
    else:
        c1,c2=st.columns([1,2])
        with c1:
            st.markdown('<div class="panel">',unsafe_allow_html=True)
            st.markdown("**Interpolation settings**")
            method=st.selectbox("Interpolation method",["IDW","Linear (griddata)","Nearest"])
            power=st.slider("IDW power",1.0,4.0,2.0,.5,disabled=method!="IDW")
            resolution=st.slider("Grid resolution",30,120,65,5)
            show_points=st.checkbox("Show monitoring wells",True)
            st.markdown("**Map parameter**")
            parameter=st.selectbox("Parameter",["Hydraulic head","Depth to water"])
            st.markdown('</div>',unsafe_allow_html=True)
        z=valid["Hydraulic_Head_m"].to_numpy() if parameter=="Hydraulic head" else valid["Depth_to_Water_m"].to_numpy()
        x=valid["X"].to_numpy(); y=valid["Y"].to_numpy()
        xi=np.linspace(x.min(),x.max(),resolution); yi=np.linspace(y.min(),y.max(),resolution)
        xx,yy=np.meshgrid(xi,yi)
        if method=="IDW":
            gx,gy,gz=idw_grid(x,y,z,resolution,power)
        else:
            gz=griddata(np.column_stack([x,y]),z,(xx,yy),method="linear" if method.startswith("Linear") else "nearest")
            if method.startswith("Linear"):
                nearest=griddata(np.column_stack([x,y]),z,(xx,yy),method="nearest")
                gz=np.where(np.isnan(gz),nearest,gz)
            gx,gy=xx,yy
        with c2:
            fig=go.Figure()
            fig.add_trace(go.Contour(x=xi,y=yi,z=gz,colorscale="Tealgrn",contours=dict(showlabels=True),
                                     colorbar=dict(title="m"),name="Interpolated surface",hovertemplate="X %{x:.1f}<br>Y %{y:.1f}<br>Value %{z:.2f}<extra></extra>"))
            if show_points:
                fig.add_trace(go.Scatter(x=x,y=y,mode="markers+text",text=valid["Well_ID"],textposition="top center",
                                         marker=dict(size=9,color="#102B3F",line=dict(width=1,color="white")),
                                         name="Monitoring wells",hovertemplate="%{text}<br>X %{x}<br>Y %{y}<extra></extra>"))
            fig.update_layout(height=520,margin=dict(l=10,r=10,t=25,b=10),paper_bgcolor="white",plot_bgcolor="white",
                              xaxis_title="Easting (m)",yaxis_title="Northing (m)",legend=dict(orientation="h",y=1.08))
            st.plotly_chart(fig,use_container_width=True)
        st.markdown("**Interpolated surface summary**")
        a,b,c=st.columns(3)
        with a: metric("MINIMUM",fmt(np.nanmin(gz))+" m","Grid estimate")
        with b: metric("MAXIMUM",fmt(np.nanmax(gz))+" m","Grid estimate")
        with c: metric("MEAN",fmt(np.nanmean(gz))+" m","Grid estimate")
        
        if parameter == "Hydraulic head":
            st.markdown("**Indicative groundwater flow direction**")
            st.caption(
                "Arah aliran diestimasi dari gradien hydraulic head. "
                "Panah menunjukkan arah penurunan hydraulic head."
            )

            # Hitung gradien hydraulic head
            gy_grid, gx_grid = np.gradient(gz, yi, xi)

            # Aliran bergerak menuju hydraulic head yang lebih rendah
            u = -gx_grid
            v = -gy_grid

            # Normalisasi vektor agar panjang panah seragam
            magnitude = np.sqrt(u**2 + v**2)
            magnitude = np.where(magnitude == 0, np.nan, magnitude)

            u_norm = u / magnitude
            v_norm = v / magnitude

            # Atur kerapatan panah
            step = max(1, resolution // 10)

            flowfig = go.Figure()

            # Kontur hydraulic head
            flowfig.add_trace(
                go.Contour(
                    x=xi,
                    y=yi,
                    z=gz,
                    colorscale="Tealgrn",
                    contours=dict(
                        showlabels=True,
                        labelfont=dict(size=10, color="#163447")
                    ),
                    colorbar=dict(title="Head (m)"),
                    opacity=0.85,
                    name="Hydraulic head"
                )
            )

            # Panah arah aliran pada titik grid terpilih
            annotations = []

            arrow_length = min(
                float(np.ptp(xi)),
                float(np.ptp(yi))
            ) * 0.035

            for j in range(0, len(yi), step):
                for i in range(0, len(xi), step):

                    if not np.isfinite(u_norm[j, i]):
                        continue

                    x_start = float(xi[i])
                    y_start = float(yi[j])

                    x_end = x_start + float(u_norm[j, i]) * arrow_length
                    y_end = y_start + float(v_norm[j, i]) * arrow_length

                    annotations.append(
                        dict(
                            x=x_end,
                            y=y_end,
                            ax=x_start,
                            ay=y_start,
                            xref="x",
                            yref="y",
                            axref="x",
                            ayref="y",
                            showarrow=True,
                            arrowhead=3,
                            arrowsize=1.2,
                            arrowwidth=1.5,
                            arrowcolor="#102B3F"
                        )
                    )

            flowfig.update_layout(
                height=550,
                margin=dict(l=10, r=10, t=35, b=10),
                paper_bgcolor="white",
                plot_bgcolor="white",
                xaxis_title="Easting (m)",
                yaxis_title="Northing (m)",
                annotations=annotations
            )

            st.plotly_chart(
                flowfig,
                use_container_width=True
            )
        st.info("Interpolasi adalah estimasi di antara titik pengamatan. Periksa sistem koordinat, sebaran titik, kondisi batas, dan hasil validasi silang sebelum menarik kesimpulan hidrogeologi.")

# ---------- Pumping Test ----------
elif page == "Pumping Test":
    header("AQUIFER TESTING", "Evaluate aquifer response.",
           "Visualisasikan drawdown dan lakukan estimasi parameter hidraulik dari data uji pemompaan.")
    if pumping.empty:
        st.warning("Belum ada data pumping test. Upload data pada Data Management.")
    else:
        if not {"Well_ID","Time_min","Drawdown_m"}.issubset(pumping.columns):
            st.error("Kolom wajib pumping test: Well_ID, Time_min, Drawdown_m.")
        else:
            ids=sorted(pumping["Well_ID"].dropna().astype(str).unique())
            selected=st.selectbox("Select observation well",ids)
            d=pumping[pumping["Well_ID"].astype(str)==selected].copy()
            d["Time_min"]=pd.to_numeric(d["Time_min"],errors="coerce")
            d["Drawdown_m"]=pd.to_numeric(d["Drawdown_m"],errors="coerce")
            d=d.dropna(subset=["Time_min","Drawdown_m"]).sort_values("Time_min")
            left,right=st.columns([1.5,1])
            with left:
                fig=px.scatter(d,x="Time_min",y="Drawdown_m",color="Phase" if "Phase" in d else None,
                               title=f"Drawdown response · {selected}",labels={"Time_min":"Elapsed time (min)","Drawdown_m":"Drawdown (m)"})
                fig.update_traces(marker=dict(size=9))
                fig.update_layout(height=390,paper_bgcolor="white",plot_bgcolor="white",margin=dict(l=10,r=10,t=50,b=10))
                st.plotly_chart(fig,use_container_width=True)
            with right:
                st.markdown('<div class="panel">',unsafe_allow_html=True)
                st.markdown("**Test summary**")
                st.metric("Observation points",len(d))
                st.metric("Maximum drawdown",f"{d['Drawdown_m'].max():.3f} m")
                st.metric("Last recorded drawdown",f"{d.iloc[-1]['Drawdown_m']:.3f} m")
                st.markdown('</div>',unsafe_allow_html=True)
            st.markdown('<div class="section-title">Cooper–Jacob straight-line estimation</div>',unsafe_allow_html=True)
            st.caption("Estimasi ini hanya sesuai jika data memenuhi asumsi metode Cooper–Jacob. Gunakan data waktu dan drawdown dari sumur observasi, debit konstan, serta kondisi akuifer yang sesuai.")
            eligible=d[(d["Time_min"]>0)&(d["Drawdown_m"]>0)].copy()
            if len(eligible)>=3:
                eligible["log10_t"]=np.log10(eligible["Time_min"])
                slope,intercept,r,p,se=linregress(eligible["log10_t"],eligible["Drawdown_m"])
                q_lmin=0.0
                if "Discharge_Ls" in eligible.columns:
                    q_lmin=pd.to_numeric(eligible["Discharge_Ls"],errors="coerce").dropna()
                    q_lmin=float(q_lmin.iloc[0])*60 if len(q_lmin) else 0
                if slope>0 and q_lmin>0:
                    # Cooper-Jacob: T = 0.183 Q / delta_s, Q in m3/day, T m2/day
                    q_m3day=q_lmin*1.44
                    T=0.183*q_m3day/slope
                    t0=10**(-intercept/slope)
                    st.metric("Estimated transmissivity (T)",f"{T:.2f} m²/day")
                    st.write(f"Estimated time intercept, t₀: **{t0:.3g} minutes**")
                    st.write(f"Linear fit R²: **{r*r:.3f}**")
                    fit=go.Figure()
                    fit.add_trace(go.Scatter(x=eligible["Time_min"],y=eligible["Drawdown_m"],mode="markers",name="Observed"))
                    fit.add_trace(go.Scatter(x=eligible["Time_min"],y=slope*eligible["log10_t"]+intercept,mode="lines",name="Semilog fit"))
                    fit.update_xaxes(type="log",title="Time (min, log scale)")
                    fit.update_yaxes(title="Drawdown (m)")
                    fit.update_layout(height=340,paper_bgcolor="white",plot_bgcolor="white")
                    st.plotly_chart(fit,use_container_width=True)
                    st.warning("Nilai T adalah estimasi berbasis segmen data yang dipilih. Validasi asumsi, satuan debit, well-loss, boundary effects, dan pemilihan straight-line segment sebelum digunakan.")
                else:
                    st.info("Estimasi T belum tersedia: perlu slope positif dan debit pemompaan yang valid pada dataset.")
            else:
                st.info("Minimal tiga observasi dengan waktu dan drawdown positif diperlukan untuk regresi demonstrasi.")
            st.markdown("**Observation table**")
            st.dataframe(d,use_container_width=True)

# ---------- Statistics ----------
elif page == "Aquifer Statistics":
    header("ADVANCED ANALYTICS", "Discover patterns in aquifer data.",
           "Analisis statistik deskriptif, korelasi, regresi, dan pengelompokan karakteristik sumur.")
    numeric=wells.select_dtypes(include=np.number).copy()
    if numeric.empty:
        st.warning("Dataset tidak memiliki kolom numerik.")
    else:
        preferred=[c for c in ["Ground_Elevation_m","Depth_to_Water_m","Hydraulic_Head_m","Well_Depth_m","pH","EC_uScm","TDS_mgL","Temperature_C"] if c in wells.columns]
        if "Hydraulic_Head_m" not in wells.columns and {"Ground_Elevation_m","Depth_to_Water_m"}.issubset(wells.columns):
            wells["Hydraulic_Head_m"]=pd.to_numeric(wells["Ground_Elevation_m"],errors="coerce")-pd.to_numeric(wells["Depth_to_Water_m"],errors="coerce")
            numeric=wells.select_dtypes(include=np.number)
            preferred=["Hydraulic_Head_m"]+preferred
        cols=st.multiselect("Select variables",preferred,default=preferred[:min(5,len(preferred))])
        if cols:
            st.markdown("**Descriptive statistics**")
            st.dataframe(numeric[cols].describe().T.round(3),use_container_width=True)
            st.markdown("**Correlation matrix (Pearson)**")
            corr=numeric[cols].corr(method="pearson")
            fig=px.imshow(corr,text_auto=".2f",color_continuous_scale="RdBu_r",zmin=-1,zmax=1,aspect="auto")
            fig.update_layout(height=430,paper_bgcolor="white")
            st.plotly_chart(fig,use_container_width=True)
            if len(cols)>=2:
                a,b=st.columns(2)
                with a:
                    xvar=st.selectbox("X variable",cols,index=0)
                with b:
                    yvar=st.selectbox("Y variable",cols,index=min(1,len(cols)-1))
                pair=wells[[xvar,yvar]].apply(pd.to_numeric,errors="coerce").dropna()
                if len(pair)>=3:
                    pr=pearsonr(pair[xvar],pair[yvar])
                    sr=spearmanr(pair[xvar],pair[yvar])
                    c1,c2,c3=st.columns(3)
                    with c1: metric("PEARSON r",f"{pr.statistic:.3f}",f"p-value {pr.pvalue:.3g}")
                    with c2: metric("SPEARMAN ρ",f"{sr.statistic:.3f}",f"p-value {sr.pvalue:.3g}")
                    with c3: metric("SAMPLE SIZE",str(len(pair)),"Complete pairs")
                    reg=linregress(pair[xvar],pair[yvar])
                    scatter=px.scatter(pair,x=xvar,y=yvar,trendline="ols",title=f"{yvar} vs {xvar}")
                    scatter.update_layout(height=380,paper_bgcolor="white",plot_bgcolor="white")
                    st.plotly_chart(scatter,use_container_width=True)
                    st.caption(f"Linear model: {yvar} = {reg.slope:.4g} × {xvar} + {reg.intercept:.4g} · R² = {reg.rvalue**2:.3f}. Korelasi tidak membuktikan hubungan sebab-akibat.")
            st.markdown("**K-Means well grouping**")
            cluster_cols=st.multiselect("Variables for clustering",cols,default=cols[:min(3,len(cols))])
            k=st.slider("Number of clusters",2, min(6,max(2,len(wells)-1)),3)
            if len(cluster_cols)>=2 and st.button("Run K-Means clustering",type="primary"):
                dat=wells[cluster_cols].apply(pd.to_numeric,errors="coerce")
                valid_idx=dat.dropna().index
                if len(valid_idx)>k:
                    scaler=StandardScaler()
                    scaled=scaler.fit_transform(dat.loc[valid_idx])
                    model=KMeans(n_clusters=k,random_state=42,n_init=10)
                    labels=model.fit_predict(scaled)
                    result=wells.loc[valid_idx,["Well_ID"]+cluster_cols].copy()
                    result["Cluster"]=labels.astype(str)
                    st.dataframe(result,use_container_width=True)
                    fig=px.scatter(result,x=cluster_cols[0],y=cluster_cols[1],color="Cluster",hover_name="Well_ID",
                                   title="K-Means grouping (selected variables)")
                    fig.update_layout(height=380,paper_bgcolor="white",plot_bgcolor="white")
                    st.plotly_chart(fig,use_container_width=True)
                    st.caption("Clustering bersifat eksploratif. Standardisasi dilakukan sebelum K-Means karena skala antarparameter dapat berbeda.")

# ---------- Water Quality ----------
elif page == "Water Quality":
    header("HYDROCHEMISTRY", "Explore groundwater quality.",
           "Bandingkan parameter fisik-kimia dan telusuri hubungan antarparameter kualitas air.")
    required=["pH","EC_uScm","TDS_mgL","Temperature_C"]
    available=[c for c in required if c in wells.columns]
    if not available:
        st.warning("Kolom kualitas air belum tersedia. Tambahkan pH, EC_uScm, TDS_mgL, atau Temperature_C pada Data Management.")
    else:
        st.markdown("**Water-quality dataset**")
        st.dataframe(wells[[c for c in ["Well_ID","Lithology"] if c in wells.columns]+available],use_container_width=True)
        col=st.selectbox("Parameter to compare",available)
        chart=px.bar(wells,x="Well_ID",y=col,color=col,color_continuous_scale="Tealgrn",
                     title=f"{col} by monitoring well")
        chart.update_layout(height=390,paper_bgcolor="white",plot_bgcolor="white")
        st.plotly_chart(chart,use_container_width=True)
        if {"EC_uScm","TDS_mgL"}.issubset(wells.columns):
            st.markdown("**EC–TDS relationship**")
            d=wells[["EC_uScm","TDS_mgL"]].apply(pd.to_numeric,errors="coerce").dropna()
            if len(d)>=3:
                fig=px.scatter(d,x="EC_uScm",y="TDS_mgL",trendline="ols",labels={"EC_uScm":"EC (µS/cm)","TDS_mgL":"TDS (mg/L)"})
                fig.update_layout(height=350,paper_bgcolor="white",plot_bgcolor="white")
                st.plotly_chart(fig,use_container_width=True)
                st.caption("Hubungan EC dan TDS bergantung pada komposisi ion dan kondisi sampel; jangan mengasumsikan faktor konversi universal.")

# ---------- Report ----------
elif page == "Report & Export":
    header("PROJECT OUTPUT", "Turn analysis into a report.",
           "Unduh dataset yang sudah diproses dan ringkasan statistik untuk dokumentasi proyek.")
    valid,_=get_valid_wells(wells)
    st.markdown("**Report summary**")
    summary={
        "Metric":["Total wells","Valid groundwater records","Mean groundwater head (m)","Mean depth to water (m)","Lithology groups","Pumping observations"],
        "Value":[len(wells),len(valid),round(valid["Hydraulic_Head_m"].mean(),3) if len(valid) else np.nan,
                 round(valid["Depth_to_Water_m"].mean(),3) if len(valid) else np.nan,
                 wells["Lithology"].nunique() if "Lithology" in wells else 0,len(pumping)]
    }
    st.dataframe(pd.DataFrame(summary),use_container_width=True)
    st.download_button("Download processed wells CSV",make_csv(valid),"hydrogeo_processed_wells.csv","text/csv",type="primary")
    st.download_button("Download pumping data CSV",make_csv(pumping),"hydrogeo_pumping_data.csv","text/csv")
    st.download_button("Download summary CSV",make_csv(pd.DataFrame(summary)),"hydrogeo_summary.csv","text/csv")
    st.info("Versi awal ini mengekspor CSV. Pembuatan PDF otomatis, penyimpanan proyek permanen, dan manajemen banyak proyek dapat ditambahkan pada pengembangan berikutnya.")

st.markdown("---")
st.markdown("<div style='text-align:center;color:#8A9AAA;font-size:11px;padding:5px'>HYDROGEO ANALYZER · Hydrogeological Data Processing & Analytics · Academic prototype</div>",unsafe_allow_html=True)
