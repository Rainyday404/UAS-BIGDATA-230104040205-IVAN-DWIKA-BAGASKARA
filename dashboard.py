import streamlit as st
import pandas as pd
import plotly.express as px
from sklearn.linear_model import LinearRegression

# ─── Page Config ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Smart Retail Dashboard",
    page_icon="data:image/svg+xml,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 36 36'><rect x='5' y='12' width='26' height='19' rx='4' fill='%231C2333' stroke='%234F8EF7' stroke-width='1.6'/><path d='M13 12V10a5 5 0 0 1 10 0v2' stroke='%234F8EF7' stroke-width='1.6' stroke-linecap='round' fill='none'/><rect x='9' y='20' width='4' height='7' rx='1.2' fill='%233FB950'/><rect x='16' y='17' width='4' height='10' rx='1.2' fill='%234F8EF7'/><rect x='23' y='22' width='4' height='5' rx='1.2' fill='%23F0883E'/></svg>",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── SVG Icons ────────────────────────────────────────────────────────────────

# Logo sidebar: shopping bag + bar chart
LOGO_SVG = """
<svg width="36" height="36" viewBox="0 0 36 36" fill="none" xmlns="http://www.w3.org/2000/svg">
  <rect x="5" y="12" width="26" height="19" rx="4"
        fill="#1C2333" stroke="#4F8EF7" stroke-width="1.6"/>
  <path d="M13 12V10a5 5 0 0 1 10 0v2"
        stroke="#4F8EF7" stroke-width="1.6" stroke-linecap="round" fill="none"/>
  <rect x="9"  y="20" width="4" height="7"  rx="1.2" fill="#3FB950"/>
  <rect x="16" y="17" width="4" height="10" rx="1.2" fill="#4F8EF7"/>
  <rect x="23" y="22" width="4" height="5"  rx="1.2" fill="#F0883E"/>
</svg>"""

# KPI 1: dua orang / pengunjung
ICON_USERS = """
<svg width="22" height="22" viewBox="0 0 24 24" fill="none"
     stroke="#3FB950" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"
     xmlns="http://www.w3.org/2000/svg">
  <circle cx="9" cy="7" r="3"/>
  <path d="M3 20c0-3.3 2.7-6 6-6s6 2.7 6 6"/>
  <circle cx="17" cy="7" r="2.5"/>
  <path d="M21 20c0-2.8-1.8-5.1-4.3-5.8"/>
</svg>"""

# KPI 2: grafik batang rata-rata
ICON_CHART = """
<svg width="22" height="22" viewBox="0 0 24 24" fill="none"
     stroke="#4F8EF7" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"
     xmlns="http://www.w3.org/2000/svg">
  <rect x="3"  y="12" width="4" height="9" rx="1"/>
  <rect x="10" y="7"  width="4" height="14" rx="1"/>
  <rect x="17" y="3"  width="4" height="18" rx="1"/>
  <line x1="3" y1="21" x2="21" y2="21"/>
</svg>"""

# KPI 3: jam / clock
ICON_CLOCK = """
<svg width="22" height="22" viewBox="0 0 24 24" fill="none"
     stroke="#F0883E" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"
     xmlns="http://www.w3.org/2000/svg">
  <circle cx="12" cy="12" r="9"/>
  <polyline points="12 7 12 12 16 14"/>
</svg>"""

# Prediksi AI: target / crosshair
ICON_TARGET = """
<svg width="22" height="22" viewBox="0 0 24 24" fill="none"
     stroke="#3FB950" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"
     xmlns="http://www.w3.org/2000/svg">
  <circle cx="12" cy="12" r="9"/>
  <circle cx="12" cy="12" r="4"/>
  <line x1="12" y1="2"  x2="12" y2="5"/>
  <line x1="12" y1="19" x2="12" y2="22"/>
  <line x1="2"  y1="12" x2="5"  y2="12"/>
  <line x1="19" y1="12" x2="22" y2="12"/>
</svg>"""

# ─── Global CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

.stApp { background-color: #0D1117; color: #E6EDF3; }

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background-color: #161B22;
    border-right: 1px solid #2D3748;
}
[data-testid="stSidebar"] .stSelectbox label,
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] span,
[data-testid="stSidebar"] .stMarkdown p {
    color: #7D8590 !important;
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.07em;
    text-transform: uppercase;
}

/* ── Sidebar selectbox ── */
[data-testid="stSelectbox"] > div > div {
    background-color: #0D1117;
    border: 1px solid #2D3748;
    border-radius: 8px;
    color: #E6EDF3;
    font-size: 0.85rem;
}
[data-testid="stSelectbox"] > div > div:hover { border-color: #4F8EF7; }

/* ── Main container ── */
.main .block-container { padding: 2rem 2.5rem; max-width: 1200px; }

/* ── Page header ── */
.page-header { margin-bottom: 1.75rem; }
.page-header h1 {
    font-size: 1.5rem;
    font-weight: 700;
    color: #E6EDF3;
    letter-spacing: -0.025em;
    margin: 0 0 4px 0;
}
.page-header p { font-size: 0.8rem; color: #7D8590; margin: 0; }

/* ── KPI Card ── */
.kpi-card {
    background: #161B22;
    border: 1px solid #2D3748;
    border-radius: 12px;
    padding: 1.25rem;
    position: relative;
    overflow: hidden;
    transition: border-color 0.2s, transform 0.15s;
    min-height: 110px;
}
.kpi-card:hover { border-color: #4F8EF7; transform: translateY(-1px); }
.kpi-top-bar {
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 2px;
    border-radius: 12px 12px 0 0;
}
.kpi-label {
    font-size: 0.68rem;
    font-weight: 600;
    color: #7D8590;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    margin-bottom: 0.5rem;
}
.kpi-value {
    font-size: 2rem;
    font-weight: 700;
    color: #E6EDF3;
    letter-spacing: -0.035em;
    line-height: 1;
    margin-bottom: 0.35rem;
}
.kpi-unit { font-size: 0.75rem; font-weight: 500; }
.kpi-icon {
    position: absolute;
    top: 1rem; right: 1rem;
    opacity: 0.2;
    line-height: 0;
}

/* ── Section title ── */
.section-title {
    font-size: 0.68rem;
    font-weight: 600;
    color: #4F8EF7;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    margin-bottom: 0.75rem;
    display: flex;
    align-items: center;
    gap: 8px;
}
.section-title::after {
    content: '';
    flex: 1;
    height: 1px;
    background: #2D3748;
}

/* ── Chart box ── */
.chart-box {
    background: #161B22;
    border: 1px solid #2D3748;
    border-radius: 12px;
    padding: 1.25rem 1.25rem 0.5rem;
    margin-bottom: 1.5rem;
}

/* ── AI Card ── */
.ai-card {
    background: #161B22;
    border: 1px solid #2D3748;
    border-radius: 12px;
    padding: 1.25rem;
    margin-bottom: 1.25rem;
}
.ai-header {
    display: flex;
    align-items: center;
    gap: 10px;
    margin-bottom: 1.1rem;
}
.ai-badge {
    background: linear-gradient(90deg, #3F5EF0, #7B5EF5);
    color: #fff;
    font-size: 0.62rem;
    font-weight: 700;
    padding: 3px 10px;
    border-radius: 99px;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    flex-shrink: 0;
}
.ai-title { font-size: 0.85rem; font-weight: 600; color: #E6EDF3; }

/* ── Result banner ── */
.result-banner {
    background: rgba(63, 185, 80, 0.08);
    border: 1px solid rgba(63, 185, 80, 0.25);
    border-radius: 9px;
    padding: 0.85rem 1.1rem;
    display: flex;
    align-items: center;
    gap: 12px;
}
.result-icon { line-height: 0; flex-shrink: 0; }
.result-label { font-size: 0.75rem; color: #7D8590; margin-bottom: 3px; }
.result-number { font-size: 1.15rem; font-weight: 700; color: #3FB950; }

/* ── Number input ── */
[data-testid="stNumberInput"] label {
    color: #7D8590 !important;
    font-size: 0.75rem;
    font-weight: 500;
}
[data-testid="stNumberInput"] input {
    background-color: #0D1117;
    border: 1px solid #2D3748;
    border-radius: 7px;
    color: #E6EDF3;
    font-family: 'Inter', sans-serif;
    font-size: 0.9rem;
}
[data-testid="stNumberInput"] input:focus {
    border-color: #4F8EF7;
    box-shadow: 0 0 0 3px rgba(79, 142, 247, 0.15);
}

/* ── Scrollbar ── */
::-webkit-scrollbar { width: 5px; height: 5px; }
::-webkit-scrollbar-track { background: #0D1117; }
::-webkit-scrollbar-thumb { background: #2D3748; border-radius: 3px; }
::-webkit-scrollbar-thumb:hover { background: #4F8EF7; }

hr { border: none; border-top: 1px solid #2D3748; margin: 1rem 0; }
</style>
""", unsafe_allow_html=True)

# ─── Load Data ────────────────────────────────────────────────────────────────
df_total = pd.read_parquet("output/visitor_total")
df_time  = pd.read_parquet("output/visitor_time")
df_ml    = pd.read_parquet("output/ml_visitor")

# ─── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown(f"""
        <div style="display:flex;align-items:center;gap:10px;padding:4px 0 20px;">
            {LOGO_SVG}
            <div>
                <div style="font-size:13px;font-weight:700;color:#E6EDF3;
                            letter-spacing:-.01em;text-transform:none;line-height:1.2">
                    Smart Retail
                </div>
                <div style="font-size:10px;color:#4F8EF7;letter-spacing:0;
                            text-transform:none;font-weight:500">
                    UAS Big Data
                </div>
            </div>
        </div>
        <hr>
    """, unsafe_allow_html=True)

    st.markdown(
        '<div style="font-size:10px;font-weight:600;color:#7D8590;'
        'text-transform:uppercase;letter-spacing:.08em;margin-bottom:8px">'
        'Pilih Zona</div>',
        unsafe_allow_html=True
    )
    zona_list     = df_total['zone'].unique().tolist()
    selected_zone = st.selectbox("", zona_list, label_visibility="collapsed")

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("""
        <div style="font-size:10px;color:#3D4757;line-height:2">
            Model · Linear Regression<br>
            Data · Parquet Pipeline<br>
            Framework · Streamlit + Plotly
        </div>
    """, unsafe_allow_html=True)

# ─── Filter Data ──────────────────────────────────────────────────────────────
filtered_total = df_total[df_total['zone'] == selected_zone]
filtered_time  = df_time[df_time['zone'] == selected_zone].sort_values('time')
filtered_ml    = df_ml[df_ml['zone'] == selected_zone].sort_values('hour')

# ─── Main Content ─────────────────────────────────────────────────────────────
st.markdown(f"""
    <div class="page-header">
        <h1>Zona · {selected_zone}</h1>
        <p>Analitik pengunjung real-time &amp; prediksi berbasis AI</p>
    </div>
""", unsafe_allow_html=True)

# ── FITUR WAJIB 2: KPI Cards ─────────────────────────────────────────────────
total_pengunjung = int(filtered_total['total_visitor'].values[0]) if not filtered_total.empty else 0
avg_per_slot     = int(filtered_time['visitor_count'].mean())     if not filtered_time.empty else 0
peak_hour        = int(filtered_ml.loc[filtered_ml['visitor_count'].idxmax(), 'hour']) if not filtered_ml.empty else 0

c1, c2, c3 = st.columns(3)

with c1:
    st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-top-bar"
                 style="background:linear-gradient(90deg,#4F8EF7,#3FB950)"></div>
            <div class="kpi-icon">{ICON_USERS}</div>
            <div class="kpi-label">Total Pengunjung</div>
            <div class="kpi-value">{total_pengunjung:,}</div>
            <div class="kpi-unit" style="color:#3FB950">orang tercatat</div>
        </div>
    """, unsafe_allow_html=True)

with c2:
    st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-top-bar"
                 style="background:linear-gradient(90deg,#7B5EF5,#4F8EF7)"></div>
            <div class="kpi-icon">{ICON_CHART}</div>
            <div class="kpi-label">Rata-rata / 15 Menit</div>
            <div class="kpi-value">{avg_per_slot:,}</div>
            <div class="kpi-unit" style="color:#4F8EF7">orang per slot waktu</div>
        </div>
    """, unsafe_allow_html=True)

with c3:
    st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-top-bar"
                 style="background:linear-gradient(90deg,#F0883E,#E3A838)"></div>
            <div class="kpi-icon">{ICON_CLOCK}</div>
            <div class="kpi-label">Jam Puncak</div>
            <div class="kpi-value">{peak_hour:02d}:00</div>
            <div class="kpi-unit" style="color:#F0883E">pengunjung tertinggi</div>
        </div>
    """, unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ── FITUR WAJIB 3: Grafik Tren ───────────────────────────────────────────────
st.markdown('<div class="section-title">Tren Pengunjung</div>', unsafe_allow_html=True)

fig = px.line(
    filtered_time,
    x='time',
    y='visitor_count',
    labels={'time': '', 'visitor_count': 'Pengunjung'},
)
fig.update_traces(
    line=dict(color='#4F8EF7', width=2),
    fill='tozeroy',
    fillcolor='rgba(79,142,247,0.07)',
    mode='lines',
)
fig.update_layout(
    paper_bgcolor='rgba(0,0,0,0)',
    plot_bgcolor='rgba(0,0,0,0)',
    font=dict(family='Inter', color='#7D8590', size=11),
    margin=dict(l=8, r=8, t=8, b=8),
    height=220,
    xaxis=dict(
        gridcolor='#1C2333',
        linecolor='#2D3748',
        tickfont=dict(size=10, color='#7D8590'),
        zeroline=False,
    ),
    yaxis=dict(
        gridcolor='#1C2333',
        linecolor='rgba(0,0,0,0)',
        tickfont=dict(size=10, color='#7D8590'),
        zeroline=False,
    ),
    hovermode='x unified',
    hoverlabel=dict(
        bgcolor='#1C2333',
        bordercolor='#4F8EF7',
        font_size=11,
        font_family='Inter',
    ),
)

st.markdown('<div class="chart-box">', unsafe_allow_html=True)
st.plotly_chart(fig, use_container_width=True, config={'displayModeBar': False})
st.markdown('</div>', unsafe_allow_html=True)

# ── FITUR WAJIB 4 & 5: Prediksi AI ──────────────────────────────────────────
st.markdown('<div class="section-title">Prediksi AI</div>', unsafe_allow_html=True)

st.markdown("""
    <div class="ai-card">
        <div class="ai-header">
            <span class="ai-badge">AI · Linear Regression</span>
            <span class="ai-title">Estimasi Pengunjung Berdasarkan Jam</span>
        </div>
    </div>
""", unsafe_allow_html=True)

# Training Model AI
X = filtered_ml[['hour']]
y = filtered_ml['visitor_count']
model = LinearRegression()
model.fit(X, y)

col_in, col_out = st.columns([1, 2])

with col_in:
    input_hour = st.number_input(
        "Masukkan jam (0–23)",
        min_value=0,
        max_value=23,
        value=12,
        help="Masukkan angka jam untuk melihat estimasi pengunjung"
    )

prediksi = model.predict([[input_hour]])
pred_val = int(prediksi[0])

with col_out:
    st.markdown(f"""
        <div class="result-banner">
            <div class="result-icon">{ICON_TARGET}</div>
            <div>
                <div class="result-label">
                    Estimasi pengunjung pada pukul
                    <strong style="color:#E6EDF3">{input_hour:02d}:00</strong>
                </div>
                <div class="result-number">{pred_val:,} orang</div>
            </div>
        </div>
    """, unsafe_allow_html=True)