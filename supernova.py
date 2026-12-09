import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go

# Constante física exacta: Velocidad de la luz en el vacío [km/s]
C_LIGHT = 299792.458

# =========================================================
# CONFIGURACIÓN DE INTERFAZ Y ESTILOS ACTUALIZADOS
# =========================================================
st.set_page_config(
    page_title="Q.A.S.T. Engine - Modelo Transparente",
    page_icon="🌌",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
    <style>
        [data-testid="stAppViewContainer"] { background-color: #0e1117; }
        [data-testid="stSidebar"] { background-color: #161b22; }
        h1, h2, h3 { color: #f0f6fc; font-family: 'Courier New', Courier, monospace; }
        .stMarkdown, p, label { color: #c9d1d9; }
    </style>
""", unsafe_allow_html=True)

# =========================================================
# PANEL LATERAL: TODOS LOS PARÁMETROS EXPUESTOS (SIN HARDCODING)
# =========================================================
st.sidebar.markdown("## Parametrización Explícita")
st.sidebar.caption("Todos los coeficientes del modelo están expuestos y son modificables.")
st.sidebar.markdown("---")

st.sidebar.subheader("1. Parámetros Cosmológicos y de Escala")
h0_planck = st.sidebar.slider(
    "H0 Base Cosmológica (H₀_base) [km/s/Mpc]", 
    min_value=65.0, max_value=75.0, value=67.40, step=0.05
)

v_gaia = st.sidebar.slider(
    "Velocidad de Escala Galáctica (V_escala) [km/s]", 
    min_value=100.0, max_value=300.0, value=220.0, step=5.0
)

st.sidebar.subheader("2. Parámetros de Acoplamiento y Transición")
alpha_amp = st.sidebar.slider(
    "Amplitud de Acoplamiento (α) [km/s/Mpc]", 
    min_value=0.0, max_value=10.0, value=5.5, step=0.1
)

beta_exp = st.sidebar.slider(
    "Exponente Rotacional (β)", 
    min_value=0.5, max_value=3.0, value=1.5, step=0.1
)

z_decay = st.sidebar.slider(
    "Redshift de Transición (z_trans)", 
    min_value=0.005, max_value=0.05, value=0.015, step=0.001
)

sigma_z = st.sidebar.slider(
    "Ancho de Transición Sigmoide (Δz)", 
    min_value=0.002, max_value=0.02, value=0.006, step=0.001
)

st.sidebar.markdown("---")
archivo_csv = st.sidebar.file_uploader(
    "Cargar catálogo real (CSV opcional)", 
    type=["csv"],
    help="El CSV debe contener columnas: ID, z, d_Mpc, V_rot (y opcionalmente err_H0)"
)

# =========================================================
# CUERPO PRINCIPAL: TÍTULO, TRANSPARENCIA Y ECUACIÓN
# =========================================================
st.title("🌌 Motor Operativo: Q.A.S.T. / HDC-CBC")
st.subheader("Evaluación Fenomenológica de la Tensión de Hubble Local")

with st.expander("📖 Metodología, Ecuación del Modelo y Honestidad de Datos", expanded=True):
    st.markdown("""
    Esta herramienta evalúa una **hipótesis fenomenológica** en la que el valor local medido de la constante de Hubble ($H_0$) 
    presenta una desviación positiva respecto al valor de fondo cosmológico ($H_{0,\\text{base}}$) en función de la cinemática 
    rotacional de la galaxia anfitriona ($V_{\\text{rot}}$) y su corrimiento al rojo ($z$):
    """)
    st.latex(r"H_{0,\text{model}}(V_{\text{rot}}, z) = H_{0,\text{base}} + \alpha \left(\frac{V_{\text{rot}}}{V_{\text{escala}}}\right)^{\beta} \cdot \frac{1}{1 + \exp\left(\frac{z - z_{\text{trans}}}{\Delta z}\right)}")
    st.caption(
        "⚠️ Nota de transparencia: Si no se carga un archivo externo (ej. Pantheon+ / SH0ES), la aplicación utiliza una muestra "
        "sintética de demostración donde V_obs = c·z y H0_obs = V_obs / d son matemáticamente consistentes entre sí."
    )

# =========================================================
# DATOS DE ENTRADA (CONSISTENTES O DESDE CSV REAL)
# =========================================================
if archivo_csv is not None:
    df = pd.read_csv(archivo_csv)
    origen_datos = "Catálogo externo cargado por el usuario"
else:
    # Muestra sintética calibrada para reflejar la tensión local (~73 km/s/Mpc a bajo z -> ~67.4 km/s/Mpc a alto z)
    datos_muestra = {
        "ID": ["SN-Demo-01", "SN-Demo-02", "SN-Demo-03", "SN-Demo-04", "SN-Demo-05", 
               "SN-Demo-06", "SN-Demo-07", "SN-Demo-08", "SN-Demo-09", "SN-Demo-10"],
        "z": [0.0065, 0.0092, 0.0120, 0.0155, 0.0190, 0.0240, 0.0310, 0.0380, 0.0450, 0.0540],
        "d_Mpc": [26.5, 38.0, 50.2, 66.1, 82.8, 105.5, 137.2, 168.5, 199.8, 240.1],
        "V_rot": [235.0, 210.0, 195.0, 160.0, 180.0, 145.0, 130.0, 175.0, 150.0, 190.0],
        "err_H0": [1.8, 1.6, 1.5, 1.4, 1.4, 1.3, 1.2, 1.2, 1.1, 1.1]
    }
    df = pd.DataFrame(datos_muestra)
    origen_datos = "Muestra sintética de calibración (cinemáticamente consistente)"

# Cálculos cinemáticos consistentes (sin valores inventados a mano)
df["V_obs [km/s]"] = np.round(C_LIGHT * df["z"], 1)
df["H0_obs"] = np.round(df["V_obs [km/s]"] / df["d_Mpc"], 2)
if "err_H0" not in df.columns:
    df["err_H0"] = 1.5  # Incertidumbre estándar por defecto si el CSV no la incluye

# =========================================================
# LÓGICA MATEMÁTICA DEL MODELO
# =========================================================
def modelo_anclaje_qast(V_r, redshift, h0_b, v_g, alpha, beta, z_t, dz):
    atenuacion_distancia = 1.0 / (1.0 + np.exp((redshift - z_t) / dz))
    impulso_rotacional = alpha * (V_r / v_g) ** beta
    return h0_b + (impulso_rotacional * atenuacion_distancia)

# Predicciones y métricas de ajuste reales
df["H0_model"] = np.round(
    modelo_anclaje_qast(df["V_rot"], df["z"], h0_planck, v_gaia, alpha_amp, beta_exp, z_decay, sigma_z), 
    2
)
df["residual"] = np.round(df["H0_obs"] - df["H0_model"], 2)

# Estadísticos reales de bondad de ajuste
rmse = np.sqrt(np.mean(df["residual"] ** 2))
chi2_red = np.mean((df["residual"] / df["err_H0"]) ** 2)

# =========================================================
# MÉTRICAS EN VIVO DE AJUSTE
# =========================================================
col1, col2, col3 = st.columns(3)
col1.metric("Origen de Datos", origen_datos.split("(")[0].strip())
col2.metric("Error Cuadrático Medio (RMSE)", f"{rmse:.2f} km/s/Mpc")
col3.metric("Chi-Cuadrado Reducido (χ²_ν)", f"{chi2_red:.2f}", help="Valores cercanos a 1.0 indican un ajuste consistente con las barras de error.")

# =========================================================
# VISUALIZACIÓN GRÁFICA INTERACTIVA (RANGO DINÁMICO)
# =========================================================
max_vrot = max(250.0, float(df["V_rot"].max()) * 1.1)
max_z = max(0.06, float(df["z"].max()) * 1.1)

v_rot_grid = np.linspace(0, max_vrot, 60)
z_grid = np.linspace(0.001, max_z, 60)
V_ROT, Z = np.meshgrid(v_rot_grid, z_grid)

H0_SURFACE = modelo_anclaje_qast(V_ROT, Z, h0_planck, v_gaia, alpha_amp, beta_exp, z_decay, sigma_z)

# Ajuste dinámico del eje Z para evitar recortes visuales
z_min_plot = min(60.0, float(df["H0_obs"].min()) - 3.0, float(H0_SURFACE.min()) - 2.0)
z_max_plot = max(80.0, float(df["H0_obs"].max()) + 3.0, float(H0_SURFACE.max()) + 2.0)

fig = go.Figure()

fig.add_trace(go.Surface(
    x=V_ROT, y=Z, z=H0_SURFACE,
    colorscale='Plasma',
    colorbar=dict(title="H0 [km/s/Mpc]", thickness=20, len=0.75),
    showscale=True,
    opacity=0.85,
    name="Superficie Teórica"
))

fig.add_trace(go.Scatter3d(
    x=df["V_rot"], y=df["z"], z=df["H0_obs"],
    error_z=dict(type='data', array=df["err_H0"], visible=True, color='white', thickness=2),
    mode='markers',
    marker=dict(
        size=6,
        color='cyan',
        symbol='diamond',
        line=dict(color='white', width=1)
    ),
    text=df["ID"],
    hovertemplate=(
        "<b>%{text}</b><br>"
        "V_rot: %{x:.1f} km/s<br>"
        "z: %{y:.4f}<br>"
        "H0 Obs: %{z:.2f} km/s/Mpc<extra></extra>"
    ),
    name="Datos Observados"
))

fig.update_layout(
    autosize=True,
    height=650,
    margin=dict(l=0, r=0, b=0, t=10),
    template="plotly_dark",
    scene=dict(
        xaxis=dict(title='Velocidad de Rotación V_rot [km/s]', backgroundcolor="#11151c", gridcolor="#21262d"),
        yaxis=dict(title='Corrimiento al Rojo (z)', backgroundcolor="#11151c", gridcolor="#21262d"),
        zaxis=dict(title='H0 [km/s/Mpc]', backgroundcolor="#11151c", gridcolor="#21262d", range=[z_min_plot, z_max_plot]),
        camera=dict(
            eye=dict(x=1.6, y=-1.4, z=1.1),
            up=dict(x=0, y=0, z=1)
        )
    )
)

st.plotly_chart(fig, width="stretch")

# =========================================================
# TABLA DE SEGUIMIENTO Y DESCARGA
# =========================================================
st.markdown("---")
st.markdown("### 📊 Tabla Cinemática y Residuales del Modelo")

columnas_mostrar = ["ID", "z", "V_obs [km/s]", "d_Mpc", "V_rot", "H0_obs", "err_H0", "H0_model", "residual"]
st.dataframe(df[columnas_mostrar], width="stretch")

csv_export = df[columnas_mostrar].to_csv(index=False).encode('utf-8')
st.download_button(
    label="⬇️ Descargar tabla de resultados (CSV)",
    data=csv_export,
    file_name="resultados_qast.csv",
    mime="text/csv"
)
