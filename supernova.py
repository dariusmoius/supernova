import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from scipy.optimize import curve_fit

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
# INICIALIZACIÓN DE ESTADO (SESSION STATE PARA AUTO-AJUSTE)
# =========================================================
defaults = {
    "h0_planck": 67.40,
    "v_gaia": 220.0,
    "alpha_amp": 5.5,
    "beta_exp": 1.5,
    "z_decay": 0.015,
    "sigma_z": 0.006
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v

# =========================================================
# FUNCIÓN MATEMÁTICA DEL MODELO
# =========================================================
def modelo_anclaje_qast(V_r, redshift, h0_b, v_g, alpha, beta, z_t, dz):
    # Evitar desbordamientos numéricos en la exponencial
    exponente = np.clip((redshift - z_t) / dz, -500, 500)
    atenuacion_distancia = 1.0 / (1.0 + np.exp(exponente))
    impulso_rotacional = alpha * (np.maximum(V_r, 0.0) / v_g) ** beta
    return h0_b + (impulso_rotacional * atenuacion_distancia)

# =========================================================
# PANEL LATERAL: CARGA DE DATOS Y PARAMETRIZACIÓN EXPLÍCITA
# =========================================================
st.sidebar.markdown("## Datos y Optimización")
archivo_csv = st.sidebar.file_uploader(
    "Cargar catálogo real (CSV opcional)", 
    type=["csv"],
    help="El CSV debe contener columnas: ID, z, d_Mpc, V_rot (y opcionalmente err_H0)"
)

# Cargar datos antes de los sliders para que el optimizador tenga acceso a ellos
if archivo_csv is not None:
    df = pd.read_csv(archivo_csv)
    origen_datos = "Catálogo externo cargado por el usuario"
else:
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

# Cálculos cinemáticos consistentes
df["V_obs [km/s]"] = np.round(C_LIGHT * df["z"], 1)
df["H0_obs"] = np.round(df["V_obs [km/s]"] / df["d_Mpc"], 2)
if "err_H0" not in df.columns:
    df["err_H0"] = 1.5

# Botones de Auto-ajuste y Restablecimiento
col_btn1, col_btn2 = st.sidebar.columns(2)

if col_btn1.button("🎯 Auto-ajustar", help="Encuentra los parámetros óptimos por Mínimos Cuadrados Ponderados"):
    try:
        h0_fijo = st.session_state["h0_planck"]
        vg_fijo = st.session_state["v_gaia"]
        
        def func_fit(X, alpha, beta, z_t, dz):
            V_r, redshift = X
            return modelo_anclaje_qast(V_r, redshift, h0_fijo, vg_fijo, alpha, beta, z_t, dz)
        
        p0 = [st.session_state["alpha_amp"], st.session_state["beta_exp"], 
              st.session_state["z_decay"], st.session_state["sigma_z"]]
        bounds = ([0.0, 0.1, 0.005, 0.002], [15.0, 3.0, 0.08, 0.03])
        
        popt, _ = curve_fit(
            func_fit,
            (df["V_rot"].values, df["z"].values),
            df["H0_obs"].values,
            p0=p0,
            sigma=df["err_H0"].values,
            bounds=bounds,
            maxfev=5000
        )
        
        st.session_state["alpha_amp"] = float(np.round(popt[0], 2))
        st.session_state["beta_exp"] = float(np.round(popt[1], 2))
        st.session_state["z_decay"] = float(np.round(popt[2], 3))
        st.session_state["sigma_z"] = float(np.round(popt[3], 3))
        st.sidebar.success("¡Parámetros optimizados!")
    except Exception as e:
        st.sidebar.error(f"No se pudo converger: {e}")

if col_btn2.button("🔄 Restablecer"):
    for k, v in defaults.items():
        st.session_state[k] = v

st.sidebar.markdown("---")
st.sidebar.subheader("1. Parámetros Cosmológicos y de Escala")
h0_planck = st.sidebar.slider(
    "H0 Base Cosmológica (H₀_base) [km/s/Mpc]", 
    min_value=65.0, max_value=75.0, step=0.05, key="h0_planck"
)

v_gaia = st.sidebar.slider(
    "Velocidad de Escala Galáctica (V_escala) [km/s]", 
    min_value=100.0, max_value=300.0, step=5.0, key="v_gaia"
)

st.sidebar.subheader("2. Parámetros de Acoplamiento y Transición")
alpha_amp = st.sidebar.slider(
    "Amplitud de Acoplamiento (α) [km/s/Mpc]", 
    min_value=0.0, max_value=15.0, step=0.1, key="alpha_amp"
)

beta_exp = st.sidebar.slider(
    "Exponente Rotacional (β)", 
    min_value=0.1, max_value=3.0, step=0.05, key="beta_exp"
)

z_decay = st.sidebar.slider(
    "Redshift de Transición (z_trans)", 
    min_value=0.005, max_value=0.08, step=0.001, key="z_decay"
)

sigma_z = st.sidebar.slider(
    "Ancho de Transición Sigmoide (Δz)", 
    min_value=0.002, max_value=0.03, step=0.001, key="sigma_z"
)

# =========================================================
# CUERPO PRINCIPAL: TÍTULO, TRANSPARENCIA Y ECUACIÓN
# =========================================================
st.title("🌌 Motor Operativo: Q.A.S.T. / HDC-CBC")
st.subheader("Evaluación Fenomenológica de la Tensión de Hubble Local")

with st.expander("📖 Metodología, Ecuación del Modelo y Honestidad de Datos", expanded=False):
    st.markdown("""
    Esta herramienta evalúa una **hipótesis fenomenológica** en la que el valor local medido de la constante de Hubble ($H_0$) 
    presenta una desviación positiva respecto al valor de fondo cosmológico ($H_{0,\\text{base}}$) en función de la cinemática 
    rotacional de la galaxia anfitriona ($V_{\\text{rot}}$) y su corrimiento al rojo corregido ($z_{\\text{HD}}$):
    """)
    st.latex(r"H_{0,\text{model}}(V_{\text{rot}}, z) = H_{0,\text{base}} + \alpha \left(\frac{V_{\text{rot}}}{V_{\text{escala}}}\right)^{\beta} \cdot \frac{1}{1 + \exp\left(\frac{z - z_{\text{trans}}}{\Delta z}\right)}")
    st.caption(
        "⚠️ Nota de transparencia: El botón 'Auto-ajustar' ejecuta una regresión no lineal por mínimos cuadrados ponderados "
        "(scipy.optimize.curve_fit) manteniendo fijos H₀_base y V_escala para evitar degeneración entre parámetros."
    )

# =========================================================
# CÁLCULO DE PREDICCIONES Y MÉTRICAS REALES
# =========================================================
df["H0_model"] = np.round(
    modelo_anclaje_qast(df["V_rot"], df["z"], h0_planck, v_gaia, alpha_amp, beta_exp, z_decay, sigma_z), 
    2
)
df["residual"] = np.round(df["H0_obs"] - df["H0_model"], 2)

rmse = np.sqrt(np.mean(df["residual"] ** 2))
chi2_red = np.mean((df["residual"] / df["err_H0"]) ** 2)

col1, col2, col3 = st.columns(3)
col1.metric("Origen de Datos", origen_datos.split("(")[0].strip())
col2.metric("Error Cuadrático Medio (RMSE)", f"{rmse:.2f} km/s/Mpc")
col3.metric("Chi-Cuadrado Reducido (χ²_ν)", f"{chi2_red:.2f}", help="Valores cercanos o menores a 1.0 indican un ajuste consistente con las barras de error.")

# =========================================================
# VISUALIZACIÓN GRÁFICA INTERACTIVA (RANGO DINÁMICO)
# =========================================================
max_vrot = max(250.0, float(df["V_rot"].max()) * 1.1)
max_z = max(0.06, float(df["z"].max()) * 1.1)

v_rot_grid = np.linspace(0, max_vrot, 60)
z_grid = np.linspace(0.001, max_z, 60)
V_ROT, Z = np.meshgrid(v_rot_grid, z_grid)

H0_SURFACE = modelo_anclaje_qast(V_ROT, Z, h0_planck, v_gaia, alpha_amp, beta_exp, z_decay, sigma_z)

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

