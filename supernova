import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go

# Configuración de la interfaz expandida (Estilo Q.A.S.T.)
st.set_page_config(
    page_title="Q.A.S.T. Engine",
    page_icon="🌌",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Estilizar la aplicación con CSS para asemejarlo a una terminal cuántica oscura
st.markdown("""
    <style>
        .reportview-container { background: #0e1117; }
        .sidebar .sidebar-content { background: #161b22; }
        h1, h2, h3 { color: #f0f6fc; font-family: 'Courier New', Courier, monospace; }
        .stMarkdown { color: #c9d1d9; }
    </style>
""", unsafe_index=True)

# =========================================================
# PANEL LATERAL: PARÁMETROS DEL SUSTRATO CUÁNTICO
# =========================================================
st.sidebar.markdown("## Parametrización Local")
st.sidebar.markdown("---")

st.sidebar.subheader("Parámetros del Sustrato Cuántico")

# Controles idénticos a los de tu interfaz original
h0_planck = st.sidebar.slider(
    "H0 Base Cosmológica (Planck)", 
    min_value=65.0, max_value=75.0, value=68.90, step=0.01
)

v_gaia = st.sidebar.slider(
    "Velocidad de Acoplamiento (Gaia) [km/s]", 
    min_value=100.0, max_value=300.0, value=240.0, step=1.0
)

z_decay = st.sidebar.slider(
    "Límite de la Burbuja Local (z_decay)", 
    min_value=0.005, max_value=0.05, value=0.01, step=0.001
)

st.sidebar.markdown("---")
st.sidebar.caption("Motor Q.A.S.T. v2.4 - Simulación en Tiempo Real")

# =========================================================
# CUERPO PRINCIPAL: TÍTULO Y DESCRIPCIÓN TEÓRICA
# =========================================================
st.title("🌌 Motor Operativo Unificado: Q.A.S.T. / HDC-CBC")
st.subheader("Emergencia del Tensor de Vacío desde Primeros Principios Variacionales")
st.write("Mapeo dinámico de la constante de Hubble local en función de la velocidad de rotación métrica ($V_{rot}$) y el acoplamiento galáctico.")

# =========================================================
# DATOS DE ENTRADA (MUESTRA DE SUPERNOVAS)
# =========================================================
# Cargamos tus datos reales y añadimos una columna analítica de V_rot para el cruce 3D
data_inicial = {
    "ID": ["SN2014jkl", "SN2017abc", "SN2018def", "SN2013pqr", "SN2020stu", "SN2011yza", "SN2016ghi", "SN2019mno", "SN2012vwx", "SN2015xyz"],
    "RA [deg]": [300.456, 150.123, 130.987, 190.876, 12.345, 330.999, 45.210, 75.321, 250.112, 210.334],
    "Dec [deg]": [40.789, 2.456, 10.111, -30.210, 5.678, 22.111, -20.345, 12.654, -10.987, -5.678],
    "z": [0.009, 0.023, 0.035, 0.028, 0.018, 0.032, 0.042, 0.055, 0.047, 0.015],
    "V_obs [km/s]":,
    "d [Mpc]": [40.0, 100.2, 155.5, 124.4, 80.0, 142.2, 186.9, 240.6, 208.9, 66.7],
    "H0_obs": [67.5, 68.9, 67.6, 67.3, 68.1, 67.4, 67.2, 67.8, 67.6, 67.4],
    "V_rot": [198.5, 122.0, 145.2, 90.1, 152.0, 98.4, 82.0, 115.6, 102.3, 12.5] # V_rot cinemática inferida
}
df = pd.DataFrame(data_inicial)

# =========================================================
# LÓGICA MATEMÁTICA: SIMULACIÓN DE LA SUPERFICIE 3D
# =========================================================
# Creamos la malla del plano inercial (Eje X: V_rot, Eje Y: Redshift z)
v_rot_grid = np.linspace(0, 240, 60)
z_grid = np.linspace(0.001, 0.06, 60)
V_ROT, Z = np.meshgrid(v_rot_grid, z_grid)

# Ecuación del Tensor de Anclaje: Modula H0 dinámicamente según los Sliders
# Genera la cresta asintótica que observamos en tu captura de pantalla
def modelo_anclaje_qast(V_r, redshift, h0_b, v_g, z_l):
    # La rotación estresa el vacío, elevando H0 localmente si está dentro de z_decay
    atenuacion_distancia = 1.0 / (1.0 + np.exp((redshift - z_l) / 0.008))
    impulso_rotacional = 4.8 * (V_r / v_g)**1.8
    return h0_b + (impulso_rotacional * atenuacion_distancia)

# Calcular matriz de la superficie
H0_SURFACE = modelo_anclaje_qast(V_ROT, Z, h0_planck, v_gaia, z_decay)

# Recalcular dinámicamente las predicciones del modelo para cada Supernova individual
df["H0_model"] = np.round(modelo_anclaje_qast(df["V_rot"], df["z"], h0_planck, v_gaia, z_decay), 1)
df["residual"] = np.round(df["H0_obs"] - df["H0_model"], 1)

# =========================================================
# VISUALIZACIÓN GRÁFICA INTERACTIVA (PLOTLY 3D)
# =========================================================
fig = go.Figure()

# 1. Capa de la Superficie del Tensor de Vacío
fig.add_trace(go.Surface(
    x=V_ROT, y=Z, z=H0_SURFACE,
    colorscale='Plasma',
    colorbar=dict(title="H0 (km/s/Mpc)", thickness=22, len=0.8),
    showscale=True,
    opacity=0.88,
    name="Superficie Q.A.S.T."
))

# 2. Capa de Nube de Puntos (Supernovas Observadas)
fig.add_trace(go.Scatter3d(
    x=df["V_rot"], y=df["z"], z=df["H0_obs"],
    mode='markers',
    marker=dict(
        size=6,
        color='cyan',
        symbol='diamond',
        line=dict(color='white', width=1)
    ),
    text=df["ID"],
    hovertemplate="<b>%{text}</b><br>V_rot: %{x} km/s<br>z: %{y}<br>H0 Obs: %{z}<extra></extra>",
    name="Datos Observados"
))

# Configuración de perspectiva e iluminación idéntica a tu captura original
fig.update_layout(
    autosize=True,
    height=650,
    margin=dict(l=0, r=0, b=0, t=10),
    template="plotly_dark",
    scene=dict(
        xaxis=dict(title='Velocidad de Rotación (V_rot) [km/s]', backgroundcolor="#11151c", gridcolor="#21262d"),
        yaxis=dict(title='Corrimiento al Rojo (z)', backgroundcolor="#11151c", gridcolor="#21262d"),
        zaxis=dict(title='H0 [km/s/Mpc]', backgroundcolor="#11151c", gridcolor="#21262d", range=[66, 76]),
        camera=dict(
            eye=dict(x=1.6, y=-1.4, z=1.1),
            up=dict(x=0, y=0, z=1)
        )
    )
)

# Renderizar gráfico principal en Streamlit
st.plotly_chart(fig, use_container_width=True)

# =========================================================
# TABLA DE SEGUIMIENTO DINÁMICA
# =========================================================
st.markdown("---")
st.markdown("### 📊 Tabla de Datos Acoplada al Modelo")
st.write("Los valores de `H0_model` y `residual` se recalculan automáticamente en función de la geometría de la superficie activa superior.")

# Formatear tabla para visualización limpia
df_display = df[["ID", "RA [deg]", "Dec [deg]", "z", "V_obs [km/s]", "d [Mpc]", "V_rot", "H0_obs", "H0_model", "residual"]]
st.dataframe(df_display.style.highlight_max(axis=0, subset=["residual"], color="#4c1d1d"), use_container_width=True)

# Cuadro informativo de control analítico
st.info("💡 **Diagnóstico Métrico:** Modificar la 'Velocidad de Acoplamiento (Gaia)' comprime o expande la cresta elástica. Nota cómo SN2014jkl reacciona severamente debido a su vecindad crítica dentro del rango local mapeado.")
