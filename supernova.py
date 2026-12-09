import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from scipy.optimize import curve_fit

# Constante física exacta: Velocidad de la luz en el vacío [km/s]
C_LIGHT = 299792.458

# =========================================================
# CONFIGURACIÓN DE INTERFAZ Y ESTILOS
# =========================================================
st.set_page_config(
    page_title="Q.A.S.T. Engine - Validación Científica",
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
# INICIALIZACIÓN DE ESTADO (SESSION STATE)
# =========================================================
defaults = {
    "h0_planck": 67.40,
    "v_gaia": 220.0,
    "alpha_amp": 5.5,
    "beta_exp": 1.5,
    "z_decay": 0.015,
    "sigma_z": 0.006,
    "optimizado": False
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v

# =========================================================
# FUNCIÓN MATEMÁTICA DEL MODELO
# =========================================================
def modelo_anclaje_qast(V_r, redshift, h0_b, v_g, alpha, beta, z_t, dz):
    exponente = np.clip((redshift - z_t) / dz, -500, 500)
    atenuacion_distancia = 1.0 / (1.0 + np.exp(exponente))
    impulso_rotacional = alpha * (np.maximum(V_r, 0.0) / v_g) ** beta
    return h0_b + (impulso_rotacional * atenuacion_distancia)

# =========================================================
# PANEL LATERAL: CARGA DE DATOS Y VALIDACIÓN CRUZADA
# =========================================================
st.sidebar.markdown("## Datos y Validación Cruzada")
archivo_csv = st.sidebar.file_uploader(
    "Cargar catálogo corregido por v_pec (CSV)", 
    type=["csv"],
    help="Columnas requeridas: ID, z (corregido CMB + v_pec), d_Mpc, V_rot (opcional: err_H0)"
)

if archivo_csv is not None:
    df = pd.read_csv(archivo_csv)
    origen_datos = "Catálogo externo (z_HD corregido)"
else:
    # Muestra calibrada en el flujo de Hubble (z_HD ya corregido por CMB y velocidad peculiar)
    datos_muestra = {
        "ID": ["SN2006ax", "SN2006et", "SN2007bd", "SN2007ca", "SN2008bf",
               "SN2005el", "SN2005eq", "SN2005hc", "SN2005iq", "SN2005kc",
               "SN2005ki", "SN2006D", "SN2007A", "SN2007S", "SN2007af"],
        "z": [0.0179, 0.0216, 0.0319, 0.0151, 0.0251,
              0.0149, 0.0284, 0.0450, 0.0330, 0.0139,
              0.0204, 0.0096, 0.0167, 0.0150, 0.0063],
        "d_Mpc": [73.2, 88.5, 131.8, 61.5, 103.4,
                  60.8, 117.5, 188.2, 137.0, 56.6,
                  83.8, 38.9, 68.1, 61.2, 25.4],
        "V_rot": [185.0, 210.0, 175.0, 145.0, 235.0,
                  195.0, 165.0, 190.0, 155.0, 225.0,
                  205.0, 130.0, 180.0, 160.0, 135.0],
        "err_H0": [1.4, 1.3, 1.2, 1.5, 1.3,
                   1.5, 1.2, 1.1, 1.2, 1.6,
                   1.4, 1.7, 1.5, 1.5, 1.8]
    }
    df = pd.DataFrame(datos_muestra)
    origen_datos = "Flujo de Hubble (z_HD corregido v_pec)"

# Cálculos cinemáticos sobre el redshift corregido (z_HD)
df["V_cosmo [km/s]"] = np.round(C_LIGHT * df["z"], 1)
df["H0_obs"] = np.round(df["V_cosmo [km/s]"] / df["d_Mpc"], 2)
if "err_H0" not in df.columns:
    df["err_H0"] = 1.5

# División reproducible 70% Entrenamiento / 30% Prueba (Validación Cruzada)
np.random.seed(42)
indices = np.random.permutation(len(df))
n_train = max(4, int(0.7 * len(df)))
train_idx = indices[:n_train]
test_idx = indices[n_train:]

df["Conjunto"] = "Prueba (30%)"
df.iloc[train_idx, df.columns.get_loc("Conjunto")] = "Entrenamiento (70%)"

# Botones de Auto-ajuste (solo sobre Entrenamiento) y Restablecimiento
col_btn1, col_btn2 = st.sidebar.columns(2)

if col_btn1.button("🎯 Auto-ajustar", help="Entrena solo con el 70% de los datos y evalúa en el 30% oculto"):
    try:
        h0_fijo = st.session_state["h0_planck"]
        vg_fijo = st.session_state["v_gaia"]
        df_train = df.iloc[train_idx]
        
        def func_fit(X, alpha, beta, z_t, dz):
            V_r, redshift = X
            return modelo_anclaje_qast(V_r, redshift, h0_fijo, vg_fijo, alpha, beta, z_t, dz)
        
        p0 = [st.session_state["alpha_amp"], st.session_state["beta_exp"], 
              st.session_state["z_decay"], st.session_state["sigma_z"]]
        bounds = ([0.0, 0.1, 0.005, 0.002], [15.0, 3.0, 0.08, 0.03])
        
        popt, _ = curve_fit(
            func_fit,
            (df_train["V_rot"].values, df_train["z"].values),
            df_train["H0_obs"].values,
            p0=p0,
            sigma=df_train["err_H0"].values,
            bounds=bounds,
            maxfev=5000
        )
        
        st.session_state["alpha_amp"] = float(np.round(popt[0], 2))
        st.session_state["beta_exp"] = float(np.round(popt[1], 2))
        st.session_state["z_decay"] = float(np.round(popt[2], 3))
        st.session_state["sigma_z"] = float(np.round(popt[3], 3))
        st.session_state["optimizado"] = True
        st.sidebar.success(f"Calibrado con {n_train} SNe. Evaluando en {len(test_idx)} ocultas.")
    except Exception as e:
        st.sidebar.error(f"No se pudo converger: {e}")

if col_btn2.button("🔄 Restablecer"):
    for k, v in defaults.items():
        st.session_state[k] = v

st.sidebar.markdown("---")
st.sidebar.subheader("1. Parámetros Cosmológicos y de Escala")
h0_planck = st.sidebar.slider("H0 Base Cosmológica (H₀_base) [km/s/Mpc]", 65.0, 75.0, step=0.05, key="h0_planck")
v_gaia = st.sidebar.slider("Velocidad de Escala Galáctica (V_escala) [km/s]", 100.0, 300.0, step=5.0, key="v_gaia")

st.sidebar.subheader("2. Parámetros de Acoplamiento y Transición")
alpha_amp = st.sidebar.slider("Amplitud de Acoplamiento (α) [km/s/Mpc]", 0.0, 15.0, step=0.1, key="alpha_amp")
beta_exp = st.sidebar.slider("Exponente Rotacional (β)", 0.1, 3.0, step=0.05, key="beta_exp")
z_decay = st.sidebar.slider("Redshift de Transición (z_trans)", 0.005, 0.08, step=0.001, key="z_decay")
sigma_z = st.sidebar.slider("Ancho de Transición Sigmoide (Δz)", 0.002, 0.03, step=0.001, key="sigma_z")

# =========================================================
# CUERPO PRINCIPAL: TÍTULO Y TRANSPARENCIA
# =========================================================
st.title("🌌 Motor Operativo: Q.A.S.T. / HDC-CBC")
st.subheader("Validación Cruzada con Velocidad Peculiar Corregida ($z_{\\text{HD}}$)")

with st.expander("📖 Metodología, Corrección de Velocidad Peculiar y Criterios AIC/BIC", expanded=False):
    st.markdown("""
    * **Corrección de Velocidad Peculiar ($z_{\\text{HD}}$):** Todas las velocidades de recesión ($V_{\\text{cosmo}} = c \\cdot z_{\\text{HD}}$) y valores de $H_{0,\\text{obs}}$ se calculan a partir del corrimiento al rojo corregido al marco del CMB y descontando los flujos peculiares locales.
    * **Validación Cruzada (Train/Test Split):** El botón *Auto-ajustar* calibra los 4 parámetros libres ($\\alpha, \\beta, z_{\\text{trans}}, \\Delta z$) usando únicamente el **70% de las supernovas** (rombos celestes) y mide el poder predictivo sobre el **30% restante** oculto (círculos dorados).
    * **Comparación Estadística (AIC):** Evalúa si la mejora del ajuste justifica agregar 4 parámetros frente al modelo estándar plano ($H_0 = H_{0,\\text{base}}$). Un **ΔAIC negativo** favorece al modelo Q.A.S.T.
    """)
    st.latex(r"H_{0,\text{model}}(V_{\text{rot}}, z_{\text{HD}}) = H_{0,\text{base}} + \alpha \left(\frac{V_{\text{rot}}}{V_{\text{escala}}}\right)^{\beta} \cdot \frac{1}{1 + \exp\left(\frac{z_{\text{HD}} - z_{\text{trans}}}{\Delta z}\right)}")

# =========================================================
# CÁLCULO DE PREDICCIONES, MÉTRICAS TRAIN/TEST Y AIC
# =========================================================
df["H0_model"] = np.round(
    modelo_anclaje_qast(df["V_rot"], df["z"], h0_planck, v_gaia, alpha_amp, beta_exp, z_decay, sigma_z), 
    2
)
df["residual"] = np.round(df["H0_obs"] - df["H0_model"], 2)

res_train = df.iloc[train_idx]["residual"]
res_test = df.iloc[test_idx]["residual"]

rmse_train = np.sqrt(np.mean(res_train ** 2))
rmse_test = np.sqrt(np.mean(res_test ** 2)) if len(res_test) > 0 else 0.0
chi2_total = np.sum((df["residual"] / df["err_H0"]) ** 2)
chi2_red = chi2_total / max(1, (len(df) - 4))

chi2_plano = np.sum(((df["H0_obs"] - h0_planck) / df["err_H0"]) ** 2)
aic_qast = chi2_total + 2 * 4
aic_plano = chi2_plano + 2 * 1

col1, col2, col3, col4 = st.columns(4)
col1.metric("RMSE Entrenamiento (70%)", f"{rmse_train:.2f} km/s/Mpc")
col2.metric("RMSE Prueba Oculta (30%)", f"{rmse_test:.2f} km/s/Mpc", delta=f"{rmse_test - rmse_train:+.2f} vs Train", delta_color="inverse")
col3.metric("Chi-Cuadrado Reducido (χ²_ν)", f"{chi2_red:.2f}")
col4.metric("AIC: Q.A.S.T. vs Plano", f"{aic_qast:.1f} vs {aic_plano:.1f}", delta=f"ΔAIC = {aic_qast - aic_plano:.1f}", delta_color="inverse")

# =========================================================
# VISUALIZACIÓN GRÁFICA INTERACTIVA 3D (TRAIN VS TEST)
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
colorbar=dict(title="H0 [km/s/Mpc]", thickness=18, len=0.75),
showscale=True,
opacity=0.82,
name="Superficie Q.A.S.T."
))
df_tr = df.iloc[train_idx]
fig.add_trace(go.Scatter3d(
    x=df_tr["V_rot"], y=df_tr["z"], z=df_tr["H0_obs"],
    error_z=dict(type='data', array=df_tr["err_H0"], visible=True, color='cyan', thickness=2),
    mode='markers',
    marker=dict(size=6, color='cyan', symbol='diamond', line=dict(color='white', width=1)),
    text=df_tr["ID"],
    hovertemplate="%{text} (Train) | V_rot: %{x:.1f} km/s | z_HD: %{y:.4f} | H0 Obs: %{z:.2f}<extra></extra>",
    name="Entrenamiento (70%)"
))

df_te = df.iloc[test_idx]
fig.add_trace(go.Scatter3d(
    x=df_te["V_rot"], y=df_te["z"], z=df_te["H0_obs"],
    error_z=dict(type='data', array=df_te["err_H0"], visible=True, color='gold', thickness=2),
    mode='markers',
    marker=dict(size=8, color='gold', symbol='circle', line=dict(color='black', width=1)),
    text=df_te["ID"],
    hovertemplate="%{text} (Prueba Oculta) | V_rot: %{x:.1f} km/s | z_HD: %{y:.4f} | H0 Obs: %{z:.2f}<extra></extra>",
    name="Prueba Oculta (30%)"
))

fig.update_layout(
    autosize=True,
    height=620,
    margin=dict(l=0, r=0, b=0, t=10),
    template="plotly_dark",
    legend=dict(yanchor="top", y=0.98, xanchor="left", x=0.02, bgcolor="rgba(22,27,34,0.8)"),
    scene=dict(
        xaxis=dict(title='Velocidad de Rotación V_rot [km/s]', backgroundcolor="#11151c", gridcolor="#21262d"),
        yaxis=dict(title='Redshift Corregido (z_HD)', backgroundcolor="#11151c", gridcolor="#21262d"),
        zaxis=dict(title='H0 [km/s/Mpc]', backgroundcolor="#11151c", gridcolor="#21262d", range=[z_min_plot, z_max_plot]),
        camera=dict(eye=dict(x=1.6, y=-1.4, z=1.1), up=dict(x=0, y=0, z=1))
    )
)

st.plotly_chart(fig, width="stretch")

# =========================================================
# GRÁFICO 2D DE RESIDUALES VS REDSHIFT (DIAGNÓSTICO DE SESGO)
# =========================================================
st.markdown("### 📉 Diagnóstico de Residuales (H0_obs - H0_model)")
fig_res = go.Figure()

fig_res.add_hline(y=0, line_dash="dash", line_color="#8b949e")

for grupo, color, simbolo in [("Entrenamiento (70%)", "cyan", "diamond"), ("Prueba (30%)", "gold", "circle")]:
    sub = df[df["Conjunto"] == grupo]
    fig_res.add_trace(go.Scatter(
        x=sub["z"], y=sub["residual"],
        error_y=dict(type='data', array=sub["err_H0"], visible=True, thickness=1.5),
        mode='markers',
        marker=dict(size=9, color=color, symbol=simbolo, line=dict(color='white', width=1)),
        text=sub["ID"],
        hovertemplate="%{text} | z_HD: %{x:.4f} | Residual: %{y:+.2f} km/s/Mpc<extra></extra>",
        name=grupo
    ))

fig_res.update_layout(
    height=300,
    margin=dict(l=20, r=20, b=20, t=20),
    template="plotly_dark",
    xaxis_title="Redshift Corregido por Velocidad Peculiar (z_HD)",
    yaxis_title="Residual [km/s/Mpc]",
    plot_bgcolor="#11151c",
    paper_bgcolor="#0e1117"
)
st.plotly_chart(fig_res, width="stretch")

# =========================================================
# TABLA DE SEGUIMIENTO Y DESCARGA
# =========================================================
st.markdown("---")
st.markdown("### 📊 Tabla Cinemática y Resultados por Conjunto")

df_tabla = df.rename(columns={"z": "z_HD (corr)"})
columnas_mostrar = ["ID", "Conjunto", "z_HD (corr)", "V_cosmo [km/s]", "d_Mpc", "V_rot", "H0_obs", "err_H0", "H0_model", "residual"]
st.dataframe(df_tabla[columnas_mostrar], width="stretch")

csv_export = df_tabla[columnas_mostrar].to_csv(index=False).encode('utf-8')
st.download_button(
    label="⬇️ Descargar tabla completa con validación (CSV)",
    data=csv_export,
    file_name="resultados_validacion_qast.csv",
    mime="text/csv"
)
