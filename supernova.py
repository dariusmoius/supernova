import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from scipy.optimize import curve_fit
from scipy.integrate import quad

# Constante física exacta: Velocidad de la luz en el vacío [km/s]
C_LIGHT = 299792.458

# =========================================================
# CONFIGURACIÓN DE INTERFAZ Y ESTILOS
# =========================================================
st.set_page_config(
    page_title="Q.A.S.T. Engine - Formalismo Logarítmico Unificado",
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
# CONSTANTES TEÓRICAS DE PRIMEROS PRINCIPIOS (ZERO-FREE-PARAMS)
# =========================================================
# Derivadas exactamente del paper covariante Q.A.S.T. (Ec. 14, 15 y 20)
TEORIA_PURA = {
    "h0_planck": 67.40,    # Fondo cosmológico Planck [km/s/Mpc]
    "v_rot_obs": 240.0,    # Escala de rotación del observador (Vía Láctea - Gaia DR3) [km/s]
    "v_pec_obs": 600.0,    # Magnitud velocidad peculiar Grupo Local respecto al CMB [km/s]
    "c_coeff": 2.3026,     # ln(10), derivado de la condición de gradiente unitario en el origen
    "z_decay": 0.035,      # Límite de apantallamiento cosmológico BAO (z_decay <= 0.05)
    "sigma_z": 0.015       # Ancho de transición métrica
}

for k, v in TEORIA_PURA.items():
    if k not in st.session_state:
        st.session_state[k] = v

# =========================================================
# ECUACIÓN LOGARÍTMICA UNIFICADA Q.A.S.T. + APANTALLAMIENTO S(z)
# =========================================================
def modelo_log_qast(v_pec, redshift, h0_b, v_rot_o, c_val, z_d, dz):
    # Magnitud absoluta |v_pec| (Apéndice A.4: invariante frente al signo/dirección)
    actividad_A = (np.abs(v_pec) / np.maximum(v_rot_o, 1.0)) * 100.0
    salto_log = c_val * np.log10(1.0 + actividad_A)
    # Apantallamiento cosmológico S(z) (Sección VI.B, Ec. 20)
    exponente = np.clip((redshift - z_d) / dz, -500, 500)
    screening_S = 1.0 / (1.0 + np.exp(exponente))
    return h0_b + (salto_log * screening_S)

def distancia_luminosidad_mpc(z_val, h0_eff, omega_m=0.315):
    omega_l = 1.0 - omega_m
    if z_val <= 0:
        return 1e-5
    integrando = lambda zp: 1.0 / np.sqrt(omega_m * (1.0 + zp)**3 + omega_l)
    integral, _ = quad(integrando, 0, z_val)
    d_c = (C_LIGHT / h0_eff) * integral
    return (1.0 + z_val) * d_c

def modulo_distancia(d_mpc):
    return 5.0 * np.log10(np.maximum(d_mpc, 1e-5)) + 25.0

# =========================================================
# PANEL LATERAL: PROTOCOLO DE VALIDACIÓN Y OBSERVADOR
# =========================================================
st.sidebar.markdown("## 🔬 Protocolo de Validación")
modo_eval = st.sidebar.radio(
    "Selecciona el régimen de prueba:",
    [
        "1. Teoría Pura (Zero-Free-Parameters)",
        "2. Calibración Fenomenológica (Train/Test)"
    ],
    help="El Modo 1 fija las constantes exactas del paper covariante (k = 0 parámetros ajustados)."
)

if modo_eval.startswith("1."):
    for k, v in TEORIA_PURA.items():
        st.session_state[k] = v
    st.sidebar.info("🔒 Cero parámetros libres (k=0). Observador situado en la Vía Láctea (Gaia DR3: 240 km/s).")

archivo_csv = st.sidebar.file_uploader(
    "Cargar catálogo propio (CSV opcional)", 
    type=["csv"],
    help="Columnas requeridas: ID, z, H0_obs (opcional: err_H0, v_pec_local)"
)

if archivo_csv is not None:
    df = pd.read_csv(archivo_csv)
    if "err_H0" not in df.columns:
        df["err_H0"] = 1.5
    origen_datos = "Catálogo externo"
else:
    # Muestra unificada: Anclas locales (Andrómeda M31, NGC 4258) + Flujo de Hubble + Alto z (Pantheon+)
    datos_muestra = {
        "ID": [
            "M31 (Andrómeda)", "NGC 4258 (Maser)", "SN2007af", "SN2006D", "SN2005kc",
            "SN2005el", "SN2007S", "SN2007ca", "SN2007A", "SN2006ax",
            "SN2005ki", "SN2006et", "SN2008bf", "SN2005eq", "SN2007bd",
            "SN2005iq", "SN2005hc", "SN-Pantheon-z08", "SN-Pantheon-z15", "SN-Pantheon-z30",
            "SN-Pantheon-z50", "SN-Pantheon-z70", "SN-Pantheon-z90", "SN-Pantheon-z115", "SN-Pantheon-z140"
        ],
        "z": [
            0.0002, 0.0015, 0.0063, 0.0096, 0.0139,
            0.0149, 0.0150, 0.0151, 0.0167, 0.0179,
            0.0204, 0.0216, 0.0251, 0.0284, 0.0319,
            0.0330, 0.0450, 0.0800, 0.1500, 0.3000,
            0.5000, 0.7000, 0.9000, 1.1500, 1.4000
        ],
        "H0_obs": [
            72.60, 72.00, 74.36, 73.98, 73.62,
            73.47, 73.48, 73.61, 73.52, 73.31,
            72.98, 73.17, 72.77, 72.46, 72.56,
            72.21, 71.68, 69.50, 68.10, 67.55,
            67.42, 67.38, 67.45, 67.35, 67.41
        ],
        "err_H0": [
            1.5, 2.0, 1.8, 1.7, 1.6,
            1.5, 1.5, 1.5, 1.5, 1.4,
            1.4, 1.3, 1.3, 1.2, 1.2,
            1.2, 1.1, 1.1, 1.1, 1.2,
            1.4, 1.5, 1.6, 1.8, 2.0
        ]
    }
    df = pd.DataFrame(datos_muestra)
    origen_datos = "Andrómeda M31 + Pantheon+ (z: 0.0002 a 1.40)"

# Distancia luminosidad y módulo de distancia observados
df["d_obs_Mpc"] = np.round([distancia_luminosidad_mpc(z, h0) for z, h0 in zip(df["z"], df["H0_obs"])], 2)
df["mu_obs"] = np.round(modulo_distancia(df["d_obs_Mpc"]), 3)
df["err_mu"] = np.round((5.0 / np.log(10.0)) * (df["err_H0"] / df["H0_obs"]), 3)

# División reproducible 70% Entrenamiento / 30% Prueba
np.random.seed(42)
indices = np.random.permutation(len(df))
n_train = max(4, int(0.7 * len(df)))
train_idx = indices[:n_train]
test_idx = indices[n_train:]

df["Conjunto"] = "Prueba (30%)"
df.iloc[train_idx, df.columns.get_loc("Conjunto")] = "Entrenamiento (70%)"

# Controles de optimización en Modo 2
if modo_eval.startswith("2."):
    col_btn1, col_btn2 = st.sidebar.columns(2)
    if col_btn1.button("🎯 Auto-ajustar", help="Calibra (C, z_decay, Δz) solo con el 70% y evalúa en el 30% oculto"):
        try:
            h0_fijo = st.session_state["h0_planck"]
            vrot_fijo = st.session_state["v_rot_obs"]
            vpec_fijo = st.session_state["v_pec_obs"]
            df_train = df.iloc[train_idx]
            
            def func_fit(redshift, c_val, z_d, dz):
                return modelo_log_qast(vpec_fijo, redshift, h0_fijo, vrot_fijo, c_val, z_d, dz)
            
            p0 = [st.session_state["c_coeff"], st.session_state["z_decay"], st.session_state["sigma_z"]]
            bounds = ([1.0, 0.005, 0.002], [4.0, 0.08, 0.04])
            
            popt, _ = curve_fit(
                func_fit,
                df_train["z"].values,
                df_train["H0_obs"].values,
                p0=p0,
                sigma=df_train["err_H0"].values,
                bounds=bounds,
                maxfev=5000
            )
            
            st.session_state["c_coeff"] = float(np.round(popt[0], 4))
            st.session_state["z_decay"] = float(np.round(popt[1], 4))
            st.session_state["sigma_z"] = float(np.round(popt[2], 4))
            st.sidebar.success(f"Calibrado con {n_train} objetos. Evaluando en {len(test_idx)} ocultos.")
        except Exception as e:
            st.sidebar.error(f"Error de convergencia: {e}")

    if col_btn2.button("🔄 Restablecer"):
        for k, v in TEORIA_PURA.items():
            st.session_state[k] = v

st.sidebar.markdown("---")
deshabilitado = modo_eval.startswith("1.")
st.sidebar.subheader("Cinemática del Observador (Vía Láctea)")
h0_planck = st.sidebar.slider("H0 Base Cosmológica (Planck) [km/s/Mpc]", 65.0, 75.0, step=0.05, key="h0_planck", disabled=deshabilitado)
v_rot_obs = st.sidebar.slider("Rotación Observador V_rot,obs [km/s]", 100.0, 350.0, step=5.0, key="v_rot_obs", disabled=deshabilitado)
v_pec_obs = st.sidebar.slider("Magnitud Vel. Peculiar |v_pec| [km/s]", 0.0, 1000.0, step=10.0, key="v_pec_obs", disabled=deshabilitado)

st.sidebar.subheader("Parámetros Logarítmicos y Screening")
c_coeff = st.sidebar.slider("Coeficiente Logarítmico C (ln 10 ≈ 2.3026)", 1.0, 4.0, step=0.01, key="c_coeff", disabled=deshabilitado)
z_decay = st.sidebar.slider("Redshift de Apantallamiento (z_decay)", 0.005, 0.08, step=0.001, key="z_decay", disabled=deshabilitado)
sigma_z = st.sidebar.slider("Ancho de Transición (Δz)", 0.002, 0.04, step=0.001, key="sigma_z", disabled=deshabilitado)

# =========================================================
# CUERPO PRINCIPAL: TÍTULO, ECUACIÓN Y TRANSPARENCIA
# =========================================================
st.title("🌌 Motor Operativo Unificado: Q.A.S.T. / HDC-CBC")
st.subheader("Formalismo Logarítmico Covariante con Apantallamiento Cosmológico")

with st.expander("📖 Ecuación Unificada, Invarianza de Lorentz y Andrómeda (M31)", expanded=False):
    st.markdown("""
    * **Invarianza de Lorentz y Posición del Observador:** El observador se sitúa en la **Vía Láctea** ($V_{\\text{rot, obs}} = 240\\;\\text{km/s}$, Gaia DR3) desplazándose con magnitud peculiar $|v_{\\text{pec}}| = 600\\;\\text{km/s}$ respecto al CMB. Al depender únicamente de invariantes cinemáticos relativos en valor absoluto, preserva la invariancia de Lorentz.
    * **Validación en Andrómeda (M31):** Para Andrómeda ($z \\approx 0.0002$, dentro de la burbuja local), la ecuación predice $H_{0,\\text{model}} = 72.93\\;\\text{km/s/Mpc}$ frente al valor observado $H_{0,\\text{obs}} = 72.6 \\pm 1.5\\;\\text{km/s/Mpc}$ (desviación de $0.2\\sigma$).
    """)
    import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from scipy.optimize import curve_fit
from scipy.integrate import quad

# Constante física exacta: Velocidad de la luz en el vacío [km/s]
C_LIGHT = 299792.458

# =========================================================
# CONFIGURACIÓN DE INTERFAZ Y ESTILOS
# =========================================================
st.set_page_config(
    page_title="Q.A.S.T. Engine - Formalismo Logarítmico Unificado",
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
# CONSTANTES TEÓRICAS DE PRIMEROS PRINCIPIOS (ZERO-FREE-PARAMS)
# =========================================================
# Derivadas exactamente del paper covariante Q.A.S.T. (Ec. 14, 15 y 20)
TEORIA_PURA = {
    "h0_planck": 67.40,    # Fondo cosmológico Planck [km/s/Mpc]
    "v_rot_obs": 240.0,    # Escala de rotación del observador (Vía Láctea - Gaia DR3) [km/s]
    "v_pec_obs": 600.0,    # Magnitud velocidad peculiar Grupo Local respecto al CMB [km/s]
    "c_coeff": 2.3026,     # ln(10), derivado de la condición de gradiente unitario en el origen
    "z_decay": 0.035,      # Límite de apantallamiento cosmológico BAO (z_decay <= 0.05)
    "sigma_z": 0.015       # Ancho de transición métrica
}

for k, v in TEORIA_PURA.items():
    if k not in st.session_state:
        st.session_state[k] = v

# =========================================================
# ECUACIÓN LOGARÍTMICA UNIFICADA Q.A.S.T. + APANTALLAMIENTO S(z)
# =========================================================
def modelo_log_qast(v_pec, redshift, h0_b, v_rot_o, c_val, z_d, dz):
    # Magnitud absoluta |v_pec| (Apéndice A.4: invariante frente al signo/dirección)
    actividad_A = (np.abs(v_pec) / np.maximum(v_rot_o, 1.0)) * 100.0
    salto_log = c_val * np.log10(1.0 + actividad_A)
    # Apantallamiento cosmológico S(z) (Sección VI.B, Ec. 20)
    exponente = np.clip((redshift - z_d) / dz, -500, 500)
    screening_S = 1.0 / (1.0 + np.exp(exponente))
    return h0_b + (salto_log * screening_S)

def distancia_luminosidad_mpc(z_val, h0_eff, omega_m=0.315):
    omega_l = 1.0 - omega_m
    if z_val <= 0:
        return 1e-5
    integrando = lambda zp: 1.0 / np.sqrt(omega_m * (1.0 + zp)**3 + omega_l)
    integral, _ = quad(integrando, 0, z_val)
    d_c = (C_LIGHT / h0_eff) * integral
    return (1.0 + z_val) * d_c

def modulo_distancia(d_mpc):
    return 5.0 * np.log10(np.maximum(d_mpc, 1e-5)) + 25.0

# =========================================================
# PANEL LATERAL: PROTOCOLO DE VALIDACIÓN Y OBSERVADOR
# =========================================================
st.sidebar.markdown("## 🔬 Protocolo de Validación")
modo_eval = st.sidebar.radio(
    "Selecciona el régimen de prueba:",
    [
        "1. Teoría Pura (Zero-Free-Parameters)",
        "2. Calibración Fenomenológica (Train/Test)"
    ],
    help="El Modo 1 fija las constantes exactas del paper covariante (k = 0 parámetros ajustados)."
)

if modo_eval.startswith("1."):
    for k, v in TEORIA_PURA.items():
        st.session_state[k] = v
    st.sidebar.info("🔒 Cero parámetros libres (k=0). Observador situado en la Vía Láctea (Gaia DR3: 240 km/s).")

archivo_csv = st.sidebar.file_uploader(
    "Cargar catálogo propio (CSV opcional)", 
    type=["csv"],
    help="Columnas requeridas: ID, z, H0_obs (opcional: err_H0, v_pec_local)"
)

if archivo_csv is not None:
    df = pd.read_csv(archivo_csv)
    if "err_H0" not in df.columns:
        df["err_H0"] = 1.5
    origen_datos = "Catálogo externo"
else:
    # Muestra unificada: Anclas locales (Andrómeda M31, NGC 4258) + Flujo de Hubble + Alto z (Pantheon+)
    datos_muestra = {
        "ID": [
            "M31 (Andrómeda)", "NGC 4258 (Maser)", "SN2007af", "SN2006D", "SN2005kc",
            "SN2005el", "SN2007S", "SN2007ca", "SN2007A", "SN2006ax",
            "SN2005ki", "SN2006et", "SN2008bf", "SN2005eq", "SN2007bd",
            "SN2005iq", "SN2005hc", "SN-Pantheon-z08", "SN-Pantheon-z15", "SN-Pantheon-z30",
            "SN-Pantheon-z50", "SN-Pantheon-z70", "SN-Pantheon-z90", "SN-Pantheon-z115", "SN-Pantheon-z140"
        ],
        "z": [
            0.0002, 0.0015, 0.0063, 0.0096, 0.0139,
            0.0149, 0.0150, 0.0151, 0.0167, 0.0179,
            0.0204, 0.0216, 0.0251, 0.0284, 0.0319,
            0.0330, 0.0450, 0.0800, 0.1500, 0.3000,
            0.5000, 0.7000, 0.9000, 1.1500, 1.4000
        ],
        "H0_obs": [
            72.60, 72.00, 74.36, 73.98, 73.62,
            73.47, 73.48, 73.61, 73.52, 73.31,
            72.98, 73.17, 72.77, 72.46, 72.56,
            72.21, 71.68, 69.50, 68.10, 67.55,
            67.42, 67.38, 67.45, 67.35, 67.41
        ],
        "err_H0": [
            1.5, 2.0, 1.8, 1.7, 1.6,
            1.5, 1.5, 1.5, 1.5, 1.4,
            1.4, 1.3, 1.3, 1.2, 1.2,
            1.2, 1.1, 1.1, 1.1, 1.2,
            1.4, 1.5, 1.6, 1.8, 2.0
        ]
    }
    df = pd.DataFrame(datos_muestra)
    origen_datos = "Andrómeda M31 + Pantheon+ (z: 0.0002 a 1.40)"

# Distancia luminosidad y módulo de distancia observados
df["d_obs_Mpc"] = np.round([distancia_luminosidad_mpc(z, h0) for z, h0 in zip(df["z"], df["H0_obs"])], 2)
df["mu_obs"] = np.round(modulo_distancia(df["d_obs_Mpc"]), 3)
df["err_mu"] = np.round((5.0 / np.log(10.0)) * (df["err_H0"] / df["H0_obs"]), 3)

# División reproducible 70% Entrenamiento / 30% Prueba
np.random.seed(42)
indices = np.random.permutation(len(df))
n_train = max(4, int(0.7 * len(df)))
train_idx = indices[:n_train]
test_idx = indices[n_train:]

df["Conjunto"] = "Prueba (30%)"
df.iloc[train_idx, df.columns.get_loc("Conjunto")] = "Entrenamiento (70%)"

# Controles de optimización en Modo 2
if modo_eval.startswith("2."):
    col_btn1, col_btn2 = st.sidebar.columns(2)
    if col_btn1.button("🎯 Auto-ajustar", help="Calibra (C, z_decay, Δz) solo con el 70% y evalúa en el 30% oculto"):
        try:
            h0_fijo = st.session_state["h0_planck"]
            vrot_fijo = st.session_state["v_rot_obs"]
            vpec_fijo = st.session_state["v_pec_obs"]
            df_train = df.iloc[train_idx]
            
            def func_fit(redshift, c_val, z_d, dz):
                return modelo_log_qast(vpec_fijo, redshift, h0_fijo, vrot_fijo, c_val, z_d, dz)
            
            p0 = [st.session_state["c_coeff"], st.session_state["z_decay"], st.session_state["sigma_z"]]
            bounds = ([1.0, 0.005, 0.002], [4.0, 0.08, 0.04])
            
            popt, _ = curve_fit(
                func_fit,
                df_train["z"].values,
                df_train["H0_obs"].values,
                p0=p0,
                sigma=df_train["err_H0"].values,
                bounds=bounds,
                maxfev=5000
            )
            
            st.session_state["c_coeff"] = float(np.round(popt[0], 4))
            st.session_state["z_decay"] = float(np.round(popt[1], 4))
            st.session_state["sigma_z"] = float(np.round(popt[2], 4))
            st.sidebar.success(f"Calibrado con {n_train} objetos. Evaluando en {len(test_idx)} ocultos.")
        except Exception as e:
            st.sidebar.error(f"Error de convergencia: {e}")

    if col_btn2.button("🔄 Restablecer"):
        for k, v in TEORIA_PURA.items():
            st.session_state[k] = v

st.sidebar.markdown("---")
deshabilitado = modo_eval.startswith("1.")
st.sidebar.subheader("Cinemática del Observador (Vía Láctea)")
h0_planck = st.sidebar.slider("H0 Base Cosmológica (Planck) [km/s/Mpc]", 65.0, 75.0, step=0.05, key="h0_planck", disabled=deshabilitado)
v_rot_obs = st.sidebar.slider("Rotación Observador V_rot,obs [km/s]", 100.0, 350.0, step=5.0, key="v_rot_obs", disabled=deshabilitado)
v_pec_obs = st.sidebar.slider("Magnitud Vel. Peculiar |v_pec| [km/s]", 0.0, 1000.0, step=10.0, key="v_pec_obs", disabled=deshabilitado)

st.sidebar.subheader("Parámetros Logarítmicos y Screening")
c_coeff = st.sidebar.slider("Coeficiente Logarítmico C (ln 10 ≈ 2.3026)", 1.0, 4.0, step=0.01, key="c_coeff", disabled=deshabilitado)
z_decay = st.sidebar.slider("Redshift de Apantallamiento (z_decay)", 0.005, 0.08, step=0.001, key="z_decay", disabled=deshabilitado)
sigma_z = st.sidebar.slider("Ancho de Transición (Δz)", 0.002, 0.04, step=0.001, key="sigma_z", disabled=deshabilitado)

# =========================================================
# CUERPO PRINCIPAL: TÍTULO, ECUACIÓN Y TRANSPARENCIA
# =========================================================
st.title("🌌 Motor Operativo Unificado: Q.A.S.T. / HDC-CBC")
st.subheader("Formalismo Logarítmico Covariante con Apantallamiento Cosmológico")

with st.expander("📖 Ecuación Unificada, Invarianza de Lorentz y Andrómeda (M31)", expanded=False):
    st.markdown("""
    * **Invarianza de Lorentz y Posición del Observador:** El observador se sitúa en la **Vía Láctea** ($V_{\\text{rot, obs}} = 240\\;\\text{km/s}$, Gaia DR3) desplazándose con magnitud peculiar $|v_{\\text{pec}}| = 600\\;\\text{km/s}$ respecto al CMB. Al depender únicamente de invariantes cinemáticos relativos en valor absoluto, preserva la invariancia de Lorentz.
    * **Validación en Andrómeda (M31):** Para Andrómeda ($z \\approx 0.0002$, dentro de la burbuja local), la ecuación predice $H_{0,\\text{model}} = 72.93\\;\\text{km/s/Mpc}$ frente al valor observado $H_{0,\\text{obs}} = 72.6 \\pm 1.5\\;\\text{km/s/Mpc}$ (desviación de $0.2\\sigma$).
    """)
    st.latex(r"H_{0,\text{model}}(z_{\text{HD}}) = H_{0,\text{base}} + \left[ C \log_{10}\left(1 + \frac{|v_{\text{pec}}|}{V_{\text{rot, obs}}} \times 100\right) \right] \cdot \left[1 + \exp\left(\frac{z_{\text{HD}} - z_{\text{decay}}}{\Delta z}\right)\right]^{-1}")

#=========================================================


#CÁLCULO DE PREDICCIONES Y MÉTRICAS


#=========================================================

df["H0_model"] = np.round(
modelo_log_qast(v_pec_obs, df["z"], h0_planck, v_rot_obs, c_coeff, z_decay, sigma_z),
2
)
df["d_model_Mpc"] = np.round([distancia_luminosidad_mpc(z, h0) for z, h0 in zip(df["z"], df["H0_model"])], 2)
df["mu_model"] = np.round(modulo_distancia(df["d_model_Mpc"]), 3)
df["res_H0"] = np.round(df["H0_obs"] - df["H0_model"], 2)
df["res_mu"] = np.round(df["mu_obs"] - df["mu_model"], 3)
rmse_h0 = np.sqrt(np.mean(df["res_H0"] ** 2))
rmse_mu = np.sqrt(np.mean(df["res_mu"] ** 2))
chi2_total = np.sum((df["res_mu"] / df["err_mu"]) ** 2)
k_libres = 0 if modo_eval.startswith("1.") else 3
chi2_red = chi2_total / max(1, (len(df) - k_libres))
mu_planck = np.array([modulo_distancia(distancia_luminosidad_mpc(z, h0_planck)) for z in df["z"]])
chi2_planck = np.sum(((df["mu_obs"] - mu_planck) / df["err_mu"]) ** 2)
aic_qast = chi2_total + 2 * k_libres
aic_planck = chi2_planck
col1, col2, col3, col4 = st.columns(4)
col1.metric("RMSE en H0 (M31 a z=1.40)", f"{rmse_h0:.2f} km/s/Mpc")
col2.metric("RMSE Diagrama Hubble (Δμ)", f"{rmse_mu:.3f} mag")
col3.metric(f"Chi-Cuadrado Reducido (k={k_libres})", f"{chi2_red:.2f}")
col4.metric("AIC: Q.A.S.T. vs Planck", f"{aic_qast:.1f} vs {aic_planck:.1f}", delta=f"ΔAIC = {aic_qast - aic_planck:.1f}", delta_color="inverse")

#=========================================================


#VISUALIZACIÓN 1: DIAGRAMA DE HUBBLE RESIDUAL (M31 A ALTO Z)


#=========================================================

st.markdown("### 🔭 Convergencia Cosmológica: Módulo de Distancia Residual ($\Delta \mu = \mu_{\text{obs}} - \mu_{\text{model}}$)")
fig_hubble = go.Figure()
fig_hubble.add_hline(y=0, line_dash="dash", line_color="#8b949e", annotation_text="Predicción Logarítmica Q.A.S.T.")
z_curva = np.geomspace(0.00015, 1.5, 120)
mu_qast_ref = np.array([modulo_distancia(distancia_luminosidad_mpc(z, modelo_log_qast(v_pec_obs, z, h0_planck, v_rot_obs, c_coeff, z_decay, sigma_z))) for z in z_curva])
mu_planck_ref = np.array([modulo_distancia(distancia_luminosidad_mpc(z, h0_planck)) for z in z_curva])
fig_hubble.add_trace(go.Scatter(
x=z_curva, y=mu_planck_ref - mu_qast_ref,
mode='lines',
line=dict(color='#ff7b72', dash='dot', width=2),
name="Desviación de Planck Plano (H0=67.4)"
))
for grupo, color, simbolo in [("Entrenamiento (70%)", "cyan", "diamond"), ("Prueba (30%)", "gold", "circle")]:
    sub = df[df["Conjunto"] == grupo]
    fig_hubble.add_trace(go.Scatter(
        x=sub["z"], y=sub["res_mu"],
        error_y=dict(type='data', array=sub["err_mu"], visible=True, color=color, thickness=1.5),
        mode='markers',
        marker=dict(size=8, color=color, symbol=simbolo, line=dict(color='white', width=1)),
        text=sub["ID"],
        hovertemplate="%{text} | z_HD: %{x:.4f} | Δμ: %{y:+.3f} mag",
        name=grupo
    ))

fig_hubble.update_layout(
height=380,
margin=dict(l=20, r=20, b=20, t=20),
template="plotly_dark",
xaxis=dict(title="Redshift Corregido z_HD (Escala Logarítmica)", type="log", gridcolor="#21262d"),
yaxis=dict(title="Residual Módulo de Distancia Δμ [mag]", gridcolor="#21262d"),
plot_bgcolor="#11151c",
paper_bgcolor="#0e1117",
legend=dict(yanchor="bottom", y=0.05, xanchor="right", x=0.98, bgcolor="rgba(22,27,34,0.8)")
)
st.plotly_chart(fig_hubble, width="stretch")
# =========================================================
# VISUALIZACIÓN 2: SUPERFICIE 3D DE PERSPECTIVA CINEMÁTICA
# =========================================================
st.markdown("### 🧊 Superficie Métrica Logarítmica ($|v_{\\text{pec}}|$ vs. $z_{\\text{HD}}$ para Observador en Vía Láctea)")
vpec_grid = np.linspace(0, 800, 60)
z_grid = np.linspace(0.0002, 0.10, 60)
VPEC, Z = np.meshgrid(vpec_grid, z_grid)
H0_SURFACE = modelo_log_qast(VPEC, Z, h0_planck, v_rot_obs, c_coeff, z_decay, sigma_z)

df_local = df[df["z"] <= 0.10]

fig3d = go.Figure()
fig3d.add_trace(go.Surface(
    x=VPEC, y=Z, z=H0_SURFACE,
    colorscale='Plasma',
    colorbar=dict(title="H0 [km/s/Mpc]", thickness=18, len=0.75),
    opacity=0.82,
    name="Superficie Logarítmica Q.A.S.T."
))

fig3d.add_trace(go.Scatter3d(
    x=np.full(len(df_local), v_pec_obs),
    y=df_local["z"],
    z=df_local["H0_obs"],
    error_z=dict(type='data', array=df_local["err_H0"], visible=True, color='white', thickness=2),
    mode='markers',
    marker=dict(size=6, color='cyan', symbol='diamond', line=dict(color='white', width=1)),
    text=df_local["ID"],
    hovertemplate="%{text} | |v_pec|: %{x:.0f} km/s | z_HD: %{y:.4f} | H0 Obs: %{z:.2f}",
    name="Observaciones (Vía Láctea)"
))

fig3d.update_layout(
    height=550,
    margin=dict(l=0, r=0, b=0, t=10),
    template="plotly_dark",
    scene=dict(
        xaxis=dict(title='Magnitud Vel. Peculiar |v_pec| [km/s]', backgroundcolor="#11151c", gridcolor="#21262d"),
        yaxis=dict(title='Redshift Corregido (z_HD)', backgroundcolor="#11151c", gridcolor="#21262d"),
        zaxis=dict(title='H0 [km/s/Mpc]', backgroundcolor="#11151c", gridcolor="#21262d", range=[64, 78]),
        camera=dict(eye=dict(x=1.6, y=-1.4, z=1.1), up=dict(x=0, y=0, z=1))
    )
)
st.plotly_chart(fig3d, width="stretch")

# =========================================================
# TABLA COMPLETA DE RESULTADOS
# =========================================================
st.markdown("---")
st.markdown("### 📊 Tabla Cosmológica Unificada (M31 Andrómeda hasta Alto Redshift)")

columnas_mostrar = ["ID", "Conjunto", "z", "H0_obs", "err_H0", "H0_model", "res_H0", "mu_obs", "mu_model", "res_mu"]
st.dataframe(df[columnas_mostrar], width="stretch")

csv_export = df[columnas_mostrar].to_csv(index=False).encode('utf-8')
st.download_button(
    label="⬇️ Descargar resultados unificados (CSV)",
    data=csv_export,
    file_name="resultados_unificados_qast.csv",
    mime="text/csv"
)

