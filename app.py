"""
Tablero: Asteroides que pasan cerca de la Tierra
Herramientas de Visualización · IDIA224 · Unidad III · UPQ
Autora: Paola Regina Morales Jaimes

API: NASA NeoWs (Near Earth Object Web Service) — https://api.nasa.gov
La llave se obtiene gratis y al momento en https://api.nasa.gov (solo nombre y correo).
"""

from datetime import date, timedelta

import numpy as np
import pandas as pd
import plotly.express as px
import requests
import streamlit as st

# ---------------------------------------------------------------
# Configuración general y paleta del curso
# ---------------------------------------------------------------
st.set_page_config(page_title="Asteroides cercanos a la Tierra", layout="wide")

GRIS = "#B9C3D1"      # contexto
AZUL = "#1C4C9A"      # lo que se destaca
VARIOS = ["#E69F00", "#56B4E9", "#009E73", "#0072B2"]

URL_API = "https://api.nasa.gov/neo/rest/v1/feed"
SEMANAS = 8  # la API solo deja pedir 7 días por consulta -> 8 consultas ≈ 2 meses
ORDEN_TAMANOS = ["Pequeño (<25 m)", "Mediano (25-140 m)", "Grande (140 m-1 km)", "Muy grande (>1 km)"]


class ErrorAPI(Exception):
    """Error con un mensaje claro para mostrar al usuario."""


# ---------------------------------------------------------------
# 1. Consulta a la API (con caché)
# ---------------------------------------------------------------
@st.cache_data(ttl=6 * 60 * 60, show_spinner="Consultando la API de la NASA...")
def cargar_datos(token: str, fecha_fin: date, semanas: int) -> pd.DataFrame:
    """Descarga varias semanas de NeoWs y regresa una tabla limpia."""
    registros = []
    inicio_total = fecha_fin - timedelta(days=7 * semanas - 1)

    for i in range(semanas):
        ini = inicio_total + timedelta(days=7 * i)
        fin = min(ini + timedelta(days=6), fecha_fin)
        try:
            r = requests.get(
                URL_API,
                params={"start_date": ini.isoformat(), "end_date": fin.isoformat(), "api_key": token},
                timeout=20,
            )
        except requests.RequestException:
            raise ErrorAPI("No se pudo conectar con la API de la NASA. Revisa tu conexión e intenta de nuevo.")

        if r.status_code == 403:
            raise ErrorAPI("La API rechazó el token (403). Revisa que la llave en Secrets sea correcta.")
        if r.status_code == 429:
            raise ErrorAPI("Se agotó el límite de consultas de la API (429). Espera un rato e intenta de nuevo.")
        if r.status_code != 200:
            raise ErrorAPI(f"La API respondió con un error ({r.status_code}). Intenta más tarde.")

        try:
            datos = r.json()["near_earth_objects"]
        except (ValueError, KeyError):
            raise ErrorAPI("La API respondió algo que no es el JSON esperado.")

        for dia, asteroides in datos.items():
            for a in asteroides:
                try:
                    acercamiento = a["close_approach_data"][0]
                    diam = a["estimated_diameter"]["meters"]
                    registros.append({
                        "fecha": dia,
                        "nombre": a["name"],
                        "diametro_m": (diam["estimated_diameter_min"] + diam["estimated_diameter_max"]) / 2,
                        "velocidad_kms": float(acercamiento["relative_velocity"]["kilometers_per_second"]),
                        "distancia_lunar": float(acercamiento["miss_distance"]["lunar"]),
                        "peligroso": a["is_potentially_hazardous_asteroid"],
                    })
                except (KeyError, IndexError, TypeError, ValueError):
                    continue  # registro incompleto: se descarta

    df = pd.DataFrame(registros)
    if df.empty:
        return df

    # Limpieza
    df["fecha"] = pd.to_datetime(df["fecha"])
    df = df.dropna().drop_duplicates(subset=["nombre", "fecha"])
    df = df[(df["diametro_m"] > 0) & (df["velocidad_kms"] > 0)]
    df["tamano"] = pd.cut(
        df["diametro_m"], bins=[0, 25, 140, 1000, np.inf], labels=ORDEN_TAMANOS
    ).astype(str)
    df["peligro"] = np.where(df["peligroso"], "Potencialmente peligroso", "No peligroso")
    return df.sort_values("fecha").reset_index(drop=True)


# ---------------------------------------------------------------
# 2. Token y carga (con manejo de errores)
# ---------------------------------------------------------------
st.title("☄️ Asteroides que pasan cerca de la Tierra")
st.caption("Datos de la API NeoWs de la NASA · últimas 8 semanas · 1 distancia lunar ≈ 384,400 km")

try:
    TOKEN = st.secrets["nasa_token"]
except Exception:  # falta secrets.toml o la clave
    st.error(
        "No se encontró el token de la API. En tu equipo agrégalo en `.streamlit/secrets.toml` "
        "y en Streamlit Cloud en **Settings → Secrets**, con la línea: `nasa_token = \"TU_LLAVE\"`."
    )
    st.stop()

try:
    df = cargar_datos(TOKEN, date.today(), SEMANAS)
except ErrorAPI as e:
    st.error(str(e))
    st.stop()

if df.empty:
    st.warning("La API no devolvió asteroides para el periodo consultado.")
    st.stop()

# ---------------------------------------------------------------
# 3. Controles en la barra lateral
# ---------------------------------------------------------------
st.sidebar.header("Filtros")

fmin, fmax = df["fecha"].min().date(), df["fecha"].max().date()
rango = st.sidebar.date_input("Rango de fechas", value=(fmin, fmax), min_value=fmin, max_value=fmax)

tamanos_disp = [t for t in ORDEN_TAMANOS if t in df["tamano"].unique()]
tamanos = st.sidebar.multiselect("Tamaño del asteroide", tamanos_disp, default=tamanos_disp)

solo_peligrosos = st.sidebar.checkbox("Solo potencialmente peligrosos")

dist_max = st.sidebar.slider(
    "Distancia máxima a la Tierra (distancias lunares)",
    min_value=1, max_value=max(2, int(np.ceil(df["distancia_lunar"].max()))),
    value=max(2, int(np.ceil(df["distancia_lunar"].max()))),
)

# Aplicar filtros
if not isinstance(rango, (list, tuple)) or len(rango) != 2:
    st.info("Elige la fecha final del rango en la barra lateral.")
    st.stop()

f = df[
    (df["fecha"].dt.date >= rango[0])
    & (df["fecha"].dt.date <= rango[1])
    & (df["tamano"].isin(tamanos))
    & (df["distancia_lunar"] <= dist_max)
]
if solo_peligrosos:
    f = f[f["peligroso"]]

if f.empty:
    st.warning("No hay asteroides con esos filtros. Amplía el rango de fechas o selecciona más tamaños.")
    st.stop()

# ---------------------------------------------------------------
# 4. Indicadores
# ---------------------------------------------------------------
c1, c2, c3, c4 = st.columns(4)
c1.metric("Asteroides", f"{len(f):,}")
c2.metric("Potencialmente peligrosos", f"{f['peligroso'].mean() * 100:.1f} %")
c3.metric("Paso más cercano", f"{f['distancia_lunar'].min():.2f} DL",
          help=f"{f.loc[f['distancia_lunar'].idxmin(), 'nombre']}")
c4.metric("Velocidad promedio", f"{f['velocidad_kms'].mean():.1f} km/s")

st.divider()


def estilo(fig):
    fig.update_layout(plot_bgcolor="white", margin=dict(t=60, l=10, r=10, b=10), title_font_size=16)
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="#EEEEEE")
    return fig


col_a, col_b = st.columns(2)

# --- Gráfica 1: DISTRIBUCIÓN --------------------------------------
q1, q3 = f["velocidad_kms"].quantile([0.25, 0.75])
lim_extremo = q3 + 1.5 * (q3 - q1)
n_ext = int((f["velocidad_kms"] > lim_extremo).sum())
titulo1 = (f"La mitad de los asteroides pasa entre {q1:.0f} y {q3:.0f} km/s; "
           f"{n_ext} van extremadamente rápido (>{lim_extremo:.0f} km/s)")
f_hist = f.assign(tipo=np.where(f["velocidad_kms"] > lim_extremo, "Extremo", "Normal"))
fig1 = px.histogram(
    f_hist, x="velocidad_kms", color="tipo", nbins=30,
    color_discrete_map={"Normal": GRIS, "Extremo": AZUL},
    labels={"velocidad_kms": "Velocidad relativa (km/s)", "tipo": ""},
)
fig1.update_layout(title=titulo1, yaxis_title="Número de asteroides", showlegend=n_ext > 0, bargap=0.05)
col_a.plotly_chart(estilo(fig1), use_container_width=True)

# --- Gráfica 2: COMPARACIÓN ---------------------------------------
comp = (f.groupby("tamano")["distancia_lunar"].median()
        .reindex([t for t in ORDEN_TAMANOS if t in f["tamano"].unique()]).reset_index())
mas_cerca = comp.loc[comp["distancia_lunar"].idxmin(), "tamano"]
comp["color"] = np.where(comp["tamano"] == mas_cerca, "dest", "ctx")
titulo2 = f"Los asteroides de tamaño {mas_cerca.split(' (')[0].lower()} son los que pasan más cerca"
fig2 = px.bar(
    comp, x="tamano", y="distancia_lunar", color="color",
    color_discrete_map={"dest": AZUL, "ctx": GRIS},
    labels={"tamano": "Tamaño del asteroide", "distancia_lunar": "Distancia mediana (distancias lunares)"},
    text_auto=".1f",
)
fig2.update_layout(title=titulo2, showlegend=False)
col_b.plotly_chart(estilo(fig2), use_container_width=True)

col_c, col_d = st.columns(2)

# --- Gráfica 3: RELACIÓN ------------------------------------------
if len(f) >= 3:
    r = np.corrcoef(np.log10(f["diametro_m"]), f["velocidad_kms"])[0, 1]
else:
    r = 0.0
fuerza = "casi no se relacionan" if abs(r) < 0.2 else ("se relacionan débilmente" if abs(r) < 0.5 else "se relacionan")
titulo3 = f"Tamaño y velocidad {fuerza} (r = {r:.2f}); los peligrosos son los más grandes"
fig3 = px.scatter(
    f, x="diametro_m", y="velocidad_kms", color="peligro", log_x=True, opacity=0.75,
    color_discrete_map={"No peligroso": GRIS, "Potencialmente peligroso": AZUL},
    labels={"diametro_m": "Diámetro estimado (m, escala log)", "velocidad_kms": "Velocidad relativa (km/s)", "peligro": ""},
    hover_name="nombre",
)
fig3.update_layout(title=titulo3, legend=dict(orientation="h", y=-0.2))
col_c.plotly_chart(estilo(fig3), use_container_width=True)

# --- Gráfica 4: EVOLUCIÓN -----------------------------------------
diario = f.groupby("fecha").size().rename("n").reset_index()
dia_max = diario.loc[diario["n"].idxmax()]
titulo4 = (f"En promedio pasan {diario['n'].mean():.0f} asteroides al día; "
           f"el pico fue el {dia_max['fecha']:%d/%m} con {dia_max['n']}")
fig4 = px.line(diario, x="fecha", y="n", labels={"fecha": "Fecha de acercamiento", "n": "Asteroides por día"})
fig4.update_traces(line_color=GRIS)
fig4.add_scatter(x=[dia_max["fecha"]], y=[dia_max["n"]], mode="markers",
                 marker=dict(color=AZUL, size=11), showlegend=False, hoverinfo="skip")
fig4.add_hline(y=diario["n"].mean(), line_dash="dot", line_color=AZUL,
               annotation_text="promedio", annotation_position="top left")
fig4.update_layout(title=titulo4)
col_d.plotly_chart(estilo(fig4), use_container_width=True)

with st.expander("Ver tabla de datos filtrados"):
    st.dataframe(f.drop(columns=["peligroso"]), use_container_width=True, hide_index=True)
