"""Aplicativo web v2 — Probabilidad de ocurrencia de ATD en Caquetá.

Cambios frente a app.py (que se conserva sin modificar):
- Lee solo el modelo final (modelos/v2/modelo_final/) y muestra su identificación y versión.
- Habla de probabilidad de ocurrencia de ATD, con el periodo de origen y el periodo predicho.
- Rangos de probabilidad sin color blanco; lo observado (ATD) se dibuja como puntos y lo
  predicho como relleno de las celdas.
- Indicadores con su denominador, ficha de la celda al hacer clic, filtros, descarga en CSV,
  página "Acerca del modelo" con métricas y aviso de uso.

Local: python app.py (puerto 8051). Azure: bash startup.sh.
"""
import math
from functools import lru_cache

import geopandas as gpd
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from shapely.geometry import mapping
from dash import Dash, Input, Output, Patch, State, ctx, dcc, html, dash_table, no_update

import datos_app_v2 as dv

# =============================================================================
# Datos
# =============================================================================
DATOS, VERSION, PANEL = dv.cargar_predicciones()
METRICAS = dv.cargar_metricas()
UMBRAL = float(VERSION["umbral_clasificacion"])
MODELO_TXT = f"{VERSION['modelo']} ({VERSION['configuracion'].lower()})"
ORIGEN = VERSION["periodo_origen_prediccion"]
PREDICHO = VERSION["periodo_predicho"]
PERIODOS_PRUEBA = sorted(DATOS.loc[DATOS["tipo"].eq("prueba"), "periodo"].unique())
PERIODOS_TECNICO = PERIODOS_PRUEBA + [ORIGEN]


def cargar_geometria():
    grilla = gpd.read_file(dv.BASE / "grilla_maestra" / "grilla_maestra_ATD_Caqueta.gpkg")
    grilla = grilla.loc[grilla["id_celda"].isin(DATOS["id_celda"].unique())]
    centros = gpd.GeoSeries(grilla.geometry.centroid, crs=grilla.crs).to_crs(4326)
    geo = pd.DataFrame({"id_celda": grilla["id_celda"].to_numpy(), "lon": centros.x.to_numpy(),
                        "lat": centros.y.to_numpy()})
    redondear = lambda c: [redondear(x) for x in c] if isinstance(c[0], (list, tuple)) else [round(c[0], 5), round(c[1], 5)]
    celdas = {i: {"type": "Feature", "id": i,
                  "geometry": {"type": g["type"], "coordinates": redondear(g["coordinates"])}}
              for i, g in zip(grilla["id_celda"], (mapping(x) for x in grilla.geometry.to_crs(4326)))}
    limite = gpd.read_file(dv.BASE / "LIM_CAQUETA" / "Limite_caqueta.shp").to_crs(4326).geometry.iloc[0]
    lon, lat = [], []
    for parte in (limite.geoms if limite.geom_type == "MultiPolygon" else [limite]):
        x, y = parte.exterior.xy
        lon += [*x, None]; lat += [*y, None]
    centro = {"lat": float(centros.y.mean()), "lon": float(centros.x.mean())}
    return geo, celdas, {"lon": lon, "lat": lat}, centro


GEO, CELDAS, CONTORNO, CENTRO = cargar_geometria()


def cargar_municipios():
    """Límites municipales de Caquetá (DANE, Marco Geoestadístico Nacional 2018) para dibujarlos sobre el mapa."""
    ruta = dv.BASE / "LIM_MUNICIPIOS" / "municipios_caqueta.geojson"
    if not ruta.exists():  # si el archivo no está, la app funciona igual, sin municipios
        return None
    mun = gpd.read_file(ruta).to_crs(4326)
    lon, lat = [], []
    for geom in mun.geometry:
        for parte in (geom.geoms if geom.geom_type == "MultiPolygon" else [geom]):
            x, y = parte.exterior.xy
            lon += [*x, None]; lat += [*y, None]
    puntos = mun.geometry.representative_point()  # punto interior para la etiqueta del nombre
    # Contorno y encuadre (centro y zoom) de cada municipio, para resaltarlo y acercar el mapa al filtrarlo
    contornos, encuadres = {}, {}
    for nombre, geom in zip(mun["municipio"], mun.geometry):
        lo, la = [], []
        for parte in (geom.geoms if geom.geom_type == "MultiPolygon" else [geom]):
            x, y = parte.exterior.xy
            lo += [*x, None]; la += [*y, None]
        contornos[nombre] = {"lon": lo, "lat": la}
        minx, miny, maxx, maxy = geom.bounds
        extension = max(maxx - minx, (maxy - miny) * 1.3, 0.05)
        encuadres[nombre] = {"centro": {"lon": (minx + maxx) / 2, "lat": (miny + maxy) / 2},
                             "zoom": min(10.0, math.log2(360 / extension) + 0.45)}
    # Cada celda se asigna al municipio que contiene su centro; las celdas del borde cuyo centro cae
    # fuera de todos los municipios se asignan al municipio más cercano.
    centros = gpd.GeoDataFrame(GEO[["id_celda"]], geometry=gpd.points_from_xy(GEO["lon"], GEO["lat"]), crs=4326)
    asignacion = gpd.sjoin_nearest(centros.to_crs(3116), mun[["municipio", "geometry"]].to_crs(3116), how="left")
    asignacion = asignacion.drop_duplicates("id_celda").set_index("id_celda")["municipio"]
    return {"lon": lon, "lat": lat, "nombres": mun["municipio"].tolist(),
            "lon_etiqueta": puntos.x.tolist(), "lat_etiqueta": puntos.y.tolist(),
            "contornos": contornos, "encuadres": encuadres, "celda_municipio": asignacion.to_dict()}


MUNICIPIOS = cargar_municipios()
COLOR_MUNICIPIOS = "#4b5563"
LISTA_MUNICIPIOS = sorted(MUNICIPIOS["nombres"]) if MUNICIPIOS else []
if MUNICIPIOS:
    GEO["municipio"] = GEO["id_celda"].map(MUNICIPIOS["celda_municipio"])
    PANEL["municipio"] = PANEL["id_celda"].map(MUNICIPIOS["celda_municipio"])
DATOS = DATOS.merge(GEO, on="id_celda", how="left")
ZOOM = 6.6
COLOR_ATD_ORIGEN = "#1d3557"      # ATD observada en el periodo de origen (puntos)
COLOR_ATD_FUTURA = "#7b2cbf"      # ATD observada en el periodo predicho (cruces)
SIMBOLO_ATD_FUTURA = "+"          # se dibuja como texto para poder darle forma de cruz y color propio
OPACIDAD = 0.62
CONFIG_MAPA = {"displaylogo": False, "scrollZoom": True, "responsive": True}
CONFIG_GRAFICA = {"displaylogo": False, "displayModeBar": False, "responsive": True}

app = Dash(__name__, suppress_callback_exceptions=True)
server = app.server  # Servidor WSGI para Gunicorn en Azure.
app.title = "Probabilidad de ATD — Caquetá (v2)"


# =============================================================================
# Componentes comunes
# =============================================================================
def encabezado():
    return html.Div([
        html.Img(src=app.get_asset_url("logosimbolo_ucentral_4.png"), className="logo-ucentral", alt="Universidad Central"),
        html.Div([
            html.H1("Probabilidad de ocurrencia de Alertas Tempranas de Deforestación (ATD) en Caquetá, Colombia"),
            html.P("Identificación de zonas con mayor probabilidad de registrar al menos una ATD en 2024 · Modelo XGBoost"),
        ]),
    ], className="encabezado")


def navegacion():
    return html.Nav([
        dcc.Link("Resumen", href="/", className="enlace-nav"),
        dcc.Link("Mapa técnico", href="/mapa-tecnico", className="enlace-nav"),
        dcc.Link("Acerca del modelo", href="/acerca", className="enlace-nav"),
    ], className="navegacion")


def aviso():
    return html.Div([html.Strong("Aviso de uso: "), dv.AVISO], className="v2-aviso")


def kpi(etiqueta, valor, ayuda):
    return html.Div([html.Span(etiqueta, className="v2-kpi-titulo"), html.Strong(valor), html.Small(ayuda, className="v2-kpi-ayuda")],
                    className="kpi v2-kpi", title=ayuda)


def tarjetas_kpi(df, umbral, periodo, municipio=None):
    k = dv.indicadores(df, umbral)
    umbral_txt = dv.fmt_pct(umbral, 0)  # p. ej. 0,498 → "50 %"
    horizonte = f"entre {dv.fp(dv.periodo_siguiente(periodo, 1))} y {dv.fp(dv.periodo_siguiente(periodo, 4))}"
    pct_nuevas = k['senaladas_sin_atd_reciente'] / k['total'] if k['total'] else float("nan")
    return [
        kpi("Celdas analizadas", dv.fmt_n(k['total']),
            "Celdas de 2,5 km × 2,5 km que intersectan el departamento de Caquetá." if not municipio
            else f"Celdas de 2,5 km × 2,5 km cuyo centro está en el municipio de {municipio}."),
        kpi(f"Con ATD reportada en {dv.fp(periodo)}", f"{dv.fmt_n(k['con_atd'])} ({dv.fmt_pct(k['pct_con_atd'])})",
            f"Porcentaje de las {dv.fmt_n(k['total'])} celdas con al menos una ATD registrada en el trimestre de origen {dv.fp(periodo)}."),
        kpi(f"Probabilidad ≥ {umbral_txt}", f"{dv.fmt_n(k['senaladas'])} ({dv.fmt_pct(k['pct_senaladas'])})",
            f"Celdas cuya probabilidad estimada de al menos una ATD {horizonte} es mayor o igual "
            f"al {umbral_txt}, sobre el total de celdas."),
        kpi("Señaladas sin ATD reciente", f"{dv.fmt_n(k['senaladas_sin_atd_reciente'])} ({dv.fmt_pct(pct_nuevas)})",
            "Celdas señaladas por el modelo que no registraron ATD en los cuatro trimestres previos al origen: "
            "posibles alertas nuevas, que la persistencia del historial no anticipa."),
    ]


def leyenda_html(con_futura=False):
    items = [html.Div([html.Span(className="v2-caja", style={"background": c}), f"Probabilidad {e}"],
                      className="v2-item") for _, _, c, e in dv.CATEGORIAS]
    items.append(html.Div([html.Span(className="v2-punto", style={"background": COLOR_ATD_ORIGEN}),
                           "ATD observada en el periodo de origen"], className="v2-item"))
    if MUNICIPIOS:
        items.append(html.Div([html.Span(className="v2-linea", style={"background": COLOR_MUNICIPIOS}),
                               "Límite municipal"], className="v2-item"))
    if con_futura:
        items.append(html.Div([html.Span(SIMBOLO_ATD_FUTURA, className="v2-cruz", style={"color": COLOR_ATD_FUTURA}),
                               "ATD observada en el periodo predicho"], className="v2-item"))
    return html.Div([
        html.Div("Relleno de la celda: lo que el modelo predice. Puntos y cruces: lo que se observó."
                 if con_futura else "Relleno de la celda: lo que el modelo predice. Puntos: lo que se observó.",
                 className="v2-leyenda-nota"),
        html.Div(items, className="v2-leyenda-items"),
        html.Div("Todas las celdas del departamento tienen predicción; el área fuera del límite no forma parte del estudio.",
                 className="v2-leyenda-nota"),
    ], className="v2-leyenda")


def guia_lectura():
    """Cómo leer la predicción frente a lo observado (modo Predicción del Mapa técnico)."""
    cruz = lambda: html.Span(SIMBOLO_ATD_FUTURA, className="v2-cruz", style={"color": COLOR_ATD_FUTURA})
    caja = lambda color: html.Span(className="v2-caja", style={"background": color})
    rojo, amarillo = dv.CATEGORIAS[3][2], dv.CATEGORIAS[0][2]
    filas = [
        ([cruz(), " sobre ", caja(rojo)], "Cruz morada sobre celda roja o naranja: ", "el modelo acertó, porque dio una probabilidad alta y hubo ATD."),
        ([cruz(), " sobre ", caja(amarillo)], "Cruz morada sobre celda amarilla: ", "el modelo no la vio venir, porque dio una probabilidad baja y hubo ATD."),
        ([caja(rojo)], "Celda roja sin cruz: ", "falsa alarma, porque dio una probabilidad alta y no hubo ATD."),
        ([caja(amarillo)], "Celda amarilla sin cruz: ", "acierto, porque dio una probabilidad baja y no hubo ATD."),
    ]
    return html.Div([
        html.H4("Cómo leer el mapa"),
        html.P("Compara la predicción (color de la celda) con lo que realmente pasó (cruces moradas):", className="nota-seccion"),
        *[html.Div([html.Span(simbolos, className="v2-guia-simbolo"),
                    html.Span([html.Strong(titulo), texto])], className="v2-guia-fila") for simbolos, titulo, texto in filas],
        html.P("Solo aplica a los periodos de prueba de 2022: para 2023-T4 todavía no hay ATD observadas.", className="nota-seccion"),
    ], className="v2-guia-lectura")


def panel_ficha(id_contenedor):
    return html.Div([html.H3("Consulta de celda"),
                     html.P("Haga clic sobre una celda del mapa para ver su información.", className="nota-seccion"),
                     html.Div(id=id_contenedor),
                     guia_lectura()], className="panel v2-ficha")


def figura_mapa(df, capas, umbral, titulo_vista, municipio=None):
    """Mapa de celdas. Si se indica un municipio, se resalta su contorno y el mapa se acerca a él."""
    fig = go.Figure()
    for inicio, fin, color, etiqueta in dv.CATEGORIAS:
        parte = df.loc[df["categoria"].eq(etiqueta)]
        if parte.empty:
            continue
        ids = parte["id_celda"].tolist()
        fig.add_trace(go.Choroplethmap(
            geojson={"type": "FeatureCollection", "features": [CELDAS[i] for i in ids if i in CELDAS]},
            locations=ids, z=[1] * len(ids), colorscale=[[0, color], [1, color]], showscale=False,
            marker={"opacity": OPACIDAD, "line": {"width": 0}}, name=f"Probabilidad {etiqueta}",
            customdata=parte[["id_celda", dv.PROB, "atd_en_periodo_origen", "municipio"]] if "municipio" in parte
            else parte[["id_celda", dv.PROB, "atd_en_periodo_origen"]].assign(municipio="—"),
            hovertemplate="<b>Probabilidad estimada: %{customdata[1]:.1%}</b><br>Municipio: %{customdata[3]}"
                          "<br>Celda %{customdata[0]}<br>ATD en el periodo de origen: %{customdata[2]}<extra></extra>",
        ))
    if "clase" in capas:
        sen = df.loc[df[dv.PROB].ge(umbral)]
        fig.add_trace(go.Scattermap(lon=sen["lon"], lat=sen["lat"], mode="markers", name=f"Señalada (≥ {umbral:.2f})",
                                    marker={"size": 4, "color": "#000000", "opacity": 0.35}, hoverinfo="skip"))
    if "atd_origen" in capas:
        o = df.loc[df["atd_en_periodo_origen"].eq(1)]
        fig.add_trace(go.Scattermap(lon=o["lon"], lat=o["lat"], mode="markers", name="ATD observada en el origen",
                                    marker={"size": 5, "color": COLOR_ATD_ORIGEN, "opacity": 0.85}, hoverinfo="skip"))
    if "atd_futura" in capas and df[dv.OBJ].notna().any():
        f = df.loc[df[dv.OBJ].eq(1)]
        fig.add_trace(go.Scattermap(lon=f["lon"], lat=f["lat"], mode="markers", name="ATD observada en el periodo predicho",
                                    marker={"size": 5, "color": COLOR_ATD_FUTURA, "opacity": 0.8}, hoverinfo="skip"))
    if MUNICIPIOS:
        fig.add_trace(go.Scattermap(lon=MUNICIPIOS["lon"], lat=MUNICIPIOS["lat"], mode="lines", name="Límites municipales",
                                    line={"color": COLOR_MUNICIPIOS, "width": 1.2}, hoverinfo="skip"))
        fig.add_trace(go.Scattermap(lon=MUNICIPIOS["lon_etiqueta"], lat=MUNICIPIOS["lat_etiqueta"], mode="text",
                                    text=MUNICIPIOS["nombres"], name="Municipios",
                                    textfont={"size": 11, "color": "#ffffff"}, hoverinfo="skip"))  # texto claro sobre recuadro oscuro (assets/etiquetas_municipios.js)
    fig.add_trace(go.Scattermap(lon=CONTORNO["lon"], lat=CONTORNO["lat"], mode="lines", name="Límite de Caquetá",
                                line={"color": "#000000", "width": 2.5}, hoverinfo="skip"))
    centro, zoom = CENTRO, ZOOM
    if MUNICIPIOS and municipio in MUNICIPIOS["encuadres"]:
        borde = MUNICIPIOS["contornos"][municipio]
        fig.add_trace(go.Scattermap(lon=borde["lon"], lat=borde["lat"], mode="lines", name=f"Municipio de {municipio}",
                                    line={"color": "#16803d", "width": 4}, hoverinfo="skip"))
        centro, zoom = MUNICIPIOS["encuadres"][municipio]["centro"], MUNICIPIOS["encuadres"][municipio]["zoom"]
    fig.update_layout(map={"style": "carto-positron", "center": centro, "zoom": zoom}, showlegend=False,
                      margin=dict(l=0, r=0, t=0, b=0), height=620,
                      uirevision=f"{titulo_vista}-{municipio or 'todos'}",  # al cambiar de municipio se reencuadra el mapa
                      clickmode="event")
    return fig


def tabla_ficha(datos_ficha):
    if not datos_ficha:
        return html.P("Sin información para esta celda.", className="nota-seccion")
    return html.Table([html.Tbody([html.Tr([html.Th(k), html.Td("—" if v is None else str(v))])
                                   for k, v in datos_ficha.items()])], className="v2-tabla-ficha")


def celda_desde_click(click):
    if not click or not click.get("points"):
        return None
    punto = click["points"][0]
    return punto.get("location") or (punto.get("customdata") or [None])[0]


# =============================================================================
# Página: Resumen (predicción operativa)
# =============================================================================
def nombre_ambito(municipio):
    """Texto del ámbito geográfico del filtro: 'Caquetá' o 'el municipio de X'."""
    return "Caquetá" if not municipio or municipio == dv.TODOS_MUNICIPIOS else municipio


VARIABLES_EJE_AJUSTADO = {"precip_t1_mm", "temp_t1_C"}  # gráficas cuyo eje Y no empieza en cero


@lru_cache(maxsize=None)  # cada municipio se calcula una sola vez y se reutiliza
def graficas_descriptivas(municipio=dv.TODOS_MUNICIPIOS):
    df = dv.filtrar(DATOS, ORIGEN, municipio=municipio)
    panel = PANEL if municipio == dv.TODOS_MUNICIPIOS or "municipio" not in PANEL else PANEL.loc[PANEL["municipio"].eq(municipio)]
    conteo = df["categoria"].value_counts().reindex(dv.ETIQUETAS_CATEGORIA, fill_value=0)
    colores = [c[2] for c in dv.CATEGORIAS]
    tarjetas = []
    fig = go.Figure(go.Bar(x=dv.ETIQUETAS_CATEGORIA, y=conteo.values, marker={"color": colores, "line": {"color": "#8a958d", "width": 1}},
                           text=[f"{dv.fmt_n(v)} ({dv.fmt_pct(v / max(1, conteo.sum()), 0)})" for v in conteo.values],
                           textposition="outside", cliponaxis=False))
    tarjetas.append(estilo(fig, "Celdas por rango de probabilidad", "celdas"))
    for columna, titulo, unidad, factor, _ in dv.VARIABLES_DESCRIPTIVAS:
        medias, general = dv.medias_por_categoria(df, columna, factor)
        fig = go.Figure(go.Bar(x=dv.ETIQUETAS_CATEGORIA, y=medias.values, marker={"color": colores, "line": {"color": "#8a958d", "width": 1}},
                               text=[dv.fmt_dec(v, 1) for v in medias.values], textposition="outside", cliponaxis=False))
        fig.add_hline(y=general, line={"dash": "dot", "color": "#17301f", "width": 1})
        if columna in VARIABLES_EJE_AJUSTADO:
            # Eje Y cerca de los valores (no desde cero) para que se vean las diferencias entre rangos
            valores = [v for v in [*medias.values, general] if pd.notna(v)]
            if valores:
                bajo, alto = min(valores), max(valores)
                margen = max((alto - bajo) * 0.6, abs(alto) * 0.01)
                fig.update_yaxes(range=[bajo - margen, alto + margen * 1.4])
        tarjetas.append(estilo(fig, f"{titulo}<br><span style='font-size:11px;color:#536158'>Promedio general: {dv.fmt_dec(general, 1)} {unidad}</span>", unidad))
    serie = panel.groupby("periodo").agg(precip=("precip_t1_mm", "mean"), temp=("temp_t1_C", "mean"),
                                         atd=("y_alerta", "mean")).reset_index()
    x = serie["periodo"].map(dv.fp)
    clima = make_subplots(specs=[[{"secondary_y": True}]])
    clima.add_trace(go.Bar(x=x, y=serie["precip"], name="Precipitación (mm)", marker_color="#7fb3d5"), secondary_y=False)
    clima.add_trace(go.Scatter(x=x, y=serie["temp"], name="Temperatura (°C)", mode="lines+markers", line={"color": "#ef4444"}), secondary_y=True)
    atd = go.Figure(go.Scatter(x=x, y=serie["atd"], mode="lines+markers", fill="tozeroy", line={"color": "#16803d"}))
    atd.update_yaxes(tickformat=".0%")
    return tarjetas, [estilo(clima, f"Clima promedio de {nombre_ambito(municipio)} por trimestre", "", 340, leyenda=True),
                      estilo(atd, "Proporción de celdas con ATD observada por trimestre", "% de celdas", 340)]


def estilo(fig, titulo, eje_y, altura=300, leyenda=False):
    fig.update_layout(title={"text": f"<b>{titulo}</b>", "font": {"size": 13}, "x": 0.02}, height=altura,
                      margin=dict(l=55, r=15, t=62, b=40), plot_bgcolor="#fff", paper_bgcolor="#fff",
                      showlegend=leyenda, legend={"orientation": "h", "y": -0.3}, font={"family": "Arial", "color": "#17301f"})
    fig.update_yaxes(title_text=eje_y, gridcolor="#e5ebe3", rangemode="tozero")
    fig.update_xaxes(showgrid=False)
    return html.Div(dcc.Graph(figure=fig, config=CONFIG_GRAFICA), className="tarjeta-grafica")


graficas_descriptivas()  # precalcula las gráficas de todo el departamento al iniciar


def nota_graficas(municipio):
    return (f"Promedio de cada variable por rango de probabilidad en {nombre_ambito(municipio)} ({dv.fp(ORIGEN)}). "
            "La línea punteada marca el promedio de todas las celdas del ámbito seleccionado. "
            "Son asociaciones descriptivas, no causas.")


def layout_resumen():
    return html.Div([
        encabezado(), navegacion(), aviso(),
        html.Div([
          # Columna lateral: filtros y, justo debajo, la leyenda del mapa
          html.Div([
            html.Aside([
                html.H2("Filtros", className="v2-titulo-filtros"),
                html.Label("Municipio"),
                dcc.Dropdown([{"label": "Todo Caquetá", "value": dv.TODOS_MUNICIPIOS}]
                             + [{"label": m, "value": m} for m in LISTA_MUNICIPIOS],
                             dv.TODOS_MUNICIPIOS, clearable=False, searchable=True, id="r-municipio",
                             className="v2-selector-municipio"),
                html.Label("Rango de probabilidad de una ATD nueva"),
                dcc.Checklist(dv.ETIQUETAS_CATEGORIA, dv.ETIQUETAS_CATEGORIA, id="r-categorias", className="v2-check v2-check-fila"),
                html.Label("Capas"),
                dcc.RadioItems([{"label": " Completo", "value": "todas"}, {"label": " ATD 2023", "value": "con"},
                                {"label": " Riesgo 2024", "value": "sin"}], "todas", id="r-atd", className="v2-check"),
                html.Hr(),
                html.Button("Descargar celdas filtradas (CSV)", id="r-btn-descarga", className="v2-boton"),
                dcc.Download(id="r-descarga"),
                html.P("Mapa base: CARTO, con datos de © OpenStreetMap. Límites municipales: DANE, MGN 2018.", className="nota-mapa"),
            ], className="panel"),
            leyenda_html(),
          ], className="v2-columna-lateral"),
            html.Main([
                html.Div([
                    html.H2(TITULO_MAPA_RESUMEN, id="r-titulo-mapa"),
                    html.P("El riesgo se expresa para zonas que no reportaron una ATD anteriormente", className="v2-subtitulo-mapa"),
                ], className="titulo-mapa v2-titulo-bloque"),
                dcc.Graph(id="r-mapa", config=CONFIG_MAPA, className="v2-mapa"),
                html.Div(id="r-kpis", className="kpis v2-kpis-bajo-mapa"),  # indicadores debajo del mapa
            ]),
        ], className="contenido v2-contenido"),
        html.Section([
            html.H2("¿Qué caracteriza a las celdas con mayor probabilidad estimada?"),
            html.P(nota_graficas(dv.TODOS_MUNICIPIOS), id="r-nota-graficas", className="nota-seccion"),
            html.Div(graficas_descriptivas()[0], id="r-graficas-descriptivas", className="rejilla-graficas"),
            html.H2("Evolución del clima y de las ATD observadas, 2016–2023"),
            html.Div(graficas_descriptivas()[1], id="r-graficas-temporales", className="rejilla-graficas dos-columnas"),
        ], className="seccion-graficas contenido-completo"),
        pie(),
    ], className="pagina")


TITULO_MAPA_RESUMEN = "Probabilidad estimada de al menos una ATD en 2024"
CAPAS_RESUMEN = ["atd_origen"]  # puntos de ATD observada en el origen, como venía por defecto


@app.callback(Output("r-mapa", "figure"), Output("r-kpis", "children"),
              Input("r-categorias", "value"), Input("r-atd", "value"), Input("r-municipio", "value"))
def actualizar_resumen(categorias, atd, municipio):
    capas = CAPAS_RESUMEN  # capas fijas: ya no hay selector de capas en el resumen
    df = dv.filtrar(DATOS, ORIGEN, categorias, atd, municipio)
    elegido = None if municipio == dv.TODOS_MUNICIPIOS else municipio
    # Las tarjetas se recalculan para el municipio elegido (sin aplicar los filtros de rango ni de capas)
    return (figura_mapa(df, capas or [], UMBRAL, "resumen", elegido),
            tarjetas_kpi(dv.filtrar(DATOS, ORIGEN, municipio=municipio), UMBRAL, ORIGEN, elegido))


@app.callback(Output("r-graficas-descriptivas", "children"), Output("r-graficas-temporales", "children"),
              Output("r-nota-graficas", "children"), Output("r-titulo-mapa", "children"),
              Input("r-municipio", "value"), prevent_initial_call=True)
def actualizar_graficas_resumen(municipio):
    descriptivas, temporales = graficas_descriptivas(municipio or dv.TODOS_MUNICIPIOS)
    titulo = TITULO_MAPA_RESUMEN if municipio in (None, dv.TODOS_MUNICIPIOS) else f"{TITULO_MAPA_RESUMEN} - {municipio}"
    return descriptivas, temporales, nota_graficas(municipio), titulo


@app.callback(Output("r-descarga", "data"), Input("r-btn-descarga", "n_clicks"),
              State("r-categorias", "value"), State("r-atd", "value"), State("r-municipio", "value"), prevent_initial_call=True)
def descargar_resumen(_, categorias, atd, municipio):
    tabla = dv.tabla_descarga(dv.filtrar(DATOS, ORIGEN, categorias, atd, municipio), VERSION)
    sufijo = "" if municipio in (None, dv.TODOS_MUNICIPIOS) else "_" + "".join(c if c.isalnum() else "_" for c in municipio)
    return dcc.send_data_frame(tabla.to_csv, f"probabilidad_atd_{PREDICHO.replace('–', '_a_')}{sufijo}.csv", index=False)


# =============================================================================
# Página: Mapa técnico — animación por periodos (dos modos)
#   · "modelo": predicciones del conjunto de prueba (2022-T1 a 2022-T4) y la operativa (2023-T4)
#   · "historial": ATD observadas trimestre a trimestre, 2016-T1 a 2023-T4
# Para que la animación sea fluida, la geometría de las celdas se envía una sola vez y en cada
# cuadro solo se actualizan los colores (Patch de Dash).
# =============================================================================
MODO_MODELO, MODO_HISTORIAL = "modelo", "historial"
PERIODOS_MODELO = PERIODOS_TECNICO                       # 2022_T1 … 2022_T4 + 2023_T4
PERIODOS_HISTORIAL = sorted(PANEL["periodo"].unique())   # 2016_T1 … 2023_T4
INTERVALO_MS = {"modelo": 10000, "historial": 1300}     # tiempo entre cuadros al reproducir, según el modo

ORDEN_CELDAS = list(CELDAS.keys())
GEOJSON_TODAS = {"type": "FeatureCollection", "features": [CELDAS[i] for i in ORDEN_CELDAS]}
TEXTO_MUNICIPIO = [(MUNICIPIOS["celda_municipio"].get(i, "—") if MUNICIPIOS else "—") for i in ORDEN_CELDAS]

# Colores del modo historial: sin ATD (transparente), ATD en trimestres anteriores, ATD en el trimestre
COLORES_HISTORIAL = ["rgba(255,255,255,0)", "#f4a582", "#b2182b"]


def escala_discreta(colores):
    """Escala de colores por pasos: el valor k + 0,5 toma el color k."""
    n = len(colores)
    return [par for k, c in enumerate(colores) for par in ([k / n, c], [(k + 1) / n, c])]


# --- Historial de ATD observadas: matrices celdas × periodos calculadas una sola vez
_hist = (PANEL.pivot_table(index="id_celda", columns="periodo", values="y_alerta", aggfunc="max")
         .reindex(index=ORDEN_CELDAS, columns=PERIODOS_HISTORIAL).fillna(0).astype(int))
HIST_ATD = _hist.to_numpy()                                   # 1 si hubo ATD en ese trimestre
HIST_CONTEO = HIST_ATD.cumsum(axis=1)                         # trimestres con ATD hasta ese periodo
HIST_ANTES = (HIST_CONTEO - HIST_ATD) > 0                     # hubo ATD en algún trimestre anterior
HIST_ESTADO = HIST_ATD * 2 + (~HIST_ATD.astype(bool) & HIST_ANTES) * 1   # 0, 1 o 2
HIST_PCT = HIST_ATD.mean(axis=0)                              # % de celdas con ATD por trimestre


def periodos_de(modo):
    return PERIODOS_HISTORIAL if modo == MODO_HISTORIAL else PERIODOS_MODELO


def periodo_actual(modo, paso):
    periodos = periodos_de(modo)
    return periodos[min(max(int(paso or 0), 0), len(periodos) - 1)]


@lru_cache(maxsize=64)
def cuadro_modelo(periodo, umbral, capas):
    """Datos que cambian de un cuadro a otro en el modo modelo."""
    df = DATOS.loc[DATOS["periodo"].eq(periodo)].set_index("id_celda").reindex(ORDEN_CELDAS)
    indice = {e: k for k, e in enumerate(dv.ETIQUETAS_CATEGORIA)}
    z = [None if pd.isna(c) else indice[c] + 0.5 for c in df["categoria"]]
    prob = df[dv.PROB].round(4).tolist()
    puntos = {}
    for capa, filtro in (("clase", df[dv.PROB].ge(umbral)),
                         ("atd_origen", df["atd_en_periodo_origen"].eq(1)),
                         ("atd_futura", df[dv.OBJ].eq(1))):
        sel = df.loc[filtro.fillna(False)] if capa in capas else df.iloc[0:0]
        puntos[capa] = (sel["lon"].round(5).tolist(), sel["lat"].round(5).tolist())
    return z, prob, puntos


def cuadro_historial(periodo):
    j = PERIODOS_HISTORIAL.index(periodo)
    return (HIST_ESTADO[:, j] + 0.5).tolist(), HIST_CONTEO[:, j].tolist()


def figura_animada(modo, periodo, umbral, capas):
    """Figura completa (se construye solo al cambiar de modo, capas o umbral)."""
    fig = go.Figure()
    if modo == MODO_HISTORIAL:
        z, custom = cuadro_historial(periodo)
        fig.add_trace(go.Choroplethmap(
            geojson=GEOJSON_TODAS, locations=ORDEN_CELDAS, z=z, zmin=0, zmax=3,
            colorscale=escala_discreta(COLORES_HISTORIAL), showscale=False, name="Celdas",
            marker={"opacity": 0.8, "line": {"width": 0}}, customdata=custom, text=TEXTO_MUNICIPIO,
            hovertemplate="<b>Trimestres con ATD hasta este periodo: %{customdata}</b><br>Municipio: %{text}<extra></extra>"))
        puntos = {c: ([], []) for c in ("clase", "atd_origen", "atd_futura")}
    else:
        z, prob, puntos = cuadro_modelo(periodo, umbral, tuple(capas))
        fig.add_trace(go.Choroplethmap(
            geojson=GEOJSON_TODAS, locations=ORDEN_CELDAS, z=z, zmin=0, zmax=4,
            colorscale=escala_discreta([c[2] for c in dv.CATEGORIAS]), showscale=False, name="Celdas",
            marker={"opacity": OPACIDAD, "line": {"width": 0}}, customdata=prob, text=TEXTO_MUNICIPIO,
            hovertemplate="<b>Probabilidad estimada: %{customdata:.1%}</b><br>Municipio: %{text}<extra></extra>"))
    # Trazas 1 a 3: puntos (siempre presentes, vacíos si la capa está apagada) para poder actualizarlas por índice
    for capa, nombre, estilo_punto in (("clase", "Señaladas", {"size": 4, "color": "#000000", "opacity": 0.35}),
                                       ("atd_origen", "ATD observada en el origen", {"size": 5, "color": COLOR_ATD_ORIGEN, "opacity": 0.85})):
        fig.add_trace(go.Scattermap(lon=puntos[capa][0], lat=puntos[capa][1], mode="markers", name=nombre,
                                    marker=estilo_punto, hoverinfo="skip"))
    # ATD del periodo predicho: cruces moradas (texto "+"), para diferenciarlas de los puntos del origen
    fig.add_trace(go.Scattermap(lon=puntos["atd_futura"][0], lat=puntos["atd_futura"][1], mode="text",
                                text=SIMBOLO_ATD_FUTURA, textposition="middle center",
                                textfont={"size": 17, "color": COLOR_ATD_FUTURA, "family": "Open Sans Bold"},
                                name="ATD observada en el periodo predicho", hoverinfo="skip"))
    if MUNICIPIOS:
        fig.add_trace(go.Scattermap(lon=MUNICIPIOS["lon"], lat=MUNICIPIOS["lat"], mode="lines", name="Límites municipales",
                                    line={"color": COLOR_MUNICIPIOS, "width": 1.2}, hoverinfo="skip"))
        fig.add_trace(go.Scattermap(lon=MUNICIPIOS["lon_etiqueta"], lat=MUNICIPIOS["lat_etiqueta"], mode="text",
                                    text=MUNICIPIOS["nombres"], name="Municipios",
                                    textfont={"size": 11, "color": "#ffffff"}, hoverinfo="skip"))
    fig.add_trace(go.Scattermap(lon=CONTORNO["lon"], lat=CONTORNO["lat"], mode="lines", name="Límite de Caquetá",
                                line={"color": "#000000", "width": 2.5}, hoverinfo="skip"))
    fig.update_layout(map={"style": "carto-positron", "center": CENTRO, "zoom": ZOOM}, showlegend=False,
                      margin=dict(l=0, r=0, t=0, b=0), height=620, uirevision="tecnico", clickmode="event")
    return fig


def parche_cuadro(modo, periodo, umbral, capas):
    """Actualización liviana entre cuadros: solo colores, valores del tooltip y puntos."""
    parche = Patch()
    if modo == MODO_HISTORIAL:
        z, custom = cuadro_historial(periodo)
        parche["data"][0]["z"] = z
        parche["data"][0]["customdata"] = custom
    else:
        z, prob, puntos = cuadro_modelo(periodo, umbral, tuple(capas))
        parche["data"][0]["z"] = z
        parche["data"][0]["customdata"] = prob
        for k, capa in enumerate(("clase", "atd_origen", "atd_futura"), start=1):
            parche["data"][k]["lon"], parche["data"][k]["lat"] = puntos[capa]
    return parche


def leyenda_historial():
    items = [html.Div([html.Span(className="v2-caja", style={"background": COLORES_HISTORIAL[2]}), "ATD en el trimestre mostrado"], className="v2-item"),
             html.Div([html.Span(className="v2-caja", style={"background": COLORES_HISTORIAL[1]}), "ATD en trimestres anteriores"], className="v2-item")]
    if MUNICIPIOS:
        items.append(html.Div([html.Span(className="v2-linea", style={"background": COLOR_MUNICIPIOS}), "Límite municipal"], className="v2-item"))
    return html.Div([
        html.Div("Relleno de la celda: ATD observadas (datos reportados), sin modelo.", className="v2-leyenda-nota"),
        html.Div(items, className="v2-leyenda-items"),
        html.Div("Las celdas sin ninguna ATD hasta el trimestre mostrado no se colorean.", className="v2-leyenda-nota"),
    ], className="v2-leyenda")


def kpis_y_grafica_historial(periodo):
    j = PERIODOS_HISTORIAL.index(periodo)
    total = HIST_ATD.shape[0]
    en_trimestre = int(HIST_ATD[:, j].sum())
    acumuladas = int((HIST_CONTEO[:, j] > 0).sum())
    primera_vez = int(((HIST_ATD[:, j] == 1) & ~HIST_ANTES[:, j]).sum())
    inicio = dv.fp(PERIODOS_HISTORIAL[0])
    kpis = [
        kpi(f"Con ATD en {dv.fp(periodo)}", f"{dv.fmt_n(en_trimestre)} ({dv.fmt_pct(en_trimestre / total)})",
            f"Celdas con al menos una ATD reportada en el trimestre {dv.fp(periodo)}, sobre {dv.fmt_n(total)} celdas."),
        kpi(f"Acumuladas desde {inicio}", f"{dv.fmt_n(acumuladas)} ({dv.fmt_pct(acumuladas / total)})",
            f"Celdas con al menos una ATD en algún trimestre entre {inicio} y {dv.fp(periodo)}."),
        kpi("ATD por primera vez", f"{dv.fmt_n(primera_vez)} ({dv.fmt_pct(primera_vez / total)})",
            f"Celdas cuya primera ATD desde {inicio} ocurrió en {dv.fp(periodo)}: frentes nuevos."),
    ]
    x = [dv.fp(p) for p in PERIODOS_HISTORIAL]
    graf = go.Figure(go.Scatter(x=x, y=HIST_PCT, mode="lines+markers", line={"color": "#16803d"},
                                marker={"size": 5}, fill="tozeroy", fillcolor="rgba(22,128,61,0.10)",
                                hovertemplate="%{x}: %{y:.1%} de las celdas<extra></extra>"))
    graf.add_trace(go.Scatter(x=[x[j]], y=[HIST_PCT[j]], mode="markers", marker={"size": 13, "color": COLORES_HISTORIAL[2]},
                              hoverinfo="skip"))
    graf.add_vline(x=j, line={"color": COLORES_HISTORIAL[2], "dash": "dot", "width": 1})
    graf.update_yaxes(tickformat=".0%", rangemode="tozero", gridcolor="#e5ebe3")
    graf.update_xaxes(tickangle=-45, nticks=16, showgrid=False)
    graf.update_layout(height=300, showlegend=False, margin=dict(l=55, r=20, t=15, b=60), plot_bgcolor="#fff",
                       paper_bgcolor="#fff", font={"family": "Arial", "color": "#17301f"})
    return kpis, graf, "Proporción de celdas con ATD por trimestre", f"{dv.fp(periodo)} resaltado"


def lecturas_metricas(c, umbral):
    """Frases de lectura de las 5 métricas, calculadas con el umbral elegido (cambian al moverlo)."""
    def redondear(x):
        return int(x + 0.5)  # 86,5 → 87 (round() de Python daría 86)

    def de_cada(valor, base):
        return "—" if pd.isna(valor) else dv.fmt_n(redondear(valor * base))
    p, r, rn, e, f1 = c["precision"], c["recall"], c["recall_sin_atd_reciente"], c["especificidad"], c["f1"]
    if pd.isna(f1):
        nivel = "no se puede calcular con este umbral"
    elif f1 >= 0.7:
        nivel = "un buen equilibrio entre acertar cuando alerta y no dejar escapar ATD"
    elif f1 >= 0.5:
        nivel = "un equilibrio intermedio entre acertar cuando alerta y no dejar escapar ATD"
    else:
        nivel = "un equilibrio bajo: falla en acertar cuando alerta, en no dejar escapar ATD, o en ambas"
    filas = [
        ("Precisión", f"de cada 10 celdas señaladas, unas {de_cada(p, 10)} tuvieron ATD y "
                      f"{'—' if pd.isna(p) else dv.fmt_n(10 - redondear(p * 10))} fueron falsas alarmas."),
        ("Recall", f"de cada 10 celdas que tuvieron ATD, el modelo anticipó unas {de_cada(r, 10)}."),
        ("Recall sin ATD reciente", f"de cada 10 ATD en zonas sin antecedente en el último año (frentes nuevos), "
                                    f"el modelo anticipó unas {de_cada(rn, 10)}."),
        ("Especificidad", f"de cada 100 celdas sin ATD, el modelo descartó correctamente unas {de_cada(e, 100)}."),
        ("F1-score", f"{dv.fmt_dec(f1)} indica {nivel}."),
    ]
    return html.Div([
        html.Div(f"Cómo leer estas métricas con el umbral de {dv.fmt_pct(umbral, 0)}", className="v2-lecturas-titulo"),
        html.Ul([html.Li([html.Strong(f"{nombre}: "), texto]) for nombre, texto in filas]),
    ], className="v2-lecturas")


def kpis_y_matriz_modelo(df, periodo, umbral):
    c = dv.confusion(df, umbral)
    matriz = go.Figure()
    if c is None:
        kpis = tarjetas_kpi(df, umbral, periodo)
        matriz.add_annotation(text="La ATD del periodo predicho aún no se ha observado para este origen.",
                              showarrow=False, x=0.5, y=0.5, xref="paper", yref="paper")
        matriz.update_xaxes(visible=False); matriz.update_yaxes(visible=False)
    else:
        kpis = [kpi("Precisión", dv.fmt_dec(c['precision']), "Proporción de celdas señaladas que registraron al menos una ATD en el periodo predicho."),
                kpi("Recall", dv.fmt_dec(c['recall']), "Proporción de celdas con ATD en el periodo predicho que el modelo señaló."),
                kpi("Recall sin ATD reciente", dv.fmt_dec(c['recall_sin_atd_reciente']), "Recall en celdas sin ATD en los cuatro trimestres previos al origen (alertas nuevas)."),
                kpi("Especificidad", dv.fmt_dec(c['especificidad']), "Proporción de celdas sin ATD en el periodo predicho que el modelo no señaló."),
                kpi("F1-score", dv.fmt_dec(c['f1']), "Media armónica de precisión y recall.")]
        kpis = [lecturas_metricas(c, umbral)] + kpis  # frases de lectura encima de las tarjetas
        etiqueta = lambda sigla, nombre, n: f"<b>{sigla}</b> · {nombre}<br><b>{dv.fmt_n(n)}</b>"
        # Columnas: "Señalada" a la izquierda; filas: "Con ATD observada" arriba
        texto = [[etiqueta("FP", "Falso positivo", c["fp"]), etiqueta("VN", "Verdadero negativo", c["tn"])],
                 [etiqueta("VP", "Verdadero positivo", c["tp"]), etiqueta("FN", "Falso negativo", c["fn"])]]
        matriz.add_trace(go.Heatmap(z=[[c["fp"], c["tn"]], [c["tp"], c["fn"]]], x=["Señalada", "No señalada"],
                                    y=["Sin ATD observada", "Con ATD observada"], colorscale="Greens", showscale=False,
                                    text=texto, texttemplate="%{text}", textfont={"size": 12},
                                    hovertemplate="%{y} · %{x}: %{z:,}<extra></extra>"))
    titulo = f"Matriz de confusión — origen {dv.fp(periodo)}, umbral {dv.fmt_pct(umbral, 0)}"
    subtitulo = "VP y VN: aciertos · FP: falsa alarma · FN: ATD no anticipada"
    matriz.update_layout(height=300, margin=dict(l=135, r=15, t=10, b=45), font={"family": "Arial", "color": "#17301f"},
                         plot_bgcolor="#fff", paper_bgcolor="#fff")
    matriz.update_xaxes(ticklabelstandoff=10)  # separa las etiquetas de los ejes de la figura
    matriz.update_yaxes(ticklabelstandoff=12)
    return kpis, matriz, titulo, subtitulo


def marcas_slider(modo):
    periodos = periodos_de(modo)
    if modo == MODO_HISTORIAL:  # una marca por año para no saturar la barra
        return {k: p[:4] for k, p in enumerate(periodos) if p.endswith("_T1")}
    return {k: dv.fp(p) for k, p in enumerate(periodos)}


def paso_inicial(modo):
    return len(PERIODOS_HISTORIAL) - 1 if modo == MODO_HISTORIAL else PERIODOS_MODELO.index(PERIODOS_PRUEBA[0])


def layout_tecnico():
    return html.Div([
        encabezado(), navegacion(), aviso(),
        html.Div([
            html.Aside([
                html.H2("Configuración técnica", className="v2-titulo-filtros"),
                html.Label("Qué mostrar"),
                dcc.RadioItems([{"label": " Predicción del modelo", "value": MODO_MODELO},
                                {"label": " Historial de ATD observadas", "value": MODO_HISTORIAL}],
                               MODO_MODELO, id="t-modo", className="v2-check"),
                html.P(id="t-nota-modo", className="nota-mapa"),
                html.Div([
                    html.Label("Capas"),
                    dcc.Checklist([{"label": " Señaladas (≥ umbral)", "value": "clase"},
                                   {"label": " ATD observada en el origen", "value": "atd_origen"},
                                   {"label": " ATD observada en el periodo predicho", "value": "atd_futura"}],
                                  ["atd_futura"], id="t-capas", className="v2-check"),
                ], id="t-controles-modelo"),
                html.Hr(),
                html.Button("Descargar periodo (CSV)", id="t-btn-descarga", className="v2-boton"),
                dcc.Download(id="t-descarga"),
            ], className="panel"),
            html.Main([
                html.H2(id="t-titulo", className="titulo-mapa"),
                # Barra de animación: reproducir/pausa, anterior/siguiente y deslizador de periodos
                html.Div([
                    html.Div([
                        html.Button("◀", id="t-btn-ant", title="Periodo anterior", className="v2-btn-anim"),
                        html.Button("▶ Reproducir", id="t-btn-play", title="Reproducir / pausar", className="v2-btn-anim v2-btn-play"),
                        html.Button("▶", id="t-btn-sig", title="Periodo siguiente", className="v2-btn-anim"),
                        html.Span(id="t-periodo-actual", className="v2-periodo-actual"),
                    ], className="v2-anim-botones"),
                    dcc.Slider(0, len(PERIODOS_MODELO) - 1, 1, value=paso_inicial(MODO_MODELO), id="t-paso",
                               marks=marcas_slider(MODO_MODELO), updatemode="drag", className="v2-anim-slider"),
                    dcc.Interval(id="t-reloj", interval=INTERVALO_MS[MODO_MODELO], disabled=True),
                    dcc.Store(id="t-paso-efectivo"),  # periodo que se dibuja, después de la transición de salida
                    dcc.Store(id="t-figura-base"),  # modo/capas/umbral con que se construyó el mapa completo
                ], className="v2-anim-barra"),
                dcc.Graph(id="t-mapa", config=CONFIG_MAPA, className="v2-mapa"),
                html.Div(leyenda_html(con_futura=True), id="t-leyenda"),

            ]),
            panel_ficha("t-ficha"),
        ], className="contenido v2-contenido"),
        # Sección inferior a todo el ancho: umbral | tarjetas | matriz de confusión
        html.H2(id="t-titulo-seccion", className="v2-titulo-seccion contenido-completo"),
        html.Div([
            # Izquierda: frases de lectura y las 5 tarjetas de métricas en una fila
            html.Div(id="t-kpis", className="kpis v2-kpis-tecnico"),
            # Derecha: umbral de clasificación (solo en el modo Predicción) encima de la matriz de confusión
            html.Div([
                html.Div([
                    html.H3("Umbral de clasificación", className="v2-titulo-tarjeta"),
                    dcc.Slider(0.05, 0.95, 0.05, value=round(UMBRAL / 0.05) * 0.05, id="t-umbral", vertical=False,
                               marks={0.05: "5 %", round(UMBRAL, 2): f"{dv.fmt_pct(UMBRAL, 0)} (modelo)", 0.95: "95 %"}),
                    html.P("Mover el umbral permite ver el intercambio entre alertas detectadas y falsas alarmas; "
                           "el umbral del modelo es el fijado en validación.", className="nota-mapa"),
                ], id="t-umbral-caja", className="v2-tarjeta-umbral"),
                html.Div([
                    html.H3(id="t-titulo-matriz", className="v2-titulo-tarjeta"),
                    html.P(id="t-subtitulo-matriz", className="nota-mapa v2-subtitulo-tarjeta"),
                    dcc.Graph(id="t-matriz", config=CONFIG_GRAFICA, style={"height": "300px"}),
                ], className="tarjeta-grafica v2-matriz"),
            ], className="v2-columna-matriz"),
        ], className="v2-fila-inferior contenido-completo"),
        pie(),
    ], className="pagina")


@app.callback(Output("t-paso", "value"), Output("t-paso", "max"), Output("t-paso", "marks"),
              Input("t-modo", "value"), Input("t-reloj", "n_intervals"), Input("t-btn-ant", "n_clicks"),
              Input("t-btn-sig", "n_clicks"), State("t-paso", "value"))
def mover_paso(modo, _tic, _ant, _sig, paso):
    """Controla el periodo mostrado: cambio de modo, reproducción automática y botones anterior/siguiente."""
    n = len(periodos_de(modo))
    origen = ctx.triggered_id
    if origen in (None, "t-modo"):
        return paso_inicial(modo), n - 1, marcas_slider(modo)
    paso = int(paso or 0)
    nuevo = (paso - 1) % n if origen == "t-btn-ant" else (paso + 1) % n  # al llegar al final vuelve a empezar
    return nuevo, no_update, no_update


@app.callback(Output("t-reloj", "disabled"), Output("t-btn-play", "children"),
              Input("t-btn-play", "n_clicks"), Input("t-modo", "value"), State("t-reloj", "disabled"),
              prevent_initial_call=True)
def reproducir(_, __, detenido):
    if ctx.triggered_id == "t-modo":  # al cambiar de modo la animación se detiene
        return True, "▶ Reproducir"
    return (False, "⏸ Pausa") if detenido else (True, "▶ Reproducir")


# Transición suave: en el navegador se desvanecen las celdas y, al terminar, se pasa el periodo al servidor
app.clientside_callback(
    "async function(paso, modo) { return window.transicionMapa ? await window.transicionMapa(paso, modo) : paso; }",
    Output("t-paso-efectivo", "data"), Input("t-paso", "value"), State("t-modo", "value"),
)


@app.callback(Output("t-controles-modelo", "style"), Output("t-leyenda", "children"), Output("t-nota-modo", "children"),
              Output("t-reloj", "interval"), Output("t-umbral-caja", "style"), Output("t-titulo-seccion", "children"),
              Input("t-modo", "value"))
def cambiar_modo(modo):
    if modo == MODO_HISTORIAL:
        return ({"display": "none"}, leyenda_historial(), 
                "ATD reportadas en cada trimestre entre 2016-T1 y 2023-T4. Es lo observado, no una predicción.",
                INTERVALO_MS[MODO_HISTORIAL], {"display": "none"}, "Resumen del trimestre")
    return ({}, leyenda_html(con_futura=True),
            f"Modelo: {MODELO_TXT}. Los periodos 2022 son el conjunto de prueba (el modelo se entrenó con orígenes "
            "hasta 2019-T2 y la ATD del periodo predicho ya fue observada). 2023-T4 es la predicción operativa: "
            "entre 2022-T4 y 2023-T4 hay tres trimestres sin predicción.", INTERVALO_MS[MODO_MODELO], {}, "Desempeño del modelo en el periodo")


@app.callback(Output("t-mapa", "figure"), Output("t-kpis", "children"), Output("t-matriz", "figure"),
              Output("t-titulo", "children"), Output("t-periodo-actual", "children"), Output("t-figura-base", "data"),
              Output("t-titulo-matriz", "children"), Output("t-subtitulo-matriz", "children"),
              Input("t-paso-efectivo", "data"), Input("t-modo", "value"), Input("t-capas", "value"), Input("t-umbral", "value"),
              State("t-figura-base", "data"))
def actualizar_tecnico(paso, modo, capas, umbral, base):
    capas = capas or []
    periodo = periodo_actual(modo, paso)
    clave = {"modo": modo, "capas": sorted(capas), "umbral": umbral}
    # Si el mapa ya existe con el mismo modo, capas y umbral, solo se actualizan los colores (rápido);
    # si no (primera carga o cambio de configuración), se construye el mapa completo.
    if base == clave:
        figura, nueva_base = parche_cuadro(modo, periodo, umbral, capas), no_update
    else:
        figura, nueva_base = figura_animada(modo, periodo, umbral, capas), clave
    if modo == MODO_HISTORIAL:
        kpis, grafica, titulo_matriz, subtitulo_matriz = kpis_y_grafica_historial(periodo)
        titulo = f"ATD observadas en {dv.fp(periodo)}"
    else:
        kpis, grafica, titulo_matriz, subtitulo_matriz = kpis_y_matriz_modelo(dv.filtrar(DATOS, periodo), periodo, umbral)
        titulo = (f"Probabilidad estimada de al menos una ATD entre {dv.fp(dv.periodo_siguiente(periodo, 1))} y "
                  f"{dv.fp(dv.periodo_siguiente(periodo, 4))} (periodo de origen {dv.fp(periodo)})")
    return figura, kpis, grafica, titulo, dv.fp(periodo), nueva_base, titulo_matriz, subtitulo_matriz


@app.callback(Output("t-ficha", "children"), Input("t-mapa", "clickData"),
              State("t-modo", "value"), State("t-paso", "value"), State("t-umbral", "value"))
def ficha_tecnico(click, modo, paso, umbral):
    celda = celda_desde_click(click)
    if celda is None:
        return no_update
    if modo == MODO_HISTORIAL:
        periodo = periodo_actual(modo, paso)
        j = PERIODOS_HISTORIAL.index(periodo)
        i = ORDEN_CELDAS.index(celda) if celda in CELDAS else None
        if i is None:
            return tabla_ficha(None)
        return tabla_ficha({"Celda": celda, "Municipio": TEXTO_MUNICIPIO[i], "Periodo": dv.fp(periodo),
                            "ATD en este trimestre": "Sí" if HIST_ATD[i, j] else "No",
                            f"Trimestres con ATD desde {dv.fp(PERIODOS_HISTORIAL[0])}": int(HIST_CONTEO[i, j])})
    return tabla_ficha(dv.ficha_celda(DATOS, celda, periodo_actual(modo, paso), umbral))


@app.callback(Output("t-descarga", "data"), Input("t-btn-descarga", "n_clicks"),
              State("t-modo", "value"), State("t-paso", "value"), prevent_initial_call=True)
def descargar_tecnico(_, modo, paso):
    periodo = periodo_actual(modo, paso)
    if modo == MODO_HISTORIAL:
        j = PERIODOS_HISTORIAL.index(periodo)
        tabla = pd.DataFrame({"id_celda": ORDEN_CELDAS, "municipio": TEXTO_MUNICIPIO, "periodo": dv.fp(periodo),
                              "atd_en_trimestre": HIST_ATD[:, j], "trimestres_con_atd_acumulados": HIST_CONTEO[:, j]})
        return dcc.send_data_frame(tabla.to_csv, f"atd_observadas_{periodo}.csv", index=False)
    return dcc.send_data_frame(dv.tabla_descarga(dv.filtrar(DATOS, periodo), VERSION).to_csv,
                               f"probabilidad_atd_origen_{periodo}.csv", index=False)


# =============================================================================
# Página: Acerca del modelo (rediseñada: secciones visuales y lenguaje sencillo)
# =============================================================================
# Explicación en lenguaje sencillo de cada hiperparámetro del XGBoost
EXPLICACION_PARAMETROS = {
    "n_estimators": ("Número de árboles", "El modelo suma muchos árboles de decisión pequeños; cada uno corrige los errores de los anteriores."),
    "max_depth": ("Profundidad máxima", "Cada árbol combina como máximo esta cantidad de preguntas seguidas. Árboles poco profundos son más simples y generalizan mejor."),
    "learning_rate": ("Tasa de aprendizaje", "Cuánto aporta cada árbol nuevo. Pasos pequeños hacen el aprendizaje lento pero estable; por eso se usan muchos árboles."),
    "subsample": ("Muestra de datos por árbol", "Cada árbol se entrena con esta fracción de las observaciones elegidas al azar, para no depender de casos particulares."),
    "colsample_bytree": ("Muestra de variables por árbol", "Cada árbol solo ve esta fracción de las variables, elegidas al azar; así ninguna variable domina todo el modelo."),
    "min_child_weight": ("Mínimo de datos por hoja", "Una regla del árbol solo se crea si la respalda suficiente información; evita reglas basadas en muy pocos casos."),
    "reg_lambda": ("Regularización L2", "Penaliza predicciones extremas en las hojas del árbol y las suaviza."),
    "gamma": ("Ganancia mínima para dividir", "Mejora mínima que debe aportar una nueva división del árbol. Con 0 no hay restricción adicional: la contención la dan la profundidad y el mínimo de datos por hoja."),
}

# Agrupación temática de los predictores (por el prefijo o nombre de la columna)
GRUPOS_VARIABLES = [
    ("Historial de ATD", "📈", ("presencia_t1", "valor_t1", "freq_", "prop_hist", "recencia", "persistencia", "sin_alerta", "historia_")),
    ("Accesibilidad", "🛣️", ("via", "vias", "vial", "centro_pob")),
    ("Áreas protegidas y resguardos", "🌳", ("runap", "resguardo")),
    ("Hidrografía", "💧", ("drenaje",)),
    ("Topografía", "⛰️", ("elev_",)),
    ("Fuegos (VIIRS)", "🔥", ("fuego", "frp_")),
    ("Clima (CHIRPS y ERA5-Land)", "🌦️", ("precip", "temp_")),
    ("Cobertura bosque–no bosque", "🌲", ("bosque", "sininfo")),
    ("Ubicación y estacionalidad", "📍", ("x_centro", "y_centro", "trimestre")),
]


def agrupar_predictores(predictores):
    grupos = {nombre: [] for nombre, _, _ in GRUPOS_VARIABLES}
    otros = []
    for p in predictores:
        destino = next((nombre for nombre, _, claves in GRUPOS_VARIABLES if any(k in p for k in claves)), None)
        (grupos[destino] if destino else otros).append(p)
    if otros:
        grupos["Otras"] = otros
    return grupos


def indice_periodo(p):
    anio, trim = map(int, p.split("_T"))
    return (anio - 2016) * 4 + trim - 1


def linea_de_tiempo(v):
    """Barra de trimestres 2016–2024 con los bloques de entrenamiento, validación, prueba y operación."""
    total = indice_periodo("2024_T4") + 1
    pe = v["particion_evaluacion"]
    op_ini, op_fin = v["periodos_entrenamiento_operativo"]

    def bloque(inicio, fin, clase, texto, visible=None):
        a, b = indice_periodo(inicio), indice_periodo(fin)
        return html.Div(html.Span(texto if visible is None else visible), className=f"ac-bloque {clase}",
                        style={"gridColumn": f"{a + 1} / {b + 2}"},
                        title=f"{texto}: {dv.fp(inicio)}" + ("" if inicio == fin else f" a {dv.fp(fin)}"))

    anios = [html.Div(str(2016 + k), className="ac-anio", style={"gridColumn": f"{4 * k + 1} / {4 * k + 5}"}) for k in range(9)]
    return html.Div([
        html.Div("Evaluación", className="ac-fila-titulo"),
        html.Div([bloque(*pe["entrenamiento"], "ac-entrena", "Entrenamiento"),
                  bloque(*pe["validacion"], "ac-valida", "Validación"),
                  bloque(*pe["prueba"], "ac-prueba", "Prueba")],
                 className="ac-rejilla", style={"gridTemplateColumns": f"repeat({total}, 1fr)"}),
        html.Div("Operación", className="ac-fila-titulo"),
        html.Div([bloque(op_ini, "2023_T3", "ac-entrena", "Se aplica con todo el historial"),
                  bloque(v["periodo_origen_prediccion"], v["periodo_origen_prediccion"], "ac-origen", "Origen de la predicción", "●"),
                  bloque("2024_T1", "2024_T4", "ac-predicho", "Predicción 2024")],
                 className="ac-rejilla", style={"gridTemplateColumns": f"repeat({total}, 1fr)"}),
        html.Div(anios, className="ac-rejilla ac-anios", style={"gridTemplateColumns": f"repeat({total}, 1fr)"}),
        html.P("Entre bloques se descartan tres trimestres para que la evaluación no use información que se solapa "
               "con el periodo que se predice (cada predicción mira cuatro trimestres hacia adelante).", className="ac-nota"),
    ], className="ac-linea-tiempo")


def grafica_comparacion():
    """Modelo final frente a la persistencia (línea base) en el conjunto de prueba."""
    modelo = METRICAS.loc[METRICAS["tabla"].eq("Modelo final") & METRICAS["conjunto"].eq("Prueba")]
    pers = METRICAS.loc[METRICAS["tabla"].str.startswith("Persistencia")]
    metricas = [("precision", "Precisión"), ("recall", "Recall"), ("especificidad", "Especificidad"),
                ("f1_score", "F1-score"), ("recall_sin_atd_reciente", "Recall sin ATD reciente")]
    fig = go.Figure()
    for tabla, color, nombre in ((modelo, "#16803d", "Modelo final (XGBoost)"), (pers, "#9ca3af", "Persistencia")):
        if tabla.empty:
            continue
        valores = [float(tabla.iloc[0][m]) for m, _ in metricas]
        fig.add_trace(go.Bar(x=[e for _, e in metricas], y=valores, name=nombre, marker_color=color,
                             text=[dv.fmt_dec(x, 2) for x in valores], textposition="outside", cliponaxis=False,
                             hovertemplate="%{x}: %{y:.3f}<extra>" + nombre + "</extra>"))
    fig.update_layout(barmode="group", height=330, margin=dict(l=45, r=15, t=20, b=40), plot_bgcolor="#fff",
                      paper_bgcolor="#fff", font={"family": "Arial", "color": "#17301f"},
                      legend={"orientation": "h", "y": 1.12, "x": 0})
    fig.update_yaxes(range=[0, 1.08], gridcolor="#e5ebe3", tickformat=".1f")
    return dcc.Graph(figure=fig, config=CONFIG_GRAFICA, style={"height": "330px"})


def layout_acerca():
    v = VERSION
    mp = v.get("metricas_prueba", {})
    grupos = agrupar_predictores(v["predictores"])

    def ficha(icono, etiqueta, valor, detalle):
        return html.Div([html.Div(icono, className="ac-ficha-icono"),
                         html.Div([html.Span(etiqueta, className="ac-ficha-etiqueta"), html.Strong(valor),
                                   html.Small(detalle)])], className="ac-ficha")

    def destacado(valor, etiqueta, detalle):
        return html.Div([html.Strong(valor), html.Span(etiqueta), html.Small(detalle)], className="ac-destacado")

    metricas = METRICAS[["tabla", "conjunto", "roc_auc", "pr_auc", "precision", "recall", "especificidad", "f1_score",
                         "recall_sin_atd_reciente"]].copy()
    metricas.columns = ["Modelo", "Conjunto", "ROC-AUC", "PR-AUC", "Precisión", "Recall", "Especificidad", "F1-score", "Recall sin ATD reciente"]
    metricas["Modelo"] = metricas["Modelo"].replace({"Persistencia (línea base)": "Persistencia"})
    for col in metricas.columns[2:]:
        metricas[col] = metricas[col].astype(float).round(3)

    return html.Div([
        encabezado(), navegacion(), aviso(),
        html.Main([
            # 1. Qué estima
            html.Section([
                html.Div("¿Qué estima el modelo?", className="ac-kicker"),
                html.H2("La probabilidad de que una celda de 2,5 km × 2,5 km registre al menos una ATD "
                        "en los cuatro trimestres siguientes"),
                html.Div([
                    html.Div([html.Strong("✔ Sirve para "), "priorizar dónde mirar: ordena el territorio según la probabilidad estimada de una nueva alerta."],
                             className="ac-si"),
                    html.Div([html.Strong("✖ No hace "), "estimar hectáreas deforestadas ni confirmar deforestación: es un apoyo al monitoreo."],
                             className="ac-no"),
                ], className="ac-si-no"),
            ], className="ac-hero"),

            # 2. Ficha rápida
            html.H2("Ficha del modelo", className="ac-titulo"),
            html.Div([
                ficha("🤖", "Modelo", f"{v['modelo']}", f"Configuración {v['configuracion'].lower()}"),
                ficha("🎯", "Umbral de alerta", dv.fmt_pct(UMBRAL, 0), f"{dv.fmt_dec(UMBRAL)} · fijado en validación"),
                ficha("🗺️", "Celdas analizadas", dv.fmt_n(v["n_celdas"]), "de 2,5 km × 2,5 km en Caquetá"),
                ficha("🧩", "Variables", f"{len(v['predictores'])}", f"en {len([g for g in grupos.values() if g])} grupos temáticos"),
                ficha("📅", "Datos hasta", dv.fp(v["fecha_corte_datos"]), "último trimestre con información"),
                ficha("🔮", "Predicción", "2024", f"{dv.fp(v['periodo_predicho'])} desde {dv.fp(v['periodo_origen_prediccion'])}"),
            ], className="ac-fichas"),

            # 3. Línea de tiempo
            html.H2("¿Con qué datos se entrenó y evaluó?", className="ac-titulo"),
            html.P("Cada cuadro es un trimestre. Primero se entrenó, validó y probó el modelo con periodos separados; "
                   "luego se aplica con todo el historial para predecir 2024.", className="ac-intro"),
            linea_de_tiempo(v),

            # 4. Hiperparámetros
            html.H2("Hiperparámetros del modelo conservador", className="ac-titulo"),
            html.Div([
                html.Strong("¿Por qué «conservador»? "),
                "Se eligió una configuración que prioriza la estabilidad sobre el ajuste fino: árboles poco profundos, "
                "aprendizaje lento, muestreo de datos y variables, y un mínimo de información por regla. "
                "Así el modelo memoriza menos los datos de entrenamiento y se comporta mejor en periodos nuevos.",
            ], className="ac-recuadro"),
            html.Div([
                html.Div([
                    html.Div([html.Span(EXPLICACION_PARAMETROS.get(k, (k, ""))[0], className="ac-param-nombre"),
                              html.Code(k)], className="ac-param-cabecera"),
                    html.Div(str(valor).replace(".", ","), className="ac-param-valor"),
                    html.P(EXPLICACION_PARAMETROS.get(k, ("", ""))[1]),
                ], className="ac-param") for k, valor in v["parametros"].items()
            ], className="ac-params"),

            # 5. Variables
            html.H2(f"Las {len(v['predictores'])} variables, por tema", className="ac-titulo"),
            html.P("Los predictores dinámicos usan información hasta el trimestre anterior al de origen.", className="ac-intro"),
            html.Div([
                html.Div([
                    html.Div([html.Span(icono, className="ac-grupo-icono"), html.Strong(nombre),
                              html.Span(str(len(grupos[nombre])), className="ac-grupo-n")], className="ac-grupo-cabecera"),
                    html.Div([html.Span(p, className="ac-chip") for p in grupos[nombre]], className="ac-chips"),
                ], className="ac-grupo") for nombre, icono, _ in GRUPOS_VARIABLES if grupos.get(nombre)
            ], className="ac-grupos"),

            # 6. Desempeño
            html.H2("¿Qué tan bien funciona?", className="ac-titulo"),
            html.P("Resultados en el conjunto de prueba (2022), que el modelo nunca vio al entrenarse, con el umbral del modelo.",
                   className="ac-intro"),
            html.Div([
                destacado(dv.fmt_dec(mp.get("roc_auc"), 2), "ROC-AUC", "Capacidad de ordenar celdas con y sin ATD (1 = perfecta, 0,5 = azar)."),
                destacado(dv.fmt_dec(mp.get("recall"), 2), "Recall", "Proporción de celdas con ATD que el modelo señaló."),
                destacado(dv.fmt_dec(mp.get("precision"), 2), "Precisión", "Proporción de celdas señaladas que tuvieron ATD."),
                destacado(dv.fmt_dec(mp.get("recall_sin_atd_reciente"), 2), "Recall en frentes nuevos",
                          "ATD anticipadas donde no hubo ATD en el último año. La persistencia aquí obtiene 0."),
            ], className="ac-destacados"),
            html.Div([
                html.Div([html.H3("Modelo final frente a la persistencia (prueba)", className="v2-titulo-tarjeta"),
                          html.P("La persistencia predice ATD solo donde ya hubo ATD en los cuatro trimestres previos: es la referencia "
                                 "sin aprendizaje automático. El aporte del modelo está en las celdas sin ATD reciente.", className="ac-nota"),
                          grafica_comparacion()], className="ac-tarjeta"),
                html.Div([html.H3("Tabla completa de métricas", className="v2-titulo-tarjeta"),
                          html.P("Validación: periodo en el que se tomaron las decisiones. Prueba: evaluación única posterior.",
                                 className="ac-nota"),
                          dash_table.DataTable(
                              metricas.to_dict("records"), [{"name": c, "id": c} for c in metricas.columns],
                              style_table={"overflowX": "auto"},
                              style_header={"fontWeight": "bold", "backgroundColor": "#e7f3ea", "color": "#17301f",
                                            "whiteSpace": "normal", "height": "auto", "border": "none"},
                              style_cell={"fontFamily": "Arial", "fontSize": "13px", "padding": "8px 10px",
                                          "border": "none", "borderBottom": "1px solid #e5ebe3", "textAlign": "center"},
                              style_cell_conditional=[{"if": {"column_id": c}, "textAlign": "left"} for c in ("Modelo", "Conjunto")],
                              style_data_conditional=[{"if": {"filter_query": '{Modelo} = "Modelo final" && {Conjunto} = "Prueba"'},
                                                       "backgroundColor": "#f1f8f2", "fontWeight": "bold"}],
                          )], className="ac-tarjeta"),
            ], className="ac-desempeno"),

            # 7. Notas técnicas
            html.H2("Notas técnicas", className="ac-titulo"),
            html.Div([
                html.Div([html.Strong("Regla del umbral. "), f"{v.get('regla_umbral', '')}: se eligió el umbral con mayor recall "
                          "cuya precisión fuera al menos igual a la de la persistencia."]),
                html.Div([html.Strong("Rangos de probabilidad. "), "0–25 %, 25–50 %, 50–75 % y 75–100 % son cuartos del intervalo "
                          "creados para facilitar la visualización; no son categorías institucionales ni una medida de riesgo calibrada."]),
                html.Div([html.Strong("Trazabilidad. "), f"Datos hasta {dv.fp(v['fecha_corte_datos'])} · versión generada el "
                          f"{v.get('generado', '')} · panel sha256 {v['panel']['sha256'][:12]}…"]),
            ], className="ac-notas"),
        ], className="contenido-completo ac-pagina"),
        pie(),
    ], className="pagina")


def pie():
    return html.Footer([
        html.Div([html.H2("Probabilidad de ATD — Caquetá"),
                  html.P(f"Modelo {MODELO_TXT} · predicción {dv.fp(PREDICHO)} desde {dv.fp(ORIGEN)}.")], className="pie-columna"),
        html.Div([html.P(dv.AVISO)], className="pie-columna"),
        html.Div([html.P("Trabajo de grado — Maestría en Analítica de Datos, Universidad Central."),
                  html.P("Mapa base: CARTO, con datos de © OpenStreetMap. Límites municipales: DANE, MGN 2018."),
                  html.P(["Código fuente: ",
                          html.A("repositorio en GitHub", href="https://github.com/jlozanoc4-ucentral/proyecto_alertas_caqueta",
                                 target="_blank", rel="noopener noreferrer", className="pie-enlace")])], className="pie-columna"),
    ], className="pie-pagina")


app.layout = html.Div([dcc.Location(id="url"), html.Div(id="contenido-pagina")])


@app.callback(Output("contenido-pagina", "children"), Input("url", "pathname"))
def mostrar_pagina(ruta):
    if ruta == "/mapa-tecnico":
        return layout_tecnico()
    if ruta == "/acerca":
        return layout_acerca()
    return layout_resumen()


if __name__ == "__main__":
    app.run(debug=False, port=8051)
