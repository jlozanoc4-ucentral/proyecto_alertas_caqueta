"""Lógica de datos del aplicativo v2 (sin dependencias de Dash).

Lee únicamente las salidas del modelo final (modelos/v2/modelo_final/), generadas por el
notebook 26 v2. El aplicativo no entrena ni ejecuta modelos: consulta y visualiza
predicciones precalculadas.
"""
from __future__ import annotations

import re

import json
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent / "datos"
CARPETA_FINAL = BASE / "modelos" / "v2" / "modelo_final"
CARPETA_SELECCION = BASE / "modelos" / "v2" / "26_seleccion_modelo_final"
RUTA_PANEL = BASE / "dataset_modelamiento" / "panel_visualizacion.csv.gz"

PROB = "probabilidad_atd_proximos_4t"
OBJ = "objetivo_atd_proximos_4t"

# Rangos de visualización de la probabilidad estimada. Son categorías creadas para facilitar
# la lectura del mapa (cuartos del intervalo 0-1); no son categorías institucionales ni una
# medida de riesgo calibrada.
CATEGORIAS = [
    (0.00, 0.25, "#ffffb2", "0–25 %"),
    (0.25, 0.50, "#fecc5c", "25–50 %"),
    (0.50, 0.75, "#fd8d3c", "50–75 %"),
    (0.75, 1.00, "#e31a1c", "75–100 %"),
]
ETIQUETAS_CATEGORIA = [c[3] for c in CATEGORIAS]

# Variables descriptivas para la ficha de la celda y las gráficas (no son el modelo completo)
VARIABLES_DESCRIPTIVAS = [
    # (columna, título, unidad, factor, grupo)
    ("precip_t1_mm", "Precipitación del trimestre anterior", "mm", 1, "Clima"),
    ("temp_t1_C", "Temperatura media del trimestre anterior", "°C", 1, "Clima"),
    ("dist_via_m", "Distancia a vías", "km", 1 / 1000, "Accesibilidad"),
    ("dist_centro_pob_m", "Distancia a centros poblados", "km", 1 / 1000, "Accesibilidad"),
    ("pct_bosque_prev", "Bosque en la celda (año anterior)", "%", 1, "Cobertura"),
    ("dist_drenaje_m", "Distancia a drenajes dobles", "km", 1 / 1000, "Hidrografía"),
    ("n_fuegos_4t", "Focos de calor en los cuatro trimestres previos", "focos", 1, "Presión"),
    ("freq_hist", "Trimestres con ATD en el historial", "trimestres", 1, "Historial"),
]
COLUMNAS_PANEL = ["id_celda", "periodo", "y_alerta", "freq_ult_4", "elev_media_m",
                  *[v[0] for v in VARIABLES_DESCRIPTIVAS]]

AVISO = ("Las predicciones representan probabilidades estimadas por el modelo y no constituyen "
         "confirmación de ocurrencia de deforestación. Su interpretación debe realizarse como apoyo "
         "al monitoreo y al análisis territorial.")


# =============================================================================
# Formato de números (miles con punto, decimales con coma)
# =============================================================================
def fmt_n(x):
    return f"{int(x):,}".replace(",", ".")


def fmt_pct(x, d=1):
    return "—" if pd.isna(x) else f"{x * 100:.{d}f}".replace(".", ",") + " %"


def fmt_dec(x, d=3):
    return "—" if pd.isna(x) else f"{x:.{d}f}".replace(".", ",")


# =============================================================================
# Carga
# =============================================================================
def leer_version(carpeta=CARPETA_FINAL):
    return json.loads((carpeta / "version.json").read_text(encoding="utf-8"))


def fp(texto):
    """Formato de visualización de periodos: 2023_T4 → 2023-T4 (los datos internos conservan el guion bajo)."""
    return re.sub(r"(\d{4})_T([1-4])", r"\1-T\2", str(texto))


def periodo_siguiente(periodo, h):
    anio, trim = map(int, periodo.split("_T"))
    i = anio * 4 + trim - 1 + h
    return f"{i // 4}_T{i % 4 + 1}"


def horizonte_de(periodo):
    return f"{periodo_siguiente(periodo, 1)}–{periodo_siguiente(periodo, 4)}"


def categoria(probabilidad):
    """Asigna cada probabilidad a un rango [inicio, fin); el último incluye el 100 %."""
    cortes = [c[0] for c in CATEGORIAS] + [1.000001]
    return pd.cut(pd.Series(probabilidad), bins=cortes, right=False, labels=ETIQUETAS_CATEGORIA)


def cargar_predicciones(carpeta=CARPETA_FINAL, ruta_panel=RUTA_PANEL):
    """Une predicciones de prueba (con ATD observada) y operativas (sin observación aún)."""
    version = leer_version(carpeta)
    panel = pd.read_csv(ruta_panel, usecols=COLUMNAS_PANEL)
    prueba = pd.read_csv(carpeta / "predicciones_prueba.csv")
    operativa = pd.read_csv(carpeta / "predicciones_operativas.csv")
    operativa = operativa.drop(columns=["atd_en_periodo_origen"], errors="ignore")
    prueba["tipo"] = "prueba"
    operativa["tipo"] = "operativa"
    datos = pd.concat([prueba, operativa], ignore_index=True)
    datos = datos.merge(panel, on=["id_celda", "periodo"], how="left").rename(
        columns={"y_alerta": "atd_en_periodo_origen"})
    datos["periodo_predicho"] = datos["periodo"].map(horizonte_de)
    datos["categoria"] = categoria(datos[PROB]).to_numpy()
    datos["sin_atd_reciente"] = datos["freq_ult_4"].eq(0)
    umbral = float(version["umbral_clasificacion"])
    datos["supera_umbral"] = datos[PROB].ge(umbral)
    return datos, version, panel


def cargar_metricas(carpeta=CARPETA_FINAL, carpeta_seleccion=CARPETA_SELECCION):
    """Métricas del modelo final (validación y prueba) y de la persistencia como referencia."""
    filas = []
    val = pd.read_csv(carpeta / "metricas_validacion.csv")
    if "regla_umbral" in val:
        val = val.loc[val["regla_umbral"].astype(str).str.startswith("precisión")]
    filas.append(val.iloc[0].to_dict() | {"tabla": "Modelo final", "conjunto": "Validación"})
    prueba = pd.read_csv(carpeta / "metricas_prueba.csv").iloc[0].to_dict()
    filas.append(prueba | {"tabla": "Modelo final", "conjunto": "Prueba"})
    ruta = carpeta_seleccion / "metricas_prueba.csv"
    if ruta.exists():
        todas = pd.read_csv(ruta)
        pers = todas.loc[todas["nombre"].astype(str).str.startswith("Persistencia")]
        if len(pers):
            filas.append(pers.iloc[0].to_dict() | {"tabla": "Persistencia (línea base)", "conjunto": "Prueba"})
    return pd.DataFrame(filas)


# =============================================================================
# Cálculos para la interfaz
# =============================================================================
TODOS_MUNICIPIOS = "todos"  # valor del filtro de municipio que incluye todo el departamento


def filtrar(datos, periodo, categorias=None, atd_origen="todas", municipio=None):
    df = datos.loc[datos["periodo"].eq(periodo)]
    if municipio and municipio != TODOS_MUNICIPIOS and "municipio" in df:
        df = df.loc[df["municipio"].eq(municipio)]
    if categorias:
        df = df.loc[df["categoria"].isin(categorias)]
    if atd_origen == "con":
        df = df.loc[df["atd_en_periodo_origen"].eq(1)]
    elif atd_origen == "sin":
        df = df.loc[df["atd_en_periodo_origen"].eq(0)]
    return df


def indicadores(df_periodo, umbral):
    """Indicadores del encabezado, con su denominador explícito."""
    total = len(df_periodo)
    con_atd = int(df_periodo["atd_en_periodo_origen"].eq(1).sum())
    senaladas = df_periodo[PROB].ge(umbral)
    nuevas = int((senaladas & df_periodo["sin_atd_reciente"]).sum())
    return {
        "total": total,
        "con_atd": con_atd,
        "pct_con_atd": con_atd / total if total else np.nan,
        "senaladas": int(senaladas.sum()),
        "pct_senaladas": senaladas.mean() if total else np.nan,
        "senaladas_sin_atd_reciente": nuevas,
        "probabilidad_media": df_periodo[PROB].mean() if total else np.nan,
    }


def confusion(df_periodo, umbral):
    """Matriz de confusión del periodo con el umbral elegido (solo si hay ATD observada)."""
    obs = df_periodo.dropna(subset=[OBJ])
    if obs.empty:
        return None
    y = obs[OBJ].astype(int).to_numpy()
    p = obs[PROB].ge(umbral).astype(int).to_numpy()
    tp = int(((p == 1) & (y == 1)).sum()); fp = int(((p == 1) & (y == 0)).sum())
    fn = int(((p == 0) & (y == 1)).sum()); tn = int(((p == 0) & (y == 0)).sum())
    precision = tp / (tp + fp) if tp + fp else np.nan
    recall = tp / (tp + fn) if tp + fn else np.nan
    nuevas = obs["sin_atd_reciente"].to_numpy()
    tp_n = int(((p == 1) & (y == 1) & nuevas).sum()); pos_n = int(((y == 1) & nuevas).sum())
    return {"tn": tn, "fp": fp, "fn": fn, "tp": tp, "precision": precision, "recall": recall,
            "especificidad": tn / (tn + fp) if tn + fp else np.nan,
            "f1": 2 * precision * recall / (precision + recall) if precision and recall else np.nan,
            "recall_sin_atd_reciente": tp_n / pos_n if pos_n else np.nan, "n": len(obs)}


def ficha_celda(datos, id_celda, periodo, umbral):
    """Información de una celda para el panel de consulta."""
    fila = datos.loc[datos["id_celda"].eq(id_celda) & datos["periodo"].eq(periodo)]
    if fila.empty:
        return None
    f = fila.iloc[0]
    def num(col, factor=1, dec=1):
        v = f.get(col)
        if pd.isna(v):
            return None
        valor = float(v) * factor
        return fmt_n(round(valor)) if dec == 0 else fmt_dec(valor, dec)
    observada = None if pd.isna(f.get(OBJ)) else ("Sí" if f[OBJ] == 1 else "No")
    return {
        "Celda": f["id_celda"],
        "Periodo de origen": fp(f["periodo"]),
        "Periodo predicho": fp(f["periodo_predicho"]),
        "Probabilidad estimada": fmt_pct(f[PROB]),
        "Rango de probabilidad": str(f["categoria"]),
        f"Clasificación (umbral {fmt_dec(umbral, 2)})": "Señalada" if f[PROB] >= umbral else "No señalada",
        "ATD observada en el periodo de origen": "Sí" if f["atd_en_periodo_origen"] == 1 else "No",
        "Trimestres con ATD (cuatro previos al origen)": num("freq_ult_4", dec=0),
        "Trimestres con ATD en el historial": num("freq_hist", dec=0),
        "ATD observada en el periodo predicho": observada if observada else "Aún no disponible",
        "Distancia a vías (km)": num("dist_via_m", 1 / 1000),
        "Distancia a centros poblados (km)": num("dist_centro_pob_m", 1 / 1000),
        "Elevación media (m)": num("elev_media_m", dec=0),
        "Bosque en la celda, año anterior (%)": num("pct_bosque_prev"),
    }


def tabla_descarga(df, version):
    """Tabla que se entrega al descargar: solo columnas interpretables y la versión del modelo."""
    columnas = ["id_celda", "municipio", "periodo", "periodo_predicho", PROB, "categoria", "supera_umbral",
                "atd_en_periodo_origen", "lat", "lon"]
    if df[OBJ].notna().any():
        columnas.insert(columnas.index("atd_en_periodo_origen") + 1, OBJ)
    salida = df[[c for c in columnas if c in df]].rename(columns={
        "periodo": "periodo_origen", PROB: "probabilidad_atd_4t", "categoria": "rango_probabilidad",
        "supera_umbral": f"senalada_umbral_{version['umbral_clasificacion']:.3f}",
        OBJ: "atd_observada_periodo_predicho"})
    salida["modelo"] = f"{version['modelo']} ({version['configuracion']})"
    salida["version_generada"] = version.get("generado", "")
    return salida


def medias_por_categoria(df, columna, factor=1):
    valores = df[columna] * factor
    return valores.groupby(df["categoria"], observed=False).mean().reindex(ETIQUETAS_CATEGORIA), valores.mean()
