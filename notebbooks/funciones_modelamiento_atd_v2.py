"""Funciones comunes para los notebooks de modelamiento ATD, versión 2.

Cambios frente a ``funciones_modelamiento_atd.py`` (versión 1, que se conserva sin cambios):

1. Variable objetivo: solo se calcula cuando los cuatro trimestres futuros están observados.
2. Partición temporal por periodos de origen, con huecos de tres trimestres entre bloques
   para que los horizontes de la variable objetivo no se superpongan.
3. Exclusión de variables de control sin significado territorial y de un par de coordenadas
   redundante.
4. Métricas adicionales: PR-AUC y recall en celdas sin ATD reciente (alertas nuevas).
5. Línea base de persistencia y regla de umbral basada en su precisión.
6. Importancia por permutación agrupada por contexto temático.
7. Criterio de selección de dos pasos, aplicado solo sobre validación.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import (ConfusionMatrixDisplay, PrecisionRecallDisplay, RocCurveDisplay,
                             accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, precision_recall_curve, precision_score, recall_score,
                             roc_auc_score)

# =============================================================================
# Constantes del protocolo (versión 2)
# =============================================================================
VERSION_PROTOCOLO = "v2"
HORIZONTE = 4  # trimestres futuros que define la variable objetivo
OBJETIVO = "objetivo_atd_proximos_4t"

# Bloques de periodos de origen (inclusive). Entre bloques quedan HORIZONTE - 1 = 3
# periodos descartados: 2019_T3-2020_T1 y 2021_T2-2021_T4.
PARTICION = {
    "entrenamiento": ("2016_T2", "2019_T2"),
    "validacion": ("2020_T2", "2021_T1"),
    "prueba": ("2022_T1", "2022_T4"),
}

# Columnas que nunca son predictores: identificadores, respuesta y auxiliares futuras
COLUMNAS_AUXILIARES = [
    "id_celda", "periodo", "y_alerta", "valor_objetivo_original", OBJETIVO,
    "atd_futuro_1t", "atd_futuro_2t", "atd_futuro_3t", "atd_futuro_4t",
]

# Exclusiones documentadas en la metodología (criterios de exclusión)
EXCLUIR_PREDICTORES = [
    # Referencia temporal posterior (2022)
    "coca_2022_ha", "pct_coca_2022", "presencia_coca_2022", "dist_coca_2022_m",
    # Versión 2025 y delimitada a partir de la cobertura del suelo
    "area_frontera_agricola_km2", "pct_frontera_agricola", "presencia_frontera_agricola",
    # Constantes
    "area_m2", "area_km2",
    # Controles de calidad del remuestreo del DEM
    "n_pixeles_dem", "pct_cobertura_dem",
    # Calendario no extrapolable
    "anio",
    # Par de coordenadas redundante (se conservan x_centro y y_centro)
    "fila", "columna",
]

# Variables de ubicación que se retiran en la prueba de robustez sin coordenadas
VARIABLES_UBICACION = ["x_centro", "y_centro"]

# Subconjunto de "alertas nuevas": celdas sin ATD en los cuatro trimestres previos al origen
COLUMNA_HISTORIA_RECIENTE = "freq_ult_4"

# Orden de simplicidad para desempates (de más simple/interpretable a menos)
ORDEN_SIMPLICIDAD = ["Regresión logística", "Random Forest", "XGBoost", "Red neuronal"]

# Diferencia por debajo de la cual se considera empate práctico
TOLERANCIA_EMPATE = 0.01


# =============================================================================
# Rutas
# =============================================================================
def raiz_proyecto(inicio=None):
    inicio = Path(inicio or Path.cwd()).resolve()
    for ruta in [inicio, *inicio.parents]:
        if (ruta / "dataset_modelamiento").is_dir() and (ruta / "notebbooks").is_dir():
            return ruta
    raise FileNotFoundError("No se encontró la raíz de proyecto_alertas_caqueta.")


def ruta_panel(base):
    return Path(base) / "dataset_modelamiento" / "dataset_modelamiento_Caqueta_panel_consolidado.csv"


def carpeta_salida(base, nombre):
    """Carpeta de resultados de la versión 2 (no sobrescribe los de la versión 1)."""
    ruta = Path(base) / "modelos" / VERSION_PROTOCOLO / nombre
    ruta.mkdir(parents=True, exist_ok=True)
    return ruta


# =============================================================================
# Panel y variable objetivo
# =============================================================================
def indice_periodo(periodo):
    """Convierte '2019_T3' en un entero consecutivo (anio * 4 + trimestre - 1)."""
    anio, trimestre = str(periodo).split("_T")
    return int(anio) * 4 + int(trimestre) - 1


def cargar_panel(ruta, excluir_2016_t1=True):
    """Carga el panel y construye la variable objetivo con horizonte completo.

    Y(i,t) = máx{A(i,t+1), ..., A(i,t+4)} solo si los cuatro trimestres futuros están
    observados; en otro caso queda vacía (NaN) y la observación no es modelable.
    """
    panel = pd.read_csv(ruta)
    panel = panel.sort_values(["id_celda", "anio", "trimestre"]).reset_index(drop=True)
    grupos = panel.groupby("id_celda")["y_alerta"]
    futuros = [f"atd_futuro_{h}t" for h in range(1, HORIZONTE + 1)]
    for h, columna in enumerate(futuros, start=1):
        panel[columna] = grupos.shift(-h)
    completo = panel[futuros].notna().all(axis=1)
    panel[OBJETIVO] = panel[futuros].max(axis=1).where(completo)
    panel["indice_periodo"] = panel["periodo"].map(indice_periodo)
    if excluir_2016_t1:
        panel = panel.loc[panel["periodo"].ne("2016_T1")].copy()
    return panel, futuros


def verificar_huecos(particion=PARTICION, horizonte=HORIZONTE):
    """Comprueba que entre bloques consecutivos haya al menos horizonte - 1 periodos libres."""
    bloques = sorted(particion.items(), key=lambda kv: indice_periodo(kv[1][0]))
    for (n1, (_, fin)), (n2, (inicio, _)) in zip(bloques, bloques[1:]):
        hueco = indice_periodo(inicio) - indice_periodo(fin) - 1
        if hueco < horizonte - 1:
            raise ValueError(f"Hueco insuficiente entre {n1} y {n2}: {hueco} < {horizonte - 1}")
    return True


def lista_predictores(panel, excluir_extra=()):
    excluir = set(COLUMNAS_AUXILIARES) | set(EXCLUIR_PREDICTORES) | set(excluir_extra) | {"indice_periodo"}
    return [c for c in panel.columns
            if c not in excluir and pd.api.types.is_numeric_dtype(panel[c])]


def preparar_divisiones(panel, particion=PARTICION, excluir_extra=()):
    """Divide las observaciones modelables en bloques de periodos de origen con huecos."""
    verificar_huecos(particion)
    predictores = lista_predictores(panel, excluir_extra)
    modelable = panel.loc[panel[OBJETIVO].notna()]
    divisiones = {}
    for nombre, (inicio, fin) in particion.items():
        a, b = indice_periodo(inicio), indice_periodo(fin)
        tabla = modelable.loc[modelable["indice_periodo"].between(a, b)].copy()
        if tabla.empty:
            raise ValueError(f"La división {nombre} no tiene filas.")
        if tabla[OBJETIVO].nunique() != 2:
            raise ValueError(f"La división {nombre} no contiene las dos clases del objetivo.")
        divisiones[nombre] = tabla
    return predictores, OBJETIVO, divisiones


def resumen_divisiones(divisiones, objetivo=OBJETIVO):
    filas = []
    for nombre, tabla in divisiones.items():
        filas.append({
            "división": nombre,
            "periodo_inicial": tabla["periodo"].min(),
            "periodo_final": tabla["periodo"].max(),
            "periodos": tabla["periodo"].nunique(),
            "observaciones": len(tabla),
            "positivos": int(tabla[objetivo].sum()),
            "prevalencia": tabla[objetivo].mean(),
        })
    return pd.DataFrame(filas)


# =============================================================================
# Línea base de persistencia y regla de umbral
# =============================================================================
def mascara_sin_atd_reciente(tabla):
    """Celdas sin ATD en los cuatro trimestres previos al origen (t-4 a t-1)."""
    return tabla[COLUMNA_HISTORIA_RECIENTE].eq(0).to_numpy()


def persistencia(tabla):
    """Línea base sin entrenamiento.

    - Puntaje (para ROC-AUC y PR-AUC): primero las celdas con ATD reciente, ordenadas por su
      frecuencia histórica de alertas.
    - Regla binaria: clase positiva si hubo al menos una ATD en los cuatro trimestres previos.
    """
    reciente = tabla[COLUMNA_HISTORIA_RECIENTE].fillna(0).to_numpy()
    historica = tabla["prop_hist"].fillna(0).to_numpy()
    puntaje = reciente * 100 + historica
    regla = (reciente > 0).astype(int)
    return puntaje, regla


def umbral_por_precision(y_real, probabilidad, precision_minima):
    """Umbral con mayor recall entre los que mantienen precisión >= precision_minima."""
    precision, recall, umbrales = precision_recall_curve(y_real, probabilidad)
    precision, recall = precision[:-1], recall[:-1]  # alinean con 'umbrales'
    validos = precision >= precision_minima
    if not validos.any():
        return 0.5, False
    mejor = np.flatnonzero(validos)[np.argmax(recall[validos])]
    return float(umbrales[mejor]), True


# =============================================================================
# Métricas
# =============================================================================
def metricas_desde_probabilidades(y_real, probabilidad, umbral, sin_atd_reciente=None,
                                  etiqueta="", y_pred=None):
    y_real = np.asarray(y_real).astype(int)
    probabilidad = np.asarray(probabilidad, dtype=float)
    if y_pred is None:
        y_pred = (probabilidad >= umbral).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_real, y_pred, labels=[0, 1]).ravel()
    fila = {
        "conjunto": etiqueta,
        "roc_auc": roc_auc_score(y_real, probabilidad),
        "pr_auc": average_precision_score(y_real, probabilidad),
        "f1_score": f1_score(y_real, y_pred, zero_division=0),
        "precision": precision_score(y_real, y_pred, zero_division=0),
        "recall": recall_score(y_real, y_pred, zero_division=0),
        "especificidad": tn / (tn + fp) if tn + fp else np.nan,
        "accuracy": accuracy_score(y_real, y_pred),
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        "umbral": umbral,
    }
    if sin_atd_reciente is not None:
        m = np.asarray(sin_atd_reciente, dtype=bool)
        yn, pn, ypn = y_real[m], probabilidad[m], y_pred[m]
        fila.update({
            "n_sin_atd_reciente": int(m.sum()),
            "prevalencia_sin_atd_reciente": yn.mean() if m.any() else np.nan,
            "roc_auc_sin_atd_reciente": roc_auc_score(yn, pn) if len(np.unique(yn)) == 2 else np.nan,
            "recall_sin_atd_reciente": recall_score(yn, ypn, zero_division=0) if m.any() else np.nan,
            "precision_sin_atd_reciente": precision_score(yn, ypn, zero_division=0) if m.any() else np.nan,
        })
    return fila


def evaluar(modelo, tabla, predictores, objetivo, umbral, etiqueta):
    """Evalúa un modelo entrenado sobre una tabla y devuelve métricas y predicciones."""
    probabilidad = modelo.predict_proba(tabla[predictores])[:, 1]
    fila = metricas_desde_probabilidades(tabla[objetivo], probabilidad, umbral,
                                         mascara_sin_atd_reciente(tabla), etiqueta)
    predicciones = tabla[["id_celda", "periodo", objetivo]].copy()
    predicciones["probabilidad_atd_proximos_4t"] = probabilidad
    predicciones["prediccion_binaria"] = (probabilidad >= umbral).astype(int)
    return pd.DataFrame([fila]), predicciones, probabilidad


def evaluar_persistencia(tabla, objetivo=OBJETIVO, etiqueta=""):
    puntaje, regla = persistencia(tabla)
    fila = metricas_desde_probabilidades(tabla[objetivo], puntaje, np.nan,
                                         mascara_sin_atd_reciente(tabla), etiqueta, y_pred=regla)
    return pd.DataFrame([fila])


def evaluar_dos_umbrales(modelo, tabla, predictores, objetivo, precision_minima,
                         umbral_referencia=0.5, etiqueta="validacion"):
    """Métricas con el umbral de referencia (0,5) y con la regla de precisión mínima.

    El umbral de la regla se calcula sobre la misma tabla, por lo que esta función solo
    debe usarse con el conjunto de validación.
    """
    probabilidad = modelo.predict_proba(tabla[predictores])[:, 1]
    y = tabla[objetivo].astype(int).to_numpy()
    nuevas = mascara_sin_atd_reciente(tabla)
    umbral_regla, cumple = umbral_por_precision(y, probabilidad, precision_minima)
    filas = [
        {**metricas_desde_probabilidades(y, probabilidad, umbral_referencia, nuevas, etiqueta),
         "regla_umbral": f"referencia {umbral_referencia:.2f}"},
        {**metricas_desde_probabilidades(y, probabilidad, umbral_regla, nuevas, etiqueta),
         "regla_umbral": "precisión ≥ persistencia" + ("" if cumple else " (no alcanzable)")},
    ]
    return pd.DataFrame(filas), umbral_regla, probabilidad


# =============================================================================
# Selección (solo validación)
# =============================================================================
def aplicar_criterio(candidatos, referencia, tolerancia=TOLERANCIA_EMPATE, orden=None):
    """Criterio de selección de dos pasos sobre métricas de validación.

    candidatos: DataFrame con columnas 'nombre', 'roc_auc', 'pr_auc', 'recall_sin_atd_reciente'
                (recall calculado con el umbral de la regla de precisión).
    referencia: dict o Serie con 'roc_auc' y 'pr_auc' de la persistencia en validación.
    Paso 1: se conservan los candidatos que superan a la persistencia en ROC-AUC y PR-AUC.
    Paso 2: se elige el de mayor recall en celdas sin ATD reciente; ante empate práctico
            (diferencia < tolerancia) se prefiere el más simple según 'orden'.
    """
    tabla = candidatos.copy()
    tabla["supera_persistencia"] = (tabla["roc_auc"] > referencia["roc_auc"]) & (
        tabla["pr_auc"] > referencia["pr_auc"])
    aptos = tabla.loc[tabla["supera_persistencia"]]
    if aptos.empty:
        raise ValueError("Ningún candidato supera a la línea base de persistencia en validación.")
    mejor = aptos["recall_sin_atd_reciente"].max()
    empatados = aptos.loc[aptos["recall_sin_atd_reciente"] >= mejor - tolerancia].copy()
    if orden:
        rango = {n: i for i, n in enumerate(orden)}
        empatados["_orden"] = empatados["nombre"].map(lambda n: rango.get(n, len(rango)))
        elegido = empatados.sort_values(["_orden", "recall_sin_atd_reciente"],
                                        ascending=[True, False]).iloc[0]["nombre"]
    else:
        elegido = empatados.sort_values("recall_sin_atd_reciente", ascending=False).iloc[0]["nombre"]
    tabla["en_empate_practico"] = tabla["nombre"].isin(empatados["nombre"])
    tabla["seleccionado"] = tabla["nombre"].eq(elegido)
    return elegido, tabla


# =============================================================================
# Importancia por permutación
# =============================================================================
def asignar_contexto(variable):
    """Agrupa cada predictor en un contexto temático."""
    if variable in {"fila", "columna", "x_centro", "y_centro"}:
        return "Ubicación"
    if variable in {"trimestre"}:
        return "Estacionalidad"
    if variable in {"presencia_t1", "valor_t1", "freq_hist", "prop_hist", "recencia", "recencia_t",
                    "persistencia", "freq_ult_2", "freq_ult_4", "sin_alerta_previa",
                    "historia_2t_disponible", "historia_4t_disponible"}:
        return "Historial de ATD"
    if "via" in variable or "centro_pob" in variable:
        return "Accesibilidad y centros poblados"
    if "drenaje" in variable:
        return "Drenajes"
    if "runap" in variable or "resguardo" in variable:
        return "Áreas protegidas y resguardos"
    if variable.startswith("elev_"):
        return "Topografía"
    if "fuego" in variable or "frp" in variable:
        return "Fuegos"
    if variable.startswith("precip_") or variable.startswith("temp_"):
        return "Clima"
    if "bosque" in variable or "sininfo" in variable:
        return "Cobertura boscosa"
    return "Otros"


def muestra_estratificada(tabla, objetivo, max_filas, semilla=42):
    """Reduce el costo de la permutación manteniendo la proporción de ambas clases."""
    if len(tabla) <= max_filas:
        return tabla.copy()
    partes = []
    for _, grupo in tabla.groupby(objetivo):
        n = max(1, round(max_filas * len(grupo) / len(tabla)))
        partes.append(grupo.sample(n=min(n, len(grupo)), random_state=semilla))
    return pd.concat(partes, ignore_index=True)


def importancia_individual(modelo, muestra, predictores, objetivo, repeticiones=3, semilla=42):
    resultado = permutation_importance(
        modelo, muestra[predictores], muestra[objetivo].astype(int),
        scoring="roc_auc", n_repeats=repeticiones, random_state=semilla, n_jobs=1,
    )
    tabla = pd.DataFrame({
        "variable": predictores,
        "importancia_permutacion": resultado.importances_mean,
        "desviacion_permutacion": resultado.importances_std,
    })
    tabla["contexto"] = tabla["variable"].map(asignar_contexto)
    return tabla.sort_values("importancia_permutacion", ascending=False).reset_index(drop=True)


def importancia_agrupada(modelo, muestra, predictores, objetivo, repeticiones=3, semilla=42):
    """Permuta simultáneamente todas las variables de cada contexto (misma permutación de filas).

    Evita subestimar el aporte de variables correlacionadas, que no se obtiene sumando sus
    importancias individuales.
    """
    rng = np.random.default_rng(semilla)
    X = muestra[predictores].reset_index(drop=True)
    y = muestra[objetivo].astype(int).to_numpy()
    base = roc_auc_score(y, modelo.predict_proba(X)[:, 1])
    contextos = pd.Series(predictores).map(asignar_contexto)
    filas = []
    for contexto in contextos.unique():
        columnas = [p for p, c in zip(predictores, contextos) if c == contexto]
        caidas = []
        for _ in range(repeticiones):
            orden = rng.permutation(len(X))
            Xp = X.copy()
            Xp[columnas] = X[columnas].to_numpy()[orden]
            caidas.append(base - roc_auc_score(y, modelo.predict_proba(Xp)[:, 1]))
        filas.append({"contexto": contexto, "n_variables": len(columnas),
                      "importancia_agrupada": float(np.mean(caidas)),
                      "desviacion": float(np.std(caidas))})
    return (pd.DataFrame(filas).sort_values("importancia_agrupada", ascending=False)
            .reset_index(drop=True))


def calcular_importancias(modelo, tabla, predictores, objetivo, repeticiones=3,
                          max_filas=12000, semilla=42):
    """Importancia individual y agrupada por contexto, sobre una muestra de validación."""
    muestra = muestra_estratificada(tabla, objetivo, max_filas, semilla)
    individual = importancia_individual(modelo, muestra, predictores, objetivo, repeticiones, semilla)
    estimador = modelo.named_steps.get("modelo", modelo) if hasattr(modelo, "named_steps") else modelo
    if hasattr(estimador, "coef_"):
        coef = pd.Series(estimador.coef_.ravel(), index=predictores)
        individual["coeficiente_estandarizado"] = individual["variable"].map(coef)
        individual["odds_ratio"] = np.exp(individual["coeficiente_estandarizado"])
    agrupada = importancia_agrupada(modelo, muestra, predictores, objetivo, repeticiones, semilla)
    return individual, agrupada, len(muestra)


# =============================================================================
# Gráficos
# =============================================================================
def graficar_resultados(y_real, probabilidad, y_pred, titulo):
    fig, ejes = plt.subplots(1, 3, figsize=(17, 5))
    ConfusionMatrixDisplay.from_predictions(y_real, y_pred, ax=ejes[0], colorbar=False)
    ejes[0].set_title(f"Matriz de confusión — {titulo}")
    RocCurveDisplay.from_predictions(y_real, probabilidad, ax=ejes[1])
    ejes[1].set_title(f"Curva ROC — {titulo}")
    PrecisionRecallDisplay.from_predictions(y_real, probabilidad, ax=ejes[2])
    ejes[2].set_title(f"Curva precisión-recall — {titulo}")
    fig.tight_layout()
    return fig


def graficar_importancias(individual, agrupada, titulo, top_n=20):
    top = individual.nlargest(top_n, "importancia_permutacion").sort_values("importancia_permutacion")
    fig_variables, eje = plt.subplots(figsize=(10, max(5, top_n * 0.35)))
    eje.barh(top["variable"], top["importancia_permutacion"],
             xerr=top["desviacion_permutacion"], color="#167a3f", alpha=0.85)
    eje.axvline(0, color="black", linewidth=0.8)
    eje.set_xlabel("Disminución del ROC-AUC al permutar la variable")
    eje.set_title(f"Importancia por variable — {titulo}")
    fig_variables.tight_layout()

    datos = agrupada.sort_values("importancia_agrupada")
    fig_contextos, eje = plt.subplots(figsize=(10, max(4, len(datos) * 0.5)))
    eje.barh(datos["contexto"], datos["importancia_agrupada"], xerr=datos["desviacion"],
             color="#005a32")
    eje.axvline(0, color="black", linewidth=0.8)
    eje.set_xlabel("Disminución del ROC-AUC al permutar el contexto completo")
    eje.set_title(f"Importancia agrupada por contexto — {titulo}")
    fig_contextos.tight_layout()
    return fig_variables, fig_contextos


def graficar_comparacion(tabla, columna_nombre, metricas, titulo, colores=None):
    """Barras agrupadas de métricas por configuración o modelo."""
    nombres = list(tabla[columna_nombre])
    posiciones = np.arange(len(metricas))
    ancho = 0.8 / max(1, len(nombres))
    fig, eje = plt.subplots(figsize=(max(9, len(metricas) * 1.6), 5))
    for i, nombre in enumerate(nombres):
        valores = tabla.loc[tabla[columna_nombre].eq(nombre), list(metricas)].iloc[0].to_numpy(float)
        barras = eje.bar(posiciones + (i - (len(nombres) - 1) / 2) * ancho, valores,
                         width=ancho * 0.95, label=nombre,
                         color=(colores or {}).get(nombre), zorder=2)
        eje.bar_label(barras, fmt="%.2f", fontsize=7, padding=2)
    eje.set_xticks(posiciones, list(metricas.values()), rotation=20)
    eje.set_ylim(0, 1.08)
    eje.grid(axis="y", alpha=0.25, zorder=0)
    eje.legend(frameon=False, ncol=min(4, len(nombres)), loc="upper center",
               bbox_to_anchor=(0.5, 1.12))
    eje.set_title(titulo, pad=30)
    for lado in ("top", "right"):
        eje.spines[lado].set_visible(False)
    fig.tight_layout()
    return fig


# =============================================================================
# Trazabilidad
# =============================================================================
def hash_archivo(ruta, bloque=1 << 20):
    h = hashlib.sha256()
    with open(ruta, "rb") as f:
        for parte in iter(lambda: f.read(bloque), b""):
            h.update(parte)
    return h.hexdigest()


def a_json(valor):
    """Convierte tipos de numpy/pandas a tipos serializables."""
    if isinstance(valor, dict):
        return {str(k): a_json(v) for k, v in valor.items()}
    if isinstance(valor, (list, tuple)):
        return [a_json(v) for v in valor]
    if isinstance(valor, (np.integer,)):
        return int(valor)
    if isinstance(valor, (np.floating,)):
        return None if np.isnan(valor) else float(valor)
    if isinstance(valor, float) and np.isnan(valor):
        return None
    return valor


def guardar_json(datos, ruta):
    datos = {"generado": datetime.now().isoformat(timespec="seconds"), **a_json(datos)}
    Path(ruta).write_text(json.dumps(datos, ensure_ascii=False, indent=2), encoding="utf-8")
    return ruta


def leer_json(ruta):
    return json.loads(Path(ruta).read_text(encoding="utf-8"))
