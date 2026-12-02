"""Funciones comunes para los notebooks 22 a 25 de modelamiento ATD."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (ConfusionMatrixDisplay, RocCurveDisplay, accuracy_score,
                             confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.inspection import permutation_importance


def raiz_proyecto(inicio=None):
    inicio = (inicio or Path.cwd()).resolve()
    for ruta in [inicio, *inicio.parents]:
        if (ruta / "dataset_modelamiento").is_dir() and (ruta / "notebbooks").is_dir():
            return ruta
    raise FileNotFoundError("No se encontró la raíz de proyecto_alertas_caqueta.")


def cargar_panel(ruta, excluir_2016_t1=True):
    panel = pd.read_csv(ruta)
    panel = panel.sort_values(["id_celda", "anio", "trimestre"]).reset_index(drop=True)
    for horizonte in range(1, 5):
        panel[f"atd_futuro_{horizonte}t"] = panel.groupby("id_celda")["y_alerta"].shift(-horizonte)
    futuros = [f"atd_futuro_{h}t" for h in range(1, 5)]
    panel["objetivo_atd_proximos_4t"] = panel[futuros].max(axis=1, skipna=True)
    panel.loc[panel[futuros].isna().all(axis=1), "objetivo_atd_proximos_4t"] = np.nan
    if excluir_2016_t1:
        panel = panel.loc[panel["periodo"].ne("2016_T1")].copy()
    return panel, futuros


def preparar_divisiones(panel, columnas_excluidas, anio_train_fin, anio_val, anio_test):
    objetivo = "objetivo_atd_proximos_4t"
    auxiliar = {"id_celda", "periodo", "y_alerta", "valor_objetivo_original", objetivo,
                 "atd_futuro_1t", "atd_futuro_2t", "atd_futuro_3t", "atd_futuro_4t"}
    excluir = auxiliar | set(columnas_excluidas)
    predictores = [c for c in panel.columns if c not in excluir and pd.api.types.is_numeric_dtype(panel[c])]
    modelable = panel.loc[panel[objetivo].notna()].copy()
    divisiones = {
        "entrenamiento": modelable.loc[modelable["anio"] <= anio_train_fin].copy(),
        "validacion": modelable.loc[modelable["anio"] == anio_val].copy(),
        "prueba": modelable.loc[modelable["anio"] == anio_test].copy(),
    }
    for nombre, tabla in divisiones.items():
        if tabla.empty:
            raise ValueError(f"La división {nombre} no tiene filas.")
        if tabla[objetivo].nunique() != 2:
            raise ValueError(f"La división {nombre} no contiene las dos clases del objetivo.")
    return predictores, objetivo, divisiones


def evaluar(modelo, tabla, predictores, objetivo, umbral, nombre):
    y_real = tabla[objetivo].astype(int)
    probabilidad = modelo.predict_proba(tabla[predictores])[:, 1]
    y_pred = (probabilidad >= umbral).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_real, y_pred, labels=[0, 1]).ravel()
    metricas = pd.DataFrame([{
        "division": nombre, "roc_auc": roc_auc_score(y_real, probabilidad),
        "f1_score": f1_score(y_real, y_pred, zero_division=0),
        "precision": precision_score(y_real, y_pred, zero_division=0),
        "recall": recall_score(y_real, y_pred, zero_division=0),
        "especificidad": tn / (tn + fp) if tn + fp else np.nan,
        "accuracy": accuracy_score(y_real, y_pred), "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        "umbral": umbral,
    }])
    predicciones = tabla[["id_celda", "periodo", objetivo]].copy()
    predicciones["probabilidad_atd_proximos_4t"] = probabilidad
    predicciones["prediccion_binaria"] = y_pred
    return metricas, predicciones, y_real, probabilidad, y_pred


def graficar_resultados(y_real, probabilidades, y_pred, titulo):
    fig, ejes = plt.subplots(1, 2, figsize=(12, 5))
    ConfusionMatrixDisplay.from_predictions(y_real, y_pred, ax=ejes[0], colorbar=False)
    ejes[0].set_title(f"Matriz de confusión — {titulo}")
    RocCurveDisplay.from_predictions(y_real, probabilidades, ax=ejes[1])
    ejes[1].set_title(f"Curva ROC — {titulo}")
    plt.tight_layout()
    plt.show()


def asignar_contexto(variable):
    """Agrupa cada predictor en un contexto interpretable para la visualizaci�n."""
    if variable in {"fila", "columna", "x_centro", "y_centro", "area_m2", "area_km2"}:
        return "Ubicaci�n y geometr�a"
    if variable in {"anio", "trimestre"}:
        return "Tiempo"
    if variable in {"presencia_t1", "valor_t1", "freq_hist", "prop_hist", "recencia_t",
                    "persistencia", "freq_ult_2", "freq_ult_4", "sin_alerta_previa",
                    "historia_2t_disponible", "historia_4t_disponible"}:
        return "Historial de ATD"
    if "via" in variable or "centro_pob" in variable:
        return "Accesibilidad y poblaci�n"
    if "drenaje" in variable:
        return "Drenajes"
    if "runap" in variable or "resguardo" in variable:
        return "�reas protegidas y resguardos"
    if variable.startswith("elev_") or variable in {"n_pixeles_dem", "pct_cobertura_dem"}:
        return "Topograf�a"
    if "fuego" in variable or "frp" in variable or "recurrencia_fuego" in variable:
        return "Fuegos"
    if variable.startswith("precip_") or variable.startswith("temp_"):
        return "Clima"
    if "bosque" in variable or "sininfo" in variable:
        return "Cobertura boscosa"
    return "Otros"


def muestra_estratificada(tabla, objetivo, max_filas, semilla=42):
    """Reduce el costo de la permutaci�n manteniendo la proporci�n de ambas clases."""
    if len(tabla) <= max_filas:
        return tabla.copy()
    partes = []
    for _, grupo in tabla.groupby(objetivo):
        n = max(1, round(max_filas * len(grupo) / len(tabla)))
        partes.append(grupo.sample(n=min(n, len(grupo)), random_state=semilla))
    return pd.concat(partes, ignore_index=True)


def calcular_importancias(modelo, tabla, predictores, objetivo, repeticiones=3,
                          max_filas=12000, semilla=42, n_jobs=1):
    """Calcula importancia por permutaci�n con ROC AUC sobre validaci�n.

    Una disminuci�n alta del ROC AUC al permutar una variable indica una mayor
    contribuci�n predictiva. No debe interpretarse como efecto causal.
    """
    muestra = muestra_estratificada(tabla, objetivo, max_filas, semilla)
    resultado = permutation_importance(
        modelo, muestra[predictores], muestra[objetivo].astype(int),
        scoring="roc_auc", n_repeats=repeticiones, random_state=semilla, n_jobs=n_jobs,
    )
    importancia = pd.DataFrame({
        "variable": predictores,
        "importancia_permutacion": resultado.importances_mean,
        "desviacion_permutacion": resultado.importances_std,
    })
    importancia["contexto"] = importancia["variable"].map(asignar_contexto)

    estimador = modelo.named_steps.get("modelo", modelo) if hasattr(modelo, "named_steps") else modelo
    if hasattr(estimador, "coef_"):
        importancia["coeficiente_estandarizado"] = estimador.coef_.ravel()
        importancia["odds_ratio"] = np.exp(importancia["coeficiente_estandarizado"])
    if hasattr(estimador, "feature_importances_"):
        importancia["importancia_interna_modelo"] = estimador.feature_importances_

    importancia = importancia.sort_values("importancia_permutacion", ascending=False).reset_index(drop=True)
    importancia["importancia_positiva"] = importancia["importancia_permutacion"].clip(lower=0)
    contextos = (importancia.groupby("contexto", as_index=False)["importancia_positiva"]
                 .sum().sort_values("importancia_positiva", ascending=False)
                 .rename(columns={"importancia_positiva": "importancia_acumulada"}))
    return importancia, contextos, len(muestra)


def graficar_importancias(importancia, contextos, titulo, top_n=20):
    """Devuelve gr�ficos de importancia por variable y por contexto."""
    top = importancia.nlargest(top_n, "importancia_permutacion").sort_values("importancia_permutacion")
    fig_variables, eje = plt.subplots(figsize=(10, max(5, top_n * 0.35)))
    eje.barh(top["variable"], top["importancia_permutacion"],
             xerr=top["desviacion_permutacion"], color="#167a3f", alpha=0.85)
    eje.axvline(0, color="black", linewidth=0.8)
    eje.set_xlabel("Disminuci�n del ROC AUC al permutar la variable")
    eje.set_title(f"Importancia por variable � {titulo}")
    fig_variables.tight_layout()

    datos_contexto = contextos.sort_values("importancia_acumulada")
    fig_contextos, eje = plt.subplots(figsize=(10, max(4, len(datos_contexto) * 0.5)))
    eje.barh(datos_contexto["contexto"], datos_contexto["importancia_acumulada"], color="#005a32")
    eje.set_xlabel("Importancia acumulada positiva")
    eje.set_title(f"Importancia por contexto � {titulo}")
    fig_contextos.tight_layout()
    return fig_variables, fig_contextos
