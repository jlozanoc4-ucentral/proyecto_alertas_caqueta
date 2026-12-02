# Alertas tempranas de deforestación en Caquetá

Trabajo de grado que estima, para cada celda de 2,5 × 2,5 km del departamento de Caquetá (Colombia), la probabilidad de que se registre **al menos una alerta temprana de deforestación (ATD) en los cuatro trimestres siguientes** a un periodo de origen. Se comparan cinco enfoques: una línea base de **persistencia**, **regresión logística**, **red neuronal (MLP)**, **XGBoost** y **Random Forest**. El repositorio incluye además un aplicativo web en Dash para visualizar las predicciones.

**Autores:** Amalia Garavito y Juan Lozano. Universidad Central.

---

## Contenido

- [Resumen del enfoque](#resumen-del-enfoque)
- [Resultados](#resultados)
- [Estructura del repositorio](#estructura-del-repositorio)
- [Flujo de notebooks](#flujo-de-notebooks)
- [Requisitos](#requisitos)
- [Cómo reproducir](#cómo-reproducir)
- [Aplicativo de visualización](#aplicativo-de-visualización)
- [Datos y fuentes](#datos-y-fuentes)

---

## Resumen del enfoque

| Elemento | Definición |
|---|---|
| Unidad de análisis | Celda de 2,5 km × 2,5 km (grilla maestra de 225 × 164 = 36.900 celdas, EPSG:32618) |
| Celdas modeladas | 14.947 |
| Periodicidad | Trimestral, 2016_T1 a 2023_T4 (32 trimestres de ATD) |
| Variable objetivo | `objetivo_atd_proximos_4t`: 1 si la celda registra al menos una ATD entre `t+1` y `t+4`. Solo se calcula cuando los cuatro trimestres futuros están observados |
| Partición temporal | Entrenamiento 2016_T2–2019_T2 · Validación 2020_T2–2021_T1 · Prueba 2022_T1–2022_T4, con huecos de tres trimestres entre bloques para evitar que los horizontes se superpongan |
| Predictores | 60 variables: historia de ATD, vías, centros poblados, drenajes, RUNAP, resguardos, elevación, fuegos VIIRS, precipitación CHIRPS, temperatura ERA5-Land y cobertura bosque/no bosque |
| Criterio de selección | (1) superar a la persistencia en ROC-AUC y PR-AUC en validación; (2) mayor recall en celdas sin ATD reciente con un umbral cuya precisión sea al menos la de la persistencia. Empates menores a 0,01 se resuelven a favor del modelo más simple |

El modelamiento tiene dos versiones. La **versión 1** (notebooks `22`–`25` sin sufijo, resultados en `modelos/`) se conserva como antecedente. La **versión 2** (sufijo `_v2`, resultados en `modelos/v2/`) es el protocolo definitivo: corrige el cálculo de la variable objetivo, introduce la partición con huecos, añade PR-AUC, la línea base de persistencia y la importancia por permutación agrupada por contexto.

## Resultados

Métricas en el conjunto de **prueba (2022_T1–2022_T4)**, con el umbral fijado en validación (`modelos/v2/26_seleccion_modelo_final/metricas_prueba.csv`):

| Modelo | ROC-AUC | PR-AUC | F1 | Precisión | Recall | Recall sin ATD reciente |
|---|---|---|---|---|---|---|
| Persistencia (línea base) | 0,886 | 0,759 | 0,671 | 0,773 | 0,593 | 0,000 |
| Regresión logística | 0,900 | 0,772 | 0,710 | 0,716 | 0,703 | 0,398 |
| Red neuronal | 0,879 | 0,750 | 0,702 | 0,675 | 0,730 | 0,549 |
| **XGBoost (modelo final)** | 0,881 | 0,748 | 0,680 | 0,679 | 0,682 | 0,448 |
| Random Forest | 0,899 | 0,764 | 0,701 | 0,691 | 0,711 | 0,457 |

El modelo final se eligió **solo con validación**: XGBoost, configuración "Conservador" (`n_estimators=800`, `max_depth=3`, `learning_rate=0.05`, `subsample=0.8`, `colsample_bytree=0.8`, `min_child_weight=10`), umbral 0,498. Para la predicción operativa se reentrena con 2016_T2–2022_T4 y se predice desde el origen 2023_T4 el periodo 2024_T1–2024_T4. La ficha completa está en `modelos/v2/modelo_final/version.json`.

## Estructura del repositorio

```
proyecto_alertas_caqueta/
├── notebbooks/                  # Notebooks numerados 00–27 y módulos de funciones
│   ├── funciones_modelamiento_atd.py       # funciones comunes, versión 1
│   └── funciones_modelamiento_atd_v2.py    # funciones comunes, versión 2 (protocolo definitivo)
│
├── originales/                  # TIF trimestrales de ATD recortados a Caquetá (2016–2023)
├── alineados/                   # ATD estandarizadas a la grilla de 2,5 km (salida del notebook 00)
├── grilla_maestra/              # Grilla maestra (shp, gpkg) y tabla de identificadores de celda
├── grilla_ATD/                  # Grilla con las ATD de todos los periodos (notebook 02)
├── variables_derivadas_ATD/     # Variables temporales de ATD por periodo (notebook 03)
│
├── LIM_CAQUETA/                 # Límite departamental
├── vias/  centro_poblado/  drenajes/  runap/  resguardos/  Frontera_Agricola/  DEM/  pendiente/
│                                # Capas fuente (vectoriales y ráster)
├── fuegos/originales/           # Lugar esperado del archivo NASA FIRMS VIIRS
├── clima/                       # CHIRPS (precipitación) y ERA5-Land (temperatura): crudo y procesado
│
├── variables_BNB/  variables_vias/  variables_centros_poblados/  variables_drenajes/
├── variables_runap/  variables_coca/  variables_resguardos/  variables_frontera_agricola/
├── variables_dem/  variables_fuegos/
│                                # Variables por celda derivadas de cada fuente (notebooks 04–17)
│
├── dataset_maestro/             # Dataset espacial consolidado, una fila por celda (notebooks 11 y 14)
├── dataset_modelamiento/        # Panel celda × trimestre usado para modelar (notebooks 18A y 21)
├── estadisticas/                # Metadatos de entrada
│
├── modelos/                     # Resultados de la versión 1
│   └── v2/                      # Resultados de la versión 2: comparaciones, selección y modelo final
│       ├── 22_*  23_*  24_*  25_*        # modelos base por algoritmo
│       ├── 22A_* 23A_* 24A_* 25A_*       # comparación de configuraciones en validación
│       ├── 26_seleccion_modelo_final/    # selección y evaluación en prueba
│       ├── 27_matrices_confusion/
│       └── modelo_final/                 # predicciones de prueba y operativas, versión del modelo
│
└── app_visualizacion/           # Aplicativo Dash (independiente del resto del proyecto)
```

## Flujo de notebooks

Los notebooks se ejecutan en orden numérico. Cada uno lee las salidas de los anteriores desde la raíz del proyecto.

| # | Notebook | Qué hace |
|---|---|---|
| 00 | Estandarización ATD | Lleva los TIF de `originales/` a la malla de 2,5 km (225 × 164, EPSG:32618) y los guarda en `alineados/` |
| 01 | Grilla maestra | Construye la grilla de 36.900 celdas |
| 02 | ATD a la grilla | Une cada trimestre de ATD como columna de la grilla |
| 03 | Variables ATD | Variables históricas por periodo sin fuga temporal (frecuencia, recencia, persistencia, etc.) |
| 04 | Bosque/No Bosque | Porcentaje de bosque, no bosque y sin información por celda y año (2012–2024) |
| 05–10 | Capas espaciales | Vías, centros poblados, drenajes dobles, RUNAP, coca 2022 y resguardos indígenas: distancias, áreas, porcentajes y presencia |
| 11 | Dataset maestro | Integra las variables espaciales, una fila por celda |
| 12–14 | Frontera agrícola y DEM | Variables de frontera agrícola y elevación; actualización del dataset maestro |
| 15, 15B, 15C | Fuegos VIIRS | Diagnóstico del archivo NASA FIRMS, panel trimestral y antecedentes temporales |
| 16A–16C | CHIRPS v3 | Descarga mensual 2015–2025, precipitación por celda y trimestre, antecedentes |
| 17A–17C | ERA5-Land | Diagnóstico del NetCDF, temperatura por celda y trimestre, antecedentes |
| 18A | Panel base | Construcción del panel celda × trimestre |
| 19 | Estructura de datos | Resumen de la base de modelamiento |
| 20 | Mapas | Mapas de las variables espaciales |
| 21 | Base final | Reconstruye, valida y exporta `dataset_modelamiento/dataset_modelamiento_Caqueta_panel_consolidado.csv` |
| 22 / 22A | Regresión logística | Modelo base y comparación de configuraciones |
| 23 / 23A | Red neuronal | `MLPClassifier` de scikit-learn, modelo base y comparación de arquitecturas |
| 24 / 24A | XGBoost | Modelo base y comparación de hiperparámetros |
| 25 / 25A | Random Forest | Modelo base y comparación de hiperparámetros |
| 26 | Selección final | Aplica el criterio de selección, evalúa en prueba y genera la predicción operativa |
| 27 | Matrices de confusión | Matrices de confusión en prueba de los cuatro algoritmos |

Para los notebooks 22 a 27, use las versiones con sufijo `_v2`, que corresponden al protocolo definitivo.

## Requisitos

- Python 3.10 o superior (el proyecto se ejecutó con Python 3.10 en Google Colab y con Python 3.14 en local).
- Jupyter (Notebook, Lab o VS Code).

Bibliotecas principales:

```
pandas
numpy
geopandas
shapely
fiona
pyogrio
pyproj
rasterio
xarray
netCDF4
scikit-learn
xgboost
matplotlib
openpyxl
requests
```

Instalación sugerida:

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate

pip install pandas numpy geopandas shapely fiona pyogrio pyproj rasterio xarray netCDF4 scikit-learn xgboost matplotlib openpyxl requests jupyter
```

En Windows, `geopandas` y `rasterio` suelen instalarse con menos problemas desde conda-forge:

```bash
conda create -n atd -c conda-forge python=3.11 geopandas rasterio xarray netcdf4 scikit-learn xgboost matplotlib openpyxl requests jupyter
```

## Cómo reproducir

### Solo el modelamiento (recomendado)

Si cuenta con el panel consolidado `dataset_modelamiento/dataset_modelamiento_Caqueta_panel_consolidado.csv`, puede reproducir los modelos sin rehacer el procesamiento geográfico:

1. Clone el repositorio y cree el entorno descrito en [Requisitos](#requisitos).
2. Coloque el panel consolidado en `dataset_modelamiento/` (ver [Datos y fuentes](#datos-y-fuentes)). Su huella SHA-256 esperada es
   `bed0dd328666e1642c189a847f0566c03aad641028a2ba4ec0e89dab332f2666`.
3. Abra Jupyter desde la raíz del proyecto o desde `notebbooks/`. Los notebooks de modelamiento localizan la raíz automáticamente buscando las carpetas `dataset_modelamiento/` y `notebbooks/`.
4. Ejecute en orden:
   `22_..._v2` → `22A_..._v2` → `23_..._v2` → `23A_..._v2` → `24_..._v2` → `24A_..._v2` → `25_..._v2` → `25A_..._v2` → `26_Seleccion_Modelo_Final_ATD_4T_v2` → `27_matrices_confusion`.
5. Los resultados se escriben en `modelos/v2/`.

### Desde las fuentes originales

1. Descargue las capas fuente indicadas en [Datos y fuentes](#datos-y-fuentes) y ubíquelas en sus carpetas.
2. Ejecute los notebooks del `00` al `21` en orden y luego el modelamiento como en la sección anterior.

> **Nota sobre rutas.** Los notebooks `04` a `19` se ejecutaron en Google Colab y montan Google Drive con la ruta `/content/drive/MyDrive/proyecto_alertas_caqueta_1`. Para ejecutarlos en local, reemplace la celda de montaje por la ruta de la raíz del proyecto en su equipo (por ejemplo, `base = Path("..")` si abre el notebook desde `notebbooks/`). Los notebooks `00`–`03` y `20` en adelante usan rutas relativas.

## Aplicativo de visualización

`app_visualizacion/` contiene un aplicativo Dash autónomo que muestra las predicciones precalculadas del modelo final (no entrena ni ejecuta XGBoost). Incluye mapa por periodo, ficha de cada celda, filtros por municipio, descarga en CSV y una página "Acerca del modelo".

Ejecución local:

```bash
cd app_visualizacion
pip install -r requirements.txt
python app.py
```

Luego abra <http://127.0.0.1:8051>. En Windows puede omitir `gunicorn` al instalar. El mapa base (CARTO/OpenStreetMap) requiere conexión a internet.

Las instrucciones de publicación en Azure App Service están en `app_visualizacion/INSTRUCCIONES_AZURE.txt`, y `app_visualizacion/datos/manifiesto.json` registra el origen y la huella de cada archivo que usa el aplicativo.

## Datos y fuentes

| Insumo | Fuente | Carpeta |
|---|---|---|
| Alertas tempranas de deforestación (ATD), trimestrales 2016–2023 | IDEAM | `originales/` |
| Bosque/No Bosque 2012–2024 | IDEAM | (no incluido, ver abajo) |
| Límite departamental, vías, centros poblados, drenajes dobles | Cartografía oficial de Colombia (IGAC) | `LIM_CAQUETA/`, `vias/`, `centro_poblado/`, `drenajes/` |
| Áreas protegidas | RUNAP, Parques Nacionales Naturales | `runap/` |
| Resguardos indígenas | Agencia Nacional de Tierras | `resguardos/` |
| Frontera agrícola (junio 2025) | UPRA | `Frontera_Agricola/` |
| Cultivos de coca 2022 (grilla de 1 km) | SIMCI / UNODC | (no incluido, ver abajo) |
| Modelo digital de elevación | DEM de Colombia | `DEM/` |
| Focos de calor VIIRS S-NPP C2, 2015–2025 | NASA FIRMS | `fuegos/originales/` |
| Precipitación mensual CHIRPS v3, 2015–2025 | Climate Hazards Center, UCSB | `clima/` |
| Temperatura mensual ERA5-Land | Copernicus Climate Data Store | `clima/ERA5Land_mensual/` |

### Archivos que no están en el repositorio

GitHub no admite archivos de más de 100 MB, por lo que estos archivos se excluyen con `.gitignore` y deben obtenerse aparte:

| Archivo | Tamaño | Cómo obtenerlo |
|---|---|---|
| `DEM/DEMCOL.tif` | 1,9 GB | Descargar el DEM de Colombia de la fuente original |
| `dataset_modelamiento/dataset_modelamiento_Caqueta_panel_consolidado.csv` | 270 MB | Ejecutar el notebook 21, o solicitarlo a los autores |
| `dataset_modelamiento/dataset_modelamiento_Caqueta_panel_consolidado.xlsx` | 196 MB | Copia en Excel del panel anterior |
| `clima/ERA5Land_procesado/ERA5Land_temperatura_mensual_celdas_2015_2025.csv` | 219 MB | Ejecutar el notebook 17B |
| `clima/CHIRPS_procesado/CHIRPS_precipitacion_mensual_celdas_2015_2025.csv` | 165 MB | Ejecutar el notebook 16B |
| `clima/CHIRPS_procesado/CHIRPS_antecedentes_temporales_2016_2025.csv` | 109 MB | Ejecutar el notebook 16C |

Tampoco están en la carpeta los insumos crudos siguientes, que deben descargarse de su fuente para rehacer el procesamiento desde cero: rásteres Bosque/No Bosque del IDEAM, `coca/Grilla_1k_coca_2022_R.kmz`, el CSV de NASA FIRMS (`fuegos/originales/fire_archive_SV-C2_793077.csv`), los GeoTIFF mensuales de CHIRPS (el notebook 16A los descarga) y los archivos `.shp` de `vias/`, `centro_poblado/`, `drenajes/`, `runap/` y `Frontera_Agricola/`.

Las salidas intermedias ya procesadas (`variables_*`, `dataset_maestro/`, `clima/*_procesado/` y `modelos/`) sí se incluyen, de modo que el modelamiento puede reproducirse con solo añadir el panel consolidado.

## Licencia y uso de datos

Los datos de terceros conservan las condiciones de uso de sus fuentes originales. Las predicciones de este trabajo son un ejercicio académico y no sustituyen los reportes oficiales de alertas de deforestación.
