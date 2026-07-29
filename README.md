# Predicción de Precios de Bienes Raices en Australia - Regresión Avanzada

## Índice

- [Índice](#índice)
- [Introducción](#introducción)
  - [Métodos Utilizados](#métodos-utilizados)
  - [Tecnologías](#tecnologías)
- [Descarga y Configuración](#descarga-y-configuración)
  - [Requisitos Previos](#requisitos-previos)
  - [Cómo Ejecutar](#cómo-ejecutar)
- [Declaración del Problema](#declaración-del-problema)
  - [Objetivo Comercial](#objetivo-comercial)
  - [Preparación de Datos:](#preparación-de-datos)
  - [Construcción y Evaluación del Modelo](#construcción-y-evaluación-del-modelo)
  - [Conclusiones](#conclusiones)
    - [Notebook: Regresión Avanzada con PyCaret](#notebook-regresión-avanzada-con-pycaret)
    - [Notebook: PyCaret Only](#notebook-pycaret-only)
    - [Variables con Mayor Contribución](#variables-con-mayor-contribución)

## Introducción

Este proyecto aborda un problema de regresión avanzada sobre un dataset de venta de viviendas en el mercado australiano. El objetivo es construir modelos de regresión regularizada (Ridge, Lasso y ElasticNet) que permitan predecir el precio de venta de una propiedad a partir de sus características físicas, de ubicación y de calidad de construcción.

### Métodos Utilizados
* Limpieza de datos e imputación de valores faltantes
* Tratamiento de valores atípicos (outliers)
* Ingeniería de características (feature engineering)
* Análisis exploratorio de datos (univariable, bivariable y multivariable)
* Selección de variables mediante RFE (Recursive Feature Elimination) y VIF (Factor de Inflación de Varianza)
* Regresión Lineal, Ridge, Lasso y ElasticNet en dos flujos:
  * Pipeline avanzado con scikit-learn + GridSearchCV
  * Flujo PyCaret-only con compare_models, create_model y tune_model
* Análisis de residuos

### Tecnologías
* Python
* Pandas / NumPy
* PyCaret
* Scikit-learn
* Statsmodels
* Matplotlib / Seaborn

## Descarga y Configuración
### Requisitos Previos

Este proyecto necesita que Anaconda esté instalado en la computadora.

Para más detalles sobre la instalación, visite: https://docs.anaconda.com/anaconda/install/index.html

Nota: PyCaret requiere Python 3.9, 3.10 u 3.11. Se recomienda crear un entorno de Anaconda específico para este proyecto.

### Cómo Ejecutar

Puede descargar el código fuente clonando este repositorio usando Git:

1. Abra su aplicación Terminal favorita (Unix, Linux o Macos), como Terminal, Comando, Consola, iTerm2, etc.

2. Clone el repositorio

```
git clone <GITHUB_REPO_URL>
```

3. Instale las dependencias necesarias (idealmente en un entorno virtual con Python 3.9-3.11):

```
pip install pandas numpy matplotlib seaborn scikit-learn statsmodels pycaret
```

4. Abra y ejecute el notebook avanzado:

```
jupyter notebook "MFSDv1p2_Regresion Avanzada con PyCaret.ipynb"
```

5. Si desea replicar el flujo exclusivo con PyCaret, ejecute también:

```
jupyter notebook MFSDv1p2_Regresion_PyCaret_Only.ipynb
```

### Uso con Google Colab

También puede ejecutar este proyecto en Google Colab sin instalar Anaconda localmente.

1. Abra Google Colab: https://colab.research.google.com/

2. Suba uno de los notebooks del proyecto:

* `MFSDv1p2_Regresion Avanzada con PyCaret.ipynb`
* `MFSDv1p2_Regresion_PyCaret_Only.ipynb`

3. Ejecute las celdas del notebook en orden.

4. La instalación de dependencias y la preparación del dataset ya están contempladas dentro de los notebooks (incluyendo la creación de `_data` y la descarga/carga de `dataset.csv`), por lo que no es necesario duplicar esos pasos manualmente.


## Declaración del Problema

Una empresa de vivienda con sede en EE. UU. llamada Surprise Housing ha decidido ingresar al mercado australiano. La empresa utiliza el análisis de datos para comprar casas a un precio inferior a sus valores reales y venderlas a un precio más alto. Con este propósito, la empresa ha recopilado un conjunto de datos de venta de casas en Australia y necesita un modelo de regresión regularizada que permita predecir el valor real de las propiedades y decidir si invertir en ellas o no.

### Objetivo Comercial

Modelar el precio de las casas con las variables independientes disponibles, determinar qué variables son más significativas para explicar el precio, y encontrar el valor óptimo de lambda para Ridge y Lasso, de modo que la gerencia pueda entender la dinámica de precios del nuevo mercado y ajustar su estrategia de inversión.


### Preparación de Datos:

1.	Limpieza de Datos y Análisis de Datos Faltantes: se identificó que la mayoría de los valores NaN en columnas categóricas representaban ausencia de una característica (por ejemplo, sin piscina, sin callejón, sin chimenea) y se codificaron como 'None'. Los faltantes numéricos genuinos (LotFrontage, GarageYrBlt, MasVnrArea) se imputaron con mediana por vecindario, año de construcción y cero, respectivamente.
2.	Análisis y Tratamiento de Valores Atípicos: se eliminaron outliers extremos en GrLivArea con precio de venta desproporcionadamente bajo, y se aplicó una transformación logarítmica a SalePrice para reducir su asimetría.
3.	Derivación de Columnas Categóricas: se crearon variables binarias (HasPool, HasGarage, HasFireplace, Has2ndFloor) y variables numéricas derivadas (HouseAge, RemodAge, TotalSF, TotalBath).
4.	Análisis Univariable: distribución de variables numéricas clave y frecuencia de variables categóricas (vecindario, estilo de casa, condición de venta).
5.	Análisis Bivariable: relación de TotalSF, OverallQual, HouseAge y TotalBath contra el precio de venta.
6.	Análisis Multivariable: matriz de correlación entre las variables numéricas más relevantes.


### Construcción y Evaluación del Modelo

1. División de datos de entrenamiento y prueba (70/30).
2. Escalado de Características - StandardScaler.
3. Ingeniería y Selección de Características usando RFE (40 variables) y refinamiento por Factor de Inflación de Varianza (VIF < 10).
4. Flujo 1 - Notebook avanzado: entrenamiento de Ridge, Lasso y ElasticNet en pipeline de scikit-learn con búsqueda de hiperparámetros vía `GridSearchCV`.
5. Flujo 2 - Notebook PyCaret-only: comparación y ajuste con `compare_models`, `create_model`, `tune_model` y `predict_model`.
6. Análisis de Residuos (homocedasticidad, normalidad y estadístico de Durbin-Watson).
7. Evaluación y Valoración del Modelo (R², RMSE, MAE y MAPE sobre prueba).
8. Predicción sobre casos de prueba.
9. Conclusión y análisis final por cada notebook.

### Conclusiones

Los resultados mostraron diferencias importantes entre ambos notebooks, aun usando el mismo objetivo de negocio.

#### Notebook: Regresión Avanzada con PyCaret

En la ejecución más reciente de `MFSDv1p2_Regresion Avanzada con PyCaret.ipynb`:

* **Ridge Regression** fue el mejor modelo general, con **R² = 0.87**, **RMSE = 23,595.99 USD** y **MAPE = 9.87%**.
* **Lasso Regression** obtuvo desempeño muy cercano a Ridge, con **R² = 0.87**, **RMSE = 23,701.31 USD** y **MAPE = 9.85%**.
* **ElasticNet Regression** también fue competitivo, con **R² = 0.87**, **RMSE = 23,700.39 USD** y **MAPE = 9.85%**.
* El diagnóstico de residuos fue consistente (Durbin-Watson = **1.931**, cercano a 2.0).

#### Notebook: PyCaret Only

En la ejecución más reciente de `MFSDv1p2_Regresion_PyCaret_Only.ipynb`:

* **Ridge Regression** fue el modelo más robusto, con **R² = 0.87**, **RMSE = 23,582.72 USD**, **MAE = 16,241.34 USD** y **MAPE = 9.90%**.
* **Lasso Regression** presentó caída importante de desempeño, con **R² ≈ 0.00**, **RMSE = 72,644.92 USD**, **MAE = 52,973.24 USD** y **MAPE = 32.17%**.
* **ElasticNet Regression** mejoró frente a Lasso pero quedó por debajo de Ridge, con **R² = 0.54**, **RMSE = 50,378.70 USD**, **MAE = 34,458.05 USD** y **MAPE = 20.58%**.
* El diagnóstico de residuos también reportó Durbin-Watson = **1.931**.

#### Variables con Mayor Contribución

En ambos análisis, las variables con mayor peso fueron principalmente:

* `2ndFlrSF` y `1stFlrSF` (área de segundo y primer piso).
* `OverallQual` (calidad general de la vivienda).
* `TotalBsmtSF` (área del sótano).
* `HouseAge` (antigüedad de la vivienda, con efecto inverso).
* `OverallCond` y `HasGarage` (condición general y presencia de garaje).

**Recomendación de negocio:** priorizar evaluación de inmuebles por calidad constructiva, superficie habitable y antigüedad. Para la última corrida, **Ridge** es el modelo más recomendable para apoyar decisiones de inversión.

