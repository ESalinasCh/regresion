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
    - [Regresión Ridge](#regresión-ridge)
    - [Regresión Lasso](#regresión-lasso)
    - [Regresión ElasticNet](#regresión-lasso)
    - [Las Variables Más Significativas Son:](#las-variables-más-significativas-son)

## Introducción

Este proyecto aborda un problema de regresión avanzada sobre un dataset de venta de viviendas en el mercado australiano. El objetivo es construir modelos de regresión regularizada (Ridge, Lasso y ElasticNet) que permitan predecir el precio de venta de una propiedad a partir de sus características físicas, de ubicación y de calidad de construcción.

### Métodos Utilizados
* Limpieza de datos e imputación de valores faltantes
* Tratamiento de valores atípicos (outliers)
* Ingeniería de características (feature engineering)
* Análisis exploratorio de datos (univariable, bivariable y multivariable)
* Selección de variables mediante RFE (Recursive Feature Elimination) y VIF (Factor de Inflación de Varianza)
* Regresión Lineal, Ridge, Lasso y ElasticNet (comparadas con PyCaret y scikit-learn)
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

4. Abra el archivo notebook **MFSDv1p2_Regresion_Avanzada_con_PyCaret.ipynb** en Anaconda.

```
jupyter notebook MFSDv1p2_Regresion_Avanzada_con_PyCaret.ipynb
```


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
4. Regresión Lineal usando PyCaret.
5. Modelos de Regularización Ridge, Lasso y ElasticNet, con optimización de hiperparámetros mediante `GridSearchCV`.
6. Análisis de Residuos (homocedasticidad, normalidad, estadístico de Durbin-Watson).
7. Evaluación y Valoración del Modelo (R² y RMSE sobre el conjunto de prueba).
8. Predicción sobre casos de prueba.
9. Conclusión y Análisis Final.

### Conclusiones

Los tres modelos regularizados obtuvieron un desempeño sumamente equilibrado y consistente sobre el conjunto de prueba. El modelo ElasticNet obtuvo el menor error general absoluto medido en dólares (RMSE de $42,088 USD y MAE de $29,129 USD), logrando explicar aproximadamente el 69.8% de la variabilidad del precio en nuevas viviendas ($R^2$ Test de 0.6988). El bajo gap de overfitting (~0.04) indica una excelente estabilidad y generalización de los coeficientes seleccionados tras filtrar la colinealidad con RFE y VIF.

#### Regresión Ridge (Scikit-Learn Pipeline)
* **Valor Óptimo de Alpha (Lambda):** 34.5510
* **R2 Score Train:** 0.7416
* **R2 Test Score:** 0.6987
* **RMSE Test (Log / USD):** 0.2175 / $42,227.08
* **MAE Test (USD):** $29,174.81
* **MAPE (%)**: 17.27%

#### Regresión Lasso (Scikit-Learn Pipeline)
* **Valor Óptimo de Alpha (Lambda):** 0.00066
* **R2 Score Train:** 0.7419
* **R2 Test Score:** 0.6972
* **RMSE Test (Log / USD):** 0.2181 / $42,362.90
* **MAE Test (USD):** $29,221.17
* **MAPE (%)**: 17.31%

#### Regresión ElasticNet (Scikit-Learn Pipeline)
* **Valor Óptimo de Alpha (Lambda):** 0.0127 (l1_ratio = 0.1)
* **R2 Score Train:** 0.7416
* **R2 Test Score:** 0.6988
* **RMSE Test (Log / USD):** 0.2175 / $42,088.08
* **MAE Test (USD):** $29,129.73
* **MAPE (%)**: 17.27%

#### Las Variables Más Significativas Son:
* `GrLivArea` (área habitable sobre el nivel del suelo) — relación positiva con el precio.
* `HouseAge` (antigüedad de la casa) — relación negativa con el precio.
* `RemodAge` (años desde la última remodelación) — relación negativa con el precio.
* `TotalSF` (superficie total construida combinada) — relación positiva con el precio.
* `OverallQual` (calidad general de materiales y acabados) — relación positiva con el precio.

