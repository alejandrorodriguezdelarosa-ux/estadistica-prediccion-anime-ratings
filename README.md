# Estadística aplicada: predicción de ratings de anime

Análisis estadístico completo realizado como práctica final del **Máster en Data Science e Inteligencia Artificial**. El proyecto integra cuatro bloques metodológicos —análisis descriptivo, inferencia y modelado, regresión lineal *from scratch* y series temporales— sobre un dataset real de 10.000 animes.

> 📄 **[Ver el informe completo (PDF)](./PracticaEstadistica__De_la_rosa_Rodríguez_Alejandro.pdf)**

---

## Objetivo

Aplicar el método estadístico de forma rigurosa a un problema real de modelado predictivo: ¿qué factores explican la puntuación (`score`) que recibe un anime y hasta qué punto se puede predecir a partir de variables disponibles antes del estreno o durante su emisión?

## Dataset

- **Fuente:** dataset público de animes (`anime.csv`)
- **Dimensiones:** 10.000 filas × 12 columnas
- **Variables clave:** `score`, `members`, `popularity`, `episodes`, `type`, `start_date`, `end_date`
- **Target principal:** `score` (regresión lineal) y `high_score = score ≥ 7.5` (regresión logística)

---

## Estructura del análisis

### Parte 1 — Análisis descriptivo

- Clasificación explícita de variables (nominales, ordinales, discretas, continuas)
- Tratamiento razonado de valores nulos: imputación de `episodes` con la **mediana por tipo** (en lugar de media global) y creación de la variable `is_ongoing` para animes en emisión
- Detección de outliers con criterio IQR: ~13% en `members` y ~11% en `episodes`, identificados como **valores reales** (animes muy populares o muy largos) en lugar de errores
- Análisis de asimetría y curtosis: `members` muestra skewness = 5.93 y curtosis = 48.56, lo que justifica el uso de transformaciones logarítmicas

### Parte 2 — Inferencia y modelado

- Matriz de correlación con variables originales y transformadas (`log_members`, `log_popularity`, `log_episodes`)
- **Hallazgo clave:** la correlación entre `score` y `members` pasa de **0.44** a **0.62** al aplicar `log1p`, demostrando el impacto de los outliers en la relación lineal
- Decisión metodológica: se excluye `rank` del modelo por ser una variable derivada del target (data leakage)
- **Regresión lineal** (sklearn): R² = 0.439, RMSE = 0.472
- **Regresión logística** (sobre `high_score`): probabilidad de clasificación con clase positiva ≈ 20.6%
- Diagnóstico de residuos: distribución, dispersión y supuestos del modelo

### Parte 3 — Regresión lineal *from scratch*

Implementación de regresión lineal simple **usando únicamente NumPy**, sin sklearn:

- Descenso de gradiente con visualización de la evolución del ajuste iteración a iteración
- Cálculo manual de MSE y R² a partir de las fórmulas (sin funciones de sklearn)
- Comparación con la solución analítica OLS (`Cov(X,Y)/Var(X)`)
- **Validación:** los parámetros estimados (b ≈ 4.11, w ≈ 2.86) convergen hacia los valores reales con los que se generó la serie (b = 4, w = 3)

### Parte 4 — Series temporales

- Resampleo mensual y cálculo de medias móviles con distintas ventanas
- Descomposición en componentes con `seasonal_decompose`: tendencia, estacionalidad y ruido
- Comparación visual entre suavizados de distinto orden

---

## Stack técnico

`Python` · `Pandas` · `NumPy` · `Matplotlib` · `Seaborn` · `scikit-learn` · `statsmodels` · `Jupyter`

---

## Conclusiones principales

El modelo lineal explica aproximadamente el **44% de la variabilidad del score**, una cifra razonable considerando que el dataset no incluye variables de contenido (género detallado, estudio, presupuesto). Las variables más influyentes resultan ser `log_members`, `type` y `is_ongoing`. La regresión logística es útil como **filtro de probabilidad de ser "top score"**, mientras que la lineal es preferible cuando el objetivo es estimar la puntuación numérica.

La implementación *from scratch* demuestra que el descenso de gradiente, con hiperparámetros adecuados, converge hacia la solución analítica OLS con diferencias numéricas despreciables.

---

## Autor

**Alejandro Rodríguez de la Rosa**
Marketing · Data Science · IA
📧 alejandrorodriguezdelarosa@gmail.com
🔗 [LinkedIn](https://www.linkedin.com/in/alejandro-rodríguez-de-la-rosa-015956301)
