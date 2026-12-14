# Pre-registro del análisis estadístico (revisión JMI-260582)

**Fijado el 2026-12-02**, después de lanzar los entrenamientos (job 51789599) y **antes de calcular cualquier
comparación entre modelos**. En ese momento solo existía un resultado: `late_fusion`, split 0 (la prueba
del script), cuyas métricas de un solo modelo ya se habían visto. Este documento no se modifica después;
cualquier análisis adicional se reporta como exploratorio.

## Datos
- 858 scans (471 FDG, 387 florbetapir) de 601 sujetos; `df_both_v2.csv`.
- Validación cruzada estratificada repetida a nivel de sujeto, 5 repeticiones × 5 folds (`splits_v2.csv`),
  idéntica para todos los modelos. En cada repetición cada sujeto está en test exactamente una vez.
- Predicción fuera de muestra (OOF) por scan y repetición: `prob_ad` del fold en que el sujeto fue test.

## Modelos
`fdg`, `amy` (un solo trazador), `pooled` (ambos, sin indicador), `late_fusion` (modelo del manuscrito),
`feature_fusion`, `film`. Mismos hiperparámetros, splits e intensidad (SUVR/2.5, recorte [0, 1]).

## Hipótesis principal (no inferioridad)
- **Comparaciones primarias (2):** `late_fusion` vs `fdg` evaluadas en los scans FDG, y `late_fusion` vs
  `amy` evaluadas en los scans florbetapir.
- **Métrica primaria:** AUROC.
- **Margen de no inferioridad:** Δ = −0.05 (AUROC del modelo combinado − AUROC del modelo de un trazador).
- **Criterio:** no inferioridad si el límite inferior del IC 95 % bilateral de la diferencia es > −0.05
  (equivale a un test unilateral con α = 0.025). Si además el límite inferior es > 0, se reporta
  superioridad; si el límite superior es < 0.05, equivalencia (TOST con ±0.05).
- No se aplica corrección por multiplicidad a las 2 comparaciones primarias (cada una responde a una
  pregunta distinta: FDG y florbetapir); ambas se reportan.

## Estimación e intervalos
- **AUROC por repetición:** sobre las predicciones OOF de los 471 FDG (o 387 florbetapir) de esa repetición.
  **Estimador puntual:** media de las 5 repeticiones.
- **IC 95 %:** bootstrap a nivel de sujeto (2000 réplicas, semilla 2026): se remuestrean sujetos con
  reemplazo (con todos sus scans) y, en cada réplica, se recalcula la diferencia de AUROC por repetición y se
  promedia sobre repeticiones. Intervalo percentil.
- **Contraste complementario de la variabilidad de entrenamiento:** test t corregido de remuestreo de
  Nadeau y Bengio (2003) sobre las 25 diferencias por split, con varianza corregida
  (1/J + n_test/n_train)·s², J = 25.
- **DeLong** (pareado) y **McNemar** (exacto, umbral 0.5) sobre la probabilidad OOF promediada en las
  5 repeticiones por scan.

## Métricas secundarias (descriptivas, sin margen formal)
Exactitud, sensibilidad, especificidad (umbral 0.5; y umbral de Youden elegido en validación por trazador),
Brier y error de calibración esperado (10 bins), cada una con IC 95 % por bootstrap de sujetos.

## Comparaciones secundarias
1. `pooled`, `feature_fusion` y `film` vs el modelo de un solo trazador correspondiente: mismo criterio de no
   inferioridad (−0.05 AUROC), reportadas como secundarias.
2. **Ablación del indicador de trazador (R1-1a):** `late_fusion` vs `pooled`, `feature_fusion` vs `pooled`,
   `film` vs `pooled`: diferencia de AUROC con IC 95 % (bilateral, sin margen).
3. Para todas las comparaciones: tabla con diferencia, IC 95 %, p de DeLong, p de McNemar, p de
   Nadeau–Bengio y tamaño de efecto.

## Subgrupos (descriptivos, con IC 95 %)
Periodo de ADNI (2005–2010, 2011–2016, 2017+), fabricante del escáner (GE, Siemens, Philips,
Siemens/CTI), estatus amiloide (A+/A−, por SUVR cortical de florbetapir) y, cuando estén disponibles,
sexo y edad. Análisis restringido al periodo 2011–2016 como control del confusor de fase (R1-3a).

## Calibración
Diagramas de confiabilidad y Brier por trazador y modelo (R1-6c).
