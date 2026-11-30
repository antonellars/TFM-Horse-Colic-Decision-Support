# Figuras de la evaluación final en el conjunto reservado

Las seis figuras utilizan los [resultados exportados](../../evaluacion_final_logistica_c/) de una única inferencia sobre 68 registros, con 41 lesiones y 27 registros sin lesión. Cada figura se conserva en PNG a 300 ppp y SVG.

| Archivo (PNG y SVG) | Origen | Pie propuesto | Interpretación |
| --- | --- | --- | --- |
| `curva_roc` | `curva_roc.csv`, `metricas_probabilisticas.csv` | Curva ROC en prueba y diagonal de referencia aleatoria. | La ROC-AUC de 0,7227 resume la discriminación observada en esta muestra. |
| `curva_precision_recall` | `curva_precision_recall.csv`, `metricas_probabilisticas.csv` | Curva precisión–sensibilidad y prevalencia positiva observada en prueba. | La Average Precision fue de 0,7991, frente a una prevalencia de 0,6029. El contexto de prevalencia es relevante al interpretar la precisión. |
| `curva_calibracion` | `calibracion.csv`, `metricas_probabilisticas.csv` | Calibración en cinco intervalos efectivos por cuantiles, con recuentos y diagonal ideal. | Los intervalos contienen entre 13 y 14 registros. En el tercero la probabilidad media fue de 0,696 y la proporción observada de 0,429. Esta discrepancia es descriptiva y está sujeta a incertidumbre muestral. |
| `matrices_confusion` | `matrices_confusion.csv` | Matrices de ambos umbrales con una escala cromática común. | El umbral definitivo produjo 10 falsos negativos y 13 falsos positivos, frente a 7 y 15 con 0,5. |
| `metricas_clasificacion` | `metricas_clasificacion.csv` | Métricas de clasificación en prueba con el umbral definitivo y la referencia descriptiva de 0,5. | El umbral definitivo aumentó la especificidad y redujo la sensibilidad. La Balanced Accuracy fue cercana a 0,637 en ambos cortes. |
| `probabilidades_por_clase` | `predicciones.csv`, `configuracion_congelada.json` | Distribución de probabilidades por clase real con los dos cortes. | Las distribuciones se solapan alrededor de ambos umbrales. Los recuentos reflejan tamaños de clase diferentes. |
