# Matriz de indicadores del proyecto

**Sí** indica que hay evidencia en el repositorio. **No** indica que la evidencia disponible es insuficiente para verificar el indicador completo.

| Rubro | Indicador | ¿Se observa? | Evidencia o pendiente |
| --- | --- | --- | --- |
| Metodología | Levantamiento completo y correcto de requerimientos | Sí | [Alcance técnico y criterios verificables de segmentación, transferencia, desempeño y reproducción](reporte-tecnico.md#alcance-y-requerimientos-del-reto). |
| Metodología | Aplica correctamente la metodología | Sí | [Inventario, modelado, validación agrupada, refinamiento y prueba por placa](reporte-tecnico.md#metodología-e-iteraciones). |
| Documentación | Documenta claramente el proceso | Sí | [Reporte técnico del equipo](reporte-tecnico.md), con método, resultados, límites y reproducción. |
| Documentación | Mantiene un repositorio estructurado y con estándares | Sí | [README](../README.md), documentación en `docs/`, manifiestos en `data/`, [reglas de exclusión](../.gitignore) y [dependencias del benchmark](../requirements-benchmark.txt). Revisión de la copia local. |
| Datos | Decide y justifica si el reto necesita big data | Sí | [Justificación por escala, formato y procesamiento local](reporte-tecnico.md#datos-y-almacenamiento). |
| Datos | Diseña el almacenamiento y manejo de datos para el reto | Sí | [Relación entre imágenes, máscaras, COCO y manifiestos, con un diseño de resguardo](reporte-tecnico.md#datos-y-almacenamiento). |
| Modelo | Selecciona un modelo adecuado al problema | Sí | [Justificación de U-Net y de sus extensiones para segmentación por píxel](reporte-tecnico.md#metodología-e-iteraciones). |
| Modelo | Emplea arquitecturas de referencia en deep learning | Sí | [U-Net con ConvNeXt y Swin V2](../paso_4_unet.ipynb) y [variantes con pirámides y fusión](../continuacion_arquitecturas_sensibilidad.ipynb). |
| Modelo | Elabora un benchmark estadístico y explica cómo se genera | Sí | [Regresión logística independiente](../benchmark_logistico.py), [procedimiento de ajuste y evaluación](reporte-tecnico.md#benchmark-de-regresión-logística) y [resultados](reporte-tecnico.md#evaluación-y-resultados). |
| Evaluación | Plantea pruebas válidas y relevantes respaldadas en la literatura | Sí | [Validación por bloques](reporte-tecnico.md#metodología-e-iteraciones), [curva precisión–sensibilidad y métricas de solapamiento](reporte-tecnico.md#evaluación-y-resultados), con referencias y prueba entre placas. |
| Evaluación | Selecciona métricas adecuadas para el modelo y el reto | Sí | [Sensibilidad, precisión, Dice, IoU y AP](reporte-tecnico.md#evaluación-y-resultados). |
| Evaluación | Interpreta los resultados correctamente | Sí | [Comparación de omisiones y falsos positivos, además de límites de transferencia](reporte-tecnico.md#evaluación-y-resultados). |
| Refinamiento | Refina el modelo después de la primera iteración | Sí | [Ajustes de arquitectura, muestreo y mezclas, con resultados por placa](../continuacion_arquitecturas_sensibilidad.ipynb). |
| Refinamiento | Prueba otras arquitecturas además del benchmark | Sí | [FCN dilatada, red de alta resolución y detector orientado](../exploracion_arquitecturas_sensibilidad.ipynb), además de [pirámides multiescala](../continuacion_arquitecturas_sensibilidad.ipynb). |
