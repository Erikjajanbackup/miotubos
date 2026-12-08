# Segmentación de miotubos en imágenes de microscopía

El proyecto delimita miotubos en micrografías mediante una máscara binaria por píxel. El conjunto original contiene 306 imágenes. La evaluación depurada usó **257 imágenes de la Placa 1** para desarrollo y **23 imágenes de 13 campos de la Placa 2** para medir el desempeño en una placa distinta.

La mezcla refinada recuperó **80,93 %** de los píxeles anotados en la Placa 2, con **41,03 %** de precisión y **54,46 %** de Dice. El ensamble histórico recuperó **22,12 %** con **78,99 %** de precisión. La mezcla reduce las omisiones y aumenta los falsos positivos.

## Documentación

- [Reporte técnico del equipo](docs/reporte-tecnico.md) — alcance, datos, método, resultados, límites y reproducción.
- [Matriz de indicadores](docs/indicadores.md) — revisión Sí/No con enlaces a la evidencia.

## Estructura del repositorio

| Recurso | Contenido |
| --- | --- |
| [`data/`](data/) | Inventario, particiones, reserva por placa y controles de calidad de anotaciones. |
| [`crear_inventario.py`](crear_inventario.py) y [`particiones_y_linea_base.ipynb`](particiones_y_linea_base.ipynb) | Auditoría inicial y línea base clásica de OpenCV. |
| [`benchmark_logistico.py`](benchmark_logistico.py) | Benchmark de regresión logística que produce una máscara a partir de la imagen y se ejecuta en CPU. |
| [`paso_4_unet.ipynb`](paso_4_unet.ipynb) y [`experimento_placas.py`](experimento_placas.py) | Implementación de U-Net y protocolo histórico de validación por pozos y prueba por placa. |
| [Exploración](exploracion_arquitecturas_sensibilidad.ipynb) y [continuación](continuacion_arquitecturas_sensibilidad.ipynb) | Comparaciones de redes, análisis de errores, refinamiento y resultados. |
| [`validar_mezcla_placa2.py`](validar_mezcla_placa2.py) | Ajuste y evaluación de la mezcla con umbral fijado en Placa 1. |

Las imágenes, los pesos y las salidas generadas se conservan fuera del control de versiones. La [guía de reproducción](docs/reporte-tecnico.md#reproducción) documenta las rutas y los insumos.
