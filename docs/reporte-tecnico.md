# Reporte técnico del equipo

## Alcance y requerimientos del reto

El prototipo recibe una imagen de microscopía y genera una máscara binaria de las regiones que identifica como miotubos. Está pensado para asistir la revisión de imágenes. Una región adicional predicha puede aumentar el trabajo de revisión, mientras que una omisión deja fuera parte de la estructura de interés.

| Requerimiento técnico | Criterio verificable |
| --- | --- |
| Delimitar miotubos frente al fondo. | Producir una máscara en la cuadrícula original y compararla por píxel con la anotación de referencia. |
| Medir transferencia entre placas. | Entrenar y seleccionar la configuración en la Placa 1. Evaluar el umbral fijo en las 23 imágenes de la Placa 2 y agrupar las capturas repetidas por campo para los intervalos. |
| Controlar simultáneamente aciertos y omisiones. | El objetivo histórico fue precisión de al menos 70 % y sensibilidad de al menos 30 %. La etapa de refinamiento buscó alcanzar al menos 50 % de sensibilidad con la mayor precisión posible, y exploró otros puntos bajo pisos explícitos de precisión y Dice. |
| Permitir la revisión y repetición de la evaluación. | Conservar el inventario, las exclusiones, la reserva por placa, la configuración y los resultados del modelo. |

## Datos y almacenamiento

El inventario original registra **306 imágenes**. En el conjunto local, las imágenes PNG ocupan aproximadamente **1,29 GB**. Los insumos tienen un esquema estable y se procesan por lotes. Para esta escala basta el procesamiento local por imagen o por parches y una GPU para los experimentos profundos. Se justifica evitar una plataforma de big data distribuida porque el reto actual carece de un flujo continuo de adquisiciones y el volumen cabe en almacenamiento local. Los píxeles y parches de un mismo campo están correlacionados, así que su cantidad tampoco equivale a tener más observaciones independientes.

- **Imagen y máscara.** El nombre `archivo` relaciona `images/<archivo>.png` con `masks_png/<archivo>.png`. Las anotaciones COCO en `coco/annotations.json` referencian la imagen mediante `file_name` e `image_id`. Las etiquetas de `labels/` se vinculan por nombre base.
- **Trazabilidad y agrupación.** El [inventario versionado](../data/inventario_vt.csv) contiene dimensiones, recuentos, huellas SHA-256 y estados de revisión. La [reserva por placa](../data/reserva_por_placa.json) registra identificador de placa, pozo y coordenadas. La combinación placa + pozo + coordenadas representa el campo de captura. Varias imágenes pueden compartir ese campo.
- **Calidad de las anotaciones.** La [auditoría](../data/auditoria_campos.json) registró 43 coincidencias geométricas entre vistas, tres de ellas entre particiones históricas. En el desarrollo por placa se excluyeron [tres máscaras rectangulares en revisión](../data/mascaras_en_revision.json) de 260 pares candidatos. Las máscaras de referencia pueden contener fondo dentro de los rectángulos, sobre todo alrededor de fibras curvas.
- **Resguardo.** Git conserva código, notebooks y manifiestos. Los PNG, pesos y salidas se guardan en las rutas locales excluidas por [`.gitignore`](../.gitignore). Para una entrega vía nube, el diseño contempla un contenedor privado de objetos con prefijos separados para originales, anotaciones y ejecuciones, permisos de lectura para revisión y versionado de insumos y resultados. Cada ejecución vincularía la revisión del código con la versión del manifiesto y las huellas de pesos. La ejecución documentada fue local.

## Metodología e iteraciones

1. **Inventario y línea base inicial.** Se identificaron clases, duplicados, máscaras vacías y discrepancias. La [línea base clásica de OpenCV](../particiones_y_linea_base.ipynb) exploró segmentación por procesamiento de imágenes en la partición provisional.
2. **Modelado.** U-Net es apropiada para segmentación semántica porque combina contexto con detalle espacial para producir una salida densa. En el [cuaderno de modelado](../paso_4_unet.ipynb) se probaron variantes con ResNet34, ConvNeXt y Swin V2. Las rondas posteriores incorporaron una FCN dilatada, un detector de rectángulos orientados y modelos con pirámide de características para combinar contexto y estructuras finas. [U-Net, Ronneberger et al.](https://doi.org/10.1007/978-3-319-24574-4_28) · [ConvNeXt, Liu et al.](https://openaccess.thecvf.com/content/CVPR2022/html/Liu_A_ConvNet_for_the_2020s_CVPR_2022_paper.html) · [Swin V2, Liu et al.](https://openaccess.thecvf.com/content/CVPR2022/papers/Liu_Swin_Transformer_V2_Scaling_Up_Capacity_and_Resolution_CVPR_2022_paper.pdf) · [FPN, Lin et al.](https://openaccess.thecvf.com/content_cvpr_2017/papers/Lin_Feature_Pyramid_Networks_CVPR_2017_paper.pdf)
3. **Validación agrupada.** La auditoría motivó sustituir la partición provisional por tres pliegues de pozos completos de la Placa 1. Los pliegues retienen A2, A3+B3+B1 y A1+B2, respectivamente. El ajuste, la normalización, los recortes y los aumentos se aplican a los pozos de entrenamiento. Agrupar por pozo reduce el riesgo de que vistas relacionadas queden a ambos lados de un pliegue. [Validación con datos dependientes, Roberts et al.](https://doi.org/10.1111/ecog.02881)
4. **Refinamiento.** La [exploración](../exploracion_arquitecturas_sensibilidad.ipynb) y su [continuación](../continuacion_arquitecturas_sensibilidad.ipynb) comparan arquitecturas, escalas, muestreo de errores y fusiones. Para maximizar sensibilidad manteniendo los pisos de **38,17 % de precisión** y **43,23 % de Dice**, se eligió en desarrollo una mezcla de 55 % del ensamble de referencia y 45 % de ConvNeXt-FPN. El punto fijo para la Placa 2 fue 0,46875.
5. **Prueba entre placas.** El [script de prueba](../validar_mezcla_placa2.py) conserva el protocolo y las huellas de los pesos antes de leer las imágenes de prueba. Calcula métricas por píxel, métricas por campo e intervalos mediante remuestreo de campos enteros. La Placa 2 ya había servido para evaluar el modelo histórico, y sus campos pertenecen a una sola placa.

## Benchmark de regresión logística

La [línea base logística](../benchmark_logistico.py) estima la probabilidad de miotubo por píxel a partir de la imagen, sin puntuaciones de otros modelos.

1. Se convierte cada imagen a escala de grises y se reduce a un cuarto en cada eje. Se crean cuatro variables por píxel: intensidad, diferencia respecto al suavizado gaussiano local, diferencia entre suavizados gaussianos de dos escalas y magnitud del gradiente local. Las escalas gaussianas son 2 y 8 píxeles de la cuadrícula reducida. La máscara se remuestrea por vecino más cercano.
2. Se toman hasta 1 536 píxeles uniformes por imagen con semilla 42. En cada pliegue, se ajustan la media y desviación de las variables y una regresión logística con penalización L2 (`C=1`), optimizador L-BFGS y pesos de clase inversos a su frecuencia. Las etiquetas de validación no intervienen en esos ajustes.
3. Se interpolan bilinealmente las probabilidades a resolución nativa y se acumulan verdaderos y falsos positivos en 256 niveles. Con las predicciones fuera de pliegue de la Placa 1 se elige el corte que maximiza precisión con sensibilidad de al menos 50 %. En caso de empate se conserva el corte más alto. Las métricas de desarrollo corresponden a la selección de ese corte.
4. Se ajusta el mismo modelo con toda la Placa 1 elegible y se evalúa en la Placa 2 con el corte fijado. El script exporta precisión, sensibilidad, Dice y AP.

## Evaluación y resultados

La **sensibilidad** (`TP / (TP + FN)`) mide cuánto de la anotación se recupera. La **precisión** (`TP / (TP + FP)`) indica qué fracción de lo encontrado coincide con la anotación. **Dice** (`2 TP / (2 TP + FP + FN)`) e **IoU** (`TP / (TP + FP + FN)`) miden el solapamiento. **AP** resume la curva precisión–sensibilidad a distintos cortes. Dado que predominan los píxeles de fondo, esta curva permite observar los errores de la clase de interés que ocultaría la exactitud global. En la prueba profunda se complementó con el emparejamiento de componentes a IoU ≥ 0,50. [Precisión–sensibilidad con clases desbalanceadas, Saito y Rehmsmeier](https://doi.org/10.1371/journal.pone.0118432)

| Configuración | Conjunto | Sensibilidad | Precisión | Dice |
| --- | --- | ---: | ---: | ---: |
| Ensamble histórico | Placa 2 | 22,12 % | 78,99 % | 34,57 % |
| Mezcla de referencia y cuatro FPN, máxima precisión con sensibilidad ≥ 50 % | Placa 1, desarrollo | 50,01 % | 44,36 % | 47,02 % |
| Mezcla de referencia y ConvNeXt-FPN, máxima sensibilidad con los pisos definidos en el experimento | Placa 1, desarrollo | 59,87 % | 38,24 % | 46,67 % |
| Misma mezcla ConvNeXt-FPN, umbral fijo | Placa 2 | 80,93 % | 41,03 % | 54,46 % |
| Regresión logística por píxel | Placa 1, desarrollo | 50,44 % | 6,43 % | 11,40 % |
| Regresión logística por píxel, umbral fijo de 0,58984375 | Placa 2 | 79,50 % | 8,16 % | 14,80 % |

El ensamble histórico superó la meta de precisión y quedó por debajo de la de sensibilidad. La mezcla aumentó **58,81 puntos porcentuales** la sensibilidad y **19,89 puntos** el Dice en las mismas imágenes, con una caída de **37,96 puntos** de precisión. La validación anidada con meta interna del 50 % obtuvo **42,06 %** de sensibilidad y **46,60 %** de precisión en los pozos externos. Ese resultado ilustra que el corte calibrado en un grupo puede rendir de forma distinta en otro. El resultado de Placa 2 describe la transferencia observada a esa placa. Las diferencias entre anotaciones, la repetición de vistas y el número de campos limitan su alcance. Véase el [cuaderno de continuación](../continuacion_arquitecturas_sensibilidad.ipynb).

En la Placa 2, el benchmark logístico recuperó un porcentaje de píxeles cercano al de la mezcla, con muchos más falsos positivos. Su AP fue **0,1164** y el de la mezcla fue **0,5980**. La comparación usa las mismas 23 imágenes evaluadas en la cuadrícula original. Cada método conserva el punto de operación que se fijó en desarrollo.

## Reproducción

Desde la raíz del repositorio, colocar los datos del proyecto en `vt/vt/`. El benchmark requiere los subdirectorios `images/` y `masks_png/`. Para regenerar el inventario se requieren, además, `labels/` y `coco/annotations.json`. Las dependencias de CPU se probaron con Python 3.13:

```sh
python -m pip install -r requirements-benchmark.txt
python crear_inventario.py --datos vt/vt --salida output/inventario_vt.csv
python benchmark_logistico.py --datos vt/vt --salida output/benchmark_logistico.json
```

El reporte JSON del benchmark queda en `output/`. Los notebooks permiten consultar las salidas históricas guardadas en Git. Para repetir el flujo profundo se necesita PyTorch y Torchvision con CUDA, una GPU con soporte BF16 y los pesos preentrenados de los encoders en `.torch-cuda/checkpoints/`. El entorno local usó PyTorch 2.9.1 y Torchvision 0.24.1. Los nombres de los pesos esperados están en el [notebook de U-Net](../paso_4_unet.ipynb): `resnet34-b627a593.pth`, `convnext_tiny-983f1562.pth` y `swin_v2_t-b137f0e2.pth`.

El flujo profundo guarda sus artefactos en `modelos_avanzados/`. [`experimento_placas.py`](../experimento_placas.py) genera los pliegues de referencia con la fase `cv`. [`exploracion_miotubos.py`](../exploracion_miotubos.py) y [`continuacion_miotubos.py`](../continuacion_miotubos.py) generan los modelos y mapas para comparar fusiones. [`calibracion_miotubos.py`](../calibracion_miotubos.py) usa los pesos y mapas previos para generar `mezclas.json`. Con esos artefactos disponibles, `python validar_mezcla_placa2.py` guarda el protocolo, las huellas y `resultado.json` en `modelos_avanzados/continuacion_sensibilidad/validacion_placa2/`.
