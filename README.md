# Piedra, papel o tijera con la cámara

Este proyecto reconoce el gesto de una mano a partir de una foto y lo usa para jugar piedra, papel o tijera contra la computadora. El [notebook del proyecto](Proyecto_Estudiante.ipynb) muestra cómo se prepararon los datos, cómo se compararon los modelos y cómo se probó el modelo final con un participante nuevo.

## Cómo funciona

1. MediaPipe detecta 21 puntos de la mano, con tres coordenadas por punto.
2. La normalización `scale` coloca la muñeca en el origen y divide las coordenadas por la mayor distancia a la muñeca. El modelo recibe 63 valores. Este paso compensa el desplazamiento y los cambios uniformes de tamaño de los puntos. La orientación de la mano todavía puede cambiar esos valores.
3. El clasificador estima una probabilidad para cada gesto. En la aplicación, una detección ausente o una confianza menor de 70 % detiene la ronda y conserva el marcador. Para una jugada aceptada, la computadora elige su gesto al azar y el juego actualiza el marcador.

## Qué datos usé

El conjunto tiene 675 fotos de tres participantes anónimos. Las primeras 540 corresponden a cuatro sesiones por persona, con 15 fotos por gesto en cada sesión. Las otras 135 son de p03 y sirven para probar condiciones adicionales.

| Uso | Participantes y sesiones | Fotos | Manos detectadas |
| --- | --- | ---: | ---: |
| Entrenamiento | p01 y p02, sesiones 1 a 3 | 270 | 245 |
| Validación | p01 y p02, sesión 4 | 90 | 75 |
| Prueba inicial | p03, sesiones 1 a 4 | 180 | 149 |
| Pruebas adicionales | p03, cinco condiciones | 135 | 110 |

Separé sesiones para reducir el riesgo de evaluar con fotos casi idénticas a las de entrenamiento. Usé validación para comparar los modelos y reservé p03 para medir cómo funcionaba el modelo elegido con otra persona. `landmarks.csv` conserva también las fotos en las que falló la detección.

## Qué aprendí al entrenar

- **Preparación de datos.** Con el mismo clasificador logístico, las coordenadas originales lograron 93,33 % de exactitud en validación, el centrado en la muñeca logró 92,00 % y el centrado con ajuste de escala logró 94,67 %. La prueba con puntos artificiales confirmó que `scale` es estable ante una traslación y un cambio uniforme de escala.
- **Regresión logística con NumPy.** Entrené un clasificador binario de papel y tijera con tres tasas de aprendizaje. La exactitud de validación fue 69,57 % con 0,001, 82,61 % con 0,01 y 97,83 % con 0,1. Con 0,1 la pérdida bajó más rápido en las 1000 iteraciones. La referencia de scikit-learn obtuvo 100 %.
- **Red neuronal.** La red de referencia B tiene capas ocultas de 32 y 16 neuronas y 2627 parámetros. Softmax produce las tres probabilidades y la entropía cruzada mide cuánto se equivoca la red al asignar probabilidad a la etiqueta correcta. Adam usa el gradiente de esa pérdida para ajustar los pesos.
- **Experimentos controlados.** Las cuatro redes se entrenaron durante 100 épocas, con lotes de 32, las mismas particiones y Adam con una tasa de 0,001. A reduce el tamaño de la red B, C cambia ReLU por sigmoide y D agrega regularización L2. B aprendió más rápido que A y ambas alcanzaron el mismo resultado en validación. Las curvas de entrenamiento y validación descendieron juntas y mostraron poca evidencia de sobreajuste en esa partición.

## Resultados en validación

El F1 macro combina precisión y exhaustividad y da el mismo peso a cada gesto.

| Modelo | Exactitud | F1 macro |
| --- | ---: | ---: |
| Regresión logística | 94,67 % | 0,9469 |
| KNN | 86,67 % | 0,8618 |
| Árbol de decisión | 98,67 % | 0,9854 |
| Red A, 8 neuronas con ReLU | 100 % | 1,0000 |
| Red B, 32 y 16 neuronas con ReLU | 100 % | 1,0000 |
| Red C, 32 y 16 neuronas con sigmoide | 96 % | 0,9599 |
| Red D, 32 y 16 neuronas con ReLU y L2 | 100 % | 1,0000 |

El árbol fue el mejor de los tres clasificadores clásicos. Su único error fue confundir papel con tijera. A, B y D empataron en F1 macro. En la última ejecución guardada, A ganó el desempate con una mediana de inferencia de 0,578 ms por imagen en validación. Es la red de 539 parámetros que carga la aplicación.

## Qué pasó con el participante nuevo

La tasa de detección indica en cuántas fotos se encontró una mano. La exactitud condicional cuenta los aciertos entre las manos detectadas. La exactitud extremo a extremo cuenta los aciertos entre todas las fotos, incluidas las que se quedaron sin detección.

| Condición | Aciertos / fotos | Detección | Exactitud condicional | Exactitud extremo a extremo |
| --- | ---: | ---: | ---: | ---: |
| Prueba inicial | 126 / 180 | 82,78 % | 84,56 % | 70,00 % |
| Normal | 22 / 30 | 80,00 % | 91,67 % | 73,33 % |
| Poca luz | 10 / 30 | 43,33 % | 76,92 % | 33,33 % |
| Mano inclinada | 27 / 30 | 100 % | 90,00 % | 90,00 % |
| Otra mano | 29 / 30 | 96,67 % | 100 % | 96,67 % |
| Personal | 11 / 15 | 93,33 % | 78,57 % | 73,33 % |

En la prueba inicial hubo 31 fallos de detección y 23 errores de clasificación. Con poca luz, solo se detectaron 13 de 30 manos y se clasificaron bien 10. Un caso para la demo es la foto `IMG_0940.jpeg` de la carpeta `dataset/p03/poca_luz/tijera/`. El gesto real era tijera. Con los puntos registrados, el modelo guardado predijo piedra con 84,4 % de confianza. Como esa confianza supera el umbral del juego, la predicción se aceptaría como piedra.

En la prueba personal hubo 14 detecciones y 11 aciertos en 15 fotos con distintas orientaciones de la mano. Para medir mejor el efecto de la orientación, repetiría la captura con la misma luz, distancia y fondo, cambiando solo la vista de la mano.

Las cifras de este README corresponden a las últimas salidas guardadas y al modelo exportado. Algunos párrafos del notebook describen ejecuciones anteriores.

## Guía para una presentación de 4 a 5 minutos

| Tiempo | Qué decir o mostrar |
| --- | --- |
| 0:00–0:35 | «Hice un juego que reconoce piedra, papel o tijera con la cámara. Quería saber qué tan bien funcionaba con una persona que el modelo nunca había visto». |
| 0:35–1:15 | Muestra una mano anotada. Explica de dónde salen los 63 valores y por qué se usa la muñeca como referencia. |
| 1:15–2:00 | Resume cómo separaste entrenamiento, validación y prueba. Muestra la tabla de modelos y explica el desempate que eligió A. |
| 2:00–2:45 | Muestra la gráfica de robustez. Compara el 100 % de validación con el 70 % de extremo a extremo en la prueba inicial. Usa la poca luz para explicar la diferencia entre detectar y clasificar. |
| 2:45–4:20 | Demuestra cinco rondas reales. Señala los puntos de la mano, las probabilidades y el marcador. Muestra también un rechazo sin mano o la foto de poca luz. |
| 4:20–4:45 | Cierra con una mejora concreta. «Lo primero que probaría es capturar más ejemplos de baja iluminación y medir por separado si mejoran la detección y la clasificación». |

Para ensayar, intenta explicar sin mirar el notebook por qué reservaste p03, qué significa 70 % de extremo a extremo y cómo una predicción con 84,4 % de confianza pudo ser incorrecta.

## Cómo abrirlo

Desde la raíz del proyecto y con Python 3.11, crea y activa el entorno si aún no lo tienes. En macOS o Linux puedes usar estos comandos.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Para jugar con el modelo guardado, ejecuta `python app.py` y abre la dirección que muestra Gradio. Puedes usar la cámara o cargar una foto. Para revisar el entrenamiento y las gráficas, ejecuta `python -m jupyter notebook` y abre el notebook del proyecto.

Los pasos de captura y las instrucciones para Windows están en [LEEME.md](LEEME.md).
