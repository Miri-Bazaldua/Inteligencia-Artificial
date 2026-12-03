# Ejercicio KNN - Unidad 4. Clasificación de género musical

Fundamentos de Inteligencia Artificial
Alumno: Miriam Bazaldua
No. de control: 23170091

## ¿De qué trata?

Hicimos un clasificador **KNN (K vecinos más cercanos)** que adivina el **género** de una canción (**Clásica**,
**Rock**, **Hip-Hop** o **Electrónica**) a partir de características de audio, parecidas a las que calculan las
plataformas de música. Para entrenarlo generamos un dataset de **12,000 canciones** (3,000 de cada género).

## Archivos de esta carpeta

| Archivo | Para qué sirve |
|---|---|
| `knn_musica.ipynb` | Cuaderno con todo el trabajo: dataset, gráficas, entrenamiento y resultados |
| `dataset_musica.csv` | El dataset de 12,000 canciones que genera el cuaderno |
| `modelo_knn_musica.joblib` | El modelo ya entrenado (escalador y KNN en un solo archivo) |
| `requirements.txt` | Librerías que se necesitan |

## El dataset

Cada registro tiene cinco características y el género:

| Columna | Qué es |
|---|---|
| `Tempo_BPM` | Velocidad de la canción (pulsos por minuto) |
| `Energia` | Qué tan intensa y activa se siente (0 a 1) |
| `Bailabilidad` | Qué tan fácil es bailarla (0 a 1) |
| `Acustica` | Qué tan acústica es, con instrumentos reales (0 a 1) |
| `Volumen_dB` | Volumen promedio (más cerca de 0 = más fuerte) |
| `Genero` | Clásica, Rock, Hip-Hop o Electrónica (lo que se quiere predecir) |

Los datos son **simulados**: los generamos con distribuciones normales con valores típicos de cada género y una
semilla fija, así que siempre salen los mismos. Para que no fuera demasiado fácil, una parte de las canciones de cada
género se sale del molde (rock suave, hip-hop más rápido, electrónica relajada), así que los géneros se traslapan un
poco, como pasa con la música real.

## Cómo funciona KNN

KNN guarda todos los ejemplos de entrenamiento. Para clasificar una canción nueva calcula la distancia a todas, se
queda con las K más cercanas y cada una vota con su género. Gana el género que más veces aparece.

## Qué hace el cuaderno

1. Genera el dataset y lo guarda en `dataset_musica.csv`.
2. Lo explora: revisa que no falten datos, que las clases estén balanceadas y grafica las variables.
3. Lo divide en 80 % para entrenar y 20 % para probar (`stratify` para mantener las proporciones).
4. Compara el resultado con y sin escalar las variables (KNN usa distancias, así que hay que escalar).
5. Busca el mejor K con validación cruzada de 5 partes, probando los impares del 1 al 31.
6. Prueba también `weights` (`uniform` o `distance`) y `metric` (`euclidean` o `manhattan`).
7. Entrena el modelo final y lo evalúa con el conjunto de prueba: exactitud, reporte por clase y matriz de confusión.
8. Dibuja las regiones de decisión y los vecinos de una canción dudosa.
9. Clasifica canciones nuevas y guarda el modelo con `joblib`.

## Resultados

Con los datos de este cuaderno el mejor valor fue **K = 19** (`weights='distance'`, distancia euclidiana) y el modelo
acertó el **92.46 %** de las 2,400 canciones de prueba (la validación cruzada había dado 92.49 %, así que los dos
números concuerdan). **Clásica** se reconoce sin errores (100 %). Los errores están entre **Rock, Hip-Hop y
Electrónica**, que comparten mucha energía y poca acústica; la confusión más común es tomar Rock por Electrónica.

La exactitud en entrenamiento sale 100 % porque con `weights='distance'` cada canción es su propia vecina a distancia
0; no es sobreajuste, y lo que cuenta es que validación cruzada y prueba den casi lo mismo.

## Cómo ejecutarlo

En Google Colab: se sube el cuaderno (Archivo > Subir cuaderno) y se ejecuta todo (Entorno de ejecución > Ejecutar
todo). No hay que instalar nada.

En la computadora:

```bash
pip install -r requirements.txt
jupyter notebook knn_musica.ipynb
```

Para usar el modelo guardado sin volver a entrenar:

```python
import joblib
import pandas as pd

modelo = joblib.load("modelo_knn_musica.joblib")
cancion = pd.DataFrame({"Tempo_BPM": [128], "Energia": [0.88], "Bailabilidad": [0.75],
                        "Acustica": [0.04], "Volumen_dB": [-5.5]})
print(modelo.predict(cancion))   # ['Electrónica']
```

## Cosas que notamos

- **Escalar las variables es indispensable en KNN.** Aquí el efecto fue enorme: 77.46 % sin escalar contra 91.75 %
  escalando (con K = 5), porque el tempo y el volumen tienen números mucho más grandes que la energía, la
  bailabilidad y la parte acústica, y sin escalar dominaban la distancia.
- K muy chico se fija en el ruido y K muy grande promedia demasiado. El mejor K salió de la validación cruzada, no del
  conjunto de prueba.
- KNN es lento con muchos datos porque calcula la distancia a todos los ejemplos guardados cada vez que clasifica.
- Como los datos son simulados, la exactitud es más alta de lo que sería con canciones reales, donde los géneros se
  mezclan mucho más.
