# Proyecto Final. Portaretrato digital con IA

Materia: Fundamentos de Inteligencia Artificial

Equipo:

- Miriam Alejandra Bazaldua Machado
- Daniel Jimenez Duarte
- José de Jesús Quintero Noris
- Rodrigo Villegas Valdez

## ¿De qué trata?

Hicimos un portaretrato digital que no solo muestra fotos y videos: también describe cada foto y le pone música.
Usamos **3 modelos de inteligencia artificial** que trabajan en cadena (lo que sale de uno le sirve de entrada al
siguiente) y una interfaz hecha con **Gradio**. Todo corre en Google Colab.

## Archivos de esta carpeta

| Archivo | Para qué sirve |
|---|---|
| `portaretrato_digital.ipynb` | Cuaderno de Colab con todo el proyecto: modelos, prueba rápida e interfaz |
| `requirements.txt` | Librerías que usa (en Colab se instalan desde la primera celda del cuaderno) |

## Modelos que usamos

| # | Modelo | Tipo de tarea | Qué hace en el portaretrato |
|---|---|---|---|
| 1 | BLIP (`Salesforce/blip-image-captioning-large`) | Imagen a texto | Describe lo que aparece en la foto (en inglés) |
| 2 | OPUS-MT (`Helsinki-NLP/opus-mt-en-es`) | Traducción | Pasa la descripción al español |
| 3 | MusicGen (`facebook/musicgen-small`) | Generación de audio | Compone música ambiental con base en la descripción de la foto |

## Cómo funciona

1. Se suben fotos y videos. Opcionalmente se escribe una nota con el recuerdo.
2. BLIP describe la foto y OPUS-MT traduce la descripción al español.
3. MusicGen compone música a partir de la descripción en inglés de BLIP.
4. El portaretrato pasa los elementos solo, con su música y su descripción.

Con los videos se hace casi lo mismo, pero solo se usa un cuadro del video para describirlo.
No se les genera música, porque ya traen su propio sonido.

## Cómo ejecutarlo en Google Colab

1. Entramos a https://colab.research.google.com y subimos `portaretrato_digital.ipynb` (Archivo > Subir cuaderno).
2. Activamos la GPU: Entorno de ejecución > Cambiar tipo de entorno de ejecución > T4 GPU.
3. Ejecutamos todo: Entorno de ejecución > Ejecutar todo.
4. La última celda abre la interfaz. Se puede usar ahí mismo o con el enlace público que termina en `gradio.live`.

La primera vez se descargan los modelos (unos 4 GB en total), así que la prueba rápida de la sección 5 tarda varios
minutos. Después va mucho más rápido. Si Colab pide reiniciar el entorno después de instalar las librerías, se
reinicia y se ejecuta todo otra vez.

## Prueba rápida de los modelos

Antes de abrir la interfaz, el cuaderno hace un recorrido con los tres modelos para comprobar que funcionan juntos:
crea una imagen de prueba, la describe (BLIP), traduce la descripción (OPUS-MT) y compone 4 segundos de música
(MusicGen). Si la descripción tiene sentido y el archivo de música se guarda, todo está bien.

## La interfaz

- **Columna izquierda:** subir fotos y videos, nota del recuerdo, estilo de marco (Clásico, Claro, Oscuro o Sin
  marco) y opciones de música. También el pase automático y su velocidad.
- **Columna derecha:** la foto o el video que se muestra, los botones Anterior y Siguiente, el resultado de los
  modelos y la música.
- **Carrusel:** miniaturas de todo lo que se cargó.

## Cómo hacer la demostración

1. Subir dos o tres fotos y un video corto. Se puede escribir una nota con el recuerdo.
2. Dejar activada la música y presionar **Cargar al portaretrato**.
3. Dejar que el portaretrato pase las fotos solo, con su música y su descripción. Probar distintos marcos.

## Cosas que notamos

- Cada modelo hace una sola tarea. La descripción de BLIP se reutiliza dos veces: se
  traduce con OPUS-MT y es el texto con el que MusicGen compone la música.
- MusicGen tarda unos segundos por foto en la GPU y genera música instrumental ambiental, no canciones.
- Las descripciones de BLIP son cortas y a veces generales.
- Si un archivo no se puede procesar, el programa lo salta y sigue con los demás.
- Las fotos y la música se guardan en la carpeta `portaretrato_datos` de Colab, que se borra al cerrar la sesión.
- Sin GPU funciona, pero MusicGen y BLIP tardan mucho más.
