# Autoencoder convolucional para restaurar dígitos escritos a mano (inpainting)

Miriam Alejandra Bazaldua Machado - 23170091

## ¿De qué trata?

Hice un **autoencoder convolucional** con PyTorch para **restaurar imágenes** (inpainting). A la red le doy un dígito
escrito a mano al que le borré un cuadro y le pido que regrese el dígito completo. El encoder comprime la imagen dañada
en un vector latente de 64 números y el decoder reconstruye la imagen entera a partir de ese vector. Como la red nunca ve
lo que había dentro del hueco, tiene que deducirlo a partir del resto del trazo.

## Archivos de esta carpeta

| Archivo | Para qué sirve |
|---|---|
| `inpainting_autoencoder.ipynb` | Cuaderno con todo el trabajo: datos, modelo, entrenamiento, resultados y guardado |
| `requirements.txt` | Librerías que se necesitan |

## Dataset

**MNIST**: 70,000 imágenes de dígitos (0 al 9) escritos a mano, en escala de grises de 28 × 28 píxeles. Trae 60,000 para
entrenar y 10,000 para probar. Del conjunto de entrenamiento aparté 6,000 para validación. El cuaderno lo descarga solo
con `torchvision`.

## El modelo

| Parte | Capa | Salida |
|---|---|---|
| Entrada | imagen con hueco + máscara (2 canales) | 2 × 28 × 28 |
| Encoder | Conv2d (32 filtros, stride 2) + ReLU | 32 × 14 × 14 |
| Encoder | Conv2d (64 filtros, stride 2) + ReLU | 64 × 7 × 7 |
| Encoder | Flatten + Linear | vector latente de 64 números |
| Decoder | Linear + ReLU + Unflatten | 64 × 7 × 7 |
| Decoder | ConvTranspose2d (32 filtros, stride 2) + ReLU | 32 × 14 × 14 |
| Decoder | ConvTranspose2d (1 filtro, stride 2) + Sigmoid | 1 × 28 × 28 |

La máscara (1 = píxel visible, 0 = hueco) se agrega como segundo canal para que la red sepa dónde falta información.
El modelo tiene unos 442,000 parámetros.

## Cómo se entrena

- Pérdida: **MSE ponderado** contra la imagen **completa** original. El error dentro del hueco pesa 5 veces más; si no,
  a la red le bastaría copiar la parte visible.
- Optimizador Adam con learning rate de 0.001, lotes de 128 y 10 épocas.
- En cada lote se borra un cuadrado de tamaño al azar (entre 6 y 12 píxeles) en una posición al azar, así que la red
  nunca ve el mismo daño dos veces.
- Para validación y prueba los huecos son de 10 × 10 y se fijan con una semilla, para que las comparaciones sean justas.
- La imagen restaurada final conserva los píxeles visibles originales y usa la salida de la red solo dentro del hueco.

## Qué muestra el cuaderno

1. Ejemplo de un dígito con huecos de distinto tamaño.
2. Curva de pérdida de entrenamiento y validación.
3. **PSNR** (en decibeles, más alto es mejor) de la imagen con hueco contra la imagen restaurada, y el error solo
   dentro del hueco, con las 10,000 imágenes de prueba.
4. Comparación visual: original, con hueco, vector latente (64 barras) e imagen restaurada.
5. El espacio latente proyectado a 2D con PCA y coloreado por dígito.
6. El error de restauración de cada dígito.
7. El PSNR con huecos de distinto tamaño (de 4 a 16 píxeles) para ver hasta dónde funciona la red.
8. Guardado de los pesos en `inpainting_autoencoder_mnist.pth` y comprobación de que al cargarlos se obtiene la
   misma salida.
