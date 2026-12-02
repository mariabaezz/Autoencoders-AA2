# Autoencoders de eliminación de ruido y superresolución sobre MNIST (CNN vs. Dense)

**Autores:** María Báez y Aday Rosillo

## Metodología y superresolución

**Objetivo:** Comparar arquitecturas convolucionales (**CNN**) y totalmente conectadas (**Dense**) en tareas de superresolución y *denoising* sobre imágenes `28×28` de dígitos manuscritos (MNIST), analizando resoluciones, niveles de ruido, configuraciones avanzadas y épocas (`10` y `30`) para justificar la elección final de la CNN.

**Arquitecturas y configuración común:** Se comparan redes convolucionales (`Conv2d` / `ConvTranspose2d`) frente a redes densas (`Linear`) entrenadas con pérdida `MSELoss` y optimizador `Adam` (`lr=0.001`) sobre el dataset dividido con semilla `42` en entrenamiento, validación y test. En superresolución básica se evalúan `10` y `30` épocas, mientras que las configuraciones avanzadas se entrenan durante `10` épocas.

**Por qué probamos `7×7`, `14×14` y `4×4`:** Estas resoluciones permiten estudiar el compromiso entre pérdida espacial y capacidad de reconstrucción: `14×14` conserva gran parte de la geometría original, `7×7` supone una reducción intermedia exigente y `4×4` pone a prueba el límite de compresión espacial severa donde los trazos pueden volverse ambiguos.

**Por qué aumentamos las épocas y elegimos la CNN:** Pasar de `10` a `30` épocas verifica si un entrenamiento más largo refina la convergencia y la nitidez de la reconstrucción. Elegimos la **CNN** porque explota la localidad espacial y la compartición de pesos con menor número de parámetros y mejor calidad reconstructiva que el modelo denso.

| Experimento | Épocas | CNN (`MSE` / `PSNR`) | Dense (`MSE` / `PSNR`) | Bilinear (`MSE` / `PSNR`) |
| :--- | :---: | :---: | :---: | :---: |
| Superresolución `14 → 28` | `10` | `0.003601` / `24.44 dB` | `0.008442` / `20.74 dB` | `0.019843` / `17.02 dB` |
| Superresolución `7 → 28` | `10` | `0.009504` / `20.22 dB` | `0.012592` / `19.00 dB` | `0.045208` / `13.45 dB` |
| Superresolución `14 → 28` | `30` | `0.002520` / `25.99 dB` | `0.005207` / `22.83 dB` | `0.019843` / `17.02 dB` |
| Superresolución `7 → 28` | `30` | `0.006911` / `21.60 dB` | `0.008341` / `20.79 dB` | `0.045208` / `13.45 dB` |
| Avanzada CNN `4 → 28` | `10` | `0.027849` / `15.55 dB` | — | `0.066338` / `11.78 dB` |
| Avanzada CNN `7 → 14` | `10` | `0.002927` / `25.34 dB` | — | `0.020306` / `16.92 dB` |

**Interpretación y configuraciones avanzadas:** Tanto en `14→28` como en `7→28`, la CNN supera a la red densa y a la interpolación bilineal en `10` y `30` épocas, reduciendo su MSE de test en `14→28` de `0.003601` (`10` épocas) a `0.002520` (`30` épocas) y en `7→28` de `0.009504` a `0.006911`. En las configuraciones avanzadas (`10` épocas), `7→14` alcanza un bajo MSE (`0.002927`, PSNR `25.34 dB`), mientras que `4→28` presenta un error mucho mayor (`0.027849`, PSNR `15.55 dB`), reflejando las limitaciones de reconstruir desde una resolución mínima.

![Reconstrucción de superresolución 14→28 con CNN (30 épocas)](results/superresolution_30epochs/CNN_14to28.png)

---

## Denoising y comparación experimental

**Niveles de ruido y criterio de validación:** Se evalúan cuatro niveles de ruido gaussiano ($\sigma \in \{0.1, 0.3, 0.5, 0.7\}$), seleccionando el mejor modelo mediante el MSE medio de validación sobre los cuatro niveles.

| $\sigma$ | Noisy (`MSE` / `PSNR`) | CNN 10 ep (`MSE` / `PSNR`) | Dense 10 ep (`MSE` / `PSNR`) | CNN 30 ep (`MSE` / `PSNR`) | Dense 30 ep (`MSE` / `PSNR`) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `0.1` | `0.005432` / `22.65 dB` | `0.004792` / `23.19 dB` | `0.011017` / `19.58 dB` | `0.004098` / `23.87 dB` | `0.007692` / `21.14 dB` |
| `0.3` | `0.046625` / `13.31 dB` | `0.006588` / `21.81 dB` | `0.012589` / `19.00 dB` | `0.005971` / `22.24 dB` | `0.009471` / `20.24 dB` |
| `0.5` | `0.115571` / `9.37 dB` | `0.011085` / `19.55 dB` | `0.016513` / `17.82 dB` | `0.010411` / `19.83 dB` | `0.013651` / `18.65 dB` |
| `0.7` | `0.181273` / `7.42 dB` | `0.017933` / `17.46 dB` | `0.022275` / `16.52 dB` | `0.017164` / `17.65 dB` | `0.019667` / `17.06 dB` |

![Reconstrucción de denoising con CNN a sigma = 0.7 (30 épocas)](results/denoising_30epochs/CNN_sigma_0.7.png)

**Resultados positivos, negativos y épocas:** En ruido intenso ($\sigma = 0.7$), ambos modelos recuperan de forma notable los dígitos frente a la entrada degradada (`7.42 dB` de PSNR inicial frente a `17.65 dB` con CNN a `30` épocas y `17.06 dB` con Dense a `30` épocas). Como resultado negativo destacado, **el modelo denso empeora las imágenes en $\sigma = 0.1$** respecto a la entrada ruidosa (`0.011017` a `10` épocas y `0.007692` a `30` épocas frente a `0.005432` de `Noisy`), mientras que la CNN mejora el MSE y el PSNR en todos los niveles. Pasar de `10` a `30` épocas reduce el MSE de validación de `0.010345` a `0.009579` en CNN (`211.905` parámetros) y de `0.016010` a `0.012903` en Dense (`484.944` parámetros). En *denoising* a `30` épocas, CNN tarda `322,65 s` frente a `230,10 s` de Dense (y en superresolución `14→28` a `30` épocas, `211,45 s` frente a `162,31 s`), aunque estos tiempos no constituyen un *benchmark* riguroso.

---

## Reconocimiento, discusión y conclusiones

**Reconocimiento automático:** Un clasificador evaluado sobre `10.000` imágenes de test por nivel de ruido alcanza `0.9873` en imágenes limpias (`Clean`), mientras que en `Noisy` cae de `0.9861` ($\sigma = 0.1$) a `0.3921` ($\sigma = 0.7$). Con restauración **CNN**, el *accuracy* sube en $\sigma \ge 0.3$ (`0.9777` en $\sigma = 0.3$, `0.9611` en $\sigma = 0.5$ y `0.9181` en $\sigma = 0.7$), superando siempre a **Dense** (`0.9659`, `0.9582`, `0.9336` y `0.8809`), aunque en $\sigma = 0.1$ queda ligeramente por debajo de `Noisy` (`0.9861` frente a `0.9808`).

| $\sigma$ | Clean | Noisy | Restaurada CNN | Restaurada Dense | P01 Noisy / CNN | P02 Noisy / CNN |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0.1` | `0.9873` | `0.9861` | `0.9808` | `0.9659` | `1.00` / `1.00` | `1.00` / `1.00` |
| `0.3` | `0.9873` | `0.9686` | `0.9777` | `0.9582` | `0.80` / `0.90` | `1.00` / `0.90` |
| `0.5` | `0.9873` | `0.7491` | `0.9611` | `0.9336` | `0.80` / `1.00` | `0.80` / `0.90` |
| `0.7` | `0.9873` | `0.3921` | `0.9181` | `0.8809` | `0.60` / `0.70` | `0.40` / `0.60` |

![Reconocimiento automático](results/recognition/automatic.png)

**Resultados humanos (`P01` y `P02`):** En las `40` muestras por participante (`10` por nivel de $\sigma$), la media en imágenes ruidosas es `0.800` en **P01** y `0.800` en **P02**, mejorando tras la CNN hasta `0.900` en **P01** y `0.850` en **P02**. En $\sigma = 0.7$, la CNN eleva el acierto de `0.60` a `0.70` en **P01** y de `0.40` a `0.60` en **P02** (quien marca `6` entradas ruidosas como `-1` y `0` tras la CNN), mientras que en $\sigma = 0.3$ **P02** pasa de `1.00` en ruidoso a `0.90` con CNN.

![Resultados humanos P01](results/recognition/human_P01.png)
![Resultados humanos P02](results/recognition/human_P02.png)

**Justificación final, limitaciones y conclusión:** Elegimos la **CNN** por su superioridad consistente en MSE/PSNR, eficiencia de parámetros, mayor reconocimiento automático y mejora global humana. Como limitaciones: se ha utilizado una única semilla experimental; el tamaño latente cambia según la resolución de entrada y no se ha aislado experimentalmente su efecto; las configuraciones avanzadas se han entrenado durante `10` épocas y la comparación de arquitecturas y épocas se limita a los parámetros estudiados; con resoluciones extremadamente bajas o ruido muy alto pueden aparecer reconstrucciones con una identidad incorrecta; el criterio de validación de *denoising* es el MSE medio entre los cuatro niveles de ruido, por lo que los errores absolutos de los niveles altos pueden tener una influencia mayor; el experimento humano tiene una muestra pequeña y un posible efecto de memoria; los tiempos de ejecución no son un *benchmark* riguroso; y mejorar el error de reconstrucción no garantiza mejorar el reconocimiento. En conclusión, la CNN es la opción más sólida y equilibrada del estudio.
