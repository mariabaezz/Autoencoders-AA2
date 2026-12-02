# Autoencoders de Denoising y Superresolución en MNIST

**Autores:** María Báez y Aday Rosillo

## Objetivos
- Implementar y comparar arquitecturas **CNN** y **Dense** para superresolución y eliminación de ruido gaussiano (*denoising*) sobre MNIST.
- Analizar el impacto de resoluciones (`14×14`, `7×7`, `4×4`), niveles de ruido ($\sigma \in \{0.1, 0.3, 0.5, 0.7\}$), configuraciones avanzadas y número de épocas (`10` y `30`).
- Evaluar las reconstrucciones mediante métricas cuantitativas, figuras visuales, reconocimiento automático y experimento humano (`P01` y `P02`) para justificar la elección de la CNN.

## Estructura del repositorio
- **Seis notebooks finales** de experimentos de superresolución, *denoising* y reconocimiento (`Superresolucion_AA2.ipynb`, `Superresolucion_30epochs.ipynb`, `Superresolucion_Avanzada_AA2.ipynb`, `Denoising_AA2.ipynb`, `Denoising_30epochs.ipynb` y `Reconocimiento_AA2.ipynb`).
- **Carpetas de resultados** separadas por experimento y épocas (`10` y `30`), con CSV de métricas e históricos, curvas de entrenamiento/validación, figuras de reconstrucción de 3 filas (objetivo, degradada, reconstrucción), `automatic.png` y resultados humanos (`P01` y `P02`).
- **Modelos entrenados** guardados en disco.
- Documentación (`README.md`, `requirements.txt` y memoria del trabajo).

## Instalación de dependencias
Crea y activa tu entorno virtual de Python y ejecuta:
`python -m pip install -r requirements.txt`

## Instrucciones de ejecución y los seis notebooks
Los modelos entrenados y los resultados ya están guardados en el repositorio, por lo que **no es necesario repetir los entrenamientos** para consultar los resultados. Si vuelves a ejecutar los notebooks de entrenamiento, **pueden sobrescribir sus respectivas carpetas de resultados**. Los resultados guardados corresponden a las ejecuciones originales, y posteriormente se han realizado pequeñas modificaciones de limpieza y portabilidad del código sin que se hayan repetido todos los entrenamientos tras esas modificaciones.

1. `Superresolucion_AA2.ipynb`: superresolución básica (`14→28` y `7→28`) con CNN y Dense durante 10 épocas.
2. `Superresolucion_30epochs.ipynb`: superresolución básica (`14→28` y `7→28`) con CNN y Dense durante 30 épocas.
3. `Superresolucion_Avanzada_AA2.ipynb`: configuraciones avanzadas de superresolución (`4→28` y `7→14`) entrenadas durante 10 épocas.
4. `Denoising_AA2.ipynb`: *denoising* multi-ruido ($\sigma \in \{0.1, 0.3, 0.5, 0.7\}$) con CNN y Dense durante 10 épocas.
5. `Denoising_30epochs.ipynb`: *denoising* multi-ruido ($\sigma \in \{0.1, 0.3, 0.5, 0.7\}$) con CNN y Dense durante 30 épocas.
6. `Reconocimiento_AA2.ipynb`: evaluación del clasificador automático (`automatic.csv` / `automatic.png`) y ejecución/resumen del experimento humano (`P01` y `P02`).

## Ubicación de métricas, figuras y modelos
- **Métricas y curvas:** archivos CSV de métricas e históricos de entrenamiento y gráficas de entrenamiento/validación en sus respectivas carpetas de resultados (separadas por experimento y `10` o `30` épocas).
- **Figuras de reconstrucción y reconocimiento:** reconstrucciones de 3 filas (objetivo, degradada, reconstrucción) y `automatic.png` en las carpetas de resultados correspondientes.
- **Modelos:** checkpoints/pesos de los modelos entrenados guardados en su carpeta correspondiente.

## Resumen de resultados principales
- **Selección de modelo:** la **CNN** supera a **Dense** en reconstrucción, eficiencia de parámetros, reconocimiento automático y mejora global humana.
- **Superresolución:** `14→28` y `7→28` mejoran al pasar de 10 a 30 épocas; `7→14` rinde con bajo error en 10 épocas y `4→28` evidencia las limitaciones de la compresión extrema.
- **Denoising y reconocimiento:** en $\sigma = 0.7$, la CNN mejora notablemente el PSNR (`17.65 dB` a 30 épocas frente a `7.42 dB` en entrada ruidosa) y el *accuracy* automático (`0.9181` frente a `0.3921`), mientras que en $\sigma = 0.1$ el modelo denso empeora las imágenes respecto a la entrada ruidosa. En el experimento humano, la media sube de `0.800` a `0.900` en **P01** y de `0.800` a `0.850` en **P02**.

## Instrucciones para el experimento humano
1. Haz `git pull` y prepara el entorno con `requirements.txt`.
2. Abre `Reconocimiento_AA2.ipynb` y completa la sesión correspondiente a **P02**.
3. Guarda y sube los tres archivos de resultados de **P02** junto con los de **P01** ya presentes.
