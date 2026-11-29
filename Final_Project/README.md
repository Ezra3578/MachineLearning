# Proyecto final del Equipo 3

El sistema aprende a generar imágenes, distinguirlas de imágenes reales y priorizar una auditoría de reconstrucción. En Fashion-MNIST se comparan nueve corridas de 6.000 rondas con uno o dos discriminadores y políticas Double DQN o fijas. Se cruzan generadores y detectores de distintas etapas. PneumoniaMNIST pone a prueba la distinguibilidad de las radiografías generadas y su efecto al entrenar un clasificador de neumonía.

[Informe final](group3_final_project.pdf) · [Resultados agregados](results/figures/metrics.json) · [Figuras](results/figures/) · [Corridas y checkpoints](results/runs/) · [Repositorio del artículo](https://github.com/Jhojan98/tex-team3-machine-learning)

## Resultados

- **Fashion-MNIST.** La exactitud balanceada de los dos discriminadores con DQN aumentó del 50,6 % al 61,5 % entre las primeras y las últimas 1.000 rondas. Los generadores tardíos recuperaron parte de la tasa de engaño ante detectores congelados. La distancia de Fréchet aumentó de 2,065 en el generador inicial de W5 a 4,689 en la condición de dos detectores con DQN. La precisión de auditoría también cayó, del 32,4 % al 27,5 % en esa condición.
- **PneumoniaMNIST.** El detector independiente alcanzó 1,000 de ROC-AUC redondeada. Con el mismo presupuesto de entrenamiento, el AUC del clasificador fue 0,9757 con datos reales, 0,9625 al agregar sintéticos y 0,9698 al agregar remuestreo real con las mismas proporciones por clase. Las tres semillas de clasificación comparten el mismo generador médico entrenado.

## Reproducir tablas y figuras a partir de las corridas guardadas

Ejecuta desde la raíz del repositorio en PowerShell. Este paso usa Python 3.11 y los archivos versionados. Puede ejecutarse sin PyTorch, GPU ni descarga de datos.

```powershell
python -m venv .venv
$python = '.\.venv\Scripts\python.exe'
& $python -m pip install -r Final_Project/requirements.txt
& .\Final_Project\reproduce.ps1 -Python $python -Stage saved -Output Final_Project/output/rebuild
```

El comando escribe figuras, métricas y tablas LaTeX en `output/rebuild`. El fuente del artículo está en `Final_Project/main.tex` del repositorio LaTeX, en la rama `codex/final-project-report` (commit `90dea76`). Ese repositorio contiene también la bibliografía, las tablas y las figuras usadas por el PDF. Para compilarlo necesitas ambos repositorios en local y TeX Live o MiKTeX con `pdflatex`, `bibtex`, `IEEEtran` y `stfloats`.

Desde la raíz de MachineLearning, ejecuta el siguiente comando. El script busca el artículo en el repositorio LaTeX hermano o en su directorio de trabajo `tex-team3-machine-learning-final-project`. Si lo tienes en otra ruta, indica la carpeta que contiene `main.tex` mediante `-Source`.

```powershell
& .\Final_Project\build_report.ps1
```

Para comprobar el origen de las cifras, `results/runs/experiments` contiene los logs y checkpoints de las nueve corridas principales y seis ablaciones. Las carpetas `fashion-val-*`, `fashion-test-*` y `ablation-test-*` contienen los resultados de los cruces entre generadores y detectores. `pneumonia` contiene el juego médico y `medical-*` guarda los resultados, pesos y puntuaciones reales de prueba de cada evaluación. Los checkpoints de entrenamiento incluyen las políticas y sus redes objetivo, optimizadores y estados aleatorios.

## Repetir evaluación o entrenamiento

Instala un par compatible de PyTorch y torchvision según el equipo. `--device auto` elige CUDA o ROCm cuando PyTorch detecta el acelerador, y usa CPU en los demás casos. Para un entorno de CPU, agrega PyTorch al entorno de la sección anterior:

```powershell
& $python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

Las corridas del informe usaron Windows, Radeon RX 6600 (`gfx1032`), Python 3.11.9, PyTorch `2.16.0a0+rocm10.3.0a20261116`, torchvision `0.30.0a0+rocm10.3.0a20261116`, NumPy 2.2.6, scikit-learn 1.9.1 y Matplotlib 3.11.2. Con el entorno ROCm del equipo se puede definir `$python = '.\Workshop_2\.venv-rocm\Scripts\python.exe'`. La [guía de TheRock](https://github.com/ROCm/TheRock/blob/main/RELEASES.md#installing-pytorch) describe la instalación en un equipo compatible y su [matriz de GPU](https://github.com/ROCm/TheRock/blob/main/SUPPORTED_GPUS.md#amd-radeon---windows) enumera el soporte de `gfx1032`. Las compilaciones nocturnas pueden rotar. Cambiar de backend puede cambiar el muestreo, los resultados numéricos y los tiempos.

Fashion-MNIST se lee de los IDX de W1 con los índices estratificados 70/15/15 de W2. Los pesos de referencia de W2, W4 y W5 están versionados. Para el dominio médico, descarga el archivo de 28 × 28 en la carpeta esperada y verifica su huella. También puedes indicar otra carpeta con `-DataRoot`. [Distribución oficial en Zenodo](https://zenodo.org/records/10519652)

```powershell
New-Item -ItemType Directory -Force Workshop_6/data | Out-Null
$medicalData = 'Workshop_6/data/pneumoniamnist.npz'
if (-not (Test-Path $medicalData)) {
    Invoke-WebRequest 'https://zenodo.org/records/10519652/files/pneumoniamnist.npz?download=1' -OutFile $medicalData
}
if ((Get-FileHash $medicalData -Algorithm MD5).Hash -ne '28209EDA62FECD6E6A2D98B1501BB15F') {
    throw 'La huella del archivo PneumoniaMNIST no coincide.'
}
```

Repite las evaluaciones con los modelos guardados o genera todas las corridas en directorios nuevos:

```powershell
& .\Final_Project\reproduce.ps1 -Python $python -Stage evaluate -Output Final_Project/output/reeval
& .\Final_Project\reproduce.ps1 -Python $python -Stage full -Output Final_Project/output/full
```

`evaluate` repite los cruces de Fashion-MNIST para lotes de 1.024 imágenes reales, entrena los clasificadores médicos de cada semilla y calcula diferencias de AUC con bootstrap pareado. `full` también entrena las tres condiciones principales y dos ablaciones a semillas 42, 43 y 44, y el juego médico a semilla 42. En la RX 6600, una corrida principal tardó unos cinco minutos, y el bloque completo requiere cerca de una hora. Usa `-Device cpu` para comprobaciones cortas si no hay GPU.

## Prueba de integración y reanudación

```powershell
& $python -m Final_Project.src.train --mode smoke --rounds 8 --out-dir Final_Project/output/check-repro
& $python -m Final_Project.src.train --device cpu --mode dqn --rounds 12 --checkpoint-every 12 --out-dir Final_Project/output/pilot-repro
& $python -m Final_Project.src.train --device cpu --mode dqn --rounds 24 --resume Final_Project/output/pilot-repro/checkpoint_00000012.pt
```

`--rounds` indica el total acumulado al reanudar. Usa el último checkpoint de la corrida y el mismo backend. La prueba `smoke` usa componentes congelados de los talleres para revisar el flujo. Las corridas de entrenamiento reservan un 10 % interno para recompensas. Las particiones oficiales de validación y prueba quedan fuera de las actualizaciones del juego. Consulta la sección de implementación del informe para ver las recompensas, los hiperparámetros y el orden de las actualizaciones.
