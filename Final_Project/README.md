# Proyecto final del Equipo 3

El sistema aprende a generar imágenes, distinguirlas de imágenes reales y priorizar una auditoría de reconstrucción. En Fashion-MNIST se comparan nueve corridas de 6.000 rondas con uno o dos discriminadores y políticas Double DQN o fijas, y extensiones con cuatro detectores y seis semillas. Se cruzan generadores y detectores de distintas etapas. PneumoniaMNIST pone a prueba la distinguibilidad de las radiografías generadas y su efecto al entrenar un clasificador de neumonía.

[Informe final](group3_final_project.pdf) · [Resultados agregados](results/figures/metrics.json) · [Figuras](results/figures/) · [Corridas y checkpoints](results/runs/) · [Repositorio del artículo](https://github.com/Jhojan98/tex-team3-machine-learning) · Video (5 a 10 min): **pendiente, se enlazará aquí cuando se publique**

Los cuatro documentos que forman el informe, en [`documents/`](documents/): [1. Diseño del sistema](documents/group3_1_system_design.pdf), [2. Resultados experimentales y análisis](documents/group3_2_experimental_results.pdf), [3. Análisis multiagente](documents/group3_3_multiagent_analysis.pdf) y [4. Integración y validación en el dominio](documents/group3_4_domain_integration.pdf).

## Resultados

- **Fashion-MNIST.** La exactitud balanceada de los dos discriminadores con DQN aumentó del 50,6 % al 61,5 % entre las primeras y las últimas 1.000 rondas. Los generadores tardíos recuperaron parte de la tasa de engaño ante detectores congelados. La distancia de Fréchet aumentó de 2,065 en el generador inicial de W5 a 4,689 en la condición de dos detectores con DQN. La precisión de auditoría también cayó, del 32,4 % al 27,5 % en esa condición.
- **Experimentos añadidos.** Con 1, 2 y 4 detectores, la exactitud balanceada tardía baja de 72,5 % a 61,5 % y a 53,8 %, y la distancia de Fréchet baja de 5,55 a 4,69 y a 3,92. Con seis semillas, DQN×2 y Fixed×2 no se distinguen (diferencia de +0,2 puntos, intervalo del 95 % de −2,1 a +2,5). Con tres generadores médicos, el cambio medio del AUC al añadir sintéticos es −0,0070 (−0,0132, −0,0051 y −0,0027 por generador). El detalle está en `results/figures/metrics.json` y en los documentos 2 a 4.
- **PneumoniaMNIST.** El detector independiente alcanzó 1,000 de ROC-AUC redondeada. Con el mismo presupuesto de entrenamiento, el AUC del clasificador fue 0,9757 con datos reales, 0,9625 al agregar sintéticos y 0,9698 al agregar remuestreo real con las mismas proporciones por clase. Esas cifras son del primer generador médico; con tres generadores entrenados con semillas distintas, el cambio medio es −0,0070 (−0,0132, −0,0051 y −0,0027 por generador), y los controles del primer generador se evaluaron con otra versión de PyTorch (ver «Repetir evaluación o entrenamiento»).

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

Para comprobar el origen de las cifras, `results/runs/experiments` contiene los logs y checkpoints de las nueve corridas principales y seis ablaciones, y los de las extensiones (cuatro detectores, detector clásico normalizado, semillas 45 a 47 y generadores médicos 43 y 44). Las carpetas `fashion-val-*`, `fashion-test-*` y `ablation-test-*` contienen los resultados de los cruces entre generadores y detectores. `pneumonia` contiene el juego médico y `medical-*` guarda los resultados, pesos y puntuaciones reales de prueba de cada evaluación. Los checkpoints de entrenamiento incluyen las políticas y sus redes objetivo, optimizadores y estados aleatorios. Solo se conservan los que algún resultado usa: las nueve corridas principales tienen sus seis checkpoints (1.000 a 6.000), las de cuatro detectores los de las rondas 1.000, 3.000 y 6.000, los juegos médicos el de la ronda 3.000, las ablaciones el de la ronda 1.000 y las semillas 45 a 47 solo sus logs y resúmenes. Reanudar o reevaluar una de esas corridas desde un checkpoint borrado exige volver a entrenarla.

## Repetir evaluación o entrenamiento

Instala un par compatible de PyTorch y torchvision según el equipo. `--device auto` elige CUDA o ROCm cuando PyTorch detecta el acelerador, y usa CPU en los demás casos. Para un entorno de CPU, agrega PyTorch al entorno de la sección anterior:

```powershell
& $python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

Las corridas del informe usaron Windows, Radeon RX 6600 (`gfx1032`), Python 3.11.9, PyTorch `2.16.0a0+rocm10.3.0a20261116` y torchvision `0.30.0a0+rocm10.3.0a20261116` en la primera entrega (nueve corridas principales, controles de un oponente y primer generador médico), y PyTorch `2.15.0+rocm10.3.0a20261201` y torchvision `0.29.2+rocm10.3.0a20261201` en las extensiones (cuatro detectores, detector clásico normalizado, semillas 45 a 47 y generadores médicos 43 y 44), con el entorno de [`requirements-rocm-freeze.txt`](requirements-rocm-freeze.txt), NumPy 2.2.6, scikit-learn 1.9.1 y Matplotlib 3.11.2. Con el entorno ROCm del equipo se puede definir `$python = '.\Workshop_2\.venv-rocm\Scripts\python.exe'`. La [guía de TheRock](https://github.com/ROCm/TheRock/blob/main/RELEASES.md#installing-pytorch) describe la instalación en un equipo compatible y su [matriz de GPU](https://github.com/ROCm/TheRock/blob/main/SUPPORTED_GPUS.md#amd-radeon---windows) enumera el soporte de `gfx1032`. Las compilaciones nocturnas pueden rotar. Cambiar de backend puede cambiar el muestreo, los resultados numéricos y los tiempos.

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

## Tiempos de reproducción en CPU

Medidos en un portátil con 4 hilos de CPU (sin GPU): unos 0,5 s por ronda con 1, 2 o 4 detectores. Una corrida de 6.000 rondas tarda unos 50 min.

| Qué | Tiempo aproximado en CPU |
|---|---|
| `-Stage saved` (figuras, `metrics.json` y tablas desde las corridas guardadas) | 30 s a 1 min |
| `pytest Final_Project` / `-m slow` | 30 s / 1 min |
| Calidad por checkpoint (9 corridas), Q-valores, robustez y línea base W1 | 9 + 0,2 + 1 + 4 min |
| `-Stage evaluate` | decenas de minutos |
| `-Stage full` (63.000 rondas) | unas 9 h |
| `-Stage extended` (E1 a E3, 27.000 rondas, más evaluaciones) | unas 4 h |

En la RX 6600 una corrida principal tardó unos 5 minutos. Las versiones exactas del entorno ROCm del equipo están en [`requirements-rocm-freeze.txt`](requirements-rocm-freeze.txt).

## Prueba de integración y reanudación

```powershell
& $python -m Final_Project.src.train --device cpu --mode dqn --rounds 12 --checkpoint-every 12 --out-dir Final_Project/output/pilot-repro
& $python -m Final_Project.src.train --device cpu --mode dqn --rounds 24 --resume Final_Project/output/pilot-repro/checkpoint_00000012.pt
```

`--rounds` indica el total acumulado al reanudar. Usa el último checkpoint de la corrida y el mismo backend. Con la misma semilla, la corrida reanudada escribe el mismo log que una corrida de 24 rondas sin interrupción (lo comprueba `pytest`). El antiguo modo `smoke` y `environment/fashion.py` se retiraron: el flujo de integración usa ahora el mismo `Game` que el entrenamiento. Las corridas de entrenamiento reservan un 10 % interno para recompensas.

## Pruebas automáticas

```powershell
& $python -m pip install -r Final_Project/requirements-dev.txt
& $python -m pytest Final_Project            # rápidas, en CPU (menos de un minuto)
& $python -m pytest Final_Project -m slow    # reconstruye todos los agregados guardados y compara el hash de metrics.json
```

Las pruebas comprueban el enmascarado de acciones ilegales en Double DQN, `roc` y `frechet` con valores conocidos, una partida corta de cada condición (1, 2 y 4 detectores, clásico, clásico normalizado, sin GAN y agenda fija), el ida y vuelta de un checkpoint y de `rounds.jsonl`, la reanudación de 12 a 24 rondas, el cruce con cuatro detectores, la línea base W1 y los equilibrios de juegos con solución conocida. Necesitan los datos de Fashion-MNIST de W1 y W2 y los checkpoints de W2 y W5; sin ellos esas pruebas se omiten.

## Código por módulo

| Módulo | Contenido |
|---|---|
| `src/agents/roles.py` | Los tres agentes (generador, detector, evaluador) con `perceive`, `act` y `learn`. |
| `src/agents/models.py` | Detectores (SmallCNN, strided de W5, MLP, residual y logístico con o sin estandarización), generador y autoencoder. |
| `src/agents/policy.py` | Double DQN con buffer de repetición. |
| `src/environment/learning.py` | `Game`: orden de la ronda, flujos aleatorios y checkpoints. |
| `src/train.py`, `src/learning_run.py` | Línea de comandos, entrenamiento y reanudación (`--detectors 1\|2\|4`, `--detector neural\|classical\|classical-scaled`). |
| `src/evaluate.py`, `src/medical.py` | Evaluación offline en Fashion-MNIST y experimento médico. |
| `src/baseline_w1.py` | Línea base de W1 con scikit-learn (logística, bosque aleatorio y boosting) sobre 7 rasgos y sobre píxeles con PCA. |
| `src/offline_probes.py`, `src/game_analysis.py` | Q-valores y robustez de los checkpoints guardados; juego empírico (Nash, explotabilidad, Pareto), calidad en el tiempo y dinámica del juego médico. |
| `src/analyze.py`, `src/report_tables.py` | Agregados, figuras, `metrics.json` y tablas LaTeX. |
| `src/plots.py` | Gráficas de depuración que el informe no usa. |

## Experimentos añadidos (etapa `extended`)

`reproduce.ps1 -Stage extended` entrena y evalúa los experimentos E1 a E3 del plan (cuatro detectores, juego médico con las semillas 43 y 44, detector clásico normalizado) y, con `-IncludeE4`, las semillas 45 a 47 de `dqn-two` y `fixed-two`. Escribe en `results/runs` y rechaza las carpetas que ya existen. Añade experimentos sobre las corridas principales archivadas, que deben estar en `results/runs`. Con `-Resume` omite las carpetas completas y se puede ejecutar sobre el árbol actual sin reentrenar nada; una carpeta incompleta detiene la ejecución y hay que borrarla antes. También ejecuta, en CPU, la línea base de W1, la calidad de cada checkpoint, los Q-valores y la robustez. Luego reagrega: `analyze` solo añade `scaling`, `six_seeds`, `medical_generators`, `ablations_extended`, `game_analysis` y `baseline_w1` a `metrics.json` cuando existen sus corridas.

```powershell
& .\Final_Project\reproduce.ps1 -Python $python -Stage extended -Output Final_Project/output/extended
```

## Construir el informe y los cuatro documentos

```powershell
& .\Final_Project\build_report.ps1 -All
```

Compila el informe final y, desde las mismas secciones, los documentos 1 a 4 (`Final_Project/documents/`). Falla si algún PDF queda fuera del rango de páginas de la guía o si hay referencias sin resolver. Las particiones oficiales de validación y prueba quedan fuera de las actualizaciones del juego. Consulta la sección de implementación del informe para ver las recompensas, los hiperparámetros y el orden de las actualizaciones.
