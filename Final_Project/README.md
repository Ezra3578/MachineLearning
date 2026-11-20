# Proyecto final del Equipo 3

El sistema entrena un generador de imágenes, uno o dos detectores real/sintético y un evaluador. En modo `dqn`, cada rol tiene una política Double DQN con su propia recompensa. El generador elige cómo muestrear el espacio latente, cada detector decide si entrena con muestras recientes o con las de la ronda anterior y el evaluador decide cómo repartir su presupuesto de auditoría. El modo `fixed` alterna decisiones predefinidas mientras las redes de imagen siguen entrenando.

## Entorno y datos

Ejecuta los comandos desde la raíz del repositorio en PowerShell. Reutilizan el entorno ROCm del Workshop 2, comprobado en Python 3.11 con PyTorch `2.16.0a0+rocm10.3.0a20261116` y torchvision `0.30.0a0+rocm10.3.0a20261116`. El entrenamiento y las métricas de modelos requieren una GPU ROCm. Si hay varias, `--gpu-index` elige el dispositivo.

```powershell
$python = '.\Workshop_2\.venv-rocm\Scripts\python.exe'
& $python -m Final_Project.src.train --help
```

Fashion-MNIST se lee de los archivos IDX de W1 con los splits de W2. El entrenamiento reserva un 10 % de su split oficial para calcular recompensas. Los splits de validación y prueba quedan fuera de la actualización de los agentes. Para el dominio médico, el archivo `pneumoniamnist.npz` debe estar en `Workshop_6/data` o en la carpeta indicada mediante `--data-root`. El proyecto reutiliza los splits oficiales del archivo. [Preparación de PneumoniaMNIST en W6](../Workshop_6/README.md)

## Prueba de integración y reanudación

```powershell
& $python -m Final_Project.src.train --mode smoke --rounds 8 --out-dir Final_Project/output/check
& $python -m Final_Project.src.train --mode dqn --rounds 24 --batch-size 32 --checkpoint-every 12 --out-dir Final_Project/output/pilot
& $python -m Final_Project.src.train --mode dqn --rounds 48 --resume Final_Project/output/pilot/checkpoint_00000024.pt
```

Cada entrenamiento escribe acciones, recompensas y pérdidas por ronda, muestras y checkpoints numerados. `--rounds` indica el total acumulado al reanudar. Usa el último checkpoint de la corrida. Guarda los pesos, los optimizadores, el estado de las políticas y del replay, y los estados aleatorios necesarios para continuar. Cada corrida nueva requiere una carpeta de salida propia.

## Corridas completas de Fashion-MNIST

El siguiente bloque ejecuta tres condiciones por semilla, con 6.000 rondas por corrida. En el piloto de 180 rondas con lote 32 y dos detectores, Double DQN tardó 14,9 segundos y el control fijo 11,8 segundos en la RX 6600. La mediana después del arranque fue 0,064 s por ronda con Double DQN. Eso proyecta entre seis y siete minutos por corrida comparable y decenas de minutos para el bloque completo. Los tiempos pueden variar con los checkpoints y la carga de la GPU.

```powershell
$base = 'Final_Project/output/experiments'
foreach ($seed in 42,43,44) {
    & $python -m Final_Project.src.train --mode dqn --detectors 1 --seed $seed --rounds 6000 --checkpoint-every 1000 --out-dir "$base/dqn-one-$seed"
    if ($LASTEXITCODE -ne 0) { throw 'Falló dqn-one' }
    & $python -m Final_Project.src.train --mode dqn --detectors 2 --seed $seed --rounds 6000 --checkpoint-every 1000 --out-dir "$base/dqn-two-$seed"
    if ($LASTEXITCODE -ne 0) { throw 'Falló dqn-two' }
    & $python -m Final_Project.src.train --mode fixed --detectors 2 --seed $seed --rounds 6000 --checkpoint-every 1000 --out-dir "$base/fixed-two-$seed"
    if ($LASTEXITCODE -ne 0) { throw 'Falló fixed-two' }
}
```

Las condiciones con uno y dos detectores emplean la misma cantidad total de imágenes de actualización por ronda. Con dos detectores, el lote se divide y cada red recibe su propia actualización. Los controles adicionales son `--detector classical --detectors 1`, que usa regresión logística con rasgos de intensidad y bordes, y `--generator corruption`, que sustituye el GAN por transformaciones fijas. Conserva el presupuesto y la semilla al usar esos controles.

## Evaluación y figuras

```powershell
$checkpoints = @(
    "$base/dqn-two-42/checkpoint_00001000.pt"
    "$base/dqn-two-42/checkpoint_00006000.pt"
    "$base/fixed-two-42/checkpoint_00006000.pt"
)
& $python -m Final_Project.src.evaluate @checkpoints --split val --examples 512 --out-dir Final_Project/output/analysis
& $python -m Final_Project.src.plots Final_Project/output/analysis/cross_play.json --runs "$base/dqn-two-42" "$base/fixed-two-42"
```

El JSON muestra la tasa de engaño entre cada generador y cada detector, exactitud balanceada, cobertura de clases, distancia de Fréchet con el extractor de W2 y frecuencia de acciones. El crítico de W5 actúa como detector reservado en Fashion-MNIST. Las figuras muestran la matriz de enfrentamientos y las curvas de aprendizaje. Usa `--split test` después de elegir las configuraciones en validación.

## Aplicación médica

```powershell
& $python -m Final_Project.src.train --dataset pneumonia --mode dqn --rounds 3000 --checkpoint-every 500 --out-dir Final_Project/output/pneumonia
& $python -m Final_Project.src.medical Final_Project/output/pneumonia/checkpoint_00003000.pt --epochs 8 --out-dir Final_Project/output/medical
```

El generador médico se entrena condicionado a la etiqueta normal o neumonía. La evaluación compara dos clasificadores, uno entrenado con radiografías reales y otro con reales más sintéticas, con el mismo presupuesto. Selecciona cada umbral en validación y calcula sensibilidad, especificidad, valores predictivos y ROC-AUC sobre las 624 radiografías reales de prueba. También entrena un detector real/sintético independiente y mide el acuerdo con las etiquetas solicitadas al generador. Estas medidas corresponden al experimento de PneumoniaMNIST a 28 × 28.
