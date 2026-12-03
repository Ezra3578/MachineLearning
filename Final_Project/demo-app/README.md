# Anatomía de una ronda

Demo web del proyecto final. El menú **Run archivado** reúne los registros de Fashion-MNIST y PneumoniaMNIST de `Final_Project/results/runs/`. El visor carga el `rounds.jsonl` y los `samples_*.png` del run seleccionado.

## Ejecutar localmente

Desde la raíz de `MachineLearning`, con Python 3:

```powershell
python -m http.server 8000 --bind 127.0.0.1 --directory Final_Project
```

Abre [localhost:8000/demo-app/](http://127.0.0.1:8000/demo-app/). El servidor expone la página y los resultados desde el mismo checkout. La demo usa HTML, CSS y JavaScript y puede ejecutarse sin conexión.

## Elegir los datos

- **Run archivado** combina el registro y los mosaicos de la misma carpeta. Si falta el mosaico de la ronda seleccionada, usa el último checkpoint anterior disponible o el primero si la ronda es más temprana. El visor indica el número de ronda de la imagen.
- **Abrir carpeta** permite seleccionar una carpeta local con un solo `rounds.jsonl` o `rounds.json`, sus mosaicos `samples_*.png` y, opcionalmente, un `summary.json` con la configuración. La página lee los archivos en tu navegador.
- **Cargar JSON** permite revisar solo los datos de un `.jsonl` o un `.json` con un arreglo de rondas, una sola ronda o el arreglo en `rows` o `rounds`. Para ver los mosaicos de ese registro, usa **Abrir carpeta**.

## Idioma y apariencia

Abre **Accesibilidad** en el encabezado para elegir Español o English y alternar entre modo claro y oscuro. El navegador guarda las dos preferencias.

## Leer las gráficas históricas

**Evolución del entrenamiento** compara la exactitud balanceada con la tasa de engaño y muestra las recompensas por agente, el desacuerdo entre detectores y las pérdidas de Double DQN cuando están disponibles. Puedes alternar entre los valores por ronda y una media móvil cuya ventana se ajusta al run. Las curvas avanzan hasta la ronda del visor. Haz clic en una gráfica o usa las flechas cuando tenga el foco para cambiar la ronda seleccionada.

**Reproducir rondas** recorre el historial desde la ronda actual. Si estás al final, vuelve a la primera. Puedes pausar o cambiar la velocidad durante la reproducción. El botón **Reproducir** del visor sigue recorriendo los ocho pasos de una sola ronda.

## Actualizar el catálogo

Si agregas resultados a `Final_Project/results/runs/`, actualiza el menú desde la raíz del repositorio:

```powershell
python Final_Project/demo-app/generar-catalogo.py
```

El script genera `catalogo.json` con los nombres, el dataset, la configuración básica y los mosaicos disponibles. Las imágenes y logs se leen desde sus carpetas originales.
