'use strict';

const spanishText = {
  intro: 'Elige un run y recorre sus ocho pasos. Compara las imágenes reales y sintéticas guardadas durante el entrenamiento.',
  dataHelp: 'Abre una carpeta para cargar juntos su rounds.jsonl y sus samples_*.png.',
  footerNote: 'Las imágenes son muestras de probe guardadas durante el entrenamiento.',
};

const englishText = {
  'Anatomía de una ronda': 'Anatomy of a round',
  'Explora una ronda del experimento Fashion-MNIST con datos reales y muestras guardadas del generador DCGAN.': 'Explore a Fashion-MNIST training round with recorded metrics and saved DCGAN samples.',
  'Laboratorio visual': 'Visual lab',
  Accesibilidad: 'Accessibility',
  Idioma: 'Language',
  'Activar modo oscuro': 'Switch to dark mode',
  'Activar modo claro': 'Switch to light mode',
  intro: 'Choose a run and follow its eight steps. Compare real and synthetic images saved during training.',
  dataHelp: 'Open a folder to load its rounds.jsonl and samples_*.png together.',
  footerNote: 'The images are probe samples saved during training.',
  'Registro de origen': 'Run source',
  'Run archivado': 'Archived run',
  'Cargando catálogo…': 'Loading run catalog…',
  'Cargar JSON': 'Load JSON',
  'Abrir carpeta': 'Open folder',
  'Registro activo': 'Active run',
  'Selección de ronda': 'Round selection',
  Ronda: 'Round',
  'Ronda {round}': 'Round {round}',
  Ir: 'Go',
  'Explorar las rondas del registro': 'Browse the recorded rounds',
  'Saltar a un checkpoint': 'Jump to a checkpoint',
  'Saltar al checkpoint de la ronda {round}': 'Jump to the round {round} checkpoint',
  'Simulación paso a paso': 'Step-by-step simulation',
  'Pasos de la ronda': 'Round steps',
  'La ronda': 'The round',
  Anterior: 'Previous',
  Siguiente: 'Next',
  Reproducir: 'Play',
  Pausar: 'Pause',
  'Visor de imágenes': 'Image viewer',
  'Imagen real': 'Real image',
  'Ejemplo anterior': 'Previous sample',
  'Ejemplo siguiente': 'Next sample',
  'Registro de la ronda': 'Round log',
  'Exactitud balanceada': 'Balanced accuracy',
  'Sintéticas aceptadas': 'Accepted synthetic images',
  'Precisión de auditoría': 'Audit precision',
  'Tiempo registrado': 'Recorded time',
  'Evolución del entrenamiento': 'Training history',
  'Vista de las métricas': 'Metrics view',
  'Media móvil': 'Moving average',
  'Por ronda': 'Per round',
  'Reproducción por rondas': 'Round playback',
  'Reproducir rondas': 'Play rounds',
  'Pausar rondas': 'Pause rounds',
  Velocidad: 'Speed',
  Lenta: 'Slow',
  Normal: 'Normal',
  Rápida: 'Fast',
  'Muy rápida': 'Very fast',
  'Ver el código en GitHub': 'View source on GitHub',
  'Ver los archivos del run': 'View run files',
  'Sin dato registrado': 'Not recorded',
  'Ruido normal': 'Normal noise',
  'Ruido recortado': 'Clipped noise',
  'Sintéticas de esta ronda': 'Synthetic images from this round',
  'Sintéticas de la ronda anterior': 'Synthetic images from the previous round',
  'Muestra al azar': 'Random sample',
  'Mayor error de reconstrucción': 'Highest reconstruction error',
  'Elegir las acciones': 'Choose actions',
  'Generar imágenes': 'Generate images',
  'Ajustar los detectores': 'Train the detectors',
  'Ajustar el generador': 'Train the generator',
  'Entrenar el autoencoder': 'Train the autoencoder',
  'Volver a medir el probe': 'Recheck the probe batch',
  'Auditar las sintéticas': 'Audit synthetic images',
  'Cerrar la ronda': 'Finish the round',
  'Detector clásico': 'Classical detector',
  'Detector clásico estandarizado': 'Standardized classical detector',
  'Selección de acciones': 'Action selection',
  '{count} de {total} imágenes': '{count} of {total} images',
  'La regla fija alterna las acciones disponibles de los agentes.': 'The fixed schedule alternates between the agents’ available actions.',
  'Cada agente elige una acción para generar, entrenar o auditar en esta ronda.': 'Each agent chooses an action for generating, training, or auditing in this round.',
  Generador: 'Generator',
  Evaluador: 'Evaluator',
  'Generador DCGAN': 'DCGAN generator',
  'Transformación de control': 'Control transformation',
  'Preparar imágenes sintéticas': 'Prepare synthetic images',
  'DCGAN convierte un vector latente en una imagen de 28 × 28. La salida de Tanh se usa para generar lotes de train y probe.': 'DCGAN converts a latent vector into a 28 × 28 image. The Tanh output is used to generate the training and probe batches.',
  'DCGAN convierte un vector latente y una etiqueta solicitada en una imagen de 28 × 28. La salida de Tanh se usa para generar lotes de train y probe.': 'DCGAN converts a latent vector and a requested label into a 28 × 28 image. The Tanh output is used to generate the training and probe batches.',
  'Este run de control aplica una transformación fija a imágenes reales para construir las sintéticas.': 'This control run applies a fixed transformation to real images to make synthetic ones.',
  'Entrada registrada': 'Recorded input',
  'Salida de Tanh': 'Tanh output',
  'Imagen de 28 × 28, un canal': '28 × 28 image, one channel',
  Origen: 'Source',
  'Imágenes reales transformadas': 'Transformed real images',
  'Aprender a distinguir': 'Learn to distinguish images',
  'Los detectores entrenan con train y comparan su desempeño sobre el mismo probe antes y después del ajuste.': 'The detectors train on the training batch and compare their performance on the same probe batch before and after the update.',
  'Exactitud balanceada después del ajuste': 'Balanced accuracy after the update',
  'Generador DCGAN + detectores': 'DCGAN generator + detectors',
  'Los detectores puntúan las nuevas imágenes de train. El gradiente pasa por ellos con sus pesos congelados y solo se actualizan los del generador.': 'The detectors score the new training images. The gradient passes through their frozen weights and updates the generator weights.',
  'La transformación fija se aplica en cada ronda. Este paso se omite en el control.': 'The same transformation is applied in every round. This update is skipped in the control run.',
  'Pérdida del generador': 'Generator loss',
  Actualización: 'Update',
  Omitida: 'Skipped',
  'Practicar la reconstrucción': 'Practice reconstruction',
  'El autoencoder practica reconstruyendo imágenes reales de train. El error de reconstrucción sirve para ajustar sus pesos.': 'The autoencoder practices reconstructing real training images. The reconstruction error is used to update its weights.',
  'Pérdida de reconstrucción en train': 'Training reconstruction loss',
  'Transformación fija + detectores': 'Fixed transformation + detectors',
  'DCGAN usa los mismos vectores de probe con sus pesos recién ajustados. Los detectores puntúan las nuevas imágenes. Los mosaicos de la ronda se guardan a partir de este lote.': 'DCGAN uses the same probe vectors with its updated weights. The detectors score the new images. The round’s image grids are saved from this batch.',
  'Los detectores puntúan las imágenes transformadas del probe y se cuentan las que pasan por reales.': 'The detectors score the transformed probe images, and the ones accepted as real are counted.',
  'Sintéticas aceptadas como reales': 'Synthetic images accepted as real',
  'Sintéticas casi repetidas': 'Near-duplicate synthetic images',
  'Desacuerdo entre detectores': 'Detector disagreement',
  'ConvAE + evaluador': 'ConvAE + evaluator',
  'Buscar centros ocultos': 'Find hidden centers',
  'El juego oculta el centro de una parte de las sintéticas. ConvAE calcula su error de reconstrucción. El evaluador revisa una muestra aleatoria o las imágenes con mayor error.': 'The game hides the centers of some synthetic images. ConvAE calculates reconstruction error. The evaluator checks a random sample or the images with the largest errors.',
  'Regla de auditoría': 'Audit rule',
  'Centros ocultos encontrados': 'Hidden centers found',
  'Error de reconstrucción en audit': 'Audit reconstruction error',
  'Game + políticas': 'Game + policies',
  'Guardar y seguir': 'Save and continue',
  'Game guarda el resumen de la ronda. La secuencia fija controla las acciones de la ronda siguiente.': 'Game saves the round summary. The fixed sequence controls the next round’s actions.',
  'Game registra el resumen de la ronda. Cuando hay Double DQN y suficientes ejemplos, se actualizan las políticas.': 'Game logs the round summary. When Double DQN is enabled and has enough examples, it updates the policies.',
  'Recompensa del generador': 'Generator reward',
  'Recompensa del evaluador': 'Evaluator reward',
  'Pérdida de la política del generador': 'Generator policy loss',
  'Sin muestra': 'No sample',
  'Este registro no trae mosaicos. Abre la carpeta del run para incluir sus samples_*.png.': 'This log has no image grids. Open the run folder to include its samples_*.png files.',
  'Mosaico de la ronda {round}': 'Image grid from round {round}',
  'Ejemplo {index} de {count}': 'Sample {index} of {count}',
  'Oclusión ilustrativa': 'Example occlusion',
  'Imagen generada por DCGAN': 'DCGAN-generated image',
  'Imagen transformada': 'Transformed image',
  'Ejemplo real del mosaico de este run': 'Real image from this run’s image grid',
  'Muestras de {run} guardadas en esta ronda.': 'Samples from {run} saved in this round.',
  'Ronda {round} sin mosaico. Se muestran ejemplos de {run}, ronda {checkpoint}.': 'Round {round} has no grid. Showing samples from {run}, round {checkpoint}.',
  'El recuadro ilustra la oclusión del centro.': 'The box illustrates the center occlusion.',
  'No se pudo abrir {file} como mosaico de este run.': 'Could not open {file} as an image grid for this run.',
  '{step} de {total}': '{step} of {total}',
  'Ronda {round}, paso {step}. {title}.': 'Round {round}, step {step}. {title}.',
  'Esa ronda no aparece en el registro. Usa el deslizador para ver las disponibles.': 'That round is missing from the log. Use the slider to browse the available rounds.',
  '1 registrada': '1 recorded',
  '{count} registradas': '{count} recorded',
  '{count} rondas': '{count} rounds',
  '1 ronda': '1 round',
  '{count} mosaicos': '{count} grids',
  '1 mosaico': '1 grid',
  'Leyendo el registro…': 'Reading the run log…',
  'No se pudo leer {file}.': 'Could not read {file}.',
  'No se pudo abrir el registro.': 'Could not open the run log.',
  'Selecciona un run': 'Select a run',
  'No se pudo leer el catálogo. Puedes abrir la carpeta de un run desde tu equipo.': 'Could not read the catalog. You can open a run folder from your device.',
  'Selecciona una carpeta con un solo rounds.jsonl o rounds.json.': 'Choose a folder containing one rounds.jsonl or rounds.json file.',
  'El archivo está vacío.': 'The file is empty.',
  'JSON inválido en la línea {line}.': 'Invalid JSON on line {line}.',
  'El archivo debe contener al menos una ronda.': 'The file must contain at least one round.',
  'Falta un número de ronda válido en el registro {index}.': 'Record {index} is missing a valid round number.',
  'La ronda {round} aparece más de una vez.': 'Round {round} appears more than once.',
  'Ronda {round}: revisa la acción del evaluador.': 'Round {round}: check the evaluator action.',
  'Ronda {round}: faltan las acciones de los detectores.': 'Round {round}: detector actions are missing.',
  'Ronda {round}: revisa la acción del generador.': 'Round {round}: check the generator action.',
  'Ronda {round}: se esperaba un número en {field}.': 'Round {round}: expected a number in {field}.',
  'Ronda {round}: revisa seconds y policy_losses.generator.': 'Round {round}: check seconds and policy_losses.generator.',
  'Detectores frente al generador': 'Detectors vs. generator',
  'Exactitud balanceada y tasa de engaño en el mismo eje.': 'Balanced accuracy and fool rate on the same scale.',
  'Tasa de engaño': 'Fool rate',
  'Recompensa por agente': 'Reward by agent',
  'Señal que recibió cada agente al cerrar la ronda.': 'Feedback each agent received at the end of the round.',
  'El registro no contiene recompensas por agente.': 'The log contains no agent rewards.',
  'Fracción de decisiones en que los detectores discrepan.': 'Share of decisions where the detectors disagree.',
  Desacuerdo: 'Disagreement',
  'Este run tiene un solo detector. El desacuerdo requiere dos o más.': 'This run has one detector. Disagreement requires two or more.',
  'Aprendizaje de la política (RL)': 'Policy learning (RL)',
  'Pérdida de Double DQN por agente desde su primera actualización.': 'Double DQN loss for each agent, starting with its first update.',
  'Este registro no contiene actualizaciones de Double DQN.': 'The log contains no Double DQN updates.',
  'Media móvil de {count} rondas.': '{count}-round moving average.',
  'Valores registrados por ronda.': 'Recorded values per round.',
  'Las curvas avanzan hasta la ronda seleccionada. Haz clic en una gráfica para cambiarla.': 'The curves stop at the selected round. Click a chart to change the round.',
  '{title} por ronda. Usa las flechas para cambiar de ronda.': '{title} by round. Use the arrow keys to change rounds.',
};

function savedPreference(key) {
  try { return localStorage.getItem(`demo-${key}`); }
  catch { return null; }
}

function savePreference(key, value) {
  try { localStorage.setItem(`demo-${key}`, value); }
  catch { /* The current page can still use the preference. */ }
}

let demoLanguage = savedPreference('language') === 'en' ? 'en' : 'es';
let demoTheme = savedPreference('theme') === 'dark' ? 'dark' : 'light';
const formatters = new Map();

function t(message, values = {}) {
  const dictionary = demoLanguage === 'en' ? englishText : spanishText;
  const text = Object.hasOwn(dictionary, message) ? dictionary[message] : message;
  return text.replace(/\{(\w+)\}/g, (placeholder, key) => Object.hasOwn(values, key) ? values[key] : placeholder);
}

function demoNumber(value, kind = 'round') {
  const key = `${demoLanguage}-${kind}`;
  if (!formatters.has(key)) {
    const options = { round: {}, percent: { style: 'percent', maximumFractionDigits: 1 },
      decimal: { maximumFractionDigits: 4 }, chart: { maximumSignificantDigits: 4 } };
    formatters.set(key, new Intl.NumberFormat(demoLanguage === 'en' ? 'en-US' : 'es-CO', options[kind]));
  }
  return formatters.get(key).format(value);
}

class DemoMessage extends Error {
  constructor(key, values = {}) {
    super(t(key, values));
    this.key = key;
    this.values = values;
  }
}

function localizeText(element, message) {
  element.dataset.i18n = message;
  element.textContent = t(message);
}

const preferencesMenu = document.getElementById('preferences');
const languageControl = document.getElementById('language-control');
const themeControl = document.getElementById('theme-control');

function applyPreferences() {
  document.documentElement.lang = demoLanguage;
  document.documentElement.dataset.theme = demoTheme;
  document.title = t('Anatomía de una ronda');
  document.querySelector('meta[name="description"]').content = t('Explora una ronda del experimento Fashion-MNIST con datos reales y muestras guardadas del generador DCGAN.');
  document.querySelectorAll('[data-i18n]').forEach((element) => { element.textContent = t(element.dataset.i18n); });
  document.querySelectorAll('[data-i18n-label]').forEach((element) => element.setAttribute('aria-label', t(element.dataset.i18nLabel)));
  languageControl.value = demoLanguage;
  themeControl.textContent = t(demoTheme === 'dark' ? 'Activar modo claro' : 'Activar modo oscuro');
  document.dispatchEvent(new Event('demo-preferences'));
}

languageControl.addEventListener('change', () => {
  demoLanguage = languageControl.value;
  savePreference('language', demoLanguage);
  applyPreferences();
});
themeControl.addEventListener('click', () => {
  demoTheme = demoTheme === 'dark' ? 'light' : 'dark';
  savePreference('theme', demoTheme);
  applyPreferences();
});
document.addEventListener('keydown', (event) => {
  if (event.key !== 'Escape' || !preferencesMenu.open) return;
  preferencesMenu.open = false;
  preferencesMenu.querySelector('summary').focus();
});
document.addEventListener('pointerdown', (event) => {
  if (preferencesMenu.open && !preferencesMenu.contains(event.target)) preferencesMenu.open = false;
});

applyPreferences();
