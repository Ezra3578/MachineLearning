'use strict';

const find = (id) => document.getElementById(id);
const archive = new URL(window.DEMO_ARCHIVE_BASE, location.href);
const repository = 'https://github.com/Ezra3578/MachineLearning';
const percentages = new Intl.NumberFormat('es-CO', { style: 'percent', maximumFractionDigits: 1 });
const decimals = new Intl.NumberFormat('es-CO', { maximumFractionDigits: 4 });
const percent = (value) => percentages.format(value);
const decimal = (value) => Number.isFinite(value) ? decimals.format(value) : 'Sin dato registrado';
const labels = {
  normal: 'Ruido normal', clipped: 'Ruido recortado',
  current: 'Sintéticas de esta ronda', replay: 'Sintéticas de la ronda anterior',
  uniform: 'Muestra al azar', highest_error: 'Mayor error de reconstrucción',
};
const datasets = { fashion: 'Fashion-MNIST', pneumonia: 'PneumoniaMNIST' };
const headings = [
  'Elegir las acciones', 'Generar imágenes', 'Ajustar los detectores', 'Ajustar el generador',
  'Entrenar el autoencoder', 'Volver a medir el probe', 'Auditar las sintéticas', 'Cerrar la ronda',
];
const state = { run: null, index: 0, step: 0, sample: 0, timer: null, request: 0, drawing: 0 };
const catalog = new Map();
const imageCache = new Map();
const runSelect = find('run-select');
const roundInput = find('round-input');
const roundRange = find('round-range');
const canvases = [find('real-image'), find('generated-image')];
const monitors = document.querySelector('.monitors');
const sampleControls = document.querySelector('.sample-controls');
const history = new RoundHistory(find('history'), (index, fromPlayback) => selectIndex(index, fromPlayback));

function describeRound(row, run) {
  const { actions, metrics, rewards, model_losses: losses, policy_losses: policies } = row;
  const detectors = Object.entries(DETECTOR_NAMES).filter(([key]) => Object.hasOwn(actions, key));
  const detectorActions = detectors.map(([key, name]) => [name, labels[actions[key]]]);
  const detectorNames = detectors.map(([, name]) => name).join(' + ');
  const usesGan = Object.hasOwn(actions, 'generator');
  const fixed = run.mode === 'fixed';
  const policy = fixed ? 'Fixed schedule' : run.mode === 'dqn' ? 'Double DQN' : 'Selección de acciones';
  const batch = run.batchSize;
  const auditCount = Number.isSafeInteger(batch) && batch > 0 ? Math.max(1, Math.floor(batch / 4)) : null;
  const auditResult = auditCount ? `${Math.round(rewards.evaluator * auditCount)} de ${auditCount} imágenes` : percent(rewards.evaluator);
  return [
    ['policy', policy, 'Elegir las acciones', fixed
      ? 'La regla fija alterna las acciones disponibles de los agentes.'
      : 'Cada agente elige una acción para generar, entrenar o auditar en esta ronda.', [
      ...(usesGan ? [['Generador', labels[actions.generator]]] : []), ...detectorActions, ['Evaluador', labels[actions.evaluator]],
    ]],
    ['gan', usesGan ? 'Generador DCGAN' : 'Transformación de control', 'Preparar imágenes sintéticas', usesGan
      ? `DCGAN convierte un vector latente${run.dataset === 'pneumonia' ? ' y una etiqueta solicitada' : ''} en una imagen de 28 × 28. La salida de Tanh se usa para generar lotes de train y probe.`
      : 'Este run de control aplica una transformación fija a imágenes reales para construir las sintéticas.', usesGan
      ? [['Entrada registrada', labels[actions.generator]], ['Salida de Tanh', 'Imagen de 28 × 28, un canal']]
      : [['Origen', 'Imágenes reales transformadas']]],
    ['detector', detectorNames, 'Aprender a distinguir', 'Los detectores entrenan con train y comparan su desempeño sobre el mismo probe antes y después del ajuste.', [
      ...detectorActions, ['Exactitud balanceada después del ajuste', percent(metrics.detector_accuracy)],
    ]],
    ['gan', usesGan ? 'Generador DCGAN + detectores' : 'Transformación de control', 'Ajustar el generador', usesGan
      ? 'Los detectores puntúan las nuevas imágenes de train. El gradiente pasa por ellos con sus pesos congelados y solo se actualizan los del generador.'
      : 'La transformación fija se aplica en cada ronda. Este paso se omite en el control.', usesGan
      ? [['Pérdida del generador', decimal(losses?.generator)]] : [['Actualización', 'Omitida']]],
    ['audit', 'ConvAE', 'Practicar la reconstrucción', 'El autoencoder practica reconstruyendo imágenes reales de train. El error de reconstrucción sirve para ajustar sus pesos.', [
      ['Pérdida de reconstrucción en train', decimal(losses?.autoencoder)],
    ]],
    ['gan', usesGan ? 'Generador DCGAN + detectores' : 'Transformación fija + detectores', 'Volver a medir el probe', usesGan
      ? 'DCGAN usa los mismos vectores de probe con sus pesos recién ajustados. Los detectores puntúan las nuevas imágenes. Los mosaicos de la ronda se guardan a partir de este lote.'
      : 'Los detectores puntúan las imágenes transformadas del probe y se cuentan las que pasan por reales.', [
      ['Sintéticas aceptadas como reales', percent(metrics.fool_rate)], ['Sintéticas casi repetidas', percent(metrics.near_repeat_rate)],
      ...(detectors.length > 1 ? [['Desacuerdo entre detectores', percent(metrics.detector_disagreement)]] : []),
    ]],
    ['audit', 'ConvAE + evaluador', 'Buscar centros ocultos', 'El juego oculta el centro de una parte de las sintéticas. ConvAE calcula su error de reconstrucción. El evaluador revisa una muestra aleatoria o las imágenes con mayor error.', [
      ['Regla de auditoría', labels[actions.evaluator]], ['Centros ocultos encontrados', auditResult],
      ['Error de reconstrucción en audit', decimal(metrics.audit_error)],
    ]],
    ['policy', fixed ? 'Game + Fixed schedule' : 'Game + políticas', 'Guardar y seguir', fixed
      ? 'Game guarda el resumen de la ronda. La secuencia fija controla las acciones de la ronda siguiente.'
      : 'Game registra el resumen de la ronda. Cuando hay Double DQN y suficientes ejemplos, se actualizan las políticas.', [
      ...(usesGan ? [['Recompensa del generador', decimal(rewards.generator)]] : []),
      ['Recompensa del evaluador', percent(rewards.evaluator)],
      ...(!fixed && usesGan ? [['Pérdida de la política del generador', decimal(policies?.generator)]] : []),
    ]],
  ];
}

function makeButton(text, onClick) {
  const button = document.createElement('button');
  button.type = 'button';
  button.textContent = text;
  button.addEventListener('click', onClick);
  return button;
}

const stepButtons = headings.map((heading, index) => {
  const item = document.createElement('li');
  const button = makeButton(heading, () => setStep(index));
  button.className = 'step-button';
  const number = document.createElement('span');
  number.className = 'step-number';
  number.setAttribute('aria-hidden', 'true');
  number.textContent = index + 1;
  button.prepend(number);
  item.append(button);
  find('steps').append(item);
  return button;
});

function renderEvidence(items) {
  find('step-evidence').replaceChildren(...items.map(([label, value]) => {
    const group = document.createElement('div');
    const term = document.createElement('dt');
    const detail = document.createElement('dd');
    term.textContent = label;
    detail.textContent = value;
    group.append(term, detail);
    return group;
  }));
}

function imageFor(checkpoint) {
  if (!imageCache.has(checkpoint.url)) {
    const image = new Image();
    image.src = checkpoint.url;
    imageCache.set(checkpoint.url, image.decode().then(() => image));
  }
  return imageCache.get(checkpoint.url);
}

function imageNotice(message) {
  monitors.hidden = true;
  sampleControls.hidden = true;
  find('sample-badge').textContent = 'Sin muestra';
  find('sample-note').textContent = message;
}

async function renderImages() {
  const request = ++state.drawing;
  const { run } = state;
  const row = run.rows[state.index];
  const checkpoint = run.samples.findLast(({ round }) => round <= row.round) ?? run.samples[0];
  if (!checkpoint) {
    imageNotice('Este registro no trae mosaicos. Abre la carpeta del run para incluir sus samples_*.png.');
    return;
  }

  try {
    const image = await imageFor(checkpoint);
    if (request !== state.drawing) return;
    const count = (image.naturalWidth - 2) / 30;
    if (!Number.isInteger(count) || count < 1 || image.naturalHeight !== 62) throw new Error('Formato de mosaico desconocido');
    state.sample = ((state.sample % count) + count) % count;
    monitors.hidden = false;
    sampleControls.hidden = false;
    find('sample-previous').disabled = find('sample-next').disabled = count === 1;
    find('sample-badge').textContent = `Mosaico de la ronda ${checkpoint.round}`;
    find('sample-status').textContent = `Ejemplo ${state.sample + 1} de ${count}`;
    const isAudit = state.step === 6;
    const label = isAudit ? 'Oclusión ilustrativa' : Object.hasOwn(row.actions, 'generator') ? 'Imagen generada por DCGAN' : 'Imagen transformada';
    const dot = document.createElement('span');
    dot.className = 'dot';
    dot.setAttribute('aria-hidden', 'true');
    find('generated-caption').replaceChildren(dot, label);
    canvases[0].setAttribute('aria-label', 'Ejemplo real del mosaico de este run');
    canvases[1].setAttribute('aria-label', label);
    find('occlusion').hidden = !isAudit;
    const provenance = checkpoint.round === row.round ? `Muestras de ${run.name} guardadas en esta ronda.`
      : `Ronda ${row.round} sin mosaico. Se muestran ejemplos de ${run.name}, ronda ${checkpoint.round}.`;
    find('sample-note').textContent = isAudit ? `${provenance} El recuadro ilustra la oclusión del centro.` : provenance;
    canvases.forEach((canvas, index) => {
      const context = canvas.getContext('2d');
      context.clearRect(0, 0, 28, 28);
      context.drawImage(image, 2 + state.sample * 30, 2 + index * 30, 28, 28, 0, 0, 28, 28);
    });
  } catch {
    if (request === state.drawing) imageNotice(`No se pudo abrir ${checkpoint.file} como mosaico de este run.`);
  }
}

function render(announce = true) {
  const { run, index, step } = state;
  const row = run.rows[index];
  const [family, model, title, description, evidence] = describeRound(row, run)[step];
  roundRange.value = index + 1;
  roundRange.setAttribute('aria-valuetext', `Ronda ${row.round}`);
  roundInput.value = row.round;
  find('step-counter').textContent = `${step + 1} de ${headings.length}`;
  stepButtons.forEach((button, buttonIndex) => {
    if (buttonIndex === step) button.setAttribute('aria-current', 'step');
    else button.removeAttribute('aria-current');
  });
  find('previous').disabled = step === 0;
  find('next').disabled = step === headings.length - 1;
  find('play').setAttribute('aria-pressed', state.timer !== null);
  find('play').textContent = state.timer === null ? 'Reproducir' : 'Pausar';
  find('step-model').textContent = model;
  find('step-title').textContent = title;
  find('step-description').textContent = description;
  find('step-description').closest('section').dataset.family = family;
  renderEvidence(evidence);
  find('metrics-round').textContent = `Ronda ${row.round}`;
  find('accuracy').textContent = percent(row.metrics.detector_accuracy);
  find('fooled').textContent = percent(row.metrics.fool_rate);
  find('audit-precision').textContent = percent(row.rewards.evaluator);
  find('duration').textContent = row.seconds < 1 ? `${decimal(row.seconds * 1000)} ms` : `${decimal(row.seconds)} s`;
  if (announce) find('announcement').textContent = `Ronda ${row.round}, paso ${step + 1}. ${title}.`;
  history.select(index);
  void renderImages();
}

function stopPlaying() {
  clearInterval(state.timer);
  state.timer = null;
}

function selectIndex(index, fromPlayback = false) {
  if (!fromPlayback) history.pause();
  state.index = index;
  state.sample = 0;
  find('round-feedback').textContent = '';
  stopPlaying();
  render(!fromPlayback);
}

function selectRound(round) {
  const index = state.run.rows.findIndex((row) => row.round === round);
  if (index >= 0) selectIndex(index);
  else {
    find('round-feedback').textContent = 'Esa ronda no aparece en el registro. Usa el deslizador para ver las disponibles.';
    roundInput.focus();
  }
}

function setStep(index) {
  history.pause();
  stopPlaying();
  state.step = Math.min(headings.length - 1, Math.max(0, index));
  render();
}

function releaseLocalSamples(samples) {
  samples.filter(({ url }) => url.startsWith('blob:')).forEach(({ url }) => URL.revokeObjectURL(url));
}

function showRun(run) {
  if (state.run) releaseLocalSamples(state.run.samples);
  imageCache.clear();
  monitors.hidden = true;
  sampleControls.hidden = true;
  state.run = run;
  history.setRows(run.rows);
  state.step = 0;
  roundInput.min = run.rows[0].round;
  roundInput.max = run.rows.at(-1).round;
  roundRange.max = run.rows.length;
  roundRange.disabled = run.rows.length === 1;
  find('round-total').textContent = run.rows.length === 1 ? '1 registrada' : `${run.rows.length} registradas`;
  find('data-name').textContent = `${run.name}${datasets[run.dataset] ? ` · ${datasets[run.dataset]}` : ''}`;
  find('data-active').hidden = false;
  runSelect.value = run.id ?? '';
  const link = find('source-link');
  link.href = run.id ? `${repository}/tree/demoApp/Final_Project/results/runs/${run.id}` : `${repository}/tree/demoApp/Final_Project/demo-app`;
  link.textContent = run.id ? 'Ver los archivos del run' : 'Ver el código en GitHub';
  const buttons = run.samples.filter(({ round }) => run.rows.some((row) => row.round === round)).map(({ round }) => {
    const button = makeButton(String(round), () => selectRound(round));
    button.setAttribute('aria-label', `Saltar al checkpoint de la ronda ${round}`);
    return button;
  });
  find('checkpoints').replaceChildren(...buttons);
  find('checkpoints').hidden = buttons.length === 0;
  for (const selector of ['.round-control', '.workbench', '.metrics']) document.querySelector(selector).hidden = false;
  selectIndex(run.id ? run.rows.length - 1 : 0);
}

function report(message, error = false) {
  const status = find('import-feedback');
  status.textContent = message;
  status.dataset.error = String(error);
}

async function resource(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`No se pudo leer ${new URL(url, location.href).pathname.split('/').at(-1)}.`);
  return response;
}

async function openRun(load) {
  const request = ++state.request;
  report('Leyendo el registro…');
  history.pause();
  stopPlaying();
  if (state.run) render();
  try {
    const run = await load();
    if (request !== state.request) {
      releaseLocalSamples(run.samples);
      return;
    }
    showRun(run);
    const imageCount = run.samples.length;
    report(`${run.rows.length} rondas · ${imageCount} ${imageCount === 1 ? 'mosaico' : 'mosaicos'}`);
  } catch (error) {
    if (request !== state.request) return;
    runSelect.value = state.run?.id ?? '';
    report(error.message, true);
  }
}

function openArchived(run) {
  const base = new URL(`${run.id}/`, archive);
  return openRun(async () => ({
    ...run,
    rows: parseRoundLog(await (await resource(new URL('rounds.jsonl', base))).text()),
    samples: run.samples.map((sample) => ({ ...sample, url: new URL(sample.file, base).href })),
  }));
}

async function loadCatalog() {
  try {
    const items = await (await resource('catalogo.json')).json();
    runSelect.replaceChildren(new Option('Selecciona un run', ''));
    for (const [dataset, label] of Object.entries(datasets)) {
      const group = document.createElement('optgroup');
      group.label = label;
      for (const entry of items.filter((item) => item.dataset === dataset)) {
        catalog.set(entry.id, entry);
        group.append(new Option(entry.name, entry.id));
      }
      if (group.children.length) runSelect.append(group);
    }
    runSelect.disabled = false;
    if (!state.request) {
      await openArchived(catalog.get('experiments/dqn-two-42'));
      if (location.hash === '#history') requestAnimationFrame(() => find('history').scrollIntoView());
    }
  } catch {
    report('No se pudo leer el catálogo. Puedes abrir la carpeta de un run desde tu equipo.', true);
  }
}

runSelect.addEventListener('change', () => {
  const entry = catalog.get(runSelect.value);
  if (entry) void openArchived(entry);
  else runSelect.value = state.run?.id ?? '';
});

find('load-data').addEventListener('click', () => find('data-file').click());
find('data-file').addEventListener('change', (event) => {
  const file = event.target.files[0];
  event.target.value = '';
  if (file) void openRun(async () => ({ name: file.name, rows: parseRoundLog(await file.text()), samples: [] }));
});

find('load-folder').addEventListener('click', () => find('run-folder').click());
find('run-folder').addEventListener('change', (event) => {
  const files = [...event.target.files];
  event.target.value = '';
  if (!files.length) return;
  void openRun(async () => {
    const logs = files.filter(({ name }) => /^rounds\.jsonl?$/i.test(name));
    if (logs.length !== 1) throw new Error('Selecciona una carpeta con un solo rounds.jsonl o rounds.json.');
    const [log] = logs;
    const parent = log.webkitRelativePath.slice(0, log.webkitRelativePath.lastIndexOf('/') + 1);
    const summary = files.find((file) => file.webkitRelativePath === `${parent}summary.json`);
    const rows = parseRoundLog(await log.text());
    const metadata = summary ? JSON.parse(await summary.text()).config ?? {} : {};
    return {
      name: parent.split('/').filter(Boolean).at(-1) ?? log.name,
      rows, samples: samplesInFolder(files, parent),
      dataset: metadata.dataset, mode: metadata.mode, batchSize: metadata.batch_size,
    };
  });
});

find('round-form').addEventListener('submit', (event) => {
  event.preventDefault();
  selectRound(Number(roundInput.value));
});
roundRange.addEventListener('input', () => selectIndex(Number(roundRange.value) - 1));
find('previous').addEventListener('click', () => setStep(state.step - 1));
find('next').addEventListener('click', () => setStep(state.step + 1));
find('play').addEventListener('click', () => {
  history.pause();
  if (state.timer !== null) stopPlaying();
  else {
    if (state.step === headings.length - 1) state.step = 0;
    state.timer = setInterval(() => {
      state.step += 1;
      if (state.step === headings.length - 1) stopPlaying();
      render();
    }, 3600);
  }
  render();
});
for (const [id, offset] of [['sample-previous', -1], ['sample-next', 1]]) {
  find(id).addEventListener('click', () => {
    state.sample += offset;
    void renderImages();
  });
}

void loadCatalog();
