'use strict';

const colorsByAgent = {
  generator: '#a93754', evaluator: '#8d571a', smallcnn: '#23715c',
  vanilla: '#315e9a', mlp: '#7051a6', residual: '#116979',
  classical: '#315e9a', classical_scaled: '#315e9a',
};
const darkSeriesColors = {
  '#a93754': '#ff9bb1', '#8d571a': '#f5c578', '#23715c': '#8de1bd',
  '#315e9a': '#9dbfff', '#7051a6': '#d2baff', '#116979': '#80dce9',
};

function historyAverage(rows, values, window) {
  let start = 0;
  let total = 0;
  let count = 0;
  return rows.map((row, index) => {
    while (start < index && row.round - rows[start].round >= window) {
      const value = values[start++];
      if (Number.isFinite(value)) {
        total -= value;
        count -= 1;
        if (!count) total = 0;
      }
    }
    const value = values[index];
    if (!Number.isFinite(value)) return null;
    total += value;
    count += 1;
    return total / count;
  });
}

function historyGroups(rows) {
  const detectors = Object.keys(DETECTOR_NAMES).filter((key) => rows.some((row) => Object.hasOwn(row.actions, key)));
  const agents = [...detectors, 'generator', 'evaluator'];
  const label = { ...DETECTOR_NAMES, generator: 'Generador', evaluator: 'Evaluador' };
  const byAgent = (field) => agents.map((agent) => ({
    name: label[agent], color: colorsByAgent[agent], read: (row) => row[field]?.[agent],
  }));
  return [
    { title: 'Detectores frente al generador', description: 'Exactitud balanceada y tasa de engaño en el mismo eje.', ratio: true, series: [
      { name: 'Exactitud balanceada', color: colorsByAgent.smallcnn, read: (row) => row.metrics.detector_accuracy },
      { name: 'Tasa de engaño', color: colorsByAgent.generator, read: (row) => row.metrics.fool_rate },
    ] },
    { title: 'Recompensa por agente', description: 'Señal que recibió cada agente al cerrar la ronda.', series: byAgent('rewards'),
      empty: 'El registro no contiene recompensas por agente.' },
    { title: 'Desacuerdo entre detectores', description: 'Fracción de decisiones en que los detectores discrepan.', ratio: true,
      series: detectors.length > 1 ? [{ name: 'Desacuerdo', color: colorsByAgent.evaluator, read: (row) => row.metrics.detector_disagreement }] : [],
      empty: 'Este run tiene un solo detector. El desacuerdo requiere dos o más.' },
    { title: 'Aprendizaje de la política (RL)', description: 'Pérdida de Double DQN por agente desde su primera actualización.', series: byAgent('policy_losses'),
      empty: 'Este registro no contiene actualizaciones de Double DQN.' },
  ];
}

function historyScale(series, ratio) {
  if (ratio) return { min: 0, max: 1, ticks: [0, .25, .5, .75, 1] };
  let min = 0;
  let max = 0;
  for (const values of series) for (const value of values) {
    if (!Number.isFinite(value)) continue;
    min = Math.min(min, value);
    max = Math.max(max, value);
  }
  if (min === max) max = 1;
  const magnitude = 10 ** Math.floor(Math.log10((max - min) / 4));
  const multiple = [1, 2, 2.5, 5, 10].find((value) => value * magnitude >= (max - min) / 4);
  const step = magnitude * multiple;
  const lower = Math.floor(min / step);
  const upper = Math.ceil(max / step);
  return { min: lower * step, max: upper * step, ticks: Array.from({ length: upper - lower + 1 }, (_, i) => (lower + i) * step) };
}

class RoundHistory {
  constructor(section, onSelect) {
    this.section = section;
    this.grid = section.querySelector('#history-charts');
    this.note = section.querySelector('#history-note');
    this.playButton = section.querySelector('#history-play');
    this.playButton.textContent = t('Reproducir rondas');
    this.speed = section.querySelector('#history-speed');
    this.onSelect = onSelect;
    this.mode = 'average';
    this.charts = [];
    this.timer = null;
    this.buttons = [...section.querySelectorAll('[data-history-mode]')];
    for (const button of this.buttons) button.addEventListener('click', () => this.setMode(button.dataset.historyMode));
    this.playButton.addEventListener('click', () => {
      if (this.timer === null) this.play();
      else this.pause();
    });
    this.resize = new ResizeObserver(() => this.draw());
    this.resize.observe(this.grid);
  }

  setRows(rows) {
    this.pause();
    this.rows = rows;
    this.index = 0;
    this.playButton.disabled = this.speed.disabled = rows.length < 2;
    this.window = Math.max(5, Math.round(rows.length / 60));
    this.charts = historyGroups(rows).map((group) => this.createChart(group));
    this.grid.replaceChildren(...this.charts.map(({ figure }) => figure));
    this.section.hidden = false;
    this.updateNote();
    this.draw();
  }

  play() {
    if (this.rows.length < 2) return;
    const last = this.rows.length - 1;
    let position = this.index === last ? 0 : this.index;
    this.onSelect(position, true);
    let previousTick = performance.now();
    this.playButton.textContent = t('Pausar rondas');
    this.timer = setInterval(() => {
      const now = performance.now();
      position = Math.min(last, position + (now - previousTick) * Number(this.speed.value) / 1000);
      previousTick = now;
      const next = Math.floor(position);
      if (next !== this.index) this.onSelect(next, true);
      if (next === last) this.pause();
    }, 50);
  }

  pause() {
    if (this.timer === null) return;
    clearInterval(this.timer);
    this.timer = null;
    this.playButton.textContent = t('Reproducir rondas');
  }

  updateNote() {
    const mode = this.mode === 'average' ? t('Media móvil de {count} rondas.', { count: this.window }) : t('Valores registrados por ronda.');
    this.note.textContent = `${mode} ${t('Las curvas avanzan hasta la ronda seleccionada. Haz clic en una gráfica para cambiarla.')}`;
  }

  refreshPreferences() {
    this.playButton.textContent = t(this.timer === null ? 'Reproducir rondas' : 'Pausar rondas');
    if (!this.rows) return;
    this.updateNote();
    for (const chart of this.charts) if (chart.canvas) this.labelChart(chart);
    this.draw();
  }

  labelChart({ canvas, group }) {
    canvas.setAttribute('aria-label', t('{title} por ronda. Usa las flechas para cambiar de ronda.', { title: t(group.title) }));
  }

  setMode(mode) {
    if (mode === this.mode) return;
    this.mode = mode;
    for (const button of this.buttons) button.setAttribute('aria-pressed', button.dataset.historyMode === mode);
    this.updateNote();
    this.draw();
  }

  createChart(group) {
    const figure = document.createElement('figure');
    figure.className = 'history-chart';
    const title = document.createElement('h3');
    localizeText(title, group.title);
    const description = document.createElement('p');
    localizeText(description, group.description);
    const round = document.createElement('output');
    round.setAttribute('aria-live', 'off');
    const caption = document.createElement('figcaption');
    caption.append(title, round);
    figure.append(caption, description);

    const legend = document.createElement('ul');
    legend.className = 'history-legend';
    const series = group.series.flatMap((item) => {
      const raw = this.rows.map(item.read);
      if (!raw.some(Number.isFinite)) return [];
      const entry = document.createElement('li');
      const name = document.createElement('span');
      localizeText(name, item.name);
      const value = document.createElement('output');
      value.setAttribute('aria-live', 'off');
      entry.append(name, value);
      legend.append(entry);
      return [{ ...item, raw, average: historyAverage(this.rows, raw, this.window), value, entry }];
    });
    if (!series.length) {
      const empty = document.createElement('div');
      empty.className = 'history-empty';
      const message = document.createElement('p');
      localizeText(message, group.empty);
      empty.append(message);
      figure.append(empty);
      return { figure };
    }

    const panel = document.createElement('div');
    panel.className = 'history-plot';
    const canvas = document.createElement('canvas');
    canvas.setAttribute('role', 'img');
    canvas.tabIndex = 0;
    panel.append(canvas);
    figure.append(legend, panel);
    const chart = { figure, canvas, round, group, series };
    this.labelChart(chart);
    canvas.addEventListener('click', ({ clientX }) => {
      if (!chart.plot) return;
      const { first, last, left, right } = chart.plot;
      const position = clientX - canvas.getBoundingClientRect().left;
      const fraction = Math.max(0, Math.min(1, (position - left) / (right - left)));
      this.onSelect(this.nearest(first + fraction * (last - first)));
    });
    canvas.addEventListener('keydown', (event) => {
      const choices = { ArrowLeft: this.index - 1, ArrowRight: this.index + 1, Home: 0, End: this.rows.length - 1 };
      if (!Object.hasOwn(choices, event.key)) return;
      event.preventDefault();
      this.onSelect(Math.max(0, Math.min(this.rows.length - 1, choices[event.key])));
    });
    return chart;
  }

  nearest(round) {
    let low = 0;
    let high = this.rows.length - 1;
    while (low < high) {
      const middle = Math.floor((low + high) / 2);
      if (this.rows[middle].round < round) low = middle + 1;
      else high = middle;
    }
    if (low > 0 && round - this.rows[low - 1].round <= this.rows[low].round - round) return low - 1;
    return low;
  }

  draw() {
    const style = getComputedStyle(this.section);
    this.ink = ['--muted', '--chart-grid', '--chart-zero', '--chart-cursor'].map((key) => style.getPropertyValue(key).trim());
    for (const chart of this.charts) if (chart.canvas) this.prepare(chart);
    this.select(this.index, true);
  }

  prepare(chart) {
    const { canvas, series, group } = chart;
    const width = canvas.clientWidth;
    const height = canvas.clientHeight;
    if (width < 90 || !height) return;
    const density = window.devicePixelRatio || 1;
    canvas.width = Math.round(width * density);
    canvas.height = Math.round(height * density);
    const left = 52, top = 10, right = width - 12, bottom = height - 28;
    const first = this.rows[0].round, last = this.rows.at(-1).round;
    const scale = historyScale(series.map((item) => item[this.mode]), group.ratio);
    const x = (round) => first === last ? (left + right) / 2 : left + ((round - first) / (last - first)) * (right - left);
    const y = (value) => bottom - ((value - scale.min) / (scale.max - scale.min)) * (bottom - top);
    chart.plot = { x, y, first, last, left, right, top, bottom, scale, width, height, density };
    for (const item of series) {
      item.displayColor = demoTheme === 'dark' ? darkSeriesColors[item.color] : item.color;
      item.entry.style.setProperty('--series', item.displayColor);
      const values = item[this.mode];
      item.path = new Path2D();
      item.dots = new Path2D();
      values.forEach((value, index) => {
        if (!Number.isFinite(value)) return;
        const round = this.rows[index].round;
        const before = Number.isFinite(values[index - 1]) && this.rows[index - 1].round === round - 1;
        const after = Number.isFinite(values[index + 1]) && this.rows[index + 1].round === round + 1;
        if (before) item.path.lineTo(x(round), y(value));
        else item.path.moveTo(x(round), y(value));
        if (!before && !after) item.dots.rect(x(round) - 2, y(value) - 2, 4, 4);
      });
    }
  }

  select(index, force = false) {
    if (!this.rows || (!force && index === this.index)) return;
    this.index = index;
    const { round } = this.rows[index];
    for (const chart of this.charts) if (chart.plot) this.paint(chart, round);
  }

  paint(chart, round) {
    const { canvas, plot, group, series } = chart;
    const { x, y, first, last, top, bottom, left, right, width, height, density, scale } = plot;
    const format = (value) => demoNumber(value, group.ratio ? 'percent' : 'chart');
    const ctx = canvas.getContext('2d');
    ctx.setTransform(density, 0, 0, density, 0, 0);
    ctx.clearRect(0, 0, width, height);
    ctx.font = '11px Segoe UI, sans-serif';
    const [muted, grid, zero, cursor] = this.ink;
    ctx.fillStyle = muted;
    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';
    for (const value of scale.ticks) {
      ctx.strokeStyle = value === 0 && scale.min < 0 ? zero : grid;
      ctx.beginPath();
      ctx.moveTo(left, y(value));
      ctx.lineTo(right, y(value));
      ctx.stroke();
      ctx.fillText(format(value), left - 6, y(value));
    }

    ctx.textBaseline = 'top';
    const ticks = [...new Set([first, Math.round((first + last) / 2), last])];
    for (const tick of ticks) {
      ctx.textAlign = ticks.length === 1 ? 'center' : tick === first ? 'left' : tick === last ? 'right' : 'center';
      ctx.fillText(demoNumber(tick), x(tick), bottom + 5);
    }
    const activeX = x(round);
    ctx.strokeStyle = cursor;
    ctx.beginPath();
    ctx.moveTo(activeX, top);
    ctx.lineTo(activeX, bottom);
    ctx.stroke();

    ctx.save();
    ctx.beginPath();
    ctx.rect(left - 2, top - 3, activeX - left + 3, bottom - top + 6);
    ctx.clip();
    ctx.lineWidth = 1.7;
    for (const item of series) {
      ctx.strokeStyle = item.displayColor;
      ctx.fillStyle = item.displayColor;
      ctx.stroke(item.path);
      ctx.fill(item.dots);
    }
    ctx.restore();

    chart.round.textContent = t('Ronda {round}', { round: demoNumber(round) });
    for (const item of series) {
      const value = item[this.mode][this.index];
      item.value.textContent = Number.isFinite(value) ? format(value) : '—';
      if (!Number.isFinite(value)) continue;
      ctx.fillStyle = item.displayColor;
      ctx.beginPath();
      ctx.arc(activeX, y(value), 3.2, 0, 2 * Math.PI);
      ctx.fill();
    }
  }
}
