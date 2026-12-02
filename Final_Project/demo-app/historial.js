'use strict';

const HISTORY_WINDOW = 250;
const HISTORY_METRICS = [
  { title: 'Exactitud balanceada', description: 'Promedio de aciertos para reales y sintéticas.', color: '#23715c', ratio: true,
    read: (row) => row.metrics.detector_accuracy },
  { title: 'Sintéticas aceptadas', description: 'Fracción de imágenes sintéticas que los detectores toman por reales.', color: '#315e9a', ratio: true,
    read: (row) => row.metrics.fool_rate },
  { title: 'Precisión de auditoría', description: 'Fracción de imágenes auditadas cuyo centro estaba oculto.', color: '#92551e', ratio: true,
    read: (row) => row.rewards.evaluator },
  { title: 'Pérdida del generador', description: 'Pérdida de DCGAN al entrenar contra los detectores.', color: '#1c786e',
    read: (row) => row.model_losses?.generator },
  { title: 'Pérdida de los detectores', description: 'Media de las pérdidas disponibles de los detectores de esta ronda.', color: '#635199',
    read: (row) => {
      const values = Object.keys(DETECTOR_NAMES).map((key) => row.model_losses?.[key]).filter(Number.isFinite);
      return values.length ? values.reduce((sum, value) => sum + value, 0) / values.length : null;
    } },
  { title: 'Pérdida de ConvAE', description: 'Error de reconstrucción del autoencoder en imágenes reales de entrenamiento.', color: '#ab4a60',
    read: (row) => row.model_losses?.autoencoder },
];

function historyAverage(rows, values) {
  let start = 0;
  let total = 0;
  let count = 0;
  return rows.map((row, index) => {
    while (start < index && row.round - rows[start].round >= HISTORY_WINDOW) {
      const oldValue = values[start++];
      if (Number.isFinite(oldValue)) {
        total -= oldValue;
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

const historyPercent = new Intl.NumberFormat('es-CO', { style: 'percent', maximumFractionDigits: 1 });
const historyNumber = new Intl.NumberFormat('es-CO', { maximumSignificantDigits: 4 });
const historyRound = new Intl.NumberFormat('es-CO');
const historyValue = (metric, value) => metric.ratio ? historyPercent.format(value) : historyNumber.format(value);

class RoundHistory {
  constructor(section, onSelect) {
    this.section = section;
    this.grid = section.querySelector('#history-charts');
    this.note = section.querySelector('#history-note');
    this.onSelect = onSelect;
    this.mode = 'average';
    this.charts = [];
    this.buttons = [...section.querySelectorAll('[data-history-mode]')];
    for (const button of this.buttons) button.addEventListener('click', () => this.setMode(button.dataset.historyMode));
    this.resize = new ResizeObserver(() => this.draw());
    this.resize.observe(this.grid);
  }

  setRows(rows) {
    this.rows = rows;
    this.index = 0;
    this.charts = HISTORY_METRICS.flatMap((metric) => {
      const raw = rows.map(metric.read);
      if (!raw.some(Number.isFinite)) return [];
      return [this.createChart(metric, raw, historyAverage(rows, raw))];
    });
    this.grid.replaceChildren(...this.charts.map(({ figure }) => figure));
    this.section.hidden = false;
    this.draw();
  }

  setMode(mode) {
    if (mode === this.mode) return;
    this.mode = mode;
    for (const button of this.buttons) button.setAttribute('aria-pressed', button.dataset.historyMode === mode);
    this.note.textContent = mode === 'average'
      ? `Media de las rondas registradas dentro de las últimas ${HISTORY_WINDOW}. Haz clic en una gráfica para cambiar la ronda del visor.`
      : 'Valores registrados en cada ronda. Haz clic en una gráfica para cambiar la ronda del visor.';
    this.draw();
  }

  createChart(metric, raw, average) {
    const figure = document.createElement('figure');
    figure.className = 'history-chart';
    figure.style.setProperty('--series', metric.color);
    const title = document.createElement('h3');
    title.textContent = metric.title;
    const description = document.createElement('p');
    description.textContent = metric.description;
    const panel = document.createElement('div');
    panel.className = 'history-plot';
    const canvas = document.createElement('canvas');
    canvas.setAttribute('role', 'img');
    canvas.setAttribute('aria-label', `${metric.title} por ronda. Usa las flechas para cambiar la ronda.`);
    canvas.tabIndex = 0;
    const cursor = document.createElement('span');
    cursor.className = 'history-cursor';
    const marker = document.createElement('span');
    marker.className = 'history-point';
    const selected = document.createElement('output');
    selected.setAttribute('aria-live', 'off');
    const caption = document.createElement('figcaption');
    caption.append(title, selected);
    panel.append(canvas, cursor, marker);
    figure.append(caption, description, panel);
    const chart = { metric, raw, average, figure, canvas, cursor, marker, selected };
    canvas.addEventListener('click', (event) => {
      const bounds = canvas.getBoundingClientRect();
      const { first, last, left, width } = chart.plot;
      const fraction = Math.max(0, Math.min(1, (event.clientX - bounds.left - left) / width));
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
    for (const chart of this.charts) this.drawChart(chart);
    this.select(this.index, true);
  }

  drawChart(chart) {
    const { canvas, metric } = chart;
    const series = chart[this.mode];
    const width = canvas.clientWidth;
    const height = canvas.clientHeight;
    if (width < 90 || !height) return;
    const ratio = window.devicePixelRatio || 1;
    canvas.width = Math.round(width * ratio);
    canvas.height = Math.round(height * ratio);
    const ctx = canvas.getContext('2d');
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    const left = 49;
    const top = 10;
    const plotWidth = width - left - 14;
    const plotHeight = height - top - 31;
    const bottom = top + plotHeight;
    const first = this.rows[0].round;
    const last = this.rows.at(-1).round;
    const max = chart.raw.reduce((highest, value) => Number.isFinite(value) ? Math.max(highest, value) : highest, 0);
    const step = 10 ** Math.floor(Math.log10((max || 1) / 4));
    const upper = metric.ratio ? 1 : Math.ceil((max || 1) / (4 * step)) * 4 * step;
    const x = (round) => first === last ? left + plotWidth / 2 : left + ((round - first) / (last - first)) * plotWidth;
    const y = (value) => bottom - (value / upper) * plotHeight;
    chart.plot = { x, y, first, last, left, top, bottom, width: plotWidth };

    ctx.font = '11px Segoe UI, sans-serif';
    ctx.fillStyle = '#4d6173';
    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';
    for (let tick = 0; tick <= 4; tick += 1) {
      const value = (tick / 4) * upper;
      ctx.strokeStyle = '#e1e8ee';
      ctx.beginPath();
      ctx.moveTo(left, y(value));
      ctx.lineTo(left + plotWidth, y(value));
      ctx.stroke();
      ctx.fillText(historyValue(metric, value), left - 6, y(value));
    }
    ctx.textBaseline = 'top';
    const ticks = [...new Set([first, Math.round((first + last) / 2), last])];
    for (const round of ticks) {
      ctx.textAlign = ticks.length === 1 ? 'center' : round === first ? 'left' : round === last ? 'right' : 'center';
      ctx.fillText(historyRound.format(round), x(round), bottom + 5);
    }
    ctx.textAlign = 'center';
    ctx.fillText('Ronda', left + plotWidth / 2, bottom + 19);

    ctx.strokeStyle = metric.color;
    ctx.fillStyle = metric.color;
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    series.forEach((value, index) => {
      if (!Number.isFinite(value)) return;
      const round = this.rows[index].round;
      if (Number.isFinite(series[index - 1]) && round - this.rows[index - 1].round === 1) ctx.lineTo(x(round), y(value));
      else ctx.moveTo(x(round), y(value));
    });
    ctx.stroke();
    series.forEach((value, index) => {
      if (!Number.isFinite(value)) return;
      const round = this.rows[index].round;
      const leftConnected = Number.isFinite(series[index - 1]) && round - this.rows[index - 1].round === 1;
      const rightConnected = Number.isFinite(series[index + 1]) && this.rows[index + 1].round - round === 1;
      if (!leftConnected && !rightConnected) ctx.fillRect(x(round) - 2, y(value) - 2, 4, 4);
    });
  }

  select(index, force = false) {
    if (!this.rows || (!force && index === this.index)) return;
    this.index = index;
    const { round } = this.rows[index];
    for (const chart of this.charts) {
      if (!chart.plot) continue;
      const { x, y, top, bottom } = chart.plot;
      const value = chart[this.mode][index];
      const left = `${x(round)}px`;
      Object.assign(chart.cursor.style, { left, top: `${top}px`, height: `${bottom - top}px` });
      chart.marker.hidden = !Number.isFinite(value);
      if (!chart.marker.hidden) Object.assign(chart.marker.style, { left, top: `${y(value)}px` });
      const label = Number.isFinite(value) ? historyValue(chart.metric, value) : 'Sin dato';
      chart.selected.textContent = `Ronda ${historyRound.format(round)} · ${label}`;
    }
  }
}
