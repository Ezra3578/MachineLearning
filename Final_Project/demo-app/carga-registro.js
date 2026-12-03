'use strict';

const DETECTOR_NAMES = {
  smallcnn: 'SmallCNN', vanilla: 'ConvolutionalDetector', mlp: 'MLPDetector',
  residual: 'ResidualDetector', classical: 'Detector clásico',
  classical_scaled: 'Detector clásico estandarizado',
};

function parseRoundLog(source) {
  const text = source.trim();
  if (!text) throw new DemoMessage('El archivo está vacío.');

  let payload;
  try {
    payload = JSON.parse(text);
  } catch {
    payload = text.split(/\r?\n/).flatMap((line, index) => {
      if (!line.trim()) return [];
      try {
        return [JSON.parse(line)];
      } catch {
        throw new DemoMessage('JSON inválido en la línea {line}.', { line: index + 1 });
      }
    });
  }

  const rows = Array.isArray(payload) ? payload : (payload?.rows ?? payload?.rounds ?? [payload]);
  if (!Array.isArray(rows) || !rows.length) throw new DemoMessage('El archivo debe contener al menos una ronda.');

  const numericFields = [
    ['metrics', ['detector_accuracy', 'fool_rate', 'near_repeat_rate', 'detector_disagreement', 'audit_error']],
    ['rewards', ['evaluator']],
  ];
  const seen = new Set();

  for (const [index, row] of rows.entries()) {
    if (!Number.isSafeInteger(row?.round) || row.round < 1) throw new DemoMessage('Falta un número de ronda válido en el registro {index}.', { index: index + 1 });
    if (seen.has(row.round)) throw new DemoMessage('La ronda {round} aparece más de una vez.', { round: row.round });
    seen.add(row.round);
    if (!['uniform', 'highest_error'].includes(row.actions?.evaluator)) {
      throw new DemoMessage('Ronda {round}: revisa la acción del evaluador.', { round: row.round });
    }
    const detectors = Object.keys(DETECTOR_NAMES).filter((key) => Object.hasOwn(row.actions, key));
    if (!detectors.length || !detectors.every((key) => ['current', 'replay'].includes(row.actions[key]))) {
      throw new DemoMessage('Ronda {round}: faltan las acciones de los detectores.', { round: row.round });
    }
    if (Object.hasOwn(row.actions, 'generator') && !['normal', 'clipped'].includes(row.actions.generator)) {
      throw new DemoMessage('Ronda {round}: revisa la acción del generador.', { round: row.round });
    }
    for (const [group, keys] of numericFields) {
      const missing = keys.find((key) => !Number.isFinite(row[group]?.[key]));
      if (missing) throw new DemoMessage('Ronda {round}: se esperaba un número en {field}.', { round: row.round, field: `${group}.${missing}` });
    }
    const policyLoss = row.policy_losses?.generator;
    if (!Number.isFinite(row.seconds) || row.seconds < 0 || (policyLoss != null && !Number.isFinite(policyLoss))) {
      throw new DemoMessage('Ronda {round}: revisa seconds y policy_losses.generator.', { round: row.round });
    }
  }

  return [...rows].sort((first, second) => first.round - second.round);
}

function samplesInFolder(files, parent) {
  return files.flatMap((file) => {
    const slash = file.webkitRelativePath.lastIndexOf('/');
    const match = /^samples_(\d+)\.png$/i.exec(file.name);
    if (!match || file.webkitRelativePath.slice(0, slash + 1) !== parent) return [];
    return [{ round: Number(match[1]), file: file.name, url: URL.createObjectURL(file) }];
  }).sort((first, second) => first.round - second.round);
}
