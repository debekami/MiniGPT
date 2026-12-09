import assert from 'node:assert/strict';
import { dashboardStatusText, deviceLabel, formatModelCount, tokenizerLabel } from './modelDashboard.js';

const cases = [];
const test = (name, run) => cases.push({ name, run });

test('parameter counts are grouped for readability', () => {
  assert.equal(formatModelCount(26400768).replace(/\s/g, ' '), '26 400 768');
  assert.equal(formatModelCount(0), '0');
  assert.equal(formatModelCount(Number.NaN), '—');
});

test('device and tokenizer labels reflect backend metadata', () => {
  assert.equal(deviceLabel('cpu'), 'CPU');
  assert.equal(deviceLabel('gpu'), 'GPU');
  assert.equal(tokenizerLabel('bpe'), 'BPE');
  assert.equal(tokenizerLabel('char'), 'Znakowy');
  assert.equal(tokenizerLabel('SentencePiece'), 'SentencePiece');
});

test('dashboard states communicate loading, missing model, API outage and ready status', () => {
  assert.match(dashboardStatusText('loading', 'checking'), /Ładowanie/);
  assert.match(dashboardStatusText('empty', 'online'), /Brak skonfigurowanego modelu/);
  assert.match(dashboardStatusText('error', 'offline'), /API niedostępne/);
  assert.match(dashboardStatusText('ready', 'online'), /API połączone/);
});

let failures = 0;
for (const { name, run } of cases) {
  try { await run(); console.log(`✓ ${name}`); }
  catch (error) { failures += 1; console.error(`✗ ${name}\n`, error); }
}
console.log(`${cases.length - failures}/${cases.length} model dashboard checks passed`);
if (failures) process.exitCode = 1;
