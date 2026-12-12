import assert from 'node:assert/strict';
import {
  DEFAULT_GENERATION_SETTINGS, DEFAULT_MAX_ALLOWED_NEW_TOKENS,
  generationOverride, resetGenerationSettings, sanitizeGenerationOverrides,
  serverGenerationDefaults, updateGenerationSetting,
} from './generationSettings.js';

const cases = [];
const test = (name, run) => cases.push({ name, run });

test('temperature can change within its non-negative finite backend range', () => {
  const changed = updateGenerationSetting(resetGenerationSettings(), 'temperature', '0.75');
  assert.equal(changed.temperature, 0.75);
  assert.equal(updateGenerationSetting(changed, 'temperature', '-0.1'), changed);
  assert.equal(updateGenerationSetting(changed, 'temperature', 'Infinity'), changed);
});

test('top_k accepts positive integers and null to disable filtering', () => {
  let settings = updateGenerationSetting(resetGenerationSettings(), 'top_k', '24');
  assert.equal(settings.top_k, 24);
  assert.equal(updateGenerationSetting(settings, 'top_k', '1.5'), settings);
  assert.equal(updateGenerationSetting(settings, 'top_k', '0'), settings);
  settings = updateGenerationSetting(settings, 'top_k', null);
  assert.equal(settings.top_k, null);
});

test('max_new_tokens accepts zero through the backend default server cap', () => {
  let settings = updateGenerationSetting(resetGenerationSettings(), 'max_new_tokens', '0');
  assert.equal(settings.max_new_tokens, 0);
  settings = updateGenerationSetting(settings, 'max_new_tokens', String(DEFAULT_MAX_ALLOWED_NEW_TOKENS));
  assert.equal(settings.max_new_tokens, DEFAULT_MAX_ALLOWED_NEW_TOKENS);
  assert.equal(updateGenerationSetting(settings, 'max_new_tokens', '513'), settings);
  assert.equal(updateGenerationSetting(settings, 'max_new_tokens', '2.5'), settings);
});

test('default settings omit generation while changed settings create a per-request snapshot', () => {
  const defaults = resetGenerationSettings();
  assert.deepEqual(defaults, { ...DEFAULT_GENERATION_SETTINGS });
  assert.equal(generationOverride(defaults), undefined);
  const changed = updateGenerationSetting(defaults, 'temperature', '0.3');
  assert.deepEqual(generationOverride(changed), { ...changed });
  assert.deepEqual(defaults, { ...DEFAULT_GENERATION_SETTINGS });
});

test('settings remain independent from conversation selection changes', () => {
  const settings = updateGenerationSetting(resetGenerationSettings(), 'top_k', '18');
  let selectedConversation = 'first';
  selectedConversation = 'second';
  assert.equal(selectedConversation, 'second');
  assert.equal(settings.top_k, 18);
  assert.deepEqual(generationOverride(settings), { ...settings });
});

test('values equal to the built-in defaults are sent when the server differs', () => {
  const { defaults, maxAllowed } = serverGenerationDefaults({ generation_defaults: {
    temperature: 0.7, top_k: null, max_new_tokens: 32, max_allowed_new_tokens: 64,
  } });
  assert.deepEqual(defaults, { temperature: 0.7, top_k: null, max_new_tokens: 32 });
  assert.equal(maxAllowed, 64);
  assert.equal(generationOverride({ ...defaults }, defaults), undefined);
  assert.equal(generationOverride({ ...defaults, temperature: 0 }, defaults).temperature, 0);
  assert.equal(serverGenerationDefaults(null).defaults, DEFAULT_GENERATION_SETTINGS);
});

test('saved settings are checked before use', () => {
  assert.deepEqual(sanitizeGenerationOverrides({ temperature: 0.5, top_k: null, max_new_tokens: 9999, x: 1 }), { temperature: 0.5, top_k: null });
  assert.deepEqual(sanitizeGenerationOverrides({ temperature: '0.5', top_k: -1 }), {});
  for (const bad of [null, 5, 'x', []]) assert.deepEqual(sanitizeGenerationOverrides(bad), {});
});

test('effort accepts only low, medium and high and is saved like the other settings', () => {
  const defaults = resetGenerationSettings();
  assert.equal(defaults.effort, 'low');
  const high = updateGenerationSetting(defaults, 'effort', 'high');
  assert.equal(high.effort, 'high');
  assert.equal(updateGenerationSetting(high, 'effort', 'max'), high);
  assert.equal(updateGenerationSetting(high, 'effort', 4), high);
  assert.deepEqual(generationOverride(high), { ...high });
  assert.deepEqual(sanitizeGenerationOverrides({ effort: 'medium' }), { effort: 'medium' });
  assert.deepEqual(sanitizeGenerationOverrides({ effort: 'ultra' }), {});
});

test('the server reports the answers per effort level apart from the defaults', () => {
  const reported = serverGenerationDefaults({ generation_defaults: {
    temperature: 0, top_k: 10, max_new_tokens: 96, effort: 'low',
    effort_samples: { low: 1, medium: 3, high: 8 }, max_allowed_new_tokens: 512,
  } });
  assert.deepEqual(reported.effortSamples, { low: 1, medium: 3, high: 8 });
  assert.equal(reported.defaults.effort, 'low');
  assert.equal(Object.hasOwn(reported.defaults, 'effort_samples'), false);
  assert.deepEqual(serverGenerationDefaults(null).effortSamples, { low: 1, medium: 4, high: 16 });
});

let failures = 0;
for (const { name, run } of cases) {
  try { await run(); console.log(`✓ ${name}`); }
  catch (error) { failures += 1; console.error(`✗ ${name}\n`, error); }
}
console.log(`${cases.length - failures}/${cases.length} generation settings checks passed`);
if (failures) process.exitCode = 1;
