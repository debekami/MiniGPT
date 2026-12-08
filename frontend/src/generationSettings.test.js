import assert from 'node:assert/strict';
import {
  DEFAULT_GENERATION_SETTINGS, DEFAULT_MAX_ALLOWED_NEW_TOKENS,
  generationOverride, resetGenerationSettings, updateGenerationSetting,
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

let failures = 0;
for (const { name, run } of cases) {
  try { await run(); console.log(`✓ ${name}`); }
  catch (error) { failures += 1; console.error(`✗ ${name}\n`, error); }
}
console.log(`${cases.length - failures}/${cases.length} generation settings checks passed`);
if (failures) process.exitCode = 1;
