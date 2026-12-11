import assert from 'node:assert/strict';
import { pickSuggestions, SUGGESTION_CATEGORIES } from './suggestions.js';

const all = SUGGESTION_CATEGORIES.flatMap(({ prompts }) => prompts.map(([, message]) => message));
assert.equal(new Set(all).size, all.length, 'every prompt appears only once');

const first = pickSuggestions(() => 0);
const last = pickSuggestions(() => 0.999999);
assert.equal(first.length, SUGGESTION_CATEGORIES.length);
assert.deepEqual(first.map(({ color }) => color), ['violet', 'amber', 'mint', 'rose']);
first.forEach(({ message }, index) => assert.equal(message, SUGGESTION_CATEGORIES[index].prompts[0][1]));
last.forEach(({ message }, index) => assert.equal(message, SUGGESTION_CATEGORIES[index].prompts.at(-1)[1]));

const seen = new Set();
for (let i = 0; i < 300; i += 1) pickSuggestions().forEach(({ message }) => seen.add(message));
assert.ok(seen.size > SUGGESTION_CATEGORIES.length * 3, 'random draws vary');
console.log(`✓ ${all.length} suggested prompts, one random per category`);
