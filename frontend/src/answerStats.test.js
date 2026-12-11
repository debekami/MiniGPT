import assert from 'node:assert/strict';
import { confidenceLevel, formatAnswerStats, formatProbability, tokenLabel, tokensLabel } from './answerStats.js';
import { dateGroup, groupConversations, searchKey } from './conversationGroups.js';

assert.deepEqual([1, 2, 4, 5, 12, 22, 25, 112].map(tokensLabel),
  ['1 token', '2 tokeny', '4 tokeny', '5 tokenów', '12 tokenów', '22 tokeny', '25 tokenów', '112 tokenów']);
assert.equal(formatAnswerStats({ output_tokens: 42, duration_ms: 1300 }), '42 tokeny · 1,3 s · 32 tok/s');
assert.equal(formatAnswerStats({ output_tokens: 5, duration_ms: 2000 }), '5 tokenów · 2 s · 2,5 tok/s');
assert.equal(formatAnswerStats(null), '');
assert.deepEqual([0.873, 0.004, null].map(formatProbability), ['87%', '<1%', '—']);
assert.deepEqual([0.9, 0.6, 0.3, 0.1, null].map(confidenceLevel), ['high', 'medium', 'low', 'lowest', 'tool']);
assert.equal(tokenLabel(' kot\n'), '·kot↵');

assert.equal(searchKey('Żółw ŁĄKA'), 'zolw laka');
const now = new Date(2026, 11, 11, 18, 0);
assert.equal(dateGroup(new Date(2026, 11, 11, 0, 5).toISOString(), now), 'Dzisiaj');
assert.equal(dateGroup(new Date(2026, 11, 10, 23, 0).toISOString(), now), 'Wczoraj');
assert.equal(dateGroup(new Date(2026, 11, 6).toISOString(), now), 'Ostatnie 7 dni');
assert.equal(dateGroup(new Date(2026, 10, 20).toISOString(), now), 'Ostatnie 30 dni');
assert.equal(dateGroup(new Date(2025, 1, 1).toISOString(), now), 'Starsze');
assert.equal(dateGroup('zły', now), 'Starsze');

const list = [
  { id: 1, title: 'Żółw i zając', updated_at: new Date(2026, 11, 11, 9).toISOString() },
  { id: 2, title: 'Stolica Polski', updated_at: new Date(2026, 11, 11, 8).toISOString() },
  { id: 3, title: 'Zolwie jajo', updated_at: new Date(2026, 11, 10).toISOString() },
];
assert.deepEqual(groupConversations(list, '', now).map(({ label, conversations }) => [label, conversations.map((c) => c.id)]),
  [['Dzisiaj', [1, 2]], ['Wczoraj', [3]]]);
assert.deepEqual(groupConversations(list, ' żółw', now).flatMap((group) => group.conversations.map((c) => c.id)), [1, 3]);
assert.deepEqual(groupConversations(list, 'xyz', now), []);
console.log('✓ answer stats, probabilities, date groups and conversation search');
