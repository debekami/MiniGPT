import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { API_ENDPOINTS, copyText, formatEndpointBody } from './apiEndpoints.js';

const expectedRoutes = [
  ['GET', '/api/health'],
  ['GET', '/api/models'],
  ['GET', '/api/models/{id}'],
  ['POST', '/api/chat'],
  ['GET', '/api/conversations'],
  ['POST', '/api/conversations'],
  ['GET', '/api/conversations/{id}'],
  ['PATCH', '/api/conversations/{id}'],
  ['DELETE', '/api/conversations/{id}'],
  ['POST', '/api/conversations/{id}/chat'],
  ['POST', '/api/conversations/{id}/stop'],
  ['GET', '/api/usage'],
  ['PUT', '/api/messages/{id}/rating'],
  ['GET', '/api/messages/{id}/tokens'],
  ['GET', '/api/ratings'],
  ['GET', '/api/export/sft.jsonl'],
];

assert.deepEqual(API_ENDPOINTS.map(({ method, path }) => [method, path]), expectedRoutes);
assert.ok(API_ENDPOINTS.every(({ description, parameters }) => description && parameters));

const endpoint = (method, path) => API_ENDPOINTS.find((item) => item.method === method && item.path === path);
assert.deepEqual(endpoint('POST', '/api/chat').bodyExample, {
  messages: [{ role: 'user', content: 'Cześć' }],
});
assert.deepEqual(endpoint('POST', '/api/conversations').bodyExample, { title: 'Moja rozmowa' });
assert.deepEqual(endpoint('PATCH', '/api/conversations/{id}').bodyExample, { title: 'Nowy tytuł' });
assert.deepEqual(endpoint('POST', '/api/conversations/{id}/chat').bodyExample, { message: 'Opowiedz coś krótkiego.' });

for (const path of ['/api/health', '/api/models', '/api/conversations']) {
  assert.equal(formatEndpointBody(endpoint('GET', path)), null);
}
assert.equal(formatEndpointBody(endpoint('DELETE', '/api/conversations/{id}')), null);

const copied = [];
await copyText('/api/models/{id}', { writeText: async (text) => copied.push(text) });
await copyText(formatEndpointBody(endpoint('PATCH', '/api/conversations/{id}')), {
  writeText: async (text) => copied.push(text),
});
assert.deepEqual(copied, ['/api/models/{id}', '{\n  "title": "Nowy tytuł"\n}']);

const chatRequest = endpoint('POST', '/api/chat').bodyExample;
assert.deepEqual(Object.keys(chatRequest), ['messages']);
assert.deepEqual(Object.keys(chatRequest.messages[0]).sort(), ['content', 'role']);
assert.equal(chatRequest.messages.at(-1).role, 'user');
assert.ok(chatRequest.messages.every((message) => ['user', 'assistant'].includes(message.role) && message.content.trim()));
assert.deepEqual(Object.keys(endpoint('POST', '/api/conversations').bodyExample), ['title']);
assert.deepEqual(Object.keys(endpoint('PATCH', '/api/conversations/{id}').bodyExample), ['title']);
assert.deepEqual(Object.keys(endpoint('POST', '/api/conversations/{id}/chat').bodyExample), ['message']);

const panelSource = await readFile(new URL('./components/ChatPanel.jsx', import.meta.url), 'utf8');
const componentSource = await readFile(new URL('./components/ApiPanel.jsx', import.meta.url), 'utf8');
assert.match(panelSource, /apiOpen &&/);
assert.match(panelSource, /<ApiPanel\s*\/>/);
assert.match(panelSource, /aria-controls="api-documentation-panel"/);
assert.match(componentSource, /aria-label="Panel API"/);
assert.match(componentSource, /Kopiuj ścieżkę/);
assert.match(componentSource, /Kopiuj JSON/);
console.log(`✓ ${API_ENDPOINTS.length} documented routes, request examples, copy actions and panel rendering`);
