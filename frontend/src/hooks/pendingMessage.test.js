import assert from 'node:assert/strict';
import {
  appendPendingMessage, makePendingMessage, rejectPendingMessage, resolvePendingMessage,
} from './pendingMessage.js';
import { createKeyedOperationGate, createSingleFlightGate } from './singleFlight.js';
import { titleFromMessage } from '../conversationTitle.js';
import { submitComposerMessage } from '../components/composerSubmission.js';

const cases = [];
const test = (name, run) => cases.push({ name, run });

test('optimistic user message appears before a pending request resolves', async () => {
  const savedHistory = [{ id: 1, role: 'assistant', content: 'Witaj' }];
  const draft = makePendingMessage('pending-1', 'Moje pytanie');
  let visible = appendPendingMessage(savedHistory, draft);
  let completeRequest;
  const request = new Promise((resolve) => { completeRequest = resolve; });
  assert.deepEqual(visible.at(-1), { id: 'pending-1', role: 'user', content: 'Moje pytanie', pending: true });

  completeRequest({ user: { id: 2, role: 'user', content: 'Moje pytanie' }, assistant: { id: 3, role: 'assistant', content: 'Odpowiedź' } });
  const response = await request;
  visible = resolvePendingMessage(visible, draft.id, response.user, response.assistant);
  assert.equal(visible.filter((message) => message.role === 'user' && message.content === 'Moje pytanie').length, 1);
  assert.equal(visible.at(-1).content, 'Odpowiedź');
});

test('failed request removes only the optimistic message and preserves retry text context', () => {
  const existing = [{ id: 1, role: 'assistant', content: 'Poprzednia odpowiedź' }];
  const draft = makePendingMessage('pending-2', 'Ponawialne pytanie');
  const visible = appendPendingMessage(existing, draft);
  const rolledBack = rejectPendingMessage(visible, draft.id);
  assert.deepEqual(rolledBack, existing);
  assert.equal(rolledBack.some((message) => message.id === draft.id), false);
});

test('composer restores draft after an unconfirmed send and does not restore after confirmation', async () => {
  let draft = '';
  let sent = 0;
  const failed = await submitComposerMessage('Zachowaj mnie', async () => {
    sent += 1;
    return false;
  }, (value) => { draft = value; });
  assert.equal(failed, false);
  assert.equal(draft, 'Zachowaj mnie');
  assert.equal(sent, 1);

  draft = '';
  const succeeded = await submitComposerMessage('Potwierdzona wiadomość', async () => true, (value) => { draft = value; });
  assert.equal(succeeded, true);
  assert.equal(draft, '');
});

test('composer preserves draft if send callback throws', async () => {
  let draft = '';
  const result = await submitComposerMessage('Tekst do zachowania', async () => { throw new Error('offline'); }, (value) => { draft = value; });
  assert.equal(result, false);
  assert.equal(draft, 'Tekst do zachowania');
});

test('single-flight gate blocks duplicate sends while generation is running', async () => {
  const gate = createSingleFlightGate();
  assert.equal(gate.tryEnter(), true);
  assert.equal(gate.tryEnter(), false);
  await Promise.resolve();
  gate.leave();
  assert.equal(gate.tryEnter(), true);
  gate.leave();
});

test('keyed operation gate prevents duplicate actions for one conversation but allows another', () => {
  const gate = createKeyedOperationGate();
  assert.equal(gate.tryEnter('chat-a'), true);
  assert.equal(gate.tryEnter('chat-a'), false);
  assert.equal(gate.tryEnter('chat-b'), true);
  gate.leave('chat-a');
  assert.equal(gate.tryEnter('chat-a'), true);
  gate.leave('chat-a');
  gate.leave('chat-b');
});

test('a history refresh during the send does not duplicate the saved pair', () => {
  const user = { id: 2, role: 'user', content: 'P' };
  const assistant = { id: 3, role: 'assistant', content: 'O' };
  assert.deepEqual(resolvePendingMessage([user, assistant], 'gone', user, assistant), [user, assistant]);
});

test('titles come from the first message', () => {
  assert.equal(titleFromMessage('  Kim\n jesteś? '), 'Kim jesteś?');
  const long = titleFromMessage('Opowiedz mi proszę bardzo długą historię o małym robocie');
  assert.equal(long, 'Opowiedz mi proszę bardzo długą historię…');
  assert.equal([...titleFromMessage('x'.repeat(99))].length, 41);
});

let failures = 0;
for (const { name, run } of cases) {
  try { await run(); console.log(`✓ ${name}`); }
  catch (error) { failures += 1; console.error(`✗ ${name}\n`, error); }
}
console.log(`${cases.length - failures}/${cases.length} optimistic chat checks passed`);
if (failures) process.exitCode = 1;
