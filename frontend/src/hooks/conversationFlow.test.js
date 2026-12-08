import assert from 'node:assert/strict';
import { ApiError } from '../api/client.js';
import {
  classifyPersistedTurn, executeConversationTurn, PERSISTED_TURN_STATE,
  reconcileUnexpectedResponse,
} from './conversationFlow.js';

const cases = [];
const test = (name, run) => cases.push({ name, run });

test('successful turn is sent once and refreshes the conversation list', async () => {
  let sent = 0; let refreshed = 0;
  const result = await executeConversationTurn({
    send: async () => { sent += 1; return { user_message: { content: 'hej' }, assistant_message: { content: 'cześć' } }; },
    refreshList: async () => { refreshed += 1; }, refreshHistory: async () => {},
  });
  assert.equal(await result.listRefresh, false);
  assert.equal(result.kind, 'success'); assert.equal(sent, 1); assert.equal(refreshed, 1);
  assert.deepEqual(result.result.assistant_message, { content: 'cześć' });
});

test('409 refreshes stored history and never retries the submitted message', async () => {
  let sent = 0; let listRefresh = 0; let historyRefresh = 0;
  const result = await executeConversationTurn({
    send: async () => { sent += 1; throw new ApiError(409, 'conflict'); },
    refreshList: async () => { listRefresh += 1; },
    refreshHistory: async () => { historyRefresh += 1; return { id: 'c-1', messages: [] }; },
  });
  assert.equal(result.kind, 'conflict'); assert.equal(sent, 1);
  assert.equal(result.historyRefreshed, true);
  assert.equal(listRefresh, 1); assert.equal(historyRefresh, 1);
});

test('500 generation errors are returned without retrying and 409 reports failed refresh accurately', async () => {
  let attempts = 0;
  const serverFailure = await executeConversationTurn({
    send: async () => { attempts += 1; throw new ApiError(500, 'Text generation failed'); },
    refreshList: async () => {}, refreshHistory: async () => ({}),
  });
  assert.equal(serverFailure.kind, 'error'); assert.equal(attempts, 1);
  assert.equal(serverFailure.error.status, 500);

  const conflict = await executeConversationTurn({
    send: async () => { throw new ApiError(409, 'changed'); },
    refreshList: async () => {}, refreshHistory: async () => null,
  });
  assert.deepEqual(conflict, { kind: 'conflict', historyRefreshed: false });
});

test('404 and 413 become explicit outcomes without replaying the request', async () => {
  for (const [status, kind] of [[404, 'missing'], [413, 'context-limit']]) {
    let sent = 0;
    const result = await executeConversationTurn({
      send: async () => { sent += 1; throw new ApiError(status, 'failed'); },
      refreshList: async () => {}, refreshHistory: async () => {},
    });
    assert.equal(result.kind, kind); assert.equal(sent, 1);
  }
});

test('network failure reconciles an already-persisted turn without a second send', async () => {
  let attempts = 0;
  const result = await executeConversationTurn({
    send: async () => { attempts += 1; throw new TypeError('fetch failed'); },
    refreshList: async () => {},
    refreshHistory: async () => ({ messages: [
      { role: 'user', content: 'Moje pytanie' },
      { role: 'assistant', content: 'Odpowiedź' },
    ] }),
    message: 'Moje pytanie', baselineMessageCount: 0,
  });
  assert.equal(result.kind, 'reconciled');
  assert.equal(attempts, 1);
  assert.equal(await result.listRefresh, false);
});

test('network failure with unavailable history stays uncertain and never resends', async () => {
  let attempts = 0;
  const result = await executeConversationTurn({
    send: async () => { attempts += 1; throw new TypeError('fetch failed'); },
    refreshList: async () => {}, refreshHistory: async () => null,
    message: 'Moje pytanie', baselineMessageCount: 0,
  });
  assert.equal(result.kind, 'uncertain');
  assert.equal(attempts, 1);
});

test('network failure with confirmed absence allows a manual retry', async () => {
  let attempts = 0;
  const result = await executeConversationTurn({
    send: async () => { attempts += 1; throw new TypeError('fetch failed'); },
    refreshList: async () => {}, refreshHistory: async () => ({ messages: [] }),
    message: 'Moje pytanie', baselineMessageCount: 0,
  });
  assert.equal(result.kind, 'error');
  assert.equal(attempts, 1);
});

test('malformed success is confirmed only when the user message and assistant reply are in refreshed history', async () => {
  let sends = 0;
  const successfulResponse = await executeConversationTurn({
    send: async () => { sends += 1; return { user_message: { role: 'user' }, assistant_message: { role: 'assistant' } }; },
    refreshList: async () => {}, refreshHistory: async () => null,
  });
  assert.equal(successfulResponse.kind, 'success');
  assert.equal(sends, 1);

  const result = await reconcileUnexpectedResponse({
    refreshHistory: async () => ({ messages: [
      { role: 'user', content: 'Treść pytania' },
      { role: 'assistant', content: 'Odpowiedź' },
    ] }),
    message: 'Treść pytania', baselineMessageCount: 0,
  });
  assert.equal(result.kind, 'confirmed');
  assert.equal(sends, 1);
});

test('persisted-turn classifier distinguishes absent, partial, complete and baseline history', () => {
  const baseline = [{ role: 'user', content: 'Treść pytania' }, { role: 'assistant', content: 'Stara odpowiedź' }];
  assert.equal(classifyPersistedTurn({ messages: baseline }, 'Treść pytania', baseline.length), PERSISTED_TURN_STATE.ABSENT);
  assert.equal(classifyPersistedTurn({ messages: [...baseline, { role: 'user', content: 'Nowe pytanie' }] }, 'Nowe pytanie', baseline.length), PERSISTED_TURN_STATE.PARTIAL);
  assert.equal(classifyPersistedTurn({ messages: [...baseline,
    { role: 'user', content: 'Nowe pytanie' }, { role: 'assistant', content: 'Odpowiedź' },
  ] }, 'Nowe pytanie', baseline.length), PERSISTED_TURN_STATE.COMPLETE);
});

test('persisted-turn classifier marks invalid histories as ambiguous', () => {
  assert.equal(classifyPersistedTurn(null, 'Pytanie'), PERSISTED_TURN_STATE.AMBIGUOUS);
  assert.equal(classifyPersistedTurn({ messages: 'not a list' }, 'Pytanie'), PERSISTED_TURN_STATE.AMBIGUOUS);
  assert.equal(classifyPersistedTurn({ messages: [null] }, 'Pytanie'), PERSISTED_TURN_STATE.AMBIGUOUS);
  assert.equal(classifyPersistedTurn({ messages: [{ role: 'system', content: 'Pytanie' }] }, 'Pytanie'), PERSISTED_TURN_STATE.AMBIGUOUS);
  assert.equal(classifyPersistedTurn({ messages: [] }, 'Pytanie', -1), PERSISTED_TURN_STATE.AMBIGUOUS);
});

test('both conversation-flow paths use the shared classification without changing outcomes', async () => {
  const pair = { messages: [
    { role: 'user', content: 'Nowe pytanie' },
    { role: 'assistant', content: 'Odpowiedź' },
  ] };
  const malformedResponse = await reconcileUnexpectedResponse({
    refreshHistory: async () => pair, message: 'Nowe pytanie', baselineMessageCount: 0,
  });
  assert.equal(malformedResponse.kind, 'confirmed');

  let attempts = 0;
  const networkPartial = await executeConversationTurn({
    send: async () => { attempts += 1; throw new TypeError('network'); },
    refreshHistory: async () => ({ messages: [{ role: 'user', content: 'Nowe pytanie' }] }),
    refreshList: async () => {}, message: 'Nowe pytanie', baselineMessageCount: 0,
  });
  assert.equal(networkPartial.kind, 'error');
  assert.equal(attempts, 1);
});

test('malformed success with absent, partial or ambiguous history never claims success', async () => {
  const absent = await reconcileUnexpectedResponse({
    refreshHistory: async () => ({ messages: [] }),
    message: 'Treść pytania', baselineMessageCount: 0,
  });
  assert.equal(absent.kind, 'absent');

  const partial = await reconcileUnexpectedResponse({
    refreshHistory: async () => ({ messages: [{ role: 'user', content: 'Treść pytania' }] }),
    message: 'Treść pytania', baselineMessageCount: 0,
  });
  assert.equal(partial.kind, 'partial');

  const ambiguous = await reconcileUnexpectedResponse({
    refreshHistory: async () => ({ messages: 'invalid' }),
    message: 'Treść pytania', baselineMessageCount: 0,
  });
  assert.equal(ambiguous.kind, 'uncertain');
});

test('malformed success with failed history refresh stays uncertain', async () => {
  const result = await reconcileUnexpectedResponse({
    refreshHistory: async () => { throw new Error('offline'); },
    message: 'Treść pytania', baselineMessageCount: 0,
  });
  assert.equal(result.kind, 'uncertain');
});

let failures = 0;
for (const { name, run } of cases) {
  try { await run(); console.log(`✓ ${name}`); }
  catch (error) { failures += 1; console.error(`✗ ${name}\n`, error); }
}
console.log(`${cases.length - failures}/${cases.length} frontend conversation flow checks passed`);
if (failures) process.exitCode = 1;
