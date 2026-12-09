import assert from 'node:assert/strict';
import React from 'react';
import { JSDOM } from 'jsdom';

const dom = new JSDOM('<!doctype html><html><body></body></html>', { url: 'http://localhost/' });
globalThis.window = dom.window;
globalThis.document = dom.window.document;
globalThis.HTMLElement = dom.window.HTMLElement;
globalThis.Node = dom.window.Node;
globalThis.Event = dom.window.Event;
globalThis.MouseEvent = dom.window.MouseEvent;
globalThis.IS_REACT_ACT_ENVIRONMENT = true;
Object.defineProperty(globalThis, 'navigator', { value: dom.window.navigator, configurable: true });

const { act, cleanup, renderHook, waitFor } = await import('@testing-library/react');
const { createServer } = await import('vite');
const vite = await createServer({ server: { middlewareMode: true }, appType: 'custom' });
const { useChat } = await vite.ssrLoadModule('/src/hooks/useChat.js');

const cases = [];
const test = (name, run) => cases.push({ name, run });
const deferred = () => {
  let resolve;
  let reject;
  const promise = new Promise((res, rej) => { resolve = res; reject = rej; });
  return { promise, resolve, reject };
};
const jsonResponse = (body, status = 200) => ({
  ok: status >= 200 && status < 300,
  status,
  json: async () => body,
});
const conversation = (id) => ({
  id, title: `Rozmowa ${id}`, messages: [{ id: `${id}-m1`, role: 'user', content: `Historia ${id}` }],
});

async function withHook(fetchMock, run) {
  const previousFetch = globalThis.fetch;
  globalThis.fetch = fetchMock;
  const hook = renderHook(() => useChat());
  try {
    await waitFor(() => assert.equal(hook.result.current.loadingConversations, false));
    await run(hook.result);
  } finally {
    hook.unmount();
    globalThis.fetch = previousFetch;
  }
}

test('stopping before the first word gives the message back without an error', async () => {
  const chat = deferred();
  const calls = [];
  await withHook(async (path) => {
    calls.push(path);
    if (path === '/api/conversations') return jsonResponse({ data: [{ id: 'A', title: 'Rozmowa A' }] });
    if (path === '/api/conversations/A') return jsonResponse(conversation('A'));
    if (path === '/api/conversations/A/chat') return chat.promise;
    if (path === '/api/conversations/A/stop') {
      chat.resolve(jsonResponse({ detail: 'Generation stopped' }, 499));
      return { ok: true, status: 204 };
    }
    throw new Error(`Unexpected request: ${path}`);
  }, async (result) => {
    await act(async () => { await result.current.openConversation('A'); });
    await act(async () => { await result.current.stopGeneration(); });
    assert.ok(!calls.includes('/api/conversations/A/stop'));
    let sending;
    await act(async () => { sending = result.current.sendMessage('Hej'); });
    let sent;
    await act(async () => { await result.current.stopGeneration(); sent = await sending; });
    assert.equal(sent, false);
    assert.equal(result.current.error, '');
    assert.equal(result.current.isSending, false);
    assert.equal(result.current.isStopping, false);
    assert.equal(result.current.messages.length, 1);
  });
});

test('opening one conversation returns the tagged current result and applies its history', async () => {
  await withHook(async (path) => {
    if (path === '/api/conversations') return jsonResponse({ data: [{ id: 'A', title: 'Rozmowa A' }] });
    if (path === '/api/conversations/A') return jsonResponse(conversation('A'));
    throw new Error(`Unexpected request: ${path}`);
  }, async (result) => {
    let outcome;
    await act(async () => { outcome = await result.current.openConversation('A'); });
    assert.deepEqual(outcome, { status: 'opened', conversation: conversation('A') });
    assert.equal(result.current.activeConversationId, 'A');
    assert.equal(result.current.messages[0].content, 'Historia A');
  });
});

test('opening A then B and receiving B first marks the late A result stale', async () => {
  const a = deferred();
  const b = deferred();
  await withHook(async (path) => {
    if (path === '/api/conversations') return jsonResponse({ data: [] });
    if (path === '/api/conversations/A') return a.promise;
    if (path === '/api/conversations/B') return b.promise;
    throw new Error(`Unexpected request: ${path}`);
  }, async (result) => {
    let openA;
    let openB;
    await act(async () => {
      openA = result.current.openConversation('A');
      openB = result.current.openConversation('B');
    });

    let outcomeB;
    await act(async () => { b.resolve(jsonResponse(conversation('B'))); outcomeB = await openB; });
    let outcomeA;
    await act(async () => { a.resolve(jsonResponse(conversation('A'))); outcomeA = await openA; });

    assert.equal(outcomeB.status, 'opened');
    assert.deepEqual(outcomeA, { status: 'stale' });
    assert.equal(result.current.activeConversationId, 'B');
    assert.equal(result.current.messages[0].content, 'Historia B');
  });
});

test('an older request error after a newer success is stale and does not set an error', async () => {
  const a = deferred();
  await withHook(async (path) => {
    if (path === '/api/conversations') return jsonResponse({ data: [] });
    if (path === '/api/conversations/A') return a.promise;
    if (path === '/api/conversations/B') return jsonResponse(conversation('B'));
    throw new Error(`Unexpected request: ${path}`);
  }, async (result) => {
    let openA;
    await act(async () => { openA = result.current.openConversation('A'); });
    let outcomeB;
    await act(async () => { outcomeB = await result.current.openConversation('B'); });
    let outcomeA;
    await act(async () => { a.reject(new Error('older request failed')); outcomeA = await openA; });

    assert.equal(outcomeB.status, 'opened');
    assert.deepEqual(outcomeA, { status: 'stale' });
    assert.equal(result.current.activeConversationId, 'B');
    assert.equal(result.current.error, '');
  });
});

test('a current history error is distinguished from a stale request', async () => {
  await withHook(async (path) => {
    if (path === '/api/conversations') return jsonResponse({ data: [] });
    if (path === '/api/conversations/A') throw new Error('history unavailable');
    throw new Error(`Unexpected request: ${path}`);
  }, async (result) => {
    let outcome;
    await act(async () => { outcome = await result.current.openConversation('A'); });
    assert.equal(outcome.status, 'error');
    assert.match(outcome.error.message, /Nie można połączyć się z API/);
    assert.equal(result.current.loadingHistory, false);
    assert.match(result.current.error, /Sprawdź, czy backend działa/);
  });
});

test('create caller ignores a stale open result instead of reporting it as opened', async () => {
  const newConversationRead = deferred();
  const newReadStarted = deferred();
  await withHook(async (path, options = {}) => {
    if (path === '/api/conversations' && !options.method) return jsonResponse({ data: [] });
    if (path === '/api/conversations' && options.method === 'POST') return jsonResponse({ id: 'new', title: 'Nowa' }, 201);
    if (path === '/api/conversations/new') {
      newReadStarted.resolve();
      return newConversationRead.promise;
    }
    if (path === '/api/conversations/B') return jsonResponse(conversation('B'));
    throw new Error(`Unexpected request: ${path}`);
  }, async (result) => {
    let created;
    await act(async () => {
      created = result.current.createNewConversation();
      await newReadStarted.promise;
    });
    await act(async () => { await result.current.openConversation('B'); });
    let createResult;
    await act(async () => {
      newConversationRead.resolve(jsonResponse({ id: 'new', title: 'Nowa', messages: [] }));
      createResult = await created;
    });
    assert.equal(createResult, false);
    assert.equal(result.current.activeConversationId, 'B');
  });
});

test('uncertain-send recovery ignores a stale history result after the user selects another conversation', async () => {
  const reconciliationRead = deferred();
  let aReads = 0;
  await withHook(async (path, options = {}) => {
    if (path === '/api/conversations' && !options.method) return jsonResponse({ data: [] });
    if (path === '/api/conversations/A' && options.method === 'GET') {
      aReads += 1;
      if (aReads === 1) return jsonResponse({ id: 'A', title: 'A', messages: [] });
      if (aReads === 2) throw new Error('history unavailable during send');
      return reconciliationRead.promise;
    }
    if (path === '/api/conversations/B') return jsonResponse(conversation('B'));
    if (path === '/api/conversations/A/chat') throw new Error('network failed');
    throw new Error(`Unexpected request: ${path}`);
  }, async (result) => {
    await act(async () => { await result.current.openConversation('A'); });
    let sendResult;
    await act(async () => { sendResult = await result.current.sendMessage('Pytanie'); });
    assert.equal(sendResult, false);
    assert.equal(result.current.sendNeedsReconciliation, true);

    let recovery;
    await act(async () => { recovery = result.current.reconcileUncertainSend(); });
    await act(async () => { await result.current.openConversation('B'); });
    let recoveryResult;
    await act(async () => {
      reconciliationRead.resolve(jsonResponse({ id: 'A', title: 'A', messages: [
        { id: 'a-u', role: 'user', content: 'Pytanie' },
        { id: 'a-a', role: 'assistant', content: 'Odpowiedź' },
      ] }));
      recoveryResult = await recovery;
    });

    assert.equal(recoveryResult, false);
    assert.equal(result.current.activeConversationId, 'B');
    assert.equal(result.current.sendNeedsReconciliation, true);
  });
});

test('one list refresh returns the tagged current list', async () => {
  const rows = [{ id: 'A', title: 'Rozmowa A' }];
  await withHook(async (path) => {
    if (path === '/api/conversations') return jsonResponse({ data: rows });
    throw new Error(`Unexpected request: ${path}`);
  }, async (result) => {
    let outcome;
    await act(async () => { outcome = await result.current.refreshConversations(); });
    assert.deepEqual(outcome, { status: 'refreshed', conversations: rows });
    assert.deepEqual(result.current.conversations, rows);
  });
});

test('overlapping list refreshes return stale for the older success and keep the newer list', async () => {
  const older = deferred();
  const newer = deferred();
  let listRequests = 0;
  await withHook(async (path) => {
    if (path !== '/api/conversations') throw new Error(`Unexpected request: ${path}`);
    listRequests += 1;
    if (listRequests === 1) return jsonResponse({ data: [] });
    return listRequests === 2 ? older.promise : newer.promise;
  }, async (result) => {
    let oldRefresh;
    let newRefresh;
    await act(async () => {
      oldRefresh = result.current.refreshConversations();
      newRefresh = result.current.refreshConversations();
    });
    let newest;
    await act(async () => { newer.resolve(jsonResponse({ data: [{ id: 'new', title: 'Nowsza' }] })); newest = await newRefresh; });
    let stale;
    await act(async () => { older.resolve(jsonResponse({ data: [{ id: 'old', title: 'Starsza' }] })); stale = await oldRefresh; });
    assert.deepEqual(newest, { status: 'refreshed', conversations: [{ id: 'new', title: 'Nowsza' }] });
    assert.deepEqual(stale, { status: 'stale' });
    assert.deepEqual(result.current.conversations, [{ id: 'new', title: 'Nowsza' }]);
  });
});

test('older list error after newer success returns stale and does not replace state', async () => {
  const older = deferred();
  let listRequests = 0;
  await withHook(async (path) => {
    if (path !== '/api/conversations') throw new Error(`Unexpected request: ${path}`);
    listRequests += 1;
    if (listRequests === 1) return jsonResponse({ data: [] });
    if (listRequests === 2) return older.promise;
    return jsonResponse({ data: [{ id: 'new', title: 'Nowsza' }] });
  }, async (result) => {
    let oldRefresh;
    await act(async () => { oldRefresh = result.current.refreshConversations(); });
    await act(async () => { await result.current.refreshConversations(); });
    let stale;
    await act(async () => { older.reject(new Error('old refresh failed')); stale = await oldRefresh; });
    assert.deepEqual(stale, { status: 'stale' });
    assert.deepEqual(result.current.conversations, [{ id: 'new', title: 'Nowsza' }]);
    assert.equal(result.current.conversationListError, '');
  });
});

test('current list error keeps the previous list and returns an error result', async () => {
  let listRequests = 0;
  await withHook(async (path) => {
    if (path !== '/api/conversations') throw new Error(`Unexpected request: ${path}`);
    listRequests += 1;
    if (listRequests === 1) return jsonResponse({ data: [{ id: 'old', title: 'Zachowana' }] });
    throw new Error('refresh unavailable');
  }, async (result) => {
    let outcome;
    await act(async () => { outcome = await result.current.refreshConversations(); });
    assert.equal(outcome.status, 'error');
    assert.match(outcome.error.message, /Nie można połączyć się z API/);
    assert.deepEqual(result.current.conversations, [{ id: 'old', title: 'Zachowana' }]);
    assert.match(result.current.conversationListError, /Nie można połączyć się z API/);
  });
});

test('404 delete does not apply the stale refresh list over a newer list', async () => {
  const deleteRefresh = deferred();
  const deleteRefreshStarted = deferred();
  let listRequests = 0;
  await withHook(async (path, options = {}) => {
    if (path === '/api/conversations' && !options.method) {
      listRequests += 1;
      if (listRequests === 1) return jsonResponse({ data: [
        { id: 'gone', title: 'Nieaktualna' }, { id: 'keeper', title: 'Zachowana' },
      ] });
      if (listRequests === 2) {
        deleteRefreshStarted.resolve();
        return deleteRefresh.promise;
      }
      return jsonResponse({ data: [
        { id: 'keeper', title: 'Zachowana' }, { id: 'new', title: 'Najnowsza' },
      ] });
    }
    if (path === '/api/conversations/gone' && options.method === 'DELETE') {
      return jsonResponse({ detail: 'not found' }, 404);
    }
    throw new Error(`Unexpected request: ${path}`);
  }, async (result) => {
    let deletion;
    await act(async () => {
      deletion = result.current.removeConversation('gone');
      await deleteRefreshStarted.promise;
    });
    let newest;
    await act(async () => { newest = await result.current.refreshConversations(); });
    assert.equal(newest.status, 'refreshed');
    let deleted;
    await act(async () => {
      deleteRefresh.resolve(jsonResponse({ data: [
        { id: 'keeper', title: 'Zachowana' }, { id: 'old', title: 'Nieaktualny wpis' },
      ] }));
      deleted = await deletion;
    });
    assert.equal(deleted, false);
    assert.deepEqual(result.current.conversations, [
      { id: 'keeper', title: 'Zachowana' }, { id: 'new', title: 'Najnowsza' },
    ]);
  });
});

test('first message creates and titles a conversation; another one stays usable meanwhile', async () => {
  const answer = deferred();
  const titles = [];
  let history = [];
  const turn = (content) => ({
    user_message: { id: 1, role: 'user', content }, assistant_message: { id: 2, role: 'assistant', content: 'Odp' },
  });
  await withHook(async (path, options = {}) => {
    if (path === '/api/conversations' && options.method === 'POST') return jsonResponse({ id: 'N', title: 'Nowa rozmowa' }, 201);
    if (path === '/api/conversations') return jsonResponse({ data: [{ id: 'N', title: 'Nowa rozmowa' }, { id: 'B', title: 'B' }] });
    if (path === '/api/conversations/N/chat') return answer.promise;
    if (path === '/api/conversations/B/chat') return jsonResponse(turn('Drugie'));
    if (path === '/api/conversations/N' && options.method === 'PATCH') {
      titles.push(JSON.parse(options.body).title);
      return jsonResponse({ id: 'N', title: titles.at(-1) });
    }
    if (path === '/api/conversations/N') return jsonResponse({ id: 'N', title: 'Nowa rozmowa', messages: history });
    if (path === '/api/conversations/B') return jsonResponse({ id: 'B', title: 'B', messages: [] });
    throw new Error(`Unexpected request: ${path}`);
  }, async (result) => {
    let sending;
    await act(async () => { sending = result.current.sendMessage('Pytanie'); });
    await waitFor(() => assert.equal(result.current.isSending, true));
    assert.equal(result.current.activeConversationId, 'N');

    await act(async () => { await result.current.openConversation('B'); });
    assert.equal(result.current.isSending, false);
    let second;
    await act(async () => { second = await result.current.sendMessage('Drugie'); });
    assert.equal(second, true);

    await act(async () => { await result.current.openConversation('N'); });
    assert.equal(result.current.isSending, true);
    assert.deepEqual(result.current.messages.map((item) => item.content), ['Pytanie']);

    history = [turn('Pytanie').user_message, turn('Pytanie').assistant_message];
    let sent;
    await act(async () => { answer.resolve(jsonResponse(turn('Pytanie'))); sent = await sending; });
    assert.equal(sent, true);
    assert.deepEqual(result.current.messages.map((item) => item.content), ['Pytanie', 'Odp']);
    assert.equal(result.current.isSending, false);
    assert.deepEqual(titles, ['Pytanie']);
  });
});

let failures = 0;
for (const { name, run } of cases) {
  try {
    await run();
    console.log(`✓ ${name}`);
  } catch (error) {
    failures += 1;
    console.error(`✗ ${name}\n`, error);
  } finally {
    cleanup();
  }
}
await vite.close();
dom.window.close();
console.log(`${cases.length - failures}/${cases.length} useChat selection checks passed`);
if (failures) process.exitCode = 1;
