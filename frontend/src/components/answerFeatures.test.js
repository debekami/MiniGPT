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
dom.window.HTMLElement.prototype.scrollTo = function scrollTo() {};

const { act, cleanup, fireEvent, render, renderHook, screen, waitFor } = await import('@testing-library/react');
const { createServer } = await import('vite');
const vite = await createServer({ server: { middlewareMode: true }, appType: 'custom' });
const [{ default: MessageList }, { default: Sidebar }, { useChat }] = await Promise.all([
  vite.ssrLoadModule('/src/components/MessageList.jsx'),
  vite.ssrLoadModule('/src/components/Sidebar.jsx'),
  vite.ssrLoadModule('/src/hooks/useChat.js'),
]);

const cases = [];
const test = (name, run) => cases.push({ name, run });
const noop = () => {};
const jsonResponse = (body, status = 200) => ({ ok: status >= 200 && status < 300, status, json: async () => body });

const turn = [
  { id: 1, role: 'user', content: 'Pierwsze' },
  { id: 2, role: 'assistant', content: 'Odpowiedź 1', stats: { output_tokens: 5, duration_ms: 2000, token_details: false } },
  { id: 3, role: 'user', content: 'Drugie' },
  { id: 4, role: 'assistant', content: 'Odpowiedź 2', rating: 1 },
];

test('answers get copy and rating; only the last turn can be answered again or edited', async () => {
  const rated = [];
  const edited = [];
  let regenerated = 0;
  render(React.createElement(MessageList, {
    messages: turn, isSending: false, modelName: 'MiniGPT', onSuggestion: noop,
    onRate: async (...args) => { rated.push(args); return true; },
    onRegenerate: () => { regenerated += 1; },
    onEditLast: (text) => edited.push(text),
  }));
  assert.equal(screen.getAllByRole('button', { name: 'Wygeneruj ponownie' }).length, 1);
  assert.equal(screen.getAllByRole('button', { name: 'Edytuj i wyślij ponownie' }).length, 1);
  assert.ok(screen.getByText('5 tokenów · 2 s · 2,5 tok/s'));
  assert.equal(screen.getByRole('button', { name: 'Dobra odpowiedź (cofnij)' }).getAttribute('aria-pressed'), 'true');

  fireEvent.click(screen.getByRole('button', { name: 'Wygeneruj ponownie' }));
  assert.equal(regenerated, 1);
  await act(async () => { fireEvent.click(screen.getAllByRole('button', { name: 'Dobra odpowiedź' })[0]); });
  assert.deepEqual(rated[0], [2, 1, null]);

  fireEvent.click(screen.getByRole('button', { name: 'Edytuj i wyślij ponownie' }));
  const editor = screen.getByRole('textbox', { name: 'Edytuj wiadomość' });
  assert.equal(editor.value, 'Drugie');
  fireEvent.change(editor, { target: { value: 'Drugie, poprawione' } });
  fireEvent.keyDown(editor, { key: 'Enter' });
  assert.deepEqual(edited, ['Drugie, poprawione']);
});

test('a bad rating asks for a better answer, which is saved with it', async () => {
  const rated = [];
  render(React.createElement(MessageList, {
    messages: turn.slice(0, 2), isSending: false, modelName: 'MiniGPT', onSuggestion: noop,
    onRate: async (...args) => { rated.push(args); return true; },
  }));
  await act(async () => { fireEvent.click(screen.getByRole('button', { name: 'Słaba odpowiedź' })); });
  const field = screen.getByLabelText(/Jak powinna brzmieć/);
  fireEvent.change(field, { target: { value: 'Lepsza odpowiedź' } });
  await act(async () => { fireEvent.click(screen.getByRole('button', { name: 'Zapisz poprawkę' })); });
  assert.deepEqual(rated, [[2, -1, null], [2, -1, 'Lepsza odpowiedź']]);
});

test('nothing can be answered again while the model is writing', () => {
  render(React.createElement(MessageList, {
    messages: turn, isSending: true, modelName: 'MiniGPT', onSuggestion: noop,
    onRate: noop, onRegenerate: noop, onEditLast: noop,
  }));
  assert.equal(screen.queryByRole('button', { name: 'Wygeneruj ponownie' }), null);
  assert.equal(screen.queryByRole('button', { name: 'Edytuj i wyślij ponownie' }), null);
});

test('the sidebar finds conversations without accents and shows the export', () => {
  const today = new Date().toISOString();
  render(React.createElement(Sidebar, {
    modelName: 'MiniGPT', connection: 'online', activeConversationId: null,
    conversations: [
      { id: 'a', title: 'Żółw i zając', updated_at: today },
      { id: 'b', title: 'Stolica Polski', updated_at: today },
    ],
    loadingConversations: false, conversationListError: '', loadingConversationId: null,
    creatingConversation: false, conversationOperations: {}, onNewChat: noop, onRetry: noop,
    onRetryConversations: async () => {}, onOpen: noop, onRename: noop, onDelete: noop,
    mobileOpen: false, onClose: noop, ratings: { good: 2, bad: 1, corrected: 1, exportable: 3 },
  }));
  assert.ok(screen.getByText('Dzisiaj'));
  fireEvent.change(screen.getByRole('searchbox', { name: 'Szukaj rozmów' }), { target: { value: 'zolw' } });
  assert.ok(screen.getByText('Żółw i zając'));
  assert.equal(screen.queryByText('Stolica Polski'), null);
  assert.equal(screen.getByRole('link', { name: /Pobierz JSONL \(3\)/ }).getAttribute('href'), '/api/export/sft.jsonl');
});

async function withChat(fetchMock, run) {
  const previousFetch = globalThis.fetch;
  globalThis.fetch = fetchMock;
  const hook = renderHook(() => useChat());
  try {
    await waitFor(() => assert.equal(hook.result.current.loadingConversations, false));
    await act(async () => { await hook.result.current.openConversation('A'); });
    await run(hook.result);
  } finally {
    hook.unmount();
    globalThis.fetch = previousFetch;
  }
}

const history = { id: 'A', title: 'A', messages: turn };

test('answering again replaces the last turn on success', async () => {
  const bodies = [];
  await withChat(async (path, options) => {
    if (path === '/api/conversations') return jsonResponse({ data: [{ id: 'A', title: 'A' }] });
    if (path === '/api/conversations/A') return jsonResponse(history);
    if (path === '/api/conversations/A/chat') {
      bodies.push(JSON.parse(options.body));
      return jsonResponse({
        conversation_id: 'A',
        user_message: { id: 5, role: 'user', content: 'Drugie' },
        assistant_message: { id: 6, role: 'assistant', content: 'Nowa odpowiedź' },
      });
    }
    throw new Error(`Unexpected request: ${path}`);
  }, async (result) => {
    let sent;
    await act(async () => { sent = await result.current.sendMessage('Drugie', undefined, { replaceLastTurn: true }); });
    assert.equal(sent, true);
    assert.deepEqual(bodies, [{ message: 'Drugie', replace_last_turn: true }]);
    assert.deepEqual(result.current.messages.map((item) => item.id), [1, 2, 5, 6]);
  });
});

test('a failed answer again keeps the old turn', async () => {
  await withChat(async (path) => {
    if (path === '/api/conversations') return jsonResponse({ data: [{ id: 'A', title: 'A' }] });
    if (path === '/api/conversations/A') return jsonResponse(history);
    if (path === '/api/conversations/A/chat') return jsonResponse({ detail: 'Text generation failed' }, 500);
    throw new Error(`Unexpected request: ${path}`);
  }, async (result) => {
    let sent;
    await act(async () => { sent = await result.current.sendMessage('Inne', undefined, { replaceLastTurn: true }); });
    assert.equal(sent, false);
    assert.deepEqual(result.current.messages.map((item) => item.id), [1, 2, 3, 4]);
    assert.notEqual(result.current.error, '');
  });
});

test('a rating replaces the shown answer with the saved one', async () => {
  await withChat(async (path, options) => {
    if (path === '/api/conversations') return jsonResponse({ data: [{ id: 'A', title: 'A' }] });
    if (path === '/api/conversations/A') return jsonResponse(history);
    if (path === '/api/messages/2/rating') {
      assert.deepEqual(JSON.parse(options.body), { rating: -1, correction: 'Lepiej' });
      return jsonResponse({ ...turn[1], rating: -1, correction: 'Lepiej' });
    }
    throw new Error(`Unexpected request: ${path}`);
  }, async (result) => {
    await act(async () => { await result.current.rateAnswer(2, -1, ' Lepiej '); });
    assert.equal(result.current.messages[1].correction, 'Lepiej');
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
console.log(`${cases.length - failures}/${cases.length} answer feature checks passed`);
if (failures) process.exitCode = 1;
