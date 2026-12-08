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

const { act, cleanup, fireEvent, render, screen } = await import('@testing-library/react');
const { createServer } = await import('vite');
const vite = await createServer({ server: { middlewareMode: true }, appType: 'custom' });
const [{ default: Composer }, { default: MessageList }, { default: Sidebar }, { default: ChatPanel }] = await Promise.all([
  vite.ssrLoadModule('/src/components/Composer.jsx'),
  vite.ssrLoadModule('/src/components/MessageList.jsx'),
  vite.ssrLoadModule('/src/components/Sidebar.jsx'),
  vite.ssrLoadModule('/src/components/ChatPanel.jsx'),
]);

const cases = [];
const test = (name, run) => cases.push({ name, run });
const noop = () => {};

test('Composer accepts input and submits it once', async () => {
  const submitted = [];
  render(React.createElement(Composer, { isSending: false, onSend: async (text) => { submitted.push(text); return true; } }));
  const input = screen.getByRole('textbox', { name: 'Wiadomość' });
  fireEvent.change(input, { target: { value: 'Cześć MiniGPT' } });
  assert.equal(input.value, 'Cześć MiniGPT');
  await act(async () => fireEvent.click(screen.getByRole('button', { name: 'Wyślij wiadomość' })));
  assert.deepEqual(submitted, ['Cześć MiniGPT']);
  assert.equal(input.value, '');
});

test('Composer is disabled during an in-flight operation and retains text after failure', async () => {
  let sendCount = 0;
  const pending = new Promise((resolve) => { globalThis.finishComposerSend = resolve; });
  function BusyComposer() {
    const [busy, setBusy] = React.useState(false);
    const onSend = async () => {
      sendCount += 1;
      setBusy(true);
      try { await pending; return false; } finally { setBusy(false); }
    };
    return React.createElement(Composer, { isSending: busy, onSend });
  }
  render(React.createElement(BusyComposer));
  const input = screen.getByRole('textbox', { name: 'Wiadomość' });
  fireEvent.change(input, { target: { value: 'Zachowaj tę treść' } });
  const sendButton = screen.getByRole('button', { name: 'Wyślij wiadomość' });
  fireEvent.click(sendButton);
  assert.equal(sendCount, 1);
  assert.equal(input.disabled, true);
  assert.equal(sendButton.disabled, true);
  fireEvent.click(sendButton);
  assert.equal(sendCount, 1);
  await act(async () => {
    globalThis.finishComposerSend();
    await pending;
  });
  assert.equal(input.value, 'Zachowaj tę treść');
  assert.equal(input.disabled, false);
  delete globalThis.finishComposerSend;
});

test('MessageList displays both roles and its empty conversation state', () => {
  const messages = [
    { id: 'm-user', role: 'user', content: 'Pytanie użytkownika' },
    { id: 'm-assistant', role: 'assistant', content: 'Odpowiedź asystenta' },
  ];
  const view = render(React.createElement(MessageList, {
    messages, isSending: false, modelName: 'MiniGPT', onSuggestion: noop, hasConversation: true,
  }));
  assert.ok(screen.getByText('Pytanie użytkownika'));
  assert.ok(screen.getByText('Odpowiedź asystenta'));
  assert.ok(screen.getByText('MiniGPT'));
  view.rerender(React.createElement(MessageList, {
    messages: [], isSending: false, modelName: 'MiniGPT', onSuggestion: noop, hasConversation: true,
  }));
  assert.match(screen.getByText(/Rozpocznij rozmowę z MiniGPT/).textContent, /Rozpocznij rozmowę/);
});

test('MessageList displays the waiting indicator while the assistant is generating', () => {
  render(React.createElement(MessageList, {
    messages: [{ id: 'm-user', role: 'user', content: 'Pytanie' }],
    isSending: true, modelName: 'MiniGPT', onSuggestion: noop, hasConversation: true,
  }));
  assert.ok(screen.getByLabelText('Model odpowiada'));
});

const sidebarProps = (overrides = {}) => ({
  modelName: 'MiniGPT', connection: 'online', conversations: [], activeConversationId: null,
  loadingConversations: false, conversationListError: '', loadingConversationId: null,
  creatingConversation: false, conversationOperations: {}, onNewChat: noop, onRetry: noop,
  onRetryConversations: async () => {}, onOpen: noop, onRename: noop, onDelete: noop,
  mobileOpen: false, onClose: noop, ...overrides,
});

test('Sidebar displays saved conversations and the empty-list state', () => {
  const view = render(React.createElement(Sidebar, sidebarProps({
    conversations: [{ id: 'c1', title: 'Pierwsza' }, { id: 'c2', title: 'Druga' }],
  })));
  assert.ok(screen.getByRole('navigation', { name: 'Zapisane rozmowy' }));
  assert.ok(screen.getByText('Pierwsza', { exact: true }));
  assert.ok(screen.getByText('Druga', { exact: true }));
  view.rerender(React.createElement(Sidebar, sidebarProps()));
  assert.ok(screen.getByText('Brak zapisanych rozmów'));
});

test('Sidebar disables only actions for the operation in progress', () => {
  render(React.createElement(Sidebar, sidebarProps({
    conversations: [{ id: 'c1', title: 'Usuwana' }, { id: 'c2', title: 'Dostępna' }],
    conversationOperations: { c1: 'deleting' },
    creatingConversation: true,
  })));
  assert.equal(screen.getByRole('button', { name: 'Tworzenie rozmowy…' }).disabled, true);
  assert.equal(screen.getByRole('button', { name: 'Usuń rozmowę: Usuwana' }).disabled, true);
  assert.equal(screen.getByRole('button', { name: 'Zmień tytuł: Usuwana' }).disabled, true);
  assert.equal(screen.getByRole('button', { name: 'Usuń rozmowę: Dostępna' }).disabled, false);
});

test('ChatPanel renders history loading and API error states accessibly', () => {
  render(React.createElement(ChatPanel, {
    messages: [], isSending: false, loadingHistory: true, hasConversation: true,
    modelName: 'MiniGPT', connection: 'offline', error: 'Nie można połączyć się z API.', notice: '',
    onDismissNotice: noop, onSend: noop, onSuggestion: noop, onDismissError: noop,
    onOpenSidebar: noop, generationSettings: {}, onChangeGenerationSetting: noop,
    onResetGenerationSettings: noop, dashboardStatus: 'error', modelInfo: null,
    dashboardError: 'API niedostępne.', sendNeedsReconciliation: false, onReconcileSend: noop,
    composerResetKey: 0,
  }));
  assert.ok(screen.getByText('Ładowanie historii rozmowy…', { exact: true }));
  assert.ok(screen.getByRole('alert').textContent.includes('Nie można połączyć się z API.'));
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
console.log(`${cases.length - failures}/${cases.length} rendered UI behavior checks passed`);
if (failures) process.exitCode = 1;
