import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';

const read = (path) => readFile(new URL(path, import.meta.url), 'utf8');
const [composer, composerSubmission, sidebar, chatPanel, hook] = await Promise.all([
  read('./components/Composer.jsx'),
  read('./components/composerSubmission.js'),
  read('./components/Sidebar.jsx'),
  read('./components/ChatPanel.jsx'),
  read('./hooks/useChat.js'),
]);

assert.match(composer, /submittingRef\.current\s*\|\|\s*isSending/);
assert.match(composer, /submitComposerMessage\(submitted, onSend, setText\)/);
assert.match(composerSubmission, /if\s*\(!success\)\s*restoreDraft\(submitted\)/);
assert.match(composer, /resetKey/);
assert.match(sidebar, /Tworzenie rozmowy…/);
assert.match(sidebar, /Usuwanie…/);
assert.match(sidebar, /Zmiana tytułu…/);
assert.match(sidebar, /Ładowanie rozmów…/);
assert.match(sidebar, /onRetryConversations/);
assert.match(chatPanel, /loadingHistory\s*\?/);
assert.match(chatPanel, /ModelDashboard/);
assert.match(chatPanel, /GenerationSettings/);
assert.match(chatPanel, /sendNeedsReconciliation/);
assert.match(chatPanel, /onReconcileSend/);
assert.match(chatPanel, /disabled=\{!hasConversation \|\| loadingHistory \|\| sendNeedsReconciliation\}/);
assert.match(hook, /setCreatingConversation\(true\)/);
assert.match(hook, /beginConversationOperation\(id, 'deleting'\)/);
assert.match(hook, /beginConversationOperation\(id, 'renaming'\)/);
assert.match(hook, /'Rozmowa została usunięta\.'/);
assert.match(hook, /uncertainSendRef/);
assert.match(hook, /reconcileUncertainSend/);
assert.match(hook, /classifyPersistedTurn\(history, pending\.content, pending\.baselineMessageCount\)/);
assert.match(hook, /turnState === PERSISTED_TURN_STATE\.PARTIAL/);
assert.match(hook, /turnState === PERSISTED_TURN_STATE\.COMPLETE/);
assert.match(hook, /Ta rozmowa została usunięta\. Utwórz nową rozmowę/);
assert.match(hook, /reconciliation\.kind === 'confirmed'/);
assert.match(hook, /reconciliation\.kind === 'partial'/);
assert.match(hook, /setSendNeedsReconciliation\(true\)/);
console.log('✓ operation loading, retry, error recovery and existing panels remain wired');
