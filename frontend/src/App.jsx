import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { getHealth, getModel, getModels, getUsage } from './api/client.js';
import ConversationDialog from './components/ConversationDialog.jsx';
import ChatPanel from './components/ChatPanel.jsx';
import Sidebar from './components/Sidebar.jsx';
import { useChat } from './hooks/useChat.js';
import { userFacingError } from './errorMessages.js';
import { createLatestRequestRunner } from './latestRequest.js';
import {
  generationOverride, sanitizeGenerationOverrides, serverGenerationDefaults, updateGenerationSetting,
} from './generationSettings.js';
import { loadStored, saveStored } from './storage.js';

const HEALTH_CHECK_INTERVAL_MS = 10_000;

export default function App() {
  const [connection, setConnection] = useState('checking');
  const [modelName, setModelName] = useState('—');
  const [modelInfo, setModelInfo] = useState(null);
  const [dashboardStatus, setDashboardStatus] = useState('loading');
  const [connectionError, setConnectionError] = useState('');
  const [sidebarOpen, setSidebarOpen] = useState(false);
  // Only what the user changed; everything else follows the server.
  const [generationOverrides, setGenerationOverrides] = useState(
    () => sanitizeGenerationOverrides(loadStored('generation'), Infinity),
  );
  const { defaults, maxAllowed } = useMemo(() => serverGenerationDefaults(modelInfo), [modelInfo]);
  const generationSettings = useMemo(
    () => ({ ...defaults, ...sanitizeGenerationOverrides(generationOverrides, maxAllowed) }),
    [defaults, generationOverrides, maxAllowed],
  );
  const apiCheckRunnerRef = useRef(null);
  if (apiCheckRunnerRef.current === null) apiCheckRunnerRef.current = createLatestRequestRunner();
  const chat = useChat();

  const checkApi = useCallback(async ({ refreshConversationList = false } = {}) => {
    setConnection('checking');
    setConnectionError('');
    setDashboardStatus('loading');
    setModelInfo(null);
    await apiCheckRunnerRef.current(async (isCurrent) => {
      const [health, models] = await Promise.all([getHealth(), getModels()]);
      if (health.status !== 'ok' || !health.model_loaded) {
        return {
          kind: 'not-ready',
          modelName: models.data?.[0]?.id || '—',
          dashboardStatus: models.data?.length ? 'error' : 'empty',
        };
      }
      const modelId = models.data?.[0]?.id;
      if (!modelId) {
        return { kind: 'no-model' };
      }
      if (!isCurrent()) return { kind: 'stale' };
      setModelName(modelId);
      const details = await getModel(modelId);
      return { kind: 'ready', modelId, details };
    }, (result) => {
      if (result.kind === 'not-ready') {
        setConnection('offline');
        setConnectionError('Backend działa, ale model nie jest załadowany.');
        setModelName(result.modelName);
        setDashboardStatus(result.dashboardStatus);
        return;
      }
      if (result.kind === 'no-model') {
        setConnection('online');
        setModelName('—');
        setDashboardStatus('empty');
        return;
      }
      if (result.kind === 'stale') return;
      setModelName(result.modelId);
      setModelInfo(result.details);
      setDashboardStatus('ready');
      setConnection('online');
      if (refreshConversationList) void chat.refreshConversations();
    }, (checkError) => {
      setConnection('offline');
      setDashboardStatus('error');
      setModelInfo(null);
      setConnectionError(userFacingError(checkError, 'dashboard'));
    });
  }, [chat.refreshConversations]);

  const retryApi = useCallback(() => checkApi({ refreshConversationList: true }), [checkApi]);

  useEffect(() => { checkApi(); }, [checkApi]);

  const connectionRef = useRef(connection);
  useEffect(() => { connectionRef.current = connection; }, [connection]);
  const pollingRef = useRef(false);

  /** Notice quietly when the backend goes away or comes back. */
  const pollHealth = useCallback(async () => {
    if (pollingRef.current || connectionRef.current === 'checking') return;
    pollingRef.current = true;
    try {
      const health = await getHealth();
      if (connectionRef.current === 'offline' && health.model_loaded) await retryApi();
    } catch (healthError) {
      if (connectionRef.current === 'online') {
        setConnection('offline');
        setConnectionError(userFacingError(healthError, 'dashboard'));
      }
    } finally {
      pollingRef.current = false;
    }
  }, [retryApi]);

  useEffect(() => {
    const timer = window.setInterval(() => { void pollHealth(); }, HEALTH_CHECK_INTERVAL_MS);
    return () => window.clearInterval(timer);
  }, [pollHealth]);

  // Token counter: read on connecting and again after every answer.
  const [usage, setUsage] = useState(null);
  const usageRunnerRef = useRef(null);
  if (usageRunnerRef.current === null) usageRunnerRef.current = createLatestRequestRunner();
  const sendingCount = Object.keys(chat.sendingConversations).length;
  useEffect(() => {
    // Only informative, so an error just leaves the previous numbers.
    if (connection === 'online') void usageRunnerRef.current(() => getUsage(), setUsage, () => {});
  }, [connection, sendingCount]);

  // Reopen the conversation that was open before the page was reloaded.
  const restoreRef = useRef(loadStored('conversation'));
  const activeConversationId = chat.activeConversationId;
  useEffect(() => {
    if (activeConversationId) {
      restoreRef.current = null;
      saveStored('conversation', activeConversationId);
    } else if (restoreRef.current === null) saveStored('conversation', null);
  }, [activeConversationId]);
  useEffect(() => {
    const id = restoreRef.current;
    if (!id || chat.loadingConversations || chat.conversationListError) return;
    restoreRef.current = null;
    if (chat.conversations.some((item) => item.id === id)) void chat.openConversation(id);
    else saveStored('conversation', null);
  }, [chat.loadingConversations, chat.conversationListError, chat.conversations, chat.openConversation]);

  useEffect(() => {
    saveStored('generation', Object.keys(generationOverrides).length ? generationOverrides : null);
  }, [generationOverrides]);

  const send = useCallback(async (text) => {
    if (connection !== 'online') {
      setConnectionError('Najpierw uruchom backend MiniGPT i sprawdź połączenie.');
      return false;
    }
    const sent = await chat.sendMessage(text, generationOverride(generationSettings, defaults));
    if (!sent) void pollHealth();
    return sent;
  }, [connection, chat.sendMessage, generationSettings, defaults, pollHealth]);

  const changeGenerationSetting = useCallback((name, value) => {
    setGenerationOverrides((current) => updateGenerationSetting(current, name, value, maxAllowed));
  }, [maxAllowed]);

  const resetGenerationSettings = useCallback(() => {
    setGenerationOverrides({});
  }, []);

  // The open question about a conversation: { kind: 'rename' | 'delete', conversation }.
  const [dialog, setDialog] = useState(null);
  const confirmDialog = (title) => {
    const { kind, conversation } = dialog;
    if (kind === 'delete') chat.removeConversation(conversation.id);
    else if (title.trim() !== conversation.title) chat.renameConversation(conversation.id, title);
  };

  const createConversation = useCallback(() => {
    setSidebarOpen(false);
    return chat.createNewConversation();
  }, [chat.createNewConversation]);

  const activeError = chat.error || connectionError;
  const closeError = chat.error ? chat.dismissError : () => setConnectionError('');

  return (
    <div className="studio-shell">
      <Sidebar
        modelName={modelName}
        connection={connection}
        conversations={chat.conversations}
        activeConversationId={chat.activeConversationId}
        loadingConversations={chat.loadingConversations}
        conversationListError={chat.conversationListError}
        loadingConversationId={chat.loadingConversationId}
        creatingConversation={chat.creatingConversation}
        conversationOperations={chat.conversationOperations}
        sendingConversations={chat.sendingConversations}
        usage={usage}
        onNewChat={createConversation}
        onRetry={retryApi}
        onRetryConversations={chat.refreshConversations}
        onOpen={chat.openConversation}
        onRename={(conversation) => setDialog({ kind: 'rename', conversation })}
        onDelete={(conversation) => setDialog({ kind: 'delete', conversation })}
        mobileOpen={sidebarOpen}
        onClose={() => setSidebarOpen(false)}
      />
      <ChatPanel
        messages={chat.messages}
        isSending={chat.isSending}
        streamingText={chat.streamingText}
        isStopping={chat.isStopping}
        onStop={chat.stopGeneration}
        loadingHistory={chat.loadingHistory}
        conversationId={chat.activeConversationId}
        modelName={modelName}
        connection={connection}
        error={activeError}
        notice={chat.notice}
        onDismissNotice={chat.dismissNotice}
        onSend={send}
        onSuggestion={send}
        onDismissError={closeError}
        onOpenSidebar={() => setSidebarOpen(true)}
        generationSettings={generationSettings}
        maxAllowedTokens={maxAllowed}
        onChangeGenerationSetting={changeGenerationSetting}
        onResetGenerationSettings={resetGenerationSettings}
        dashboardStatus={dashboardStatus}
        modelInfo={modelInfo}
        dashboardError={connectionError}
        sendNeedsReconciliation={chat.sendNeedsReconciliation}
        onReconcileSend={chat.reconcileUncertainSend}
        composerResetKey={chat.composerResetKey}
      />
      {dialog && <ConversationDialog {...dialog} onConfirm={confirmDialog} onClose={() => setDialog(null)} />}
    </div>
  );
}
