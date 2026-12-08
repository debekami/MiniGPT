import { useCallback, useEffect, useRef, useState } from 'react';
import { getHealth, getModel, getModels } from './api/client.js';
import ChatPanel from './components/ChatPanel.jsx';
import ModelDashboard from './components/ModelDashboard.jsx';
import Sidebar from './components/Sidebar.jsx';
import { useChat } from './hooks/useChat.js';
import { userFacingError } from './errorMessages.js';
import { createLatestRequestRunner } from './latestRequest.js';
import {
  generationOverride, resetGenerationSettings as getDefaultGenerationSettings, updateGenerationSetting,
} from './generationSettings.js';

export default function App() {
  const [connection, setConnection] = useState('checking');
  const [modelName, setModelName] = useState('—');
  const [modelInfo, setModelInfo] = useState(null);
  const [dashboardStatus, setDashboardStatus] = useState('loading');
  const [connectionError, setConnectionError] = useState('');
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [generationSettings, setGenerationSettings] = useState(getDefaultGenerationSettings);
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

  const send = useCallback(async (text) => {
    if (connection !== 'online') {
      setConnectionError('Najpierw uruchom backend MiniGPT i sprawdź połączenie.');
      return false;
    }
    return chat.sendMessage(text, generationOverride(generationSettings));
  }, [connection, chat.sendMessage, generationSettings]);

  const changeGenerationSetting = useCallback((name, value) => {
    setGenerationSettings((current) => updateGenerationSetting(current, name, value));
  }, []);

  const resetGenerationSettings = useCallback(() => {
    setGenerationSettings(getDefaultGenerationSettings());
  }, []);

  const deleteConversation = useCallback((conversation) => {
    if (window.confirm(`Usunąć rozmowę „${conversation.title}”? Tej operacji nie można cofnąć.`)) {
      chat.removeConversation(conversation.id);
    }
  }, [chat.removeConversation]);

  const renameConversation = useCallback((conversation) => {
    const title = window.prompt('Nowy tytuł rozmowy:', conversation.title);
    if (title !== null && title.trim()) chat.renameConversation(conversation.id, title);
  }, [chat.renameConversation]);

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
        onNewChat={createConversation}
        onRetry={retryApi}
        onRetryConversations={chat.refreshConversations}
        onOpen={chat.openConversation}
        onRename={renameConversation}
        onDelete={deleteConversation}
        mobileOpen={sidebarOpen}
        onClose={() => setSidebarOpen(false)}
      />
      <ChatPanel
        messages={chat.messages}
        isSending={chat.isSending}
        loadingHistory={chat.loadingHistory}
        hasConversation={Boolean(chat.activeConversationId)}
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
        onChangeGenerationSetting={changeGenerationSetting}
        onResetGenerationSettings={resetGenerationSettings}
        dashboardStatus={dashboardStatus}
        modelInfo={modelInfo}
        dashboardError={connectionError}
        sendNeedsReconciliation={chat.sendNeedsReconciliation}
        onReconcileSend={chat.reconcileUncertainSend}
        composerResetKey={chat.composerResetKey}
      />
    </div>
  );
}
