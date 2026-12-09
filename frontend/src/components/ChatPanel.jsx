import { useState } from 'react';
import Composer, { NEW_CONVERSATION_DRAFT } from './Composer.jsx';
import GenerationSettings from './GenerationSettings.jsx';
import MessageList from './MessageList.jsx';
import ModelDashboard from './ModelDashboard.jsx';
import ApiPanel from './ApiPanel.jsx';

export default function ChatPanel({
  messages,
  isSending,
  streamingText,
  loadingHistory,
  conversationId = null,
  modelName,
  connection,
  error,
  notice,
  onDismissNotice,
  onSend,
  onSuggestion,
  onDismissError,
  onOpenSidebar,
  generationSettings,
  maxAllowedTokens,
  onChangeGenerationSetting,
  onResetGenerationSettings,
  dashboardStatus,
  modelInfo,
  dashboardError,
  sendNeedsReconciliation,
  onReconcileSend,
  composerResetKey,
}) {
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [dashboardOpen, setDashboardOpen] = useState(false);
  const [apiOpen, setApiOpen] = useState(false);
  return (
    <main className="main-panel">
      <header className="topbar">
        <button className="mobile-menu-button" onClick={onOpenSidebar} aria-label="Otwórz listę rozmów">☰</button>
        <div className="mobile-brand"><span className="mobile-brand-dot" /> MiniGPT <b>Studio</b></div>
        <div className="topbar-context"><span>Rozmowa</span><span className="context-divider">/</span><span className="context-model">{modelName}</span></div>
        <div className="topbar-actions">
          <button
            className="api-toggle"
            aria-label="Panel API"
            aria-expanded={apiOpen}
            aria-controls="api-documentation-panel"
            onClick={() => {
              setApiOpen((open) => !open);
              setDashboardOpen(false);
              setSettingsOpen(false);
            }}
          >⌘ <span>Panel API</span></button>
          <button
            className="dashboard-toggle"
            aria-label="Informacje o modelu"
            aria-expanded={dashboardOpen}
            aria-controls="model-dashboard-panel"
            onClick={() => {
              setDashboardOpen((open) => !open);
              setSettingsOpen(false);
              setApiOpen(false);
            }}
          >▦ <span>Model</span></button>
          <button
            className="settings-toggle"
            aria-label="Ustawienia generowania"
            aria-expanded={settingsOpen}
            aria-controls="generation-settings-panel"
            onClick={() => {
              setSettingsOpen((open) => !open);
              setDashboardOpen(false);
              setApiOpen(false);
            }}
          >⚙ <span>Ustawienia</span></button>
          <div className="topbar-badge"><span /> lokalny model</div>
        </div>
      </header>

      {apiOpen && (
        <div id="api-documentation-panel" className="api-panel-wrap">
          <ApiPanel />
        </div>
      )}

      {dashboardOpen && (
        <div id="model-dashboard-panel" className="dashboard-panel-wrap">
          <ModelDashboard
            status={dashboardStatus}
            connection={connection}
            modelInfo={modelInfo}
            error={dashboardError}
          />
        </div>
      )}

      {settingsOpen && (
        <div id="generation-settings-panel" className="settings-panel-wrap">
          <GenerationSettings
            settings={generationSettings}
            maxAllowedTokens={maxAllowedTokens}
            onChange={onChangeGenerationSetting}
            onReset={onResetGenerationSettings}
          />
        </div>
      )}

      {error && (
        <div className="error-banner" role="alert">
          <span className="error-symbol">!</span>
          <span>{error}</span>
          {sendNeedsReconciliation && <button className="reconcile-send-button" onClick={onReconcileSend}>Odśwież historię</button>}
          {!sendNeedsReconciliation && <button onClick={onDismissError} aria-label="Zamknij komunikat">×</button>}
        </div>
      )}
      {notice && <div className="notice-banner" role="status">{notice}<button onClick={onDismissNotice} aria-label="Zamknij komunikat">×</button></div>}

      <section className={`conversation-area ${messages.length === 0 ? 'is-empty' : ''}`}>
        {loadingHistory ? <div className="history-loading" role="status">Ładowanie historii rozmowy…</div> : <MessageList
          messages={messages}
          isSending={isSending}
          streamingText={streamingText}
          modelName={modelName}
          onSuggestion={onSuggestion}
        />}
      </section>
      <Composer isSending={isSending} disabled={loadingHistory || sendNeedsReconciliation} draftKey={conversationId ?? NEW_CONVERSATION_DRAFT} resetKey={composerResetKey} onSend={onSend} />
    </main>
  );
}
