import { useMemo, useState } from 'react';
import Icon from './Icon.jsx';
import { SFT_EXPORT_URL } from '../api/client.js';
import { groupConversations } from '../conversationGroups.js';
import TokenUsage from './TokenUsage.jsx';

function Mark() {
  return (
    <div className="brand-mark" aria-hidden="true">
      <span />
      <span />
      <span />
      <span />
    </div>
  );
}

export default function Sidebar({
  modelName, connection, conversations, activeConversationId, loadingConversations,
  conversationListError, loadingConversationId, creatingConversation, conversationOperations,
  sendingConversations = {}, usage = null, ratings = null, onNewChat, onRetry, onRetryConversations, onOpen, onRename, onDelete, mobileOpen, onClose,
}) {
  const [query, setQuery] = useState('');
  const groups = useMemo(() => groupConversations(conversations, query), [conversations, query]);
  const renderConversation = (conversation) => {
    const busy = loadingConversationId === conversation.id || Boolean(sendingConversations[conversation.id]);
    return (
      <div className={`conversation-item ${conversation.id === activeConversationId ? 'active' : ''}`} key={conversation.id}>
        <button
          className="conversation-open"
          title={conversation.title}
          disabled={loadingConversationId === conversation.id}
          onClick={() => { onOpen(conversation.id); onClose?.(); }}
        >
          <span className={`conversation-icon ${busy ? 'loading' : ''}`} aria-hidden="true">{busy ? null : <Icon name="chat" />}</span>
          <span className="conversation-title">{conversation.title}</span>
        </button>
        <button className="conversation-action" title={conversationOperations[conversation.id] === 'renaming' ? 'Zmiana tytułu…' : 'Zmień tytuł'} aria-label={`Zmień tytuł: ${conversation.title}`} disabled={Boolean(conversationOperations[conversation.id])} onClick={() => onRename(conversation)}>{conversationOperations[conversation.id] === 'renaming' ? '…' : <Icon name="edit" />}</button>
        <button className="conversation-action delete" title={conversationOperations[conversation.id] === 'deleting' ? 'Usuwanie…' : 'Usuń rozmowę'} aria-label={`Usuń rozmowę: ${conversation.title}`} disabled={Boolean(conversationOperations[conversation.id])} onClick={() => onDelete(conversation)}>{conversationOperations[conversation.id] === 'deleting' ? '…' : <Icon name="trash" />}</button>
      </div>
    );
  };

  const connectionText = {
    checking: 'Sprawdzanie połączenia',
    online: 'API połączone',
    offline: 'API niedostępne',
  }[connection];

  return (
    <>
    {mobileOpen && <button className="sidebar-backdrop" aria-label="Zamknij menu" onClick={onClose} />}
    <aside className={`sidebar ${mobileOpen ? 'mobile-open' : ''}`}>
      <div className="brand-lockup">
        <Mark />
        <div>
          <div className="brand-name">MiniGPT <span>Studio</span></div>
          <div className="brand-caption">LOKALNY MODEL JĘZYKOWY</div>
        </div>
      </div>

      <button className="new-chat-button" onClick={onNewChat} disabled={creatingConversation}>
        <span className="plus-icon" aria-hidden="true"><Icon name="plus" /></span>
        {creatingConversation ? 'Tworzenie rozmowy…' : 'Nowa rozmowa'}
      </button>

      <div className="conversation-section">
        <div className="conversation-list-heading"><span>ROZMOWY</span>{loadingConversations && <i aria-label="Ładowanie" />}</div>
        {conversations.length > 0 && (
          <label className="conversation-search">
            <Icon name="search" />
            <input
              type="search" placeholder="Szukaj rozmów" aria-label="Szukaj rozmów" value={query}
              onChange={(event) => setQuery(event.target.value)}
              onKeyDown={(event) => { if (event.key === 'Escape') setQuery(''); }}
            />
          </label>
        )}
        {loadingConversations && conversations.length === 0 ? (
          <div className="conversation-list-state">Ładowanie rozmów…</div>
        ) : conversationListError && conversations.length === 0 ? (
          <div className="conversation-list-state conversation-list-error">
            <span>{conversationListError}</span>
            <button type="button" onClick={() => { void onRetryConversations(); }} disabled={loadingConversations}>
              {loadingConversations ? 'Odświeżanie…' : 'Spróbuj ponownie'}
            </button>
          </div>
        ) : conversations.length === 0 ? (
          <div className="conversation-list-state">Brak zapisanych rozmów</div>
        ) : (
          <>
          {conversationListError && (
            <div className="conversation-list-state conversation-list-error">
              <span>{conversationListError}</span>
              <button type="button" onClick={() => { void onRetryConversations(); }} disabled={loadingConversations}>
                {loadingConversations ? 'Odświeżanie…' : 'Spróbuj ponownie'}
              </button>
            </div>
          )}
          <nav className="conversation-list" aria-label="Zapisane rozmowy">
            {groups.length === 0 && <div className="conversation-list-state">Brak rozmów pasujących do „{query.trim()}”</div>}
            {groups.map((group) => (
              <section className="conversation-group" key={group.label} aria-label={group.label}>
                <h3 className="conversation-group-label">{group.label}</h3>
                {group.conversations.map(renderConversation)}
              </section>
            ))}
          </nav>
          </>
        )}
      </div>

      <div className="sidebar-section-label">ŚRODOWISKO</div>
      <div className="sidebar-model-card">
        <div className="model-glyph" aria-hidden="true">M</div>
        <div className="model-meta">
          <span className="model-label">AKTYWNY MODEL</span>
          <span className="model-name" title={modelName}>{modelName !== '—' ? modelName : connection === 'checking' ? 'Ładowanie…' : 'Brak modelu'}</span>
        </div>
        <span className={`model-indicator connection-dot ${connection}`} aria-hidden="true" />
      </div>

      <TokenUsage usage={usage} conversationId={activeConversationId} />

      {ratings && (
        <section className="training-export" aria-label="Dane do treningu">
          <span className="model-label">DANE DO TRENINGU</span>
          <div className="training-counts">
            <span title="Dobre odpowiedzi"><Icon name="thumbUp" />{ratings.good}</span>
            <span title="Słabe odpowiedzi"><Icon name="thumbDown" />{ratings.bad}</span>
            <span title="Słabe odpowiedzi z poprawką">poprawione {ratings.corrected}</span>
          </div>
          {ratings.exportable > 0 ? (
            <a className="export-button" href={SFT_EXPORT_URL} download>
              <Icon name="download" />Pobierz JSONL ({ratings.exportable})
            </a>
          ) : (
            <p className="training-hint">Oceniaj odpowiedzi 👍/👎, żeby zebrać przykłady do fine-tuningu.</p>
          )}
        </section>
      )}

      <div className="sidebar-spacer" />
      <div className="sidebar-footer">
        <div className="connection-row">
          <span className={`connection-dot ${connection}`} />
          <span>{connectionText}</span>
          {connection !== 'online' && (
            <button className="retry-button" onClick={onRetry} disabled={connection === 'checking'}>
              {connection === 'checking' ? 'Sprawdzanie…' : 'Ponów'}
            </button>
          )}
        </div>
        <div className="local-note"><span aria-hidden="true"><Icon name="lock" /></span> Twoje rozmowy pozostają lokalne</div>
        <div className="version-label">MINIGPT STUDIO <span>·</span> 0.1</div>
      </div>
    </aside>
    </>
  );
}
