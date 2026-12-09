import { useEffect, useRef } from 'react';
import Icon from './Icon.jsx';

// Taken from the fine-tuning set, so the model has a fair chance to answer.
const SUGGESTIONS = [
  { icon: 'spark', color: 'violet', title: 'Poznaj model', message: 'Opowiedz o sobie' },
  { icon: 'globe', color: 'amber', title: 'Zapytaj o fakt', message: 'Jaka jest stolica Polski?' },
  { icon: 'list', color: 'mint', title: 'Poproś o listę', message: 'Wymień trzy owoce.' },
  { icon: 'smile', color: 'rose', title: 'Pośmiej się', message: 'Opowiedz mi żart.' },
];

function AssistantMark() {
  return <div className="assistant-mark" aria-hidden="true"><i /><i /><i /><i /></div>;
}

export default function MessageList({
  messages, isSending, streamingText = '', isStopping = false, onStop, modelName, onSuggestion,
}) {
  const historyRef = useRef(null);
  useEffect(() => {
    const history = historyRef.current;
    if (history) history.scrollTo({ top: history.scrollHeight, behavior: 'smooth' });
  }, [messages, isSending]);
  useEffect(() => {
    const history = historyRef.current;
    if (!streamingText || !history) return;
    // Follow the text, unless the user scrolled up to read something.
    const distance = history.scrollHeight - history.scrollTop - history.clientHeight;
    if (distance < 140) history.scrollTo({ top: history.scrollHeight });
  }, [streamingText]);

  if (messages.length === 0) {
    return (
      <div className="welcome-state">
        <div className="welcome-orbit"><AssistantMark /></div>
        <div className="eyebrow">PRACOWNIA JĘZYKOWA</div>
        <h1>Myśl na głos.<br /><span>Odkrywaj po swojemu.</span></h1>
        <p>Rozpocznij rozmowę z {modelName === '—' ? 'MiniGPT' : modelName}. To mały model, więc najlepiej radzi sobie z krótkimi, prostymi pytaniami.</p>
        <div className="suggestion-grid">
          {SUGGESTIONS.map(({ icon, color, title, message }) => (
            <button key={message} onClick={() => onSuggestion(message)}>
              <span className={`suggestion-icon ${color}`}><Icon name={icon} /></span>
              <span><strong>{title}</strong><small>{message}</small></span>
            </button>
          ))}
        </div>
      </div>
    );
  }

  return (
    <div className="message-list" ref={historyRef} aria-live="polite" aria-busy={isSending}>
      {messages.map((message, index) => (
        <article className={`message-row ${message.role} ${message.pending ? 'optimistic' : ''}`} key={message.id ?? `${index}-${message.role}`}>
          {message.role === 'assistant' ? (
            <AssistantMark />
          ) : (
            <div className="user-mark" aria-label="Ty">T</div>
          )}
          <div className="message-content">
            <div className="message-author">
              {message.role === 'assistant' ? modelName : 'Ty'}
              {message.pending && !streamingText && <span className="message-pending-label">Wysyłanie…</span>}
            </div>
            <div className="message-text">{message.content}</div>
          </div>
        </article>
      ))}
      {isSending && (
        <article className="message-row assistant pending-row">
          <AssistantMark />
          <div className="message-content">
            <div className="message-author">
              {modelName}
              {onStop && (
                <button type="button" className="stop-button" onClick={onStop} disabled={isStopping}>
                  <i aria-hidden="true" />{isStopping ? 'Zatrzymuję…' : 'Stop'}
                </button>
              )}
            </div>
            {streamingText
              ? <div className="message-text streaming">{streamingText}</div>
              : <div className="typing-indicator" aria-label="Model odpowiada"><i /><i /><i /></div>}
          </div>
        </article>
      )}
    </div>
  );
}
