import { useEffect, useRef, useState } from 'react';
import Icon from './Icon.jsx';
import { pickSuggestions } from '../suggestions.js';
import { canReplaceLastTurn } from '../hooks/useChat.js';
import { ActionButton, AnswerActions, CopyButton, MessageEditor } from './MessageActions.jsx';
import TokenConfidence from './TokenConfidence.jsx';

function AssistantMark() {
  return <div className="assistant-mark" aria-hidden="true"><i /><i /><i /><i /></div>;
}

function WelcomeState({ modelName, onSuggestion }) {
  // Drawn anew each time the welcome screen appears.
  const [suggestions] = useState(() => pickSuggestions());
  return (
    <div className="welcome-state">
      <div className="welcome-orbit"><AssistantMark /></div>
      <div className="eyebrow">PRACOWNIA JĘZYKOWA</div>
      <h1>Myśl na głos.<br /><span>Odkrywaj po swojemu.</span></h1>
      <p>Rozpocznij rozmowę z {modelName === '—' ? 'MiniGPT' : modelName}. To mały model, więc najlepiej radzi sobie z krótkimi, prostymi pytaniami.</p>
      <div className="suggestion-grid">
        {suggestions.map(({ icon, color, title, message }) => (
          <button key={message} onClick={() => onSuggestion(message)}>
            <span className={`suggestion-icon ${color}`}><Icon name={icon} /></span>
            <span><strong>{title}</strong><small>{message}</small></span>
          </button>
        ))}
      </div>
    </div>
  );
}

export default function MessageList({
  messages, isSending, streamingText = '', isStopping = false, onStop, modelName, onSuggestion,
  onRate, onRegenerate, onEditLast,
}) {
  const historyRef = useRef(null);
  const [atBottom, setAtBottom] = useState(true);
  const [editing, setEditing] = useState(false);
  // Answers shown with their token probabilities.
  const [confidenceOpen, setConfidenceOpen] = useState({});
  const lastId = messages.at(-1)?.id;
  useEffect(() => {
    // A new message (not a rating or another change of one) goes to the bottom.
    const history = historyRef.current;
    if (history) history.scrollTo({ top: history.scrollHeight, behavior: 'smooth' });
  }, [messages.length, lastId, isSending]);
  useEffect(() => {
    const history = historyRef.current;
    if (!streamingText || !history) return;
    // Follow the text, unless the user scrolled up to read something.
    const distance = history.scrollHeight - history.scrollTop - history.clientHeight;
    if (distance < 140) history.scrollTo({ top: history.scrollHeight });
  }, [streamingText]);
  useEffect(() => { setEditing(false); }, [lastId]);

  if (messages.length === 0) return <WelcomeState modelName={modelName} onSuggestion={onSuggestion} />;

  const replaceable = !isSending && canReplaceLastTurn(messages);
  const onScroll = (event) => {
    const { scrollHeight, scrollTop, clientHeight } = event.currentTarget;
    setAtBottom(scrollHeight - scrollTop - clientHeight < 160);
  };
  const toBottom = () => historyRef.current?.scrollTo({ top: historyRef.current.scrollHeight, behavior: 'smooth' });

  return (
    <>
    <div className="message-list" ref={historyRef} aria-live="polite" aria-busy={isSending} onScroll={onScroll}>
      {messages.map((message, index) => {
        const isLastUser = replaceable && index === messages.length - 2;
        const isLastAnswer = replaceable && index === messages.length - 1;
        const saved = !message.pending && typeof message.id === 'number';
        return (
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
            {isLastUser && editing ? (
              <MessageEditor
                initialText={message.content}
                onCancel={() => setEditing(false)}
                onSubmit={(text) => { setEditing(false); onEditLast?.(text); }}
              />
            ) : message.role === 'assistant' && confidenceOpen[message.id] ? (
              <TokenConfidence messageId={message.id} fallbackText={message.content} />
            ) : (
              <div className="message-text">{message.content}</div>
            )}
            {message.role === 'user' && saved && !(isLastUser && editing) && (
              <div className="message-actions user-actions">
                <CopyButton text={message.content} />
                {isLastUser && onEditLast && <ActionButton icon="edit" label="Edytuj i wyślij ponownie" onClick={() => setEditing(true)} />}
              </div>
            )}
            {message.role === 'assistant' && saved && (
              <AnswerActions
                message={message} isLast={isLastAnswer && Boolean(onRegenerate)} busy={isSending}
                confidenceOpen={Boolean(confidenceOpen[message.id])}
                onToggleConfidence={() => setConfidenceOpen((open) => ({ ...open, [message.id]: !open[message.id] }))}
                onRate={onRate ?? (() => false)}
                onRegenerate={onRegenerate}
              />
            )}
          </div>
        </article>
        );
      })}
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
    {!atBottom && (
      <button type="button" className="scroll-bottom-button" aria-label="Przewiń na dół" title="Przewiń na dół" onClick={toBottom}>
        <Icon name="arrowDown" />
      </button>
    )}
    </>
  );
}
