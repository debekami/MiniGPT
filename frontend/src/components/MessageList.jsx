import { useEffect, useRef } from 'react';

function AssistantMark() {
  return <div className="assistant-mark" aria-hidden="true"><i /><i /><i /><i /></div>;
}

export default function MessageList({ messages, isSending, modelName, onSuggestion, hasConversation }) {
  const historyRef = useRef(null);
  useEffect(() => {
    const history = historyRef.current;
    if (history) history.scrollTo({ top: history.scrollHeight, behavior: 'smooth' });
  }, [messages, isSending]);

  if (messages.length === 0) {
    return (
      <div className="welcome-state">
        <div className="welcome-orbit"><AssistantMark /></div>
        <div className="eyebrow">PRACOWNIA JĘZYKOWA</div>
        <h1>Myśl na głos.<br /><span>Odkrywaj po swojemu.</span></h1>
        <p>{hasConversation ? `Rozpocznij rozmowę z ${modelName}. Możesz pytać, prosić o wyjaśnienia albo wspólnie szukać pomysłów.` : 'Wybierz zapisaną rozmowę lub utwórz nową w panelu bocznym.'}</p>
        {hasConversation && <div className="suggestion-grid">
          <button onClick={() => onSuggestion('Wyjaśnij mi, jak działa pamięć komputera.') }>
            <span className="suggestion-icon violet">↗</span>
            <span><strong>Wyjaśnij pojęcie</strong><small>Prosto i krok po kroku</small></span>
          </button>
          <button onClick={() => onSuggestion('Podaj ciekawy pomysł na mały projekt programistyczny.') }>
            <span className="suggestion-icon amber">✳</span>
            <span><strong>Znajdź inspirację</strong><small>Pomysły na nowy projekt</small></span>
          </button>
          <button onClick={() => onSuggestion('Pomóż mi rozwiązać 18 × 7 i pokaż sposób.') }>
            <span className="suggestion-icon mint">∑</span>
            <span><strong>Rozwiąż zadanie</strong><small>Zobacz tok rozumowania</small></span>
          </button>
          <button onClick={() => onSuggestion('Napisz krótką, pogodną historię o małym robocie.') }>
            <span className="suggestion-icon rose">✎</span>
            <span><strong>Stwórz coś nowego</strong><small>Historia, tekst lub szkic</small></span>
          </button>
        </div>}
      </div>
    );
  }

  return (
    <div className="message-list" ref={historyRef} aria-live="polite">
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
              {message.pending && <span className="message-pending-label">Wysyłanie…</span>}
            </div>
            <div className="message-text">{message.content}</div>
          </div>
        </article>
      ))}
      {isSending && (
        <article className="message-row assistant pending-row">
          <AssistantMark />
          <div className="message-content">
            <div className="message-author">{modelName}</div>
            <div className="typing-indicator" aria-label="Model odpowiada"><i /><i /><i /></div>
          </div>
        </article>
      )}
    </div>
  );
}
