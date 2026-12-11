import { useEffect, useRef, useState } from 'react';
import { formatAnswerStats } from '../answerStats.js';
import Icon from './Icon.jsx';

/** Copy text; falls back to a hidden field where the clipboard API is missing (plain http). */
export async function copyToClipboard(text) {
  if (globalThis.navigator?.clipboard?.writeText && globalThis.isSecureContext !== false) {
    await navigator.clipboard.writeText(text);
    return;
  }
  const field = document.createElement('textarea');
  field.value = text;
  field.setAttribute('readonly', '');
  field.style.cssText = 'position:fixed;opacity:0;pointer-events:none';
  document.body.append(field);
  field.select();
  const copied = document.execCommand?.('copy');
  field.remove();
  if (!copied) throw new Error('Schowek nie jest dostępny.');
}

function ActionButton({ icon, label, active = false, onClick, disabled = false, className = '' }) {
  return (
    <button
      type="button" className={`message-action ${active ? 'active' : ''} ${className}`}
      aria-label={label} title={label} aria-pressed={active || undefined}
      onClick={onClick} disabled={disabled}
    >
      <Icon name={icon} />
    </button>
  );
}

export function CopyButton({ text }) {
  const [state, setState] = useState('idle');
  const timer = useRef(null);
  useEffect(() => () => window.clearTimeout(timer.current), []);
  async function copy() {
    try {
      await copyToClipboard(text);
      setState('copied');
    } catch {
      setState('failed');
    }
    window.clearTimeout(timer.current);
    timer.current = window.setTimeout(() => setState('idle'), 1600);
  }
  const label = { idle: 'Kopiuj', copied: 'Skopiowano', failed: 'Nie udało się skopiować' }[state];
  return <ActionButton icon={state === 'copied' ? 'check' : 'copy'} label={label} active={state === 'copied'} onClick={copy} />;
}

/** Copy, rating, answering again, the confidence view and the speed of one answer. */
export function AnswerActions({
  message, isLast, busy, confidenceOpen, onToggleConfidence, onRate, onRegenerate,
}) {
  const [correcting, setCorrecting] = useState(false);
  const [correction, setCorrection] = useState(message.correction ?? '');
  const [saving, setSaving] = useState(false);
  const stats = formatAnswerStats(message.stats);
  const rated = (rating, text = null) => {
    setSaving(true);
    return Promise.resolve(onRate(message.id, rating, text)).finally(() => setSaving(false));
  };

  async function rateDown() {
    if (message.rating === -1) {
      setCorrecting(false);
      await rated(null);
      return;
    }
    if (await rated(-1)) {
      setCorrection(message.correction ?? '');
      setCorrecting(true);
    }
  }

  async function saveCorrection(event) {
    event.preventDefault();
    if (await rated(-1, correction)) setCorrecting(false);
  }

  return (
    <>
      <div className="message-actions">
        <CopyButton text={message.content} />
        <ActionButton
          icon="thumbUp" label={message.rating === 1 ? 'Dobra odpowiedź (cofnij)' : 'Dobra odpowiedź'}
          active={message.rating === 1} disabled={saving}
          onClick={() => { setCorrecting(false); rated(message.rating === 1 ? null : 1); }}
        />
        <ActionButton
          icon="thumbDown" label={message.rating === -1 ? 'Słaba odpowiedź (cofnij)' : 'Słaba odpowiedź'}
          active={message.rating === -1} className="negative" disabled={saving} onClick={rateDown}
        />
        {isLast && <ActionButton icon="refresh" label="Wygeneruj ponownie" onClick={onRegenerate} disabled={busy} />}
        {message.stats?.token_details && (
          <ActionButton
            icon="gauge" label={confidenceOpen ? 'Ukryj pewność modelu' : 'Pokaż pewność modelu'}
            active={confidenceOpen} onClick={onToggleConfidence}
          />
        )}
        {stats && <span className="answer-stats" title="Wygenerowane tokeny · czas generowania · szybkość">{stats}</span>}
      </div>
      {message.rating === -1 && !correcting && message.correction && (
        <div className="answer-correction">
          <span>Poprawiona odpowiedź</span>
          <p>{message.correction}</p>
          <button type="button" onClick={() => { setCorrection(message.correction); setCorrecting(true); }}>Zmień</button>
        </div>
      )}
      {correcting && (
        <form className="correction-form" onSubmit={saveCorrection}>
          <label htmlFor={`correction-${message.id}`}>
            Jak powinna brzmieć dobra odpowiedź? <span>Opcjonalnie: trafi do eksportu danych treningowych.</span>
          </label>
          <textarea
            id={`correction-${message.id}`} rows={2} value={correction} autoFocus
            onChange={(event) => setCorrection(event.target.value)}
            onKeyDown={(event) => { if (event.key === 'Escape') setCorrecting(false); }}
          />
          <div className="correction-buttons">
            <button type="button" onClick={() => setCorrecting(false)}>Pomiń</button>
            <button type="submit" className="primary" disabled={saving || !correction.trim()}>Zapisz poprawkę</button>
          </div>
        </form>
      )}
    </>
  );
}

/** The last message of the user, edited in place and sent again. */
export function MessageEditor({ initialText, onSubmit, onCancel }) {
  const [text, setText] = useState(initialText);
  const ref = useRef(null);
  useEffect(() => {
    const field = ref.current;
    field.focus();
    field.setSelectionRange(field.value.length, field.value.length);
  }, []);
  useEffect(() => {
    const field = ref.current;
    field.style.height = 'auto';
    field.style.height = `${Math.min(field.scrollHeight, 220)}px`;
  }, [text]);
  const submit = () => { if (text.trim()) onSubmit(text); };
  return (
    <div className="message-editor">
      <textarea
        ref={ref} aria-label="Edytuj wiadomość" rows={1} value={text}
        onChange={(event) => setText(event.target.value)}
        onKeyDown={(event) => {
          if (event.key === 'Escape') onCancel();
          if (event.key === 'Enter' && !event.shiftKey) { event.preventDefault(); submit(); }
        }}
      />
      <div className="correction-buttons">
        <button type="button" onClick={onCancel}>Anuluj</button>
        <button type="button" className="primary" onClick={submit} disabled={!text.trim()}>Wyślij ponownie</button>
      </div>
    </div>
  );
}

export { ActionButton };
