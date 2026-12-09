import { useEffect, useRef, useState } from 'react';
import { submitComposerMessage } from './composerSubmission.js';

export const NEW_CONVERSATION_DRAFT = 'new';

export default function Composer({
  isSending, disabled = false, resetKey = 0, draftKey = NEW_CONVERSATION_DRAFT, onSend,
}) {
  // One draft per conversation, so switching never mixes or loses text.
  const [drafts, setDrafts] = useState({});
  const text = drafts[draftKey] ?? '';
  const setText = (value) => setDrafts((current) => ({ ...current, [draftKey]: value }));
  const textareaRef = useRef(null);
  const submittingRef = useRef(new Set());
  const previousResetKeyRef = useRef(resetKey);

  useEffect(() => {
    if (previousResetKeyRef.current !== resetKey) {
      previousResetKeyRef.current = resetKey;
      setText('');
    }
  }, [resetKey]);

  useEffect(() => {
    // Text typed before the conversation existed follows the user into it.
    if (draftKey === NEW_CONVERSATION_DRAFT) return;
    setDrafts((current) => {
      const unsent = current[NEW_CONVERSATION_DRAFT];
      if (!unsent || current[draftKey]) return current;
      return { ...current, [draftKey]: unsent, [NEW_CONVERSATION_DRAFT]: '' };
    });
  }, [draftKey, drafts]);

  useEffect(() => {
    // Ready to type, except on touch screens, where it would open the keyboard.
    const focused = document.activeElement?.tagName;
    if (isSending || disabled || focused === 'INPUT') return;
    if (window.matchMedia?.('(pointer: fine)').matches) textareaRef.current?.focus();
  }, [isSending, disabled, draftKey]);

  useEffect(() => {
    const textarea = textareaRef.current;
    if (!textarea) return;
    textarea.style.height = 'auto';
    textarea.style.height = `${Math.min(textarea.scrollHeight, 180)}px`;
  }, [text]);

  async function submit() {
    if (submittingRef.current.has(draftKey) || isSending || disabled || !text.trim()) return;
    submittingRef.current.add(draftKey);
    const submitted = text;
    setText('');
    try { await submitComposerMessage(submitted, onSend, setText); }
    finally { submittingRef.current.delete(draftKey); }
  }

  function onKeyDown(event) {
    if (event.key === 'Enter' && !event.shiftKey) {
      event.preventDefault();
      submit();
    }
  }

  return (
    <div className="composer-wrap">
      <div className={`composer ${isSending ? 'is-sending' : ''}`}>
        <textarea
          ref={textareaRef}
          aria-label="Wiadomość"
          placeholder="Napisz wiadomość do MiniGPT…"
          rows={1}
          value={text}
          onChange={(event) => setText(event.target.value)}
          onKeyDown={onKeyDown}
          disabled={isSending || disabled}
        />
        <div className="composer-bottom">
          <span className="composer-hint"><kbd>Enter</kbd> wyślij <span>·</span> <kbd>Shift + Enter</kbd> nowa linia</span>
          <button
            className="send-button"
            aria-label="Wyślij wiadomość"
            title="Wyślij"
            onClick={submit}
            disabled={isSending || disabled || !text.trim()}
          >
            {isSending ? <span className="send-spinner" /> : <svg viewBox="0 0 20 20" aria-hidden="true"><path d="M10 15.5V4.5M5.5 9 10 4.5 14.5 9" /></svg>}
          </button>
        </div>
      </div>
      <div className="composer-disclaimer">MiniGPT może popełniać błędy. Ważne informacje sprawdzaj w wiarygodnych źródłach.</div>
    </div>
  );
}
