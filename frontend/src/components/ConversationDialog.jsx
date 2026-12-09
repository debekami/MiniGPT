import { useEffect, useRef, useState } from 'react';

/** Asks for a new title, or for confirmation before deleting a conversation. */
export default function ConversationDialog({ kind, conversation, onConfirm, onClose }) {
  const renaming = kind === 'rename';
  const dialogRef = useRef(null);
  const inputRef = useRef(null);
  const [title, setTitle] = useState(conversation.title);

  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog.open) dialog.showModal();
    inputRef.current?.select();
  }, []);

  function submit(event) {
    event.preventDefault();
    if (renaming && !title.trim()) return;
    dialogRef.current.close();
    onConfirm(title);
  }

  return (
    <dialog
      className="conversation-dialog" aria-labelledby="conversation-dialog-title" ref={dialogRef} onClose={onClose}
      onMouseDown={(event) => { if (event.target === event.currentTarget) event.currentTarget.close(); }}
    >
      <form onSubmit={submit}>
        <h2 id="conversation-dialog-title">{renaming ? 'Zmień tytuł rozmowy' : 'Usunąć rozmowę?'}</h2>
        {renaming ? (
          <input ref={inputRef} aria-label="Tytuł rozmowy" value={title} onChange={(event) => setTitle(event.target.value)} />
        ) : (
          <p>Rozmowa „{conversation.title}” zostanie usunięta. Tej operacji nie można cofnąć.</p>
        )}
        <div className="dialog-actions">
          <button type="button" autoFocus={!renaming} onClick={() => dialogRef.current.close()}>Anuluj</button>
          <button type="submit" className={renaming ? 'primary' : 'danger'} disabled={renaming && !title.trim()}>
            {renaming ? 'Zapisz' : 'Usuń'}
          </button>
        </div>
      </form>
    </dialog>
  );
}
