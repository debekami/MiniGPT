import { useCallback, useEffect, useRef, useState } from 'react';
import {
  ApiError, createConversation, deleteConversation, getConversation,
  getConversations, isConnectionError, rateMessage, sendConversationMessage, stopConversation, updateConversation,
} from '../api/client.js';
import {
  classifyPersistedTurn, executeConversationTurn, PERSISTED_TURN_STATE,
  reconcileUnexpectedResponse,
} from './conversationFlow.js';
import {
  appendPendingMessage, makePendingMessage, rejectPendingMessage,
  resolvePendingMessage,
} from './pendingMessage.js';
import { createKeyedOperationGate, createSingleFlightGate } from './singleFlight.js';
import { userFacingError } from '../errorMessages.js';
import { DEFAULT_CONVERSATION_TITLE, titleFromMessage } from '../conversationTitle.js';

/** The last turn is answered and saved, so it can be answered again. */
export function canReplaceLastTurn(messages) {
  const [user, answer] = messages.slice(-2);
  return messages.length >= 2 && user.role === 'user' && answer.role === 'assistant'
    && !user.pending && !answer.pending;
}

export function useChat() {
  const [conversations, setConversations] = useState([]);
  const [activeConversation, setActiveConversation] = useState(null);
  const [messages, setMessages] = useState([]);
  const [loadingConversations, setLoadingConversations] = useState(true);
  const [conversationListError, setConversationListError] = useState('');
  const [loadingHistory, setLoadingHistory] = useState(false);
  const [creatingConversation, setCreatingConversation] = useState(false);
  const [conversationOperations, setConversationOperations] = useState({});
  const [sendingConversations, setSendingConversations] = useState({});
  // Answers being written right now, by conversation.
  const [streamingTexts, setStreamingTexts] = useState({});
  // Conversations whose answer the user has asked to stop.
  const [stoppingConversations, setStoppingConversations] = useState({});
  const [sendNeedsReconciliation, setSendNeedsReconciliation] = useState(false);
  const [composerResetKey, setComposerResetKey] = useState(0);
  const [error, setError] = useState('');
  const [notice, setNotice] = useState('');
  const messagesRef = useRef(messages);
  const uncertainSendRef = useRef(null);
  const sendingGateRef = useRef(createKeyedOperationGate());
  // Messages shown in each conversation that is waiting for an answer.
  const inFlightMessagesRef = useRef(new Map());
  const conversationsRef = useRef(conversations);
  const createGateRef = useRef(createSingleFlightGate());
  const conversationOperationLocksRef = useRef(createKeyedOperationGate());
  const pendingSequenceRef = useRef(0);
  const selectionRef = useRef(0);
  const conversationListRequestRef = useRef(0);
  const activeIdRef = useRef(null);

  useEffect(() => { messagesRef.current = messages; }, [messages]);
  useEffect(() => { conversationsRef.current = conversations; }, [conversations]);

  const beginConversationOperation = useCallback((id, operation) => {
    if (!conversationOperationLocksRef.current.tryEnter(id)) return false;
    setConversationOperations((current) => ({ ...current, [id]: operation }));
    return true;
  }, []);

  const finishConversationOperation = useCallback((id) => {
    conversationOperationLocksRef.current.leave(id);
    setConversationOperations((current) => {
      const next = { ...current };
      delete next[id];
      return next;
    });
  }, []);

  const refreshConversations = useCallback(async () => {
    const requestId = ++conversationListRequestRef.current;
    setLoadingConversations(true);
    try {
      const result = await getConversations();
      const data = result?.data || [];
      if (requestId === conversationListRequestRef.current) {
        setConversations(data);
        setConversationListError('');
        return { status: 'refreshed', conversations: data };
      }
      return { status: 'stale' };
    } catch (e) {
      if (requestId !== conversationListRequestRef.current) return { status: 'stale' };
      setConversationListError(userFacingError(e, 'list'));
      return { status: 'error', error: e };
    } finally {
      if (requestId === conversationListRequestRef.current) setLoadingConversations(false);
    }
  }, []);

  useEffect(() => {
    refreshConversations();
  }, [refreshConversations]);

  const openConversation = useCallback(async (id) => {
    const requestId = ++selectionRef.current;
    activeIdRef.current = id;
    setActiveConversation(conversations.find((item) => item.id === id) || { id });
    setError('');
    setNotice('');
    const inFlight = inFlightMessagesRef.current.get(id);
    if (inFlight) {
      // The server answers for this conversation only once its turn is done.
      messagesRef.current = inFlight;
      setMessages(inFlight);
      setLoadingHistory(false);
      return { status: 'opened', conversation: { id, messages: inFlight } };
    }
    setMessages([]);
    setLoadingHistory(true);
    try {
      const result = await getConversation(id);
      if (requestId === selectionRef.current) {
        setActiveConversation(result);
        messagesRef.current = result.messages || [];
        setMessages(result.messages || []);
        return { status: 'opened', conversation: result };
      }
      return { status: 'stale' };
    } catch (e) {
      if (requestId !== selectionRef.current) return { status: 'stale' };
      if (e instanceof ApiError && e.status === 404) {
        activeIdRef.current = null;
        setActiveConversation(null);
        setMessages([]);
        void refreshConversations();
        setError('Ta rozmowa została usunięta. Wybierz inną albo utwórz nową.');
      } else setError(userFacingError(e, 'history'));
      return { status: 'error', error: e };
    } finally {
      if (requestId === selectionRef.current) setLoadingHistory(false);
    }
  }, [conversations, refreshConversations]);

  const refreshCurrentHistory = useCallback(async (id) => {
    // Unlike openConversation, never pulls the user back from another one.
    const requestId = selectionRef.current;
    const history = await getConversation(id);
    if (requestId === selectionRef.current && activeIdRef.current === id) {
      messagesRef.current = history.messages || [];
      setMessages(history.messages || []);
    }
    return history;
  }, []);

  const createNewConversation = useCallback(async () => {
    if (!createGateRef.current.tryEnter()) return false;
    setCreatingConversation(true);
    setError('');
    setNotice('');
    try {
      const created = await createConversation();
      setConversations((items) => [created, ...items.filter((item) => item.id !== created.id)]);
      void refreshConversations();
      const opened = await openConversation(created.id);
      return opened.status === 'opened';
    } catch (e) {
      setError(userFacingError(e, 'create'));
      return false;
    } finally {
      createGateRef.current.leave();
      setCreatingConversation(false);
    }
  }, [openConversation, refreshConversations]);

  const renameConversation = useCallback(async (id, title) => {
    const cleanTitle = title.trim();
    if (!cleanTitle || !beginConversationOperation(id, 'renaming')) return false;
    setError('');
    setNotice('');
    try {
      const updated = await updateConversation(id, cleanTitle);
      setConversations((items) => items.map((item) => item.id === id ? updated : item));
      setActiveConversation((item) => item?.id === id ? { ...item, ...updated } : item);
      void refreshConversations();
      setNotice('Tytuł rozmowy został zmieniony.');
      return true;
    } catch (e) {
      if (e instanceof ApiError && e.status === 404) void refreshConversations();
      setError(userFacingError(e, 'rename'));
      return false;
    } finally {
      finishConversationOperation(id);
    }
  }, [beginConversationOperation, finishConversationOperation, refreshConversations]);

  const removeConversation = useCallback(async (id) => {
    if (!beginConversationOperation(id, 'deleting')) return false;
    setError('');
    setNotice('');
    try {
      await deleteConversation(id);
      setConversations((items) => items.filter((item) => item.id !== id));
      if (activeIdRef.current === id) {
        ++selectionRef.current;
        activeIdRef.current = null;
        setActiveConversation(null);
        setMessages([]);
        setLoadingHistory(false);
      }
      void refreshConversations();
      setNotice('Rozmowa została usunięta.');
      return true;
    } catch (e) {
      if (e instanceof ApiError && e.status === 404) {
        const latest = await refreshConversations();
        if (latest?.status === 'refreshed') {
          if (!latest.conversations.some((item) => item.id === id)) {
            if (activeIdRef.current === id) {
              ++selectionRef.current;
              activeIdRef.current = null;
              setActiveConversation(null);
              setMessages([]);
            }
            setNotice('Ta rozmowa była już usunięta. Lista została odświeżona.');
            return true;
          }
        } else if (latest?.status === 'stale') {
          setError('Nie można jeszcze potwierdzić aktualnej listy rozmów. Poczekaj na trwające odświeżenie.');
          return false;
        }
      }
      setError(userFacingError(e, 'delete'));
      return false;
    } finally {
      finishConversationOperation(id);
    }
  }, [beginConversationOperation, finishConversationOperation, refreshConversations]);

  /**
   * Send a message. With replaceLastTurn the last answered turn is sent again
   * (the same or an edited message) and its new answer takes the old one's
   * place; until then, and after any failure, the old turn stays.
   */
  const sendMessage = useCallback(async (rawText, generation, { replaceLastTurn = false } = {}) => {
    const content = rawText.trim();
    if (!content) return false;
    if (replaceLastTurn && !canReplaceLastTurn(messagesRef.current)) return false;
    if (!activeIdRef.current && !(await createNewConversation())) return false;
    const conversationId = activeIdRef.current;
    if (!conversationId || !sendingGateRef.current.tryEnter(conversationId)) return false;
    const reportError = (text) => setError(
      activeIdRef.current === conversationId ? text : `Inna rozmowa: ${text}`,
    );
    const previousMessages = messagesRef.current;
    const baseMessages = replaceLastTurn ? previousMessages.slice(0, -2) : previousMessages;
    const baselineMessageCount = baseMessages.filter((item) => !item.pending).length;
    const pendingId = `pending-${Date.now()}-${++pendingSequenceRef.current}`;
    const pendingMessage = makePendingMessage(pendingId, content);
    const shownMessages = appendPendingMessage(baseMessages, pendingMessage);
    // Takes back what this send showed: the pending message, or for a
    // replaced turn the old turn returns.
    const undoShown = () => setMessages((items) => {
      if (!replaceLastTurn) return rejectPendingMessage(items, pendingId);
      if (activeIdRef.current !== conversationId) return items;
      messagesRef.current = previousMessages;
      return previousMessages;
    });
    inFlightMessagesRef.current.set(conversationId, shownMessages);
    messagesRef.current = shownMessages;
    setMessages(shownMessages);
    setSendingConversations((current) => ({ ...current, [conversationId]: true }));
    setError('');
    setNotice('');
    try {
      const outcome = await executeConversationTurn({
        send: () => sendConversationMessage(conversationId, content, generation, (text) => {
          setStreamingTexts((current) => ({
            ...current, [conversationId]: (current[conversationId] ?? '') + text,
          }));
        }, { replaceLastTurn }),
        refreshList: refreshConversations,
        refreshHistory: () => refreshCurrentHistory(conversationId),
        message: content,
        baselineMessageCount,
      });
      if (outcome.kind === 'success') {
        const result = outcome.result;
        if (result?.user_message?.role !== 'user' || result?.assistant_message?.role !== 'assistant') {
          const reconciliation = await reconcileUnexpectedResponse({
            refreshHistory: () => refreshCurrentHistory(conversationId),
            message: content,
            baselineMessageCount,
          });
          if (reconciliation.kind === 'confirmed') {
            if (activeIdRef.current === conversationId) {
              messagesRef.current = reconciliation.history.messages || [];
              setMessages(reconciliation.history.messages || []);
            }
            setNotice('Odpowiedź API miała nieoczekiwany format, ale wiadomość i odpowiedź zostały potwierdzone w historii.');
            outcome.listRefresh.then((failed) => {
              if (failed) setNotice('Wiadomość została potwierdzona w historii, ale lista rozmów nie mogła zostać odświeżona.');
            });
            return true;
          }
          if (reconciliation.kind === 'absent') {
            undoShown();
            reportError('API zwróciło odpowiedź w nieoczekiwanym formacie, a wiadomości nie ma w historii. Tekst pozostał w polu; możesz spróbować ponownie.');
            return false;
          }

          uncertainSendRef.current = { conversationId, content, baselineMessageCount };
          setSendNeedsReconciliation(true);
          reportError(reconciliation.kind === 'partial'
            ? 'Wiadomość jest w historii, ale odpowiedź asystenta nie została potwierdzona. Nie wysyłaj jej ponownie; odśwież historię.'
            : 'API zwróciło odpowiedź w nieoczekiwanym formacie i nie udało się potwierdzić zapisu. Tekst zachowano; odśwież historię przed ponowieniem.');
          undoShown();
          return false;
        }
        if (activeIdRef.current === conversationId) {
          setMessages((items) => resolvePendingMessage(
            items,
            pendingId,
            result.user_message,
            result.assistant_message,
          ));
        }
        const title = conversationsRef.current.find((item) => item.id === conversationId)?.title;
        if (baselineMessageCount === 0 && title === DEFAULT_CONVERSATION_TITLE) {
          // Cosmetic, so a failure is ignored.
          updateConversation(conversationId, titleFromMessage(content)).then((updated) => {
            setConversations((items) => items.map((item) => item.id === conversationId ? updated : item));
            setActiveConversation((item) => item?.id === conversationId ? { ...item, ...updated } : item);
            // Outdates any list request started before the rename.
            void refreshConversations();
          }).catch(() => {});
        }
        outcome.listRefresh.then((failed) => {
          if (failed) setNotice('Wiadomość została zapisana, ale lista rozmów nie mogła zostać odświeżona.');
        });
        return true;
      }
      if (outcome.kind === 'reconciled') {
        if (activeIdRef.current === conversationId) setMessages(outcome.history.messages || []);
        outcome.listRefresh.then((failed) => {
          setNotice(failed
            ? 'Wiadomość została zapisana. Historia została odświeżona, ale lista rozmów nie mogła zostać zaktualizowana.'
            : 'Wiadomość została zapisana. Historia została odświeżona; nie wysłano jej ponownie.');
        });
        return true;
      }
      if (outcome.kind === 'uncertain') {
        uncertainSendRef.current = { conversationId, content, baselineMessageCount };
        setSendNeedsReconciliation(true);
        reportError(isConnectionError(outcome.error)
          ? 'Nie można połączyć się z API. Uruchom backend, a potem odśwież historię, zanim wyślesz wiadomość ponownie.'
          : 'Nie udało się potwierdzić zapisu. Odśwież historię przed ponowieniem wiadomości.');
        undoShown();
        return false;
      }
      if (outcome.kind === 'conflict') {
        if (outcome.historyRefreshed) {
          setNotice('Historia została odświeżona. Wiadomość nie została wysłana ponownie.');
        } else {
          reportError('Wykryto zmianę historii, ale nie udało się jej odświeżyć. Wiadomość nie została ponowiona. Spróbuj ponownie otworzyć rozmowę.');
        }
      } else if (outcome.kind === 'context-limit') {
        undoShown();
        reportError('Ta wiadomość nie mieści się w limicie kontekstu. Skróć ją lub rozpocznij nową rozmowę.');
      } else if (outcome.kind === 'missing') {
        reportError('Ta rozmowa została usunięta. Wybierz inną albo utwórz nową.');
        if (activeIdRef.current === conversationId) {
          activeIdRef.current = null;
          setActiveConversation(null);
          setMessages([]);
        }
      } else if (outcome.error instanceof ApiError && outcome.error.status === 499) {
        // Stopped before the first word: nothing was saved, the text goes back to the composer.
        undoShown();
      } else {
        undoShown();
        reportError(userFacingError(outcome.error, 'send'));
      }
      return false;
    } catch (e) {
      undoShown();
      reportError(userFacingError(e, 'send'));
      return false;
    } finally {
      sendingGateRef.current.leave(conversationId);
      inFlightMessagesRef.current.delete(conversationId);
      const withoutConversation = (current) => {
        const next = { ...current };
        delete next[conversationId];
        return next;
      };
      setSendingConversations(withoutConversation);
      setStreamingTexts(withoutConversation);
      setStoppingConversations(withoutConversation);
    }
  }, [createNewConversation, refreshConversations, refreshCurrentHistory]);

  const stopGeneration = useCallback(async () => {
    const id = activeIdRef.current;
    if (!id || !inFlightMessagesRef.current.has(id)) return;
    setStoppingConversations((current) => ({ ...current, [id]: true }));
    try {
      // The answer then ends by itself, like a finished one.
      await stopConversation(id);
    } catch (e) {
      setStoppingConversations((current) => ({ ...current, [id]: false }));
      setError(e instanceof ApiError && e.status === 404
        ? 'Uruchom backend ponownie, aby przycisk Stop zaczął działać.'
        : userFacingError(e, 'stop'));
    }
  }, []);

  const reconcileUncertainSend = useCallback(async () => {
    const pending = uncertainSendRef.current;
    if (!pending) return false;
    const outcome = await openConversation(pending.conversationId);
    if (outcome.status === 'stale') return false;
    if (outcome.status === 'error') {
      if (outcome.error instanceof ApiError && outcome.error.status === 404) {
        uncertainSendRef.current = null;
        setSendNeedsReconciliation(false);
        setError('Ta rozmowa została usunięta. Utwórz nową rozmowę, aby kontynuować.');
        return true;
      }
      setError('Nie udało się potwierdzić zapisu. Spróbuj ponownie odświeżyć historię; wiadomość nie została wysłana ponownie.');
      return false;
    }
    const history = outcome.conversation;
    const turnState = classifyPersistedTurn(history, pending.content, pending.baselineMessageCount);
    if (turnState === PERSISTED_TURN_STATE.PARTIAL) {
      setError('Wiadomość jest zapisana, ale odpowiedź asystenta nie jest jeszcze widoczna. Nie wysyłaj jej ponownie; spróbuj odświeżyć historię później.');
      return false;
    }
    if (turnState === PERSISTED_TURN_STATE.AMBIGUOUS) {
      setError('Nie można jednoznacznie odczytać historii. Wiadomość nie została ponowiona; spróbuj odświeżyć historię później.');
      return false;
    }
    uncertainSendRef.current = null;
    setSendNeedsReconciliation(false);
    if (turnState === PERSISTED_TURN_STATE.COMPLETE) {
      setComposerResetKey((key) => key + 1);
      setNotice('Wiadomość była już zapisana. Historia została odświeżona i nie wysłano jej ponownie.');
    } else {
      setNotice('Historia została odświeżona. Nie znaleziono zapisanej odpowiedzi, więc możesz bezpiecznie ponowić wiadomość.');
    }
    return true;
  }, [openConversation]);

  /** Rate an answer; the saved message replaces the shown one. */
  const rateAnswer = useCallback(async (messageId, rating, correction = null) => {
    try {
      const saved = await rateMessage(messageId, rating, correction);
      const update = (items) => items.map((item) => (item.id === saved.id ? saved : item));
      messagesRef.current = update(messagesRef.current);
      setMessages(update);
      return true;
    } catch (e) {
      setError(userFacingError(e, 'rate'));
      return false;
    }
  }, []);

  const dismissError = useCallback(() => setError(''), []);
  const dismissNotice = useCallback(() => setNotice(''), []);
  return {
    conversations, activeConversation, activeConversationId: activeConversation?.id || null,
    messages, loadingConversations, conversationListError, loadingHistory,
    loadingConversationId: loadingHistory ? activeIdRef.current : null,
    creatingConversation, conversationOperations, error, notice,
    isSending: Boolean(activeConversation && sendingConversations[activeConversation.id]),
    sendingConversations,
    isStopping: Boolean(activeConversation && stoppingConversations[activeConversation.id]),
    streamingText: (activeConversation && streamingTexts[activeConversation.id]) || '',
    sendNeedsReconciliation, composerResetKey,
    refreshConversations, openConversation, createNewConversation, renameConversation,
    removeConversation, sendMessage, rateAnswer, stopGeneration, reconcileUncertainSend, dismissError, dismissNotice,
  };
}
