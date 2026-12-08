import { ApiError } from '../api/client.js';

export const PERSISTED_TURN_STATE = Object.freeze({
  ABSENT: 'absent',
  PARTIAL: 'partial',
  COMPLETE: 'complete',
  AMBIGUOUS: 'ambiguous',
});

/** Classify the target user's turn in the portion of history after the baseline. */
export function classifyPersistedTurn(history, message, baselineMessageCount = 0) {
  if (
    !history
    || typeof history !== 'object'
    || Array.isArray(history)
    || typeof message !== 'string'
    || !Number.isInteger(baselineMessageCount)
    || baselineMessageCount < 0
  ) return PERSISTED_TURN_STATE.AMBIGUOUS;

  const messages = history.messages ?? [];
  if (!Array.isArray(messages)) return PERSISTED_TURN_STATE.AMBIGUOUS;
  const tail = messages.slice(baselineMessageCount);
  if (tail.some((item) => (
    !item
    || typeof item !== 'object'
    || !['user', 'assistant'].includes(item.role)
    || typeof item.content !== 'string'
  ))) return PERSISTED_TURN_STATE.AMBIGUOUS;

  let userMessageFound = false;
  for (let index = 0; index < tail.length; index += 1) {
    const item = tail[index];
    if (item.role !== 'user' || item.content !== message) continue;
    userMessageFound = true;
    if (tail[index + 1]?.role === 'assistant') return PERSISTED_TURN_STATE.COMPLETE;
  }
  return userMessageFound ? PERSISTED_TURN_STATE.PARTIAL : PERSISTED_TURN_STATE.ABSENT;
}

/** Verify a malformed successful response against the persisted conversation. */
export async function reconcileUnexpectedResponse({ refreshHistory, message, baselineMessageCount = 0 }) {
  let history;
  try { history = await refreshHistory(); } catch { history = null; }
  const state = classifyPersistedTurn(history, message, baselineMessageCount);
  if (state === PERSISTED_TURN_STATE.COMPLETE) return { kind: 'confirmed', history };
  if (state === PERSISTED_TURN_STATE.ABSENT) return { kind: 'absent', history };
  if (state === PERSISTED_TURN_STATE.PARTIAL) return { kind: 'partial', history };
  return { kind: 'uncertain', history: history || null };
}

/** Execute one persisted turn. A conflict refreshes history but is never retried. */
export async function executeConversationTurn({
  send, refreshList, refreshHistory, message, baselineMessageCount = 0,
}) {
  try {
    const result = await send();
    const listRefresh = Promise.resolve()
      .then(refreshList)
      .then(() => false, () => true);
    return { kind: 'success', result, listRefresh };
  } catch (error) {
    if (error instanceof ApiError && error.status === 409) {
      let historyRefreshed = false;
      try { historyRefreshed = Boolean(await refreshHistory()); } catch { historyRefreshed = false; }
      await refreshList().catch(() => {});
      return { kind: 'conflict', historyRefreshed };
    }
    if (error instanceof ApiError && error.status === 413) return { kind: 'context-limit' };
    if (error instanceof ApiError && error.status === 404) {
      await refreshList().catch(() => {});
      return { kind: 'missing' };
    }
    if (!(error instanceof ApiError)) {
      let history = null;
      try { history = await refreshHistory(); } catch { history = null; }
      if (!history) return { kind: 'uncertain', error };
      const state = classifyPersistedTurn(history, message, baselineMessageCount);
      if (state === PERSISTED_TURN_STATE.COMPLETE) {
        const listRefresh = Promise.resolve().then(refreshList).then(() => false, () => true);
        return { kind: 'reconciled', history, listRefresh };
      }
    }
    return { kind: 'error', error };
  }
}
