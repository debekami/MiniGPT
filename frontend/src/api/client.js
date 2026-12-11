export class ApiError extends Error {
  constructor(status, message) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
  }
}

const STREAM_TYPE = 'application/x-ndjson';

const connectionError = () => new Error('Nie można połączyć się z API. Sprawdź, czy backend działa.');

export const isConnectionError = (error) => (
  error instanceof Error && !(error instanceof ApiError)
  && error.message.includes('Nie można połączyć się z API')
);

/** Read JSON lines, reporting text as it arrives; resolve with the final one. */
async function readStream(response, onDelta) {
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffered = '';
  while (true) {
    let chunk;
    try { chunk = await reader.read(); } catch { throw connectionError(); }
    if (chunk.done) throw connectionError();
    buffered += decoder.decode(chunk.value, { stream: true });
    const lines = buffered.split('\n');
    buffered = lines.pop();
    for (const line of lines) {
      if (!line) continue;
      const { type, ...event } = JSON.parse(line);
      if (type === 'delta') onDelta(event.text);
      else if (type === 'error') throw new ApiError(event.status, event.detail);
      else return event;
    }
  }
}

async function request(path, options, onDelta) {
  let response;
  try {
    response = await fetch(path, {
      ...options,
      headers: {
        ...(options?.body ? { 'Content-Type': 'application/json' } : {}),
        ...options?.headers,
      },
    });
  } catch {
    throw connectionError();
  }

  if (response.status === 204) return null;
  if (onDelta && response.ok && response.headers?.get('content-type')?.includes(STREAM_TYPE)) {
    return readStream(response, onDelta);
  }
  let payload;
  try { payload = await response.json(); } catch { payload = null; }
  // With the backend down the dev proxy answers itself, without our JSON body.
  if (payload === null && [502, 504].includes(response.status)) throw connectionError();
  if (!response.ok) {
    const detail = typeof payload?.detail === 'string' ? payload.detail : null;
    throw new ApiError(response.status, detail || `API zwróciło błąd HTTP ${response.status}.`);
  }
  return payload;
}

const json = (method, value) => ({ method, body: JSON.stringify(value) });
const conversationPath = (id) => `/api/conversations/${encodeURIComponent(id)}`;

export const getHealth = () => request('/api/health');
export const getModels = () => request('/api/models');
export const getModel = (id) => request(`/api/models/${encodeURIComponent(id)}`);
export const getUsage = () => request('/api/usage');
export const getConversations = () => request('/api/conversations');
export const createConversation = (title) => request('/api/conversations', json('POST', title ? { title } : {}));
export const getConversation = (id) => request(conversationPath(id));
export const updateConversation = (id, title) => request(conversationPath(id), json('PATCH', { title }));
export const deleteConversation = (id) => request(conversationPath(id), { method: 'DELETE' });
/** End the answer being written; what is already there gets saved. */
export const stopConversation = (id) => request(`${conversationPath(id)}/stop`, { method: 'POST' });
/**
 * Send a message. With onDelta the answer is also reported piece by piece.
 * With replaceLastTurn the last saved turn is answered again in its place.
 */
export const sendConversationMessage = (id, message, generation, onDelta, { replaceLastTurn = false } = {}) => request(
  `${conversationPath(id)}/chat`,
  {
    ...json('POST', {
      message,
      ...(generation === undefined ? {} : { generation }),
      ...(replaceLastTurn ? { replace_last_turn: true } : {}),
    }),
    ...(onDelta ? { headers: { Accept: STREAM_TYPE } } : {}),
  },
  onDelta,
);

const messagePath = (id) => `/api/messages/${encodeURIComponent(id)}`;
/** Rate an answer: 1, -1 (with an optional better answer) or null. */
export const rateMessage = (id, rating, correction = null) => request(
  `${messagePath(id)}/rating`,
  json('PUT', { rating, correction: rating === -1 && correction?.trim() ? correction.trim() : null }),
);
/** Every token of an answer with its probability and alternatives. */
export const getTokenDetails = (id) => request(`${messagePath(id)}/tokens`);
export const getRatingSummary = () => request('/api/ratings');
export const SFT_EXPORT_URL = '/api/export/sft.jsonl';
