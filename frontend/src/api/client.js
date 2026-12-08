export class ApiError extends Error {
  constructor(status, message) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
  }
}

async function request(path, options) {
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
    throw new Error('Nie można połączyć się z API. Sprawdź, czy backend działa.');
  }

  if (response.status === 204) return null;
  let payload;
  try { payload = await response.json(); } catch { payload = null; }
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
export const getConversations = () => request('/api/conversations');
export const createConversation = (title) => request('/api/conversations', json('POST', title ? { title } : {}));
export const getConversation = (id) => request(conversationPath(id));
export const updateConversation = (id, title) => request(conversationPath(id), json('PATCH', { title }));
export const deleteConversation = (id) => request(conversationPath(id), { method: 'DELETE' });
export const sendConversationMessage = (id, message, generation) => request(
  `${conversationPath(id)}/chat`,
  json('POST', generation === undefined ? { message } : { message, generation }),
);
