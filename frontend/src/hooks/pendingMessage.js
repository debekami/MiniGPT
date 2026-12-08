export function makePendingMessage(id, content) {
  return { id, role: 'user', content, pending: true };
}

export function appendPendingMessage(messages, pendingMessage) {
  return [...messages, pendingMessage];
}

export function resolvePendingMessage(messages, pendingId, userMessage, assistantMessage) {
  let replaced = false;
  const resolved = messages.map((message) => {
    if (message.id !== pendingId) return message;
    replaced = true;
    return userMessage;
  });
  return replaced ? [...resolved, assistantMessage] : [...messages, userMessage, assistantMessage];
}

export function rejectPendingMessage(messages, pendingId) {
  return messages.filter((message) => message.id !== pendingId);
}
