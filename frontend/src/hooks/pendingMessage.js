export function makePendingMessage(id, content) {
  return { id, role: 'user', content, pending: true };
}

export function appendPendingMessage(messages, pendingMessage) {
  return [...messages, pendingMessage];
}

export function resolvePendingMessage(messages, pendingId, userMessage, assistantMessage) {
  // A history refresh may already have loaded the saved pair.
  const savedIds = new Set([userMessage.id, assistantMessage.id].filter((id) => id !== undefined));
  let replaced = false;
  const resolved = messages.filter((message) => !savedIds.has(message.id)).map((message) => {
    if (message.id !== pendingId) return message;
    replaced = true;
    return userMessage;
  });
  return replaced ? [...resolved, assistantMessage] : [...resolved, userMessage, assistantMessage];
}

export function rejectPendingMessage(messages, pendingId) {
  return messages.filter((message) => message.id !== pendingId);
}
