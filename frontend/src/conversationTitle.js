export const DEFAULT_CONVERSATION_TITLE = 'Nowa rozmowa';
const MAX_TITLE_LENGTH = 40;

/** Short title from the first message, cut at a word when possible. */
export function titleFromMessage(message) {
  const text = message.trim().replace(/\s+/g, ' ');
  const characters = [...text];
  if (characters.length <= MAX_TITLE_LENGTH) return text;
  const cut = characters.slice(0, MAX_TITLE_LENGTH).join('');
  // The limit may fall exactly at the end of a word.
  const lastSpace = characters[MAX_TITLE_LENGTH] === ' ' ? cut.length : cut.lastIndexOf(' ');
  return `${lastSpace > 15 ? cut.slice(0, lastSpace) : cut}…`;
}
