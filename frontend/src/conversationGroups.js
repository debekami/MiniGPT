const PLAIN = { ą: 'a', ć: 'c', ę: 'e', ł: 'l', ń: 'n', ó: 'o', ś: 's', ź: 'z', ż: 'z' };

/** Lower case without Polish accents, so "zolw" finds "Żółw". */
export function searchKey(text) {
  return text.toLocaleLowerCase('pl-PL').replace(/[ąćęłńóśźż]/g, (char) => PLAIN[char]);
}

const DAY = 24 * 60 * 60 * 1000;
const startOfDay = (date) => new Date(date.getFullYear(), date.getMonth(), date.getDate()).getTime();

/** Group label of a conversation last changed at `updatedAt`. */
export function dateGroup(updatedAt, now = new Date()) {
  const time = new Date(updatedAt).getTime();
  if (!Number.isFinite(time)) return 'Starsze';
  const today = startOfDay(now);
  if (time >= today) return 'Dzisiaj';
  if (time >= today - DAY) return 'Wczoraj';
  if (time >= today - 6 * DAY) return 'Ostatnie 7 dni';
  if (time >= today - 29 * DAY) return 'Ostatnie 30 dni';
  return 'Starsze';
}

/** Conversations matching `query`, in groups by date; the list order is kept. */
export function groupConversations(conversations, query = '', now = new Date()) {
  const key = searchKey(query.trim());
  const groups = [];
  for (const conversation of conversations) {
    if (key && !searchKey(conversation.title).includes(key)) continue;
    const label = dateGroup(conversation.updated_at, now);
    const group = groups.at(-1)?.label === label ? groups.at(-1) : groups.find((item) => item.label === label);
    if (group) group.conversations.push(conversation);
    else groups.push({ label, conversations: [conversation] });
  }
  return groups;
}
