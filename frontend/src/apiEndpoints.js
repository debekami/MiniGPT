export const API_ENDPOINTS = Object.freeze([
  {
    method: 'GET', path: '/api/health',
    description: 'Sprawdza dostępność API i informuje, czy model jest załadowany.',
    parameters: 'Brak parametrów i body.',
  },
  {
    method: 'GET', path: '/api/models',
    description: 'Zwraca listę modeli udostępnionych przez backend.',
    parameters: 'Brak parametrów i body.',
  },
  {
    method: 'GET', path: '/api/models/{id}',
    description: 'Zwraca metadane modelu o podanym ID.',
    parameters: 'Parametr ścieżki: id.',
  },
  {
    method: 'POST', path: '/api/chat',
    description: 'Generuje odpowiedź na podstawie wiadomości przekazanych w historii.',
    parameters: 'Body wymagane: messages; generation jest opcjonalne.',
    bodyExample: { messages: [{ role: 'user', content: 'Cześć' }] },
  },
  {
    method: 'GET', path: '/api/conversations',
    description: 'Zwraca listę zapisanych rozmów.',
    parameters: 'Brak parametrów i body.',
  },
  {
    method: 'POST', path: '/api/conversations',
    description: 'Tworzy rozmowę. Bez body tytułem będzie „Nowa rozmowa”.',
    parameters: 'Body opcjonalne: title.',
    bodyExample: { title: 'Moja rozmowa' },
  },
  {
    method: 'GET', path: '/api/conversations/{id}',
    description: 'Zwraca zapisane dane i wiadomości rozmowy.',
    parameters: 'Parametr ścieżki: id.',
  },
  {
    method: 'PATCH', path: '/api/conversations/{id}',
    description: 'Zmienia tytuł zapisanej rozmowy.',
    parameters: 'Parametr ścieżki: id; body wymagane: title.',
    bodyExample: { title: 'Nowy tytuł' },
  },
  {
    method: 'DELETE', path: '/api/conversations/{id}',
    description: 'Usuwa rozmowę wraz z jej wiadomościami.',
    parameters: 'Parametr ścieżki: id.',
  },
  {
    method: 'POST', path: '/api/conversations/{id}/chat',
    description: 'Dodaje wiadomość użytkownika, generuje odpowiedź i zapisuje pełną turę.',
    parameters: 'Parametr ścieżki: id; body wymagane: message; generation jest opcjonalne.',
    bodyExample: { message: 'Opowiedz coś krótkiego.' },
  },
  {
    method: 'POST', path: '/api/conversations/{id}/stop',
    description: 'Zatrzymuje pisaną właśnie odpowiedź. Napisany już tekst zostaje zapisany.',
    parameters: 'Parametr ścieżki: id.',
  },
  {
    method: 'GET', path: '/api/usage',
    description: 'Zwraca liczbę zużytych tokenów: łącznie i dla każdej rozmowy.',
    parameters: 'Brak parametrów i body.',
  },
  {
    method: 'PUT', path: '/api/messages/{id}/rating',
    description: 'Ocenia odpowiedź modelu: 1 (dobra), -1 (słaba, z opcjonalną poprawką) albo null (bez oceny).',
    parameters: 'Parametr ścieżki: id; body wymagane: rating; correction jest opcjonalne.',
    bodyExample: { rating: -1, correction: 'Stolicą Polski jest Warszawa.' },
  },
  {
    method: 'GET', path: '/api/messages/{id}/tokens',
    description: 'Zwraca tokeny odpowiedzi z prawdopodobieństwem i alternatywami, które rozważał model.',
    parameters: 'Parametr ścieżki: id.',
  },
  {
    method: 'GET', path: '/api/ratings',
    description: 'Zlicza ocenione odpowiedzi i te, które trafią do eksportu.',
    parameters: 'Brak parametrów i body.',
  },
  {
    method: 'GET', path: '/api/export/sft.jsonl',
    description: 'Pobiera ocenione odpowiedzi jako plik JSONL w formacie sft_data/my_sft.jsonl.',
    parameters: 'Brak parametrów i body.',
  },
]);

export function formatEndpointBody(endpoint) {
  return endpoint.bodyExample === undefined
    ? null
    : JSON.stringify(endpoint.bodyExample, null, 2);
}

export async function copyText(text, clipboard = globalThis.navigator?.clipboard) {
  if (!clipboard?.writeText) throw new Error('Schowek nie jest dostępny.');
  await clipboard.writeText(text);
}
