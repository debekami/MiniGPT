import { ApiError, isConnectionError } from './api/client.js';

const operationLabels = {
  list: 'pobrać listę rozmów',
  history: 'pobrać historię rozmowy',
  create: 'utworzyć rozmowę',
  rename: 'zmienić tytuł rozmowy',
  delete: 'usunąć rozmowę',
  stop: 'zatrzymać odpowiedzi',
  dashboard: 'pobrać informacji o modelu',
  rate: 'zapisać oceny',
  tokens: 'pobrać pewności modelu',
};

export function userFacingError(error, operation = 'general') {
  if (error instanceof ApiError) {
    if (error.status === 404 && ['rate', 'tokens'].includes(operation)) {
      return 'Ta funkcja nie jest dostępna. Jeśli backend działał przed aktualizacją, uruchom go ponownie.';
    }
    if (error.status === 404) {
      return operation === 'dashboard'
        ? 'Nie znaleziono skonfigurowanego modelu.'
        : 'Ta rozmowa nie jest już dostępna. Odśwież listę i wybierz inną.';
    }
    if (error.status === 409) {
      return 'Historia rozmowy zmieniła się. Odśwież rozmowę przed ponowieniem.';
    }
    if (error.status === 413) {
      return 'Ta wiadomość nie mieści się w limicie kontekstu. Skróć ją lub rozpocznij nową rozmowę.';
    }
    if (error.status === 422) {
      return operation === 'send'
        ? 'API odrzuciło wiadomość lub ustawienia generowania. Sprawdź je i spróbuj ponownie.'
        : 'Podane dane są nieprawidłowe. Sprawdź je i spróbuj ponownie.';
    }
    if (error.status === 429) {
      return 'Model odpowiada już na kilka wiadomości. Poczekaj chwilę i spróbuj ponownie.';
    }
    if (error.status === 500) {
      if (operation === 'send') {
        return 'Model nie wygenerował odpowiedzi. Tekst pozostał w polu wiadomości, więc możesz spróbować ponownie.';
      }
      return 'Serwer napotkał problem. Spróbuj ponownie za chwilę.';
    }
    const action = operationLabels[operation];
    return action
      ? `Nie udało się ${action}. Sprawdź połączenie z API i spróbuj ponownie.`
      : 'API zwróciło błąd. Spróbuj ponownie za chwilę.';
  }

  if (isConnectionError(error)) {
    return 'Nie można połączyć się z API. Sprawdź, czy backend działa, i spróbuj ponownie.';
  }
  if (error instanceof Error && error.message) return error.message;
  const action = operationLabels[operation];
  return action ? `Nie udało się ${action}. Spróbuj ponownie.` : 'Wystąpił nieoczekiwany błąd.';
}
