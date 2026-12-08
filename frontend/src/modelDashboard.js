const numberFormatter = new Intl.NumberFormat('en-US');

export function formatModelCount(value) {
  return Number.isFinite(value) && value >= 0 ? numberFormatter.format(value) : '—';
}

export function dashboardStatusText(status, connection) {
  if (status === 'loading') return 'Ładowanie informacji o modelu…';
  if (status === 'error') return connection === 'offline' ? 'API niedostępne' : 'Nie udało się pobrać danych';
  if (status === 'empty') return 'Brak skonfigurowanego modelu';
  return connection === 'online' ? 'API połączone' : 'API niedostępne';
}

export function tokenizerLabel(tokenizerType) {
  if (!tokenizerType) return '—';
  if (tokenizerType.toLowerCase() === 'bpe') return 'BPE';
  if (tokenizerType.toLowerCase() === 'char') return 'Character';
  return tokenizerType;
}

export function deviceLabel(device) {
  if (device === 'cpu') return 'CPU';
  if (device === 'gpu') return 'GPU';
  return device || '—';
}
