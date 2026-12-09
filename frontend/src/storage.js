const PREFIX = 'minigpt-studio:';

/** Small per-browser conveniences; unavailable storage is never an error. */
export function loadStored(key) {
  try { return JSON.parse(window.localStorage.getItem(PREFIX + key)); } catch { return null; }
}

export function saveStored(key, value) {
  try {
    if (value === null) window.localStorage.removeItem(PREFIX + key);
    else window.localStorage.setItem(PREFIX + key, JSON.stringify(value));
  } catch { /* private mode or full storage */ }
}
