export const DEFAULT_GENERATION_SETTINGS = Object.freeze({
  temperature: 0.0,
  top_k: 10,
  max_new_tokens: 96,
});

// Matches AppSettings.max_allowed_new_tokens in the backend's default config.
export const DEFAULT_MAX_ALLOWED_NEW_TOKENS = 512;

export function resetGenerationSettings() {
  return { ...DEFAULT_GENERATION_SETTINGS };
}

export function updateGenerationSetting(current, name, rawValue) {
  if (!Object.hasOwn(DEFAULT_GENERATION_SETTINGS, name)) return current;
  if (rawValue === '' || rawValue === undefined) return current;
  if (name === 'top_k' && rawValue === null) return { ...current, top_k: null };
  if (name === 'temperature') {
    const value = Number(rawValue);
    if (!Number.isFinite(value) || value < 0) return current;
    return { ...current, temperature: value };
  }
  const value = Number(rawValue);
  if (!Number.isSafeInteger(value)) return current;
  if (name === 'top_k' && value >= 1) return { ...current, top_k: value };
  if (name === 'max_new_tokens' && value >= 0 && value <= DEFAULT_MAX_ALLOWED_NEW_TOKENS) {
    return { ...current, max_new_tokens: value };
  }
  return current;
}

export function generationOverride(settings) {
  const unchanged = Object.keys(DEFAULT_GENERATION_SETTINGS).every(
    (key) => settings[key] === DEFAULT_GENERATION_SETTINGS[key],
  );
  return unchanged ? undefined : { ...settings };
}
