export const DEFAULT_GENERATION_SETTINGS = Object.freeze({
  temperature: 0.0,
  top_k: 10,
  max_new_tokens: 96,
});

// Matches AppSettings.max_allowed_new_tokens in the backend's default config.
export const DEFAULT_MAX_ALLOWED_NEW_TOKENS = 512;

/** Defaults and limit reported by the server, or the built-in ones. */
export function serverGenerationDefaults(modelInfo) {
  const reported = modelInfo?.generation_defaults;
  if (!reported) {
    return { defaults: DEFAULT_GENERATION_SETTINGS, maxAllowed: DEFAULT_MAX_ALLOWED_NEW_TOKENS };
  }
  const { max_allowed_new_tokens: maxAllowed, ...defaults } = reported;
  return { defaults, maxAllowed };
}

/** Keep only well-formed saved values; anything else falls back to defaults. */
export function sanitizeGenerationOverrides(saved, maxAllowed = DEFAULT_MAX_ALLOWED_NEW_TOKENS) {
  const result = {};
  if (!saved || typeof saved !== 'object' || Array.isArray(saved)) return result;
  for (const name of Object.keys(DEFAULT_GENERATION_SETTINGS)) {
    const value = saved[name];
    if (typeof value !== 'number' && !(name === 'top_k' && value === null)) continue;
    if (updateGenerationSetting({}, name, value, maxAllowed)[name] === value) result[name] = value;
  }
  return result;
}

export function resetGenerationSettings() {
  return { ...DEFAULT_GENERATION_SETTINGS };
}

export function updateGenerationSetting(
  current, name, rawValue, maxAllowed = DEFAULT_MAX_ALLOWED_NEW_TOKENS,
) {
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
  if (name === 'max_new_tokens' && value >= 0 && value <= maxAllowed) {
    return { ...current, max_new_tokens: value };
  }
  return current;
}

export function generationOverride(settings, defaults = DEFAULT_GENERATION_SETTINGS) {
  const unchanged = Object.keys(DEFAULT_GENERATION_SETTINGS).every(
    (key) => settings[key] === defaults[key],
  );
  return unchanged ? undefined : { ...settings };
}
