import { DEFAULT_GENERATION_SETTINGS, DEFAULT_MAX_ALLOWED_NEW_TOKENS } from '../generationSettings.js';

export default function GenerationSettings({ settings, onChange, onReset }) {
  return (
    <section className="generation-settings" aria-label="Generation Settings">
      <div className="settings-heading">
        <div>
          <strong>Generation Settings</strong>
          <span>Zmiany dotyczą kolejnych odpowiedzi.</span>
        </div>
        <button type="button" className="reset-settings" onClick={onReset}>Reset to defaults</button>
      </div>

      <label className="setting-control">
        <span className="setting-title">Temperature <output>{settings.temperature}</output></span>
        <span className="setting-description">Kontroluje losowość odpowiedzi. 0 oznacza wybór najbardziej prawdopodobnego tokenu.</span>
        <input
          type="number" min="0" step="any" value={settings.temperature}
          onChange={(event) => onChange('temperature', event.target.value)}
        />
      </label>

      <div className="setting-control">
        <label className="setting-title" htmlFor="setting-top-k">Top-K {settings.top_k === null ? <output>wyłączone</output> : <output>{settings.top_k}</output>}</label>
        <span className="setting-description">Ogranicza losowanie do K najbardziej prawdopodobnych tokenów.</span>
        <div className="top-k-control">
          <input
            id="setting-top-k-enabled" type="checkbox" checked={settings.top_k !== null}
            onChange={(event) => onChange('top_k', event.target.checked ? (settings.top_k ?? DEFAULT_GENERATION_SETTINGS.top_k) : null)}
          />
          <label htmlFor="setting-top-k-enabled">Włącz Top-K</label>
          <input
            id="setting-top-k" aria-label="Top-K" type="number" min="1" step="1"
            value={settings.top_k ?? ''} disabled={settings.top_k === null}
            onChange={(event) => onChange('top_k', event.target.value)}
          />
        </div>
      </div>

      <label className="setting-control">
        <span className="setting-title">Max new tokens <output>{settings.max_new_tokens}</output></span>
        <span className="setting-description">Maksymalna długość nowej odpowiedzi. Limit serwera: {DEFAULT_MAX_ALLOWED_NEW_TOKENS} tokenów.</span>
        <input
          type="number" min="0" max={DEFAULT_MAX_ALLOWED_NEW_TOKENS} step="1"
          value={settings.max_new_tokens}
          onChange={(event) => onChange('max_new_tokens', event.target.value)}
        />
      </label>
    </section>
  );
}
