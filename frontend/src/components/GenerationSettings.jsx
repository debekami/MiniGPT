import { useRef } from 'react';
import {
  DEFAULT_EFFORT_SAMPLES, DEFAULT_GENERATION_SETTINGS, DEFAULT_MAX_ALLOWED_NEW_TOKENS, EFFORT_LEVELS,
} from '../generationSettings.js';
import SliderField from './SliderField.jsx';

// Comfortable slider ranges. A larger value set on the server extends them.
const MAX_TEMPERATURE = 2;
const MAX_TOP_K = 100;

const EFFORT_NAMES = { low: 'Low', medium: 'Medium', high: 'High' };

function answers(count) {
  return count === 1 ? '1 odpowiedź' : `${count} odpowiedzi`;
}

export default function GenerationSettings({
  settings, maxAllowedTokens = DEFAULT_MAX_ALLOWED_NEW_TOKENS, effortSamples = DEFAULT_EFFORT_SAMPLES,
  onChange, onReset,
}) {
  const effort = settings.effort ?? 'low';
  const topKEnabled = settings.top_k !== null;
  // Turning Top-K off and on again brings the previous value back.
  const lastTopKRef = useRef(DEFAULT_GENERATION_SETTINGS.top_k);
  if (topKEnabled) lastTopKRef.current = settings.top_k;
  const topK = lastTopKRef.current;

  return (
    <section className="generation-settings" aria-label="Ustawienia generowania">
      <div className="settings-heading">
        <div>
          <strong>Ustawienia generowania</strong>
          <span>Zmiany dotyczą kolejnych odpowiedzi.</span>
        </div>
        <button type="button" className="reset-settings" onClick={onReset}>Przywróć domyślne</button>
      </div>

      <div className="setting-control">
        <div className="setting-title">
          <label htmlFor="setting-temperature">Temperatura</label>
          <output htmlFor="setting-temperature">{settings.temperature}</output>
        </div>
        <span className="setting-description">Losowość odpowiedzi. 0 to zawsze najbardziej prawdopodobny token.</span>
        <SliderField
          id="setting-temperature" min={0} max={Math.max(MAX_TEMPERATURE, settings.temperature)} step={0.05}
          value={settings.temperature}
          onChange={(value) => onChange('temperature', value)}
        />
      </div>

      <div className="setting-control">
        <div className="setting-title">
          <label htmlFor="setting-top-k">Top-K</label>
          <span className="top-k-state">
            <output htmlFor="setting-top-k">{topKEnabled ? topK : 'wyłączone'}</output>
            <input
              className="switch" type="checkbox" role="switch" aria-label="Włącz Top-K" checked={topKEnabled}
              onChange={(event) => onChange('top_k', event.target.checked ? topK : null)}
            />
          </span>
        </div>
        <span className="setting-description">Losowanie tylko spośród K najbardziej prawdopodobnych tokenów.</span>
        <SliderField
          id="setting-top-k" min={1} max={Math.max(MAX_TOP_K, topK)} value={topK} disabled={!topKEnabled}
          onChange={(value) => onChange('top_k', value)}
        />
      </div>

      <div className="setting-control">
        <div className="setting-title">
          <label htmlFor="setting-max-tokens">Długość odpowiedzi</label>
          <output htmlFor="setting-max-tokens">{settings.max_new_tokens}</output>
        </div>
        <span className="setting-description">Maksymalna liczba nowych tokenów w odpowiedzi.</span>
        <SliderField
          id="setting-max-tokens" min={1} max={Math.max(1, maxAllowedTokens)} value={settings.max_new_tokens}
          onChange={(value) => onChange('max_new_tokens', value)}
        />
      </div>

      <div className="setting-control effort-control">
        <div className="setting-title">
          <span id="setting-effort-label">Wysiłek (Best-of-N)</span>
          <output>{answers(effortSamples[effort] ?? 1)}</output>
        </div>
        <span className="setting-description">
          Medium i High: model pisze kilka odpowiedzi i pokazuje najlepszą (przy wyniku liczbowym ten,
          który wyszedł najczęściej). Trwa tyle razy dłużej, a odpowiedź pojawia się dopiero w całości.
        </span>
        <div className="effort-options" role="radiogroup" aria-labelledby="setting-effort-label">
          {EFFORT_LEVELS.map((level) => (
            <button
              key={level} type="button" role="radio" aria-checked={effort === level}
              className="effort-option" onClick={() => onChange('effort', level)}
            >
              {EFFORT_NAMES[level]}
              <small>{effortSamples[level] ?? DEFAULT_EFFORT_SAMPLES[level]}×</small>
            </button>
          ))}
        </div>
      </div>
    </section>
  );
}
