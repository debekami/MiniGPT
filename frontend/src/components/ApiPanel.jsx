import { useState } from 'react';
import { API_ENDPOINTS, copyText, formatEndpointBody } from '../apiEndpoints.js';

export default function ApiPanel() {
  const [feedback, setFeedback] = useState('');

  async function copy(value, successMessage) {
    try {
      await copyText(value);
      setFeedback(successMessage);
    } catch {
      setFeedback('Nie udało się skopiować. Sprawdź uprawnienia schowka.');
    }
  }

  return (
    <section className="api-panel" aria-label="Panel API">
      <div className="api-panel-heading">
        <div>
          <strong>MiniGPT API</strong>
          <span>Dokumentacja dostępnych endpointów</span>
        </div>
        <span className="api-panel-count">{API_ENDPOINTS.length} endpointów</span>
      </div>
      <div className="api-endpoint-list">
        {API_ENDPOINTS.map((endpoint) => {
          const json = formatEndpointBody(endpoint);
          return (
            <article className="api-endpoint" key={`${endpoint.method} ${endpoint.path}`}>
              <div className="api-endpoint-topline">
                <span className={`api-method method-${endpoint.method.toLowerCase()}`}>{endpoint.method}</span>
                <code className="api-path">{endpoint.path}</code>
                <div className="api-copy-actions">
                  <button type="button" onClick={() => copy(endpoint.path, 'Ścieżka skopiowana')}>
                    Kopiuj ścieżkę
                  </button>
                  {json !== null && (
                    <button type="button" onClick={() => copy(json, 'Przykładowy JSON skopiowany')}>
                      Kopiuj JSON
                    </button>
                  )}
                </div>
              </div>
              <p>{endpoint.description}</p>
              <div className="api-parameters">{endpoint.parameters}</div>
              {json !== null && <pre className="api-example"><code>{json}</code></pre>}
            </article>
          );
        })}
      </div>
      <div className="api-copy-feedback" role="status" aria-live="polite">{feedback}</div>
    </section>
  );
}
