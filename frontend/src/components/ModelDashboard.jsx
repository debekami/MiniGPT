import { dashboardStatusText, deviceLabel, formatModelCount, tokenizerLabel } from '../modelDashboard.js';

function Metric({ label, value }) {
  return (
    <div className="dashboard-metric">
      <span>{label}</span>
      <strong>{value}</strong>
    </div>
  );
}

export default function ModelDashboard({ status, connection, modelInfo, error }) {
  const ready = status === 'ready' && modelInfo;
  return (
    <section className="model-dashboard" aria-label="Informacje o modelu">
      <div className="dashboard-heading">
        <div>
          <strong>Informacje o modelu</strong>
          <span className={`dashboard-status ${connection}`}><i />{dashboardStatusText(status, connection)}</span>
        </div>
        {ready && <span className="dashboard-model-id">{modelInfo.id}</span>}
      </div>
      {status === 'loading' ? (
        <div className="dashboard-state" role="status">Pobieranie danych modelu…</div>
      ) : status === 'empty' ? (
        <div className="dashboard-state">API nie zwróciło skonfigurowanego modelu.</div>
      ) : status === 'error' ? (
        <div className="dashboard-state dashboard-error" role="alert">{error || 'Nie można pobrać informacji o modelu.'}</div>
      ) : ready ? (
        <div className="dashboard-grid">
          <Metric label="Nazwa / ID" value={modelInfo.id} />
          <Metric label="Parametry" value={formatModelCount(modelInfo.parameter_count)} />
          <Metric label="Długość kontekstu" value={formatModelCount(modelInfo.context_length)} />
          <Metric label="Rozmiar słownika" value={formatModelCount(modelInfo.vocab_size)} />
          <Metric label="Tokenizer" value={tokenizerLabel(modelInfo.tokenizer_type)} />
          <Metric label="Urządzenie" value={deviceLabel(modelInfo.device)} />
        </div>
      ) : null}
    </section>
  );
}
