import { formatModelCount } from '../modelDashboard.js';

/** Tokens used so far: all conversations together and the open one. */
export default function TokenUsage({ usage, conversationId }) {
  if (!usage?.total) return null;
  const current = usage.conversations?.[conversationId]?.total_tokens ?? 0;
  const rows = [
    ['Ta rozmowa', current],
    ['Przeczytane', usage.total.input_tokens],
    ['Napisane', usage.total.output_tokens],
  ];
  return (
    <section
      className="token-usage" aria-label="Zużyte tokeny"
      title="Przeczytane: Twoje wiadomości wraz z historią rozmowy. Napisane: odpowiedzi modelu."
    >
      <div className="token-usage-total">
        <span className="model-label">ŁĄCZNIE TOKENÓW</span>
        <strong>{formatModelCount(usage.total.total_tokens)}</strong>
      </div>
      <dl>
        {rows.map(([label, value]) => (
          <div key={label}><dt>{label}</dt><dd>{formatModelCount(value)}</dd></div>
        ))}
      </dl>
    </section>
  );
}
