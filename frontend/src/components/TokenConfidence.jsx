import { useEffect, useState } from 'react';
import { getTokenDetails } from '../api/client.js';
import { confidenceLevel, formatProbability, tokenLabel } from '../answerStats.js';
import { userFacingError } from '../errorMessages.js';

const LEGEND = [
  ['high', '≥ 80%'], ['medium', '50–80%'], ['low', '20–50%'], ['lowest', '< 20%'],
];

/** The answer split into its tokens, coloured by how sure the model was of each. */
export default function TokenConfidence({ messageId, fallbackText }) {
  const [state, setState] = useState({ status: 'loading' });
  useEffect(() => {
    let current = true;
    getTokenDetails(messageId).then(
      (result) => { if (current) setState({ status: 'ready', tokens: result.tokens }); },
      (error) => { if (current) setState({ status: 'error', error: userFacingError(error, 'tokens') }); },
    );
    return () => { current = false; };
  }, [messageId]);

  if (state.status === 'loading') {
    return <div className="message-text">{fallbackText}<div className="confidence-note" role="status">Wczytywanie pewności modelu…</div></div>;
  }
  if (state.status === 'error') {
    return <div className="message-text">{fallbackText}<div className="confidence-note error" role="alert">{state.error}</div></div>;
  }

  const sampled = state.tokens.filter((token) => token.p !== null);
  const average = sampled.length ? sampled.reduce((sum, token) => sum + token.p, 0) / sampled.length : null;
  return (
    <div className="token-confidence">
      <div className="message-text">
        {state.tokens.map((token, index) => (
          <span
            // Pieces repeat (the same word twice) and never move: the index is the key.
            key={index}
            className={`token confidence-${confidenceLevel(token.p)}`}
            tabIndex={0}
            aria-label={`${token.text}: ${token.p === null ? 'wynik kalkulatora' : formatProbability(token.p)}`}
          >
            {token.text}
            <span className="token-popup" role="tooltip">
              <strong>{token.p === null ? 'Wpisane przez kalkulator' : `Pewność: ${formatProbability(token.p)}`}</strong>
              {token.top.length > 0 && (
                <ol>
                  {token.top.map(([text, p], rank) => (
                    <li key={rank}><code>{tokenLabel(text)}</code><span>{formatProbability(p)}</span></li>
                  ))}
                </ol>
              )}
            </span>
          </span>
        ))}
      </div>
      <div className="confidence-legend">
        <span>Pewność modelu{average !== null && <> · średnio <b>{formatProbability(average)}</b></>}</span>
        {LEGEND.map(([level, label]) => <span key={level}><i className={`confidence-${level}`} />{label}</span>)}
        <span className="confidence-hint">Najedź na fragment, żeby zobaczyć tokeny, które model też rozważał.</span>
      </div>
    </div>
  );
}
