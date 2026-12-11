const decimal = new Intl.NumberFormat('pl-PL', { maximumFractionDigits: 1 });
const whole = new Intl.NumberFormat('pl-PL');

/** "1 token", "2 tokeny", "5 tokenów". */
export function tokensLabel(count) {
  const last = count % 10;
  const lastTwo = count % 100;
  if (count === 1) return '1 token';
  if (last >= 2 && last <= 4 && !(lastTwo >= 12 && lastTwo <= 14)) return `${whole.format(count)} tokeny`;
  return `${whole.format(count)} tokenów`;
}

/** Generation speed of an answer, e.g. "42 tokeny · 1,3 s · 32 tok/s". */
export function formatAnswerStats(stats) {
  if (!stats || !Number.isFinite(stats.output_tokens) || !Number.isFinite(stats.duration_ms)) return '';
  const seconds = stats.duration_ms / 1000;
  const parts = [tokensLabel(stats.output_tokens), `${decimal.format(seconds)} s`];
  if (seconds > 0 && stats.output_tokens > 0) {
    const speed = stats.output_tokens / seconds;
    parts.push(`${speed < 10 ? decimal.format(speed) : whole.format(Math.round(speed))} tok/s`);
  }
  return parts.join(' · ');
}

/** Probability as a percentage, e.g. "87%" or "<1%". */
export function formatProbability(p) {
  if (p === null || p === undefined) return '—';
  if (p > 0 && p < 0.01) return '<1%';
  return `${Math.round(p * 100)}%`;
}

/** Colour band of a token's probability: how sure the model was. */
export function confidenceLevel(p) {
  if (p === null || p === undefined) return 'tool';
  if (p >= 0.8) return 'high';
  if (p >= 0.5) return 'medium';
  if (p >= 0.2) return 'low';
  return 'lowest';
}

/** A token as shown in a list of alternatives: spaces and line ends made visible. */
export function tokenLabel(text) {
  if (text === '') return '∅';
  return text.replace(/\n/g, '↵').replace(/^ | $/g, '·');
}
