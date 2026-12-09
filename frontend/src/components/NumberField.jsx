import { useState } from 'react';

/**
 * Number input that can be cleared and retyped. What is typed stays a draft;
 * only values within the range are reported, and leaving the field shows the
 * value actually in use.
 */
export default function NumberField({ value, min, max = Infinity, integer = false, onCommit, ...props }) {
  const [draft, setDraft] = useState(null);

  function commit(number) {
    if (Number.isFinite(number) && number >= min && number <= max
      && (!integer || Number.isInteger(number))) onCommit(number);
  }

  return (
    <input
      {...props}
      type="number"
      min={min}
      max={Number.isFinite(max) ? max : undefined}
      step={integer ? 1 : 'any'}
      value={draft ?? value ?? ''}
      onChange={(event) => {
        setDraft(event.target.value);
        if (event.target.value !== '') commit(Number(event.target.value));
      }}
      onBlur={() => {
        // A value past the limit becomes the limit instead of being lost.
        if (draft !== null && draft !== '') commit(Math.min(max, Math.max(min, Number(draft))));
        setDraft(null);
      }}
    />
  );
}
