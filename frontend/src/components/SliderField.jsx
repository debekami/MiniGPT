/** Range input whose track is filled up to the current value. */
export default function SliderField({ value, min, max, step = 1, onChange, ...props }) {
  const fill = Math.min(100, Math.max(0, ((value - min) / (max - min || 1)) * 100));
  return (
    <div className="slider-field">
      <input
        {...props}
        className="slider"
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        style={{ '--slider-fill': `${fill}%` }}
        onChange={(event) => onChange(Number(event.target.value))}
      />
      <div className="slider-scale" aria-hidden="true"><span>{min}</span><span>{max}</span></div>
    </div>
  );
}
