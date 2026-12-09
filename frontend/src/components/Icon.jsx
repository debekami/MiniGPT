// One set of line icons, so every button is drawn the same way on every system.
const PATHS = {
  menu: 'M3.5 6h13M3.5 10h13M3.5 14h13',
  code: 'M7 6 3 10l4 4M13 6l4 4-4 4',
  chip: 'M6 6h8v8H6zM8.5 3v3M11.5 3v3M8.5 14v3M11.5 14v3M3 8.5h3M3 11.5h3M14 8.5h3M14 11.5h3',
  sliders: 'M3 6h6M13 6h4M3 14h3M10 14h7M11 4a2 2 0 1 0 0 4 2 2 0 0 0 0-4M8 12a2 2 0 1 0 0 4 2 2 0 0 0 0-4',
  chat: 'M4 4.5h12a1 1 0 0 1 1 1v7.500a1 1 0 0 1-1 1H9l-4 3v-3H4a1 1 0 0 1-1-1V5.500a1 1 0 0 1 1-1z',
  edit: 'M4 16l.8-3.500L13 4.300a1.600 1.600 0 0 1 2.700 2.400L7.500 15.200zM11.500 5.800l2.700 2.700',
  trash: 'M4 6h12M8 6V4h4v2M5.500 6l.700 10.500h7.600L14.500 6M8.500 9v4.500M11.500 9v4.500',
  close: 'M5.500 5.500l9 9M14.500 5.500l-9 9',
  plus: 'M10 5v10M5 10h10',
  spark: 'M10 3l1.700 5.300L17 10l-5.300 1.700L10 17l-1.700-5.300L3 10l5.300-1.700z',
  globe: 'M10 3a7 7 0 1 0 0 14 7 7 0 0 0 0-14M3 10h14M10 3c-4.700 4.500-4.700 9.500 0 14M10 3c4.700 4.500 4.700 9.500 0 14',
  list: 'M8 5.500h8.500M8 10h8.500M8 14.500h8.500M4 5.500h.01M4 10h.01M4 14.500h.01',
  smile: 'M10 3a7 7 0 1 0 0 14 7 7 0 0 0 0-14M7 11.500c1.300 2.300 4.700 2.300 6 0M7.700 8h.01M12.300 8h.01',
  lock: 'M5.500 9h9v7.500h-9zM7.500 9V6.500a2.500 2.500 0 0 1 5 0V9',
};

export default function Icon({ name }) {
  return <svg className="icon" viewBox="0 0 20 20" aria-hidden="true"><path d={PATHS[name]} /></svg>;
}
