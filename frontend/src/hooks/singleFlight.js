export function createSingleFlightGate() {
  let busy = false;
  return {
    tryEnter() {
      if (busy) return false;
      busy = true;
      return true;
    },
    leave() { busy = false; },
  };
}

export function createKeyedOperationGate() {
  const active = new Set();
  return {
    tryEnter(key) {
      if (active.has(key)) return false;
      active.add(key);
      return true;
    },
    leave(key) { active.delete(key); },
  };
}
