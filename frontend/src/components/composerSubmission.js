export async function submitComposerMessage(submitted, onSend, restoreDraft) {
  let success = false;
  try { success = await onSend(submitted); } catch { success = false; }
  if (!success) restoreDraft(submitted);
  return success;
}
