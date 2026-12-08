/** Run async checks while allowing only the newest invocation to commit its result. */
export function createLatestRequestRunner() {
  let latestRequestId = 0;

  return async function runLatestRequest(request, onSuccess, onError) {
    const requestId = ++latestRequestId;
    const isCurrent = () => requestId === latestRequestId;
    let result;
    try {
      result = await request(isCurrent);
    } catch (error) {
      if (isCurrent()) onError(error);
      return undefined;
    }
    if (isCurrent()) onSuccess(result);
    return result;
  };
}
