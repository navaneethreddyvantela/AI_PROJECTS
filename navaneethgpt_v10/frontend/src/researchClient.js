// NDJSON streaming: the backend sends text deltas only after source validation.
export async function askResearch(base, token, body, onEvent, timeout = 360000) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeout);
  let finalResult;
  const handle = (line) => {
    if (!line.trim()) return;
    const event = JSON.parse(line);
    if (event.type === 'error') throw new Error(event.message || 'Research failed.');
    if (event.type === 'result') finalResult = event.result;
    onEvent(event);
  };
  try {
    const response = await fetch(base + '/documents/ask/stream', {
      method: 'POST', headers: { Authorization: 'Bearer ' + token, 'Content-Type': 'application/json' },
      body: JSON.stringify(body), signal: controller.signal,
    });
    if (!response.ok) {
      const error = await response.json().catch(() => ({}));
      throw new Error(typeof error.detail === 'string' ? error.detail : 'API error ' + response.status);
    }
    if (!response.body) throw new Error('This browser does not support streaming responses.');
    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let pending = '';
    try {
      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        pending += decoder.decode(value, { stream: true });
        let index;
        while ((index = pending.indexOf('\n')) >= 0) {
          handle(pending.slice(0, index));
          pending = pending.slice(index + 1);
        }
      }
      pending += decoder.decode();
      if (pending.trim()) handle(pending);
    } finally {
      reader.cancel().catch(() => {});
      reader.releaseLock();
    }
    if (!finalResult) throw new Error('The research stream ended without a validated result.');
    return finalResult;
  } catch (error) {
    if (error.name === 'AbortError') throw new Error('Research timed out. Check your backend or try a shorter query.');
    throw error;
  } finally {
    clearTimeout(timer);
  }
}

export async function openPdfPage(base, token, source) {
  const tab = window.open('about:blank', '_blank');
  if (!tab) throw new Error('Allow pop-ups from this local application to open PDFs.');
  tab.opener = null;
  try {
    const response = await fetch(base + '/documents/' + encodeURIComponent(source.document_id) + '/file', {
      headers: { Authorization: 'Bearer ' + token },
    });
    if (!response.ok) throw new Error('This PDF is unavailable or was deleted.');
    const blob = await response.blob();
    const url = URL.createObjectURL(blob);
    tab.location.replace(url + '#page=' + Math.max(1, Number(source.page_number) || 1));
    // Browser PDF viewer owns the tab; keep URL available while viewing.
    setTimeout(() => URL.revokeObjectURL(url), 10 * 60 * 1000);
  } catch (error) {
    tab.close();
    throw error;
  }
}
