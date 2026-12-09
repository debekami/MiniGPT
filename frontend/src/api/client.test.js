import assert from 'node:assert/strict';
import {
  ApiError, createConversation, deleteConversation, getConversation,
  getConversations, isConnectionError, getHealth, getModel, getModels, sendConversationMessage, updateConversation,
} from './client.js';

const cases = [];
const test = (name, run) => cases.push({ name, run });
async function withFetch(fake, run) {
  const original = globalThis.fetch;
  globalThis.fetch = fake;
  try { await run(); } finally { globalThis.fetch = original; }
}
const ok = (payload, status = 200) => ({ ok: true, status, json: async () => payload });

test('conversation list uses persistent conversations endpoint', async () => {
  await withFetch(async (path) => { assert.equal(path, '/api/conversations'); return ok({ data: [] }); }, async () => {
    assert.deepEqual(await getConversations(), { data: [] });
  });
});

test('model list and detail requests use configured model ID and return backend metadata', async () => {
  const details = {
    id: 'minigpt-prod', object: 'model', context_length: 256, vocab_size: 8000,
    parameter_count: 26400768, tokenizer_type: 'bpe', device: 'cpu',
  };
  await withFetch(async (path) => {
    if (path === '/api/models') return ok({ data: [{ id: 'minigpt-prod', object: 'model' }] });
    assert.equal(path, '/api/models/minigpt-prod');
    return ok(details);
  }, async () => {
    assert.deepEqual((await getModels()).data[0], { id: 'minigpt-prod', object: 'model' });
    assert.deepEqual(await getModel('minigpt-prod'), details);
  });
});

test('a proxy answer without JSON means the backend is down; a JSON error does not', async () => {
  const response = (status, json) => async () => ({ ok: false, status, json });
  await withFetch(response(502, async () => { throw new Error('not JSON'); }), async () => {
    await assert.rejects(getHealth(), isConnectionError);
  });
  await withFetch(response(503, async () => ({ detail: 'x' })), async () => {
    await assert.rejects(getHealth(), (error) => error instanceof ApiError && !isConnectionError(error));
  });
});

function streamResponse(chunks) {
  const encoder = new TextEncoder();
  const body = new ReadableStream({ start(controller) {
    for (const chunk of chunks) controller.enqueue(typeof chunk === 'string' ? encoder.encode(chunk) : chunk);
    controller.close();
  } });
  return new Response(body, { status: 200, headers: { 'Content-Type': 'application/x-ndjson' } });
}

test('a streamed answer is reported piece by piece however the bytes are split', async () => {
  const bytes = new TextEncoder().encode('{"type":"delta","text":"Zaż"}\n{"type":"delta","text":"ółć"}\n{"type":"done","assistant_message":{"role":"assistant"}}\n');
  for (const size of [1, 7, 1000]) {
    const chunks = [];
    for (let i = 0; i < bytes.length; i += size) chunks.push(bytes.slice(i, i + size));
    const pieces = [];
    await withFetch(async (_path, options) => {
      assert.equal(options.headers.Accept, 'application/x-ndjson');
      return streamResponse(chunks);
    }, async () => {
      const result = await sendConversationMessage('c', 'x', undefined, (text) => pieces.push(text));
      assert.deepEqual(result, { assistant_message: { role: 'assistant' } });
      assert.deepEqual(pieces, ['Zaż', 'ółć']);
    });
  }
});

test('a broken stream is a connection error and an error line keeps its status', async () => {
  const send = () => sendConversationMessage('c', 'x', undefined, () => {});
  await withFetch(async () => streamResponse(['{"type":"delta","text":"a"}\n']), async () => {
    await assert.rejects(send(), isConnectionError);
  });
  await withFetch(async () => streamResponse(['{"type":"error","status":409,"detail":"x"}\n']), async () => {
    await assert.rejects(send(), (error) => error instanceof ApiError && error.status === 409);
  });
});

test('creating a conversation posts optional title', async () => {
  await withFetch(async (path, options) => {
    assert.equal(path, '/api/conversations'); assert.equal(options.method, 'POST');
    assert.deepEqual(JSON.parse(options.body), { title: 'Moja rozmowa' });
    return ok({ id: 'a1' }, 201);
  }, async () => assert.deepEqual(await createConversation('Moja rozmowa'), { id: 'a1' }));
});

test('opening a conversation fetches its stored history with an encoded id', async () => {
  await withFetch(async (path) => { assert.equal(path, '/api/conversations/id%2F1'); return ok({ id: 'id/1', messages: [] }); }, async () => {
    assert.equal((await getConversation('id/1')).id, 'id/1');
  });
});

test('chat sends only the new message to the selected conversation endpoint', async () => {
  await withFetch(async (path, options) => {
    assert.equal(path, '/api/conversations/c-1/chat'); assert.equal(options.method, 'POST');
    assert.deepEqual(JSON.parse(options.body), { message: 'Cześć' });
    return ok({ user_message: { role: 'user' }, assistant_message: { role: 'assistant' } });
  }, async () => assert.equal((await sendConversationMessage('c-1', 'Cześć')).assistant_message.role, 'assistant'));
});

test('generation options are sent per call and do not leak into later requests', async () => {
  const bodies = [];
  await withFetch(async (_path, options) => {
    bodies.push(JSON.parse(options.body));
    return ok({ user_message: { role: 'user' }, assistant_message: { role: 'assistant' } });
  }, async () => {
    const options = { temperature: 0.6, top_k: null, max_new_tokens: 48 };
    await sendConversationMessage('c-1', 'Pierwsza wiadomość', options);
    options.temperature = 0.9;
    await sendConversationMessage('c-1', 'Druga wiadomość');
  });
  assert.deepEqual(bodies, [
    { message: 'Pierwsza wiadomość', generation: { temperature: 0.6, top_k: null, max_new_tokens: 48 } },
    { message: 'Druga wiadomość' },
  ]);
});

test('title update uses PATCH and delete accepts an empty 204 response', async () => {
  await withFetch(async (path, options) => {
    if (options.method === 'PATCH') {
      assert.equal(path, '/api/conversations/c-1');
      assert.deepEqual(JSON.parse(options.body), { title: 'Nowy tytuł' });
      return ok({ id: 'c-1', title: 'Nowy tytuł' });
    }
    assert.equal(path, '/api/conversations/c-1'); assert.equal(options.method, 'DELETE');
    return { ok: true, status: 204, json: async () => { throw new Error('no body'); } };
  }, async () => {
    assert.equal((await updateConversation('c-1', 'Nowy tytuł')).title, 'Nowy tytuł');
    assert.equal(await deleteConversation('c-1'), null);
  });
});

test('health endpoint and connection errors stay clear', async () => {
  await withFetch(async (path) => { assert.equal(path, '/api/health'); throw new Error('offline'); }, async () => {
    await assert.rejects(getHealth(), /Nie można połączyć się z API/);
  });
});

test('HTTP errors retain status for 404, 409 and 413 handling', async () => {
  for (const status of [404, 409, 413, 500]) {
    await withFetch(async () => ({ ok: false, status, json: async () => ({ detail: `failure ${status}` }) }), async () => {
      await assert.rejects(sendConversationMessage('c', 'x'), (error) => {
        assert.ok(error instanceof ApiError); assert.equal(error.status, status);
        assert.equal(error.message, `failure ${status}`); return true;
      });
    });
  }
});

let failures = 0;
for (const { name, run } of cases) {
  try { await run(); console.log(`✓ ${name}`); }
  catch (error) { failures += 1; console.error(`✗ ${name}\n`, error); }
}
console.log(`${cases.length - failures}/${cases.length} frontend API checks passed`);
if (failures) process.exitCode = 1;
