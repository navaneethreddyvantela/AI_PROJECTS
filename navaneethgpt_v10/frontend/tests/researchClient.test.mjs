import test from 'node:test';
import assert from 'node:assert/strict';
import { askResearch } from '../src/researchClient.js';

test('NDJSON handles split events and returns final verified result', async () => {
  const original = globalThis.fetch;
  const result = { grounding_status: 'verified_supported', answer: 'INR 4,800 [S1]' };
  const stream = [
    '{"type":"progress","message":"working"}\n{"type":"answer_',
    'delta","text":"INR 4,800 [S1]"}\n',
    JSON.stringify({type:'result',result})+'\n',
  ];
  globalThis.fetch = async (_url, options) => {
    assert.equal(options.headers.Authorization, 'Bearer sample-token');
    return new Response(new ReadableStream({start(controller) {
      for (const part of stream) controller.enqueue(new TextEncoder().encode(part));
      controller.close();
    }}), {status:200});
  };
  try {
    const events=[];
    assert.deepEqual(await askResearch('http://localhost', 'sample-token', {}, e=>events.push(e.type)),result);
    assert.deepEqual(events,['progress','answer_delta','result']);
  } finally {globalThis.fetch=original;}
});

test('stream failure cannot be presented as a final answer', async () => {
  const original = globalThis.fetch;
  globalThis.fetch=async()=>new Response('{"type":"progress","message":"working"}\n{"type":"error","message":"verification unavailable"}\n');
  try {
    await assert.rejects(askResearch('http://localhost','token',{},()=>{}),/verification unavailable/);
  } finally {globalThis.fetch=original;}
});
