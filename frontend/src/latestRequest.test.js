import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { createLatestRequestRunner } from './latestRequest.js';

const cases = [];
const test = (name, run) => cases.push({ name, run });
const deferred = () => {
  let resolve;
  let reject;
  const promise = new Promise((res, rej) => { resolve = res; reject = rej; });
  return { promise, resolve, reject };
};

test('only the newest request commits when two successes finish in reverse order', async () => {
  const run = createLatestRequestRunner();
  const first = deferred();
  const second = deferred();
  const committed = [];
  const firstRun = run(() => first.promise, (value) => committed.push(value), () => {});
  const secondRun = run(() => second.promise, (value) => committed.push(value), () => {});

  second.resolve('new');
  await secondRun;
  first.resolve('old');
  await firstRun;
  assert.deepEqual(committed, ['new']);
});

test('an older failure after a newer success cannot replace that success', async () => {
  const run = createLatestRequestRunner();
  const first = deferred();
  const committed = [];
  const errors = [];
  const firstRun = run(() => first.promise, (value) => committed.push(value), (error) => errors.push(error));
  await run(async () => 'new success', (value) => committed.push(value), (error) => errors.push(error));
  first.reject(new Error('old failure'));
  await firstRun;
  assert.deepEqual(committed, ['new success']);
  assert.deepEqual(errors, []);
});

test('an older success after a newer failure cannot replace that failure', async () => {
  const run = createLatestRequestRunner();
  const first = deferred();
  const committed = [];
  const errors = [];
  const firstRun = run(() => first.promise, (value) => committed.push(value), (error) => errors.push(error.message));
  await run(async () => { throw new Error('new failure'); }, (value) => committed.push(value), (error) => errors.push(error.message));
  first.resolve('old success');
  await firstRun;
  assert.deepEqual(committed, []);
  assert.deepEqual(errors, ['new failure']);
});

test('a single check commits normally and a later retry becomes the current request', async () => {
  const run = createLatestRequestRunner();
  const committed = [];
  const errors = [];
  await run(async () => 'first', (value) => committed.push(value), (error) => errors.push(error));
  await run(async () => 'retry', (value) => committed.push(value), (error) => errors.push(error));
  assert.deepEqual(committed, ['first', 'retry']);
  assert.deepEqual(errors, []);
});

test('App uses the latest-request runner for its API status checks', async () => {
  const app = await readFile(new URL('./App.jsx', import.meta.url), 'utf8');
  assert.match(app, /createLatestRequestRunner/);
  assert.match(app, /apiCheckRunnerRef\.current\(/);
});

let failures = 0;
for (const { name, run } of cases) {
  try { await run(); console.log(`✓ ${name}`); }
  catch (error) { failures += 1; console.error(`✗ ${name}\n`, error); }
}
console.log(`${cases.length - failures}/${cases.length} latest-request checks passed`);
if (failures) process.exitCode = 1;
