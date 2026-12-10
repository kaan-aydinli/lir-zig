import test from 'node:test';
import assert from 'node:assert/strict';
import { SessionStore } from './session-store.mjs';

test('sessions expire server-side at the cookie lifetime', () => {
  let time = 1_000;
  const store = new SessionStore({ now: () => time });
  const token = store.issue();
  assert.equal(store.has(token), true);
  time += 86_399_999;
  assert.equal(store.has(token), true);
  time += 1;
  assert.equal(store.has(token), false);
  assert.equal(store.sessions.has(token), false);
});

test('sessions reject invalid tokens and evict the oldest at capacity', () => {
  const store = new SessionStore({ limit: 2 });
  const first = store.issue();
  const second = store.issue();
  const third = store.issue();
  assert.equal(store.has(first), false);
  assert.equal(store.has(second), true);
  assert.equal(store.has(third), true);
  assert.equal(store.has('invalid'), false);
});
