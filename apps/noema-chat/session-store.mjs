import { randomBytes } from 'node:crypto';

// The server enforces the same lifetime as the cookie, even if a client
// retains or replays the token after its browser expiration.
export class SessionStore {
  constructor({ limit = 1024, ttlMs = 86_400_000, now = Date.now } = {}) {
    this.limit = limit;
    this.ttlMs = ttlMs;
    this.now = now;
    this.sessions = new Map();
  }

  issue() {
    const token = randomBytes(32).toString('base64url');
    if (this.sessions.size >= this.limit) this.sessions.delete(this.sessions.keys().next().value);
    this.sessions.set(token, this.now());
    return token;
  }

  has(token) {
    if (typeof token !== 'string' || token.length !== 43) return false;
    const issuedAt = this.sessions.get(token);
    if (issuedAt === undefined) return false;
    if (this.now() - issuedAt >= this.ttlMs) {
      this.sessions.delete(token);
      return false;
    }
    return true;
  }
}
