import crypto from 'node:crypto';

const JWT_EXPIRE_HOURS = 720;

let fallbackSecret = null;
function getJwtSecret() {
  const envSecret = (process.env.JWT_SECRET || '').trim();
  if (envSecret.length >= 16) return envSecret;
  if (!fallbackSecret) {
    fallbackSecret = crypto.randomBytes(48).toString('base64url');
  }
  return fallbackSecret;
}

function base64UrlEncode(input) {
  return Buffer.from(input).toString('base64url');
}

function base64UrlDecode(str) {
  return Buffer.from(str, 'base64url').toString('utf8');
}

export function newGuestId() {
  return crypto.randomUUID().replace(/-/g, '');
}

export function createAccessToken(guestId, hours = JWT_EXPIRE_HOURS) {
  const now = Math.floor(Date.now() / 1000);
  const header = base64UrlEncode(JSON.stringify({ alg: 'HS256', typ: 'JWT' }));
  const payload = base64UrlEncode(
    JSON.stringify({
      sub: guestId,
      iat: now,
      exp: now + Math.floor(hours * 3600),
    })
  );
  const data = `${header}.${payload}`;
  const sig = crypto.createHmac('sha256', getJwtSecret()).update(data).digest('base64url');
  return `${data}.${sig}`;
}

export function decodeAccessToken(token) {
  if (!token || typeof token !== 'string') return null;
  const parts = token.split('.');
  if (parts.length !== 3) return null;
  const [headerB64, payloadB64, sigB64] = parts;
  const data = `${headerB64}.${payloadB64}`;
  const expectedSig = crypto.createHmac('sha256', getJwtSecret()).update(data).digest('base64url');
  const sigBuf = Buffer.from(sigB64);
  const expBuf = Buffer.from(expectedSig);
  if (sigBuf.length !== expBuf.length || !crypto.timingSafeEqual(sigBuf, expBuf)) {
    return null;
  }
  try {
    const payload = JSON.parse(base64UrlDecode(payloadB64));
    const now = Math.floor(Date.now() / 1000);
    if (!payload.sub || typeof payload.sub !== 'string' || !/^[0-9a-f]{32}$/i.test(payload.sub)) {
      return null;
    }
    if (typeof payload.exp !== 'number' || payload.exp < now) {
      return null;
    }
    return payload.sub;
  } catch {
    return null;
  }
}

export function extractBearerToken(req) {
  const auth = req.headers?.authorization || '';
  if (auth.toLowerCase().startsWith('bearer ')) {
    return auth.slice(7).trim();
  }
  const url = req.url || '';
  const qIdx = url.indexOf('?');
  if (qIdx !== -1) {
    const params = new URLSearchParams(url.slice(qIdx + 1));
    const tok = params.get('token');
    if (tok) return tok.trim();
  }
  return '';
}

export function requireSession(req, res, next) {
  const token = extractBearerToken(req);
  const guestId = decodeAccessToken(token);
  if (!guestId) {
    return res.status(401).json({ detail: 'Invalid or expired session token' });
  }
  req.guestId = guestId;
  return next();
}

export function optionalSession(req, _res, next) {
  const token = extractBearerToken(req);
  req.guestId = decodeAccessToken(token) || null;
  return next();
}
