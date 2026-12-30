import crypto from 'node:crypto';

const PLAN_COOKIE_NAME = 'ems_plan_session';
export const PLAN_DURATION_DAYS = 90;
export const PLAN_DURATION_MONTHS = 3;
export const PLAN_COOKIE_MAX_AGE_MS = PLAN_DURATION_DAYS * 24 * 60 * 60 * 1000; // 90 days (3 mois)
export const PRO_PRICE_EUR = 4.99;
export const ULTRA_PRICE_EUR = 7.99;
// SHA-256 digest of the default promo code (case-insensitive trimmed). Overridden by PRO_UNLOCK_CODE env var.
const DEFAULT_UNLOCK_DIGEST = '9dac4ff7b9356cc7e291c43341251e7694b04ad45c1e7d1560b110e81d9f6d37';
export type PlanTier = 'free' | 'pro' | 'ultra';

export interface PlanActivation {
  plan: Exclude<PlanTier, 'free'>;
  token: string;
  expiresAt: number;
  daysRemaining: number;
}

const PLAN_RANK: Record<PlanTier, number> = {
  free: 0,
  pro: 1,
  ultra: 2,
};

export function sha256Hex(value: string): string {
  return crypto.createHash('sha256').update(value).digest('hex');
}

export function safeEqualHex(a: string, b: string): boolean {
  if (a.length !== b.length) return false;
  try {
    return crypto.timingSafeEqual(Buffer.from(a, 'hex'), Buffer.from(b, 'hex'));
  } catch {
    return false;
  }
}

export function matchesUnlockCode(rawInput: string, configuredCode: string | undefined): boolean {
  const normalized = rawInput.trim().toLowerCase();
  if (!normalized || normalized.length > 64 || /\s/.test(normalized)) return false;
  const candidateDigest = sha256Hex(normalized);
  const envCode = configuredCode?.trim().toLowerCase();
  const expectedDigest = envCode ? sha256Hex(envCode) : DEFAULT_UNLOCK_DIGEST;
  return safeEqualHex(candidateDigest, expectedDigest);
}

export function getDaysLeft(expiresAt: number | null): number {
  if (!expiresAt) return 0;
  const remaining = expiresAt - Date.now();
  if (remaining <= 0) return 0;
  return Math.max(1, Math.ceil(remaining / (24 * 60 * 60 * 1000)));
}

function parseCookieHeader(header: string | undefined): Record<string, string> {
  const result: Record<string, string> = {};
  if (!header) return result;
  for (const part of header.split(';')) {
    const eqIdx = part.indexOf('=');
    if (eqIdx === -1) continue;
    const key = part.slice(0, eqIdx).trim();
    const val = part.slice(eqIdx + 1).trim();
    if (key) {
      try {
        result[key] = decodeURIComponent(val);
      } catch {
        result[key] = val;
      }
    }
  }
  return result;
}

export function getRequestPlanToken(authHeader?: string | null, cookieHeader?: string | null): string | undefined {
  if (typeof authHeader === 'string' && authHeader.startsWith('Bearer ')) {
    const bearer = authHeader.slice(7).trim();
    if (bearer) return bearer;
  }
  const cookies = parseCookieHeader(cookieHeader ?? undefined);
  return cookies[PLAN_COOKIE_NAME];
}

export function hasTierAccess(userPlan: PlanTier, requiredTier: PlanTier): boolean {
  return PLAN_RANK[userPlan] >= PLAN_RANK[requiredTier];
}

export function planSessionCookie(token: string): string {
  const attrs = [
    `${PLAN_COOKIE_NAME}=${encodeURIComponent(token)}`,
    'Path=/',
    `Max-Age=${Math.floor(PLAN_COOKIE_MAX_AGE_MS / 1000)}`,
    'HttpOnly',
    'SameSite=None',
    'Secure',
    'Partitioned',
  ];
  return attrs.join('; ');
}

export function clearPlanSessionCookie(): string {
  return `${PLAN_COOKIE_NAME}=; Path=/; Max-Age=0; HttpOnly; SameSite=None; Secure; Partitioned`;
}
