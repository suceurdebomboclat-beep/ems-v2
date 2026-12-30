import { randomBytes } from 'node:crypto';
import { and, eq, gt } from 'drizzle-orm';
import { drizzle } from 'drizzle-orm/netlify-db';
import {
  PLAN_COOKIE_MAX_AGE_MS,
  PLAN_DURATION_DAYS,
  getDaysLeft,
  getRequestPlanToken,
  sha256Hex,
  type PlanActivation,
  type PlanTier,
} from '../backend/plans.ts';
import { planGrants } from './schema.js';

function requestTokenHash(req: Request): string | null {
  const token = getRequestPlanToken(req.headers.get('authorization'), req.headers.get('cookie'));
  return token?.startsWith('ems_pt_') && token.length <= 128 ? sha256Hex(token) : null;
}

export async function findPlanGrant(req: Request): Promise<{
  plan: PlanTier;
  unlocked: boolean;
  expiresAt: number | null;
  daysRemaining: number;
}> {
  const tokenHash = requestTokenHash(req);
  if (tokenHash) {
    const [grant] = await drizzle()
      .select({ plan: planGrants.plan, expiresAt: planGrants.expiresAt })
      .from(planGrants)
      .where(and(eq(planGrants.tokenHash, tokenHash), gt(planGrants.expiresAt, new Date())));

    if (grant) {
      const expiresAt = grant.expiresAt.getTime();
      return { plan: grant.plan, unlocked: true, expiresAt, daysRemaining: getDaysLeft(expiresAt) };
    }
  }
  return { plan: 'free', unlocked: false, expiresAt: null, daysRemaining: 0 };
}

export async function activateUltra(): Promise<PlanActivation> {
  const token = `ems_pt_${randomBytes(24).toString('base64url')}`;
  const expiresAt = Date.now() + PLAN_COOKIE_MAX_AGE_MS;
  await drizzle().insert(planGrants).values({
    tokenHash: sha256Hex(token),
    plan: 'ultra',
    expiresAt: new Date(expiresAt),
  });
  return { token, plan: 'ultra', expiresAt, daysRemaining: PLAN_DURATION_DAYS };
}

export async function revokePlanGrant(req: Request): Promise<void> {
  const tokenHash = requestTokenHash(req);
  if (tokenHash) await drizzle().delete(planGrants).where(eq(planGrants.tokenHash, tokenHash));
}
