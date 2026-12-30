import type { Config } from '@netlify/functions';
import {
  PLAN_DURATION_DAYS,
  PLAN_DURATION_MONTHS,
  PRO_PRICE_EUR,
  ULTRA_PRICE_EUR,
  clearPlanSessionCookie,
} from '../../backend/plans.ts';
import { findPlanGrant, revokePlanGrant } from '../../db/planGrants.ts';

export const config: Config = { path: ['/api/plan/status', '/api/plan/reset'] };

export default async function plan(req: Request): Promise<Response> {
  const url = new URL(req.url);
  const isStatus = url.pathname.replace(/\/$/, '') === '/api/plan/status';
  const allowedMethod = isStatus ? 'GET' : 'POST';
  const headers = { 'Cache-Control': 'no-store' };

  if (req.method !== allowedMethod) {
    return Response.json({ error: 'Méthode non autorisée.' }, {
      status: 405,
      headers: { ...headers, Allow: allowedMethod },
    });
  }

  const origin = req.headers.get('origin');
  if (!isStatus && origin && origin !== url.origin) {
    return Response.json({ error: 'Origine non autorisée.' }, { status: 403, headers });
  }

  try {
    if (isStatus) {
      return Response.json({
        ...await findPlanGrant(req),
        proPriceEur: PRO_PRICE_EUR,
        ultraPriceEur: ULTRA_PRICE_EUR,
        durationMonths: PLAN_DURATION_MONTHS,
        durationDays: PLAN_DURATION_DAYS,
        stripeConfigured: false,
      }, { headers });
    }

    await revokePlanGrant(req);
    return Response.json({ ok: true, plan: 'free', expiresAt: null, daysRemaining: 0 }, {
      headers: { ...headers, 'Set-Cookie': clearPlanSessionCookie() },
    });
  } catch {
    return Response.json({ error: 'Le service EMS est momentanément indisponible.' }, { status: 503, headers });
  }
}
