import type { Config } from '@netlify/functions';
import {
  PLAN_DURATION_DAYS,
  PLAN_DURATION_MONTHS,
  matchesUnlockCode,
  planSessionCookie,
} from '../../backend/plans.ts';
import { activateUltra } from '../../db/planGrants.ts';

export const config: Config = {
  path: '/api/plan/redeem',
  method: 'POST',
  rateLimit: { windowSize: 60, windowLimit: 15, aggregateBy: ['ip', 'domain'] },
};

export default async function redeem(req: Request): Promise<Response> {
  const headers = { 'Cache-Control': 'no-store' };
  const origin = req.headers.get('origin');
  if (origin && origin !== new URL(req.url).origin) {
    return Response.json({ error: 'Origine non autorisée.' }, { status: 403, headers });
  }

  let body: { code?: unknown } | null;
  try {
    body = await req.json();
  } catch {
    return Response.json({ error: 'Corps JSON invalide.' }, { status: 400, headers });
  }

  if (typeof body?.code !== 'string' || !matchesUnlockCode(body.code, Netlify.env.get('PRO_UNLOCK_CODE'))) {
    return Response.json({ error: 'Code invalide. Vérifiez la saisie et réessayez.' }, { status: 403, headers });
  }

  try {
    const grant = await activateUltra();
    return Response.json({
      ok: true,
      ...grant,
      durationMonths: PLAN_DURATION_MONTHS,
      durationDays: PLAN_DURATION_DAYS,
    }, { headers: { ...headers, 'Set-Cookie': planSessionCookie(grant.token) } });
  } catch {
    return Response.json({ error: 'Le service EMS est momentanément indisponible.' }, { status: 503, headers });
  }
}
