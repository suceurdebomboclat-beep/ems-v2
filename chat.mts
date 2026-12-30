import type { Config } from '@netlify/functions';
import { handleChat } from '../../backend/chat.ts';
import { matchesUnlockCode } from '../../backend/plans.ts';
import { activateUltra, findPlanGrant } from '../../db/planGrants.ts';

export const config: Config = { path: '/api/chat' };

export default async function chat(req: Request): Promise<Response> {
  if (req.method !== 'POST') {
    return Response.json({ error: 'Méthode non autorisée.' }, {
      status: 405,
      headers: { Allow: 'POST' },
    });
  }

  let body: unknown;
  try {
    body = await req.json();
  } catch {
    return Response.json({ error: 'Corps JSON invalide.' }, { status: 400 });
  }

  try {
    return await handleChat(body, req.signal, {
      geminiKey: Netlify.env.get('GEMINI_API_KEY'),
      matchesUnlockCode: (input) => matchesUnlockCode(input, Netlify.env.get('PRO_UNLOCK_CODE')),
      getActivePlan: async () => (await findPlanGrant(req)).plan,
      issueUltra: activateUltra,
    });
  } catch {
    return Response.json({ error: 'Le service EMS est momentanément indisponible.' }, { status: 503 });
  }
}
