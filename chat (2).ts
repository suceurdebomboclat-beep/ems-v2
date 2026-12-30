import {
  analyzePromptIntent,
  extractCryptoIds,
  extractCurrencyQuery,
  extractWeatherCity,
} from '../src/utils/aiRouter.ts';
import {
  computeVerifiedHints,
  detectSlashCommand,
  detectUserLanguage,
  rankRelevantMemories,
} from '../src/utils/aiBoost.ts';
import {
  FAST_MODEL,
  MAX_MEMORY_FACTS,
  MAX_MEMORY_FACTS_STANDARD,
  MAX_SOURCES,
  buildInteractionInput,
  buildSystemInstruction,
  extractUserUrls,
  fetchLiveCrypto,
  fetchLiveCurrency,
  fetchLiveWeather,
  fetchLiveWebContext,
  formatFriendlyError,
  getGeminiClient,
  isAuthOrQuotaError,
  runStreamAttempt,
  validateAndParseChatBody,
  type GroundingTool,
  type LiveToolTag,
  type SourceEntry,
  type ThinkingLevel,
} from './gemini.ts';
import { hasTierAccess, planSessionCookie, type PlanActivation, type PlanTier } from './plans.ts';
import { eventStream } from './eventStream.ts';

interface ChatServices {
  geminiKey: string | undefined;
  matchesUnlockCode: (input: string) => boolean;
  getActivePlan: () => PlanTier | Promise<PlanTier>;
  issueUltra: () => PlanActivation | Promise<PlanActivation>;
}

export async function handleChat(body: unknown, requestSignal: AbortSignal, services: ChatServices): Promise<Response> {
  const startedAt = Date.now();
  const parsed = validateAndParseChatBody(body);
  if (!parsed.ok) {
    return Response.json({ error: parsed.error }, { status: 400 });
  }

  const {
    messages,
    style,
    speedMode,
    persona,
    responseFormat,
    thinkingLevel,
    modelTier,
    webSearchMode,
    customInstruction,
    memoryFacts,
    creativeBoost,
    emotion,
    enabledPlugins,
    customPluginInstructions,
  } = parsed.data;
  const lastMessage = messages[messages.length - 1];
  const lastUserText = lastMessage?.content ?? '';

  if (!lastMessage?.attachments?.length && services.matchesUnlockCode(lastUserText)) {
    const grant = await services.issueUltra();
    return eventStream(requestSignal, async (send) => {
      send({
        type: 'plan_unlocked',
        plan: grant.plan,
        expiresAt: grant.expiresAt,
        daysRemaining: grant.daysRemaining,
        token: grant.token,
      });
      send({
        type: 'start',
        intent: 'chat',
        phaseLabel: 'Activation…',
        modelTier: 'ultra',
      });
      send({
        type: 'delta',
        text:
          "**EMS Ultra activé pour 3 mois (90 jours) !**\n\n" +
          "Ton code a bien été validé et **enregistré de façon persistante** (tu le gardes même quand tu quittes et reviens). Tu as maintenant accès aux 3 niveaux séparés :\n\n" +
          "- **EMS Standard** — Gratuit, illimité et éclair\n" +
          "- **EMS Pro** *(4,99 € / 3 mois)* — code, maths, rédaction, lecture PDF/ePub, correcteur syntaxique\n" +
          "- **EMS Ultra** *(7,99 € / 3 mois)* — raisonnement expert double-vérifié, Multi-Agents, images natives et mémoire longue étendue (**100 faits**)\n\n" +
          "Tu peux basculer librement entre **Standard**, **Pro** et **Ultra** depuis le sélecteur de modèle en haut à gauche.",
      });
      send({
        type: 'done',
        ttftMs: Date.now() - startedAt,
        durationMs: Date.now() - startedAt,
        intent: 'chat',
        modelTier: 'ultra',
      });
    }, { 'Set-Cookie': planSessionCookie(grant.token) });
  }

  // Strict server-side tier authorization (Pro and Ultra are strictly separated)
  const activePlan = await services.getActivePlan();
  if (modelTier === 'ultra' && !hasTierAccess(activePlan, 'ultra')) {
    return Response.json({
      error: 'Ce modèle fait partie d’EMS Ultra (7,99 € / 3 mois). Active Ultra ou saisis ton code d’accès.',
      requiresTier: 'ultra',
      requiresPro: true,
    }, { status: 403 });
  }
  if (modelTier === 'pro' && !hasTierAccess(activePlan, 'pro')) {
    return Response.json({
      error: 'Ce modèle fait partie d’EMS Pro (4,99 € / 3 mois). Active Pro ou saisis ton code d’accès.',
      requiresTier: 'pro',
      requiresPro: true,
    }, { status: 403 });
  }

  const ai = getGeminiClient(services.geminiKey);
  if (!ai) {
    return Response.json({ error: 'La clé Gemini du serveur est manquante.' }, { status: 503 });
  }


  const slashDetected = detectSlashCommand(lastUserText);
  const effectiveUserText = slashDetected ? slashDetected.body : lastUserText;
  const detectedLang = detectUserLanguage(effectiveUserText);
  const verifiedHints = computeVerifiedHints(effectiveUserText);
  const verifiedHintsText =
    verifiedHints.length > 0
      ? `Calculs/conversions pré-vérifiés exacts (utilise ces chiffres sans erreur) : ${verifiedHints.map((h) => `${h.label} = ${h.value}`).join(' ; ')}.`
      : '';
  const memoryCap = activePlan === 'ultra' ? MAX_MEMORY_FACTS : MAX_MEMORY_FACTS_STANDARD;
  const rankedMemories = rankRelevantMemories(
    memoryFacts.slice(0, memoryCap),
    effectiveUserText,
    modelTier === 'ultra' ? 18 : 12
  );
  const extraDirectives = slashDetected ? [slashDetected.command.systemDirective] : [];

  const analysis = analyzePromptIntent(effectiveUserText, persona);
  // Speed parity guarantee: Standard, Pro, AND Ultra ALL run on FAST_MODEL for identical lightning latency!
  // Intelligence scales via sharper reasoning prompts, verified math grounding, semantic memory, and live sources.
  const activeModel = FAST_MODEL;
  const effectiveThinking: ThinkingLevel = thinkingLevel;
  const fallbackThinking: ThinkingLevel = 'minimal';
  const enabledSet = enabledPlugins ? new Set(enabledPlugins) : undefined;

  const weatherCity = (!enabledSet || enabledSet.has('weather')) ? extractWeatherCity(effectiveUserText) : null;
  const currencyQuery = (!enabledSet || enabledSet.has('finance')) ? extractCurrencyQuery(effectiveUserText) : null;
  const cryptoIds = (!enabledSet || enabledSet.has('crypto')) ? extractCryptoIds(effectiveUserText) : [];
  const hasFiles = Boolean(lastMessage?.files && lastMessage.files.length > 0);
  const useUrlContext = Boolean(analysis.hasUrl) && (!enabledSet || enabledSet.has('url_reader'));
  const wantsFinance = currencyQuery !== null || cryptoIds.length > 0;
  const wantsWeather = weatherCity !== null;
  const wantsWebSearch =
    !wantsWeather &&
    !wantsFinance &&
    (!enabledSet || enabledSet.has('web_news') || enabledSet.has('wikipedia') || enabledSet.has('duckduckgo')) &&
    (webSearchMode === 'on' || (webSearchMode === 'auto' && Boolean(analysis.webLikely)));

  const tools: GroundingTool[] = useUrlContext ? [{ type: 'url_context' }] : [];

  const liveTools: LiveToolTag[] = [];
  if (verifiedHints.length > 0) liveTools.push('calc');
  if (slashDetected?.command.id === 'quiz') liveTools.push('quiz');
  if (slashDetected?.command.id === 'plan') liveTools.push('plan');
  if (slashDetected?.command.id === 'critique') liveTools.push('debate');
  if (wantsWeather) liveTools.push('weather');
  if (wantsFinance) liveTools.push('finance');
  if (wantsWebSearch) liveTools.push('web');
  if (useUrlContext) liveTools.push('url');
  if (hasFiles) liveTools.push('file');
  if (creativeBoost) liveTools.push('creative');
  if (customPluginInstructions.length > 0) liveTools.push('plugin');

  const effectivePhaseLabel = slashDetected
    ? `Mode ${slashDetected.command.shortTag}…`
    : wantsWeather
      ? `Météo à ${weatherCity}…`
      : wantsFinance
        ? 'Cours en direct…'
        : wantsWebSearch
          ? analysis.hasUrl
            ? 'Recherche web & lecture du lien…'
            : 'Recherche sur le web…'
          : useUrlContext
            ? 'Lecture de la page web…'
            : hasFiles
              ? 'Analyse du fichier…'
              : analysis.phaseLabel;


  return eventStream(requestSignal, async (send, signal) => {
    send({
      type: 'start',
      intent: analysis.intent,
      phaseLabel: effectivePhaseLabel,
      modelTier,
      usedWebSearch: wantsWebSearch || wantsWeather || wantsFinance,
      usedUrlContext: useUrlContext,
      liveTools,
      verifiedHints,
    });

    // Fetch live context in parallel with a hard 1.45s cap so external APIs never delay TTFT
    const emptyLive = { contextBlock: '', sources: [] as SourceEntry[] };
    const fetchLiveWithCap = <T>(promise: Promise<T>, fallback: T): Promise<T> =>
      Promise.race([
        promise.catch(() => fallback),
        new Promise<T>((resolve) => setTimeout(() => resolve(fallback), 1450)),
      ]);

    const [weatherRes, fxRes, cryptoRes, webRes] =
      wantsWeather || currencyQuery || cryptoIds.length > 0 || wantsWebSearch
        ? await Promise.all([
            wantsWeather && weatherCity
              ? fetchLiveWithCap(fetchLiveWeather(weatherCity), emptyLive)
              : Promise.resolve(emptyLive),
            currencyQuery
              ? fetchLiveWithCap(fetchLiveCurrency(currencyQuery), emptyLive)
              : Promise.resolve(emptyLive),
            cryptoIds.length > 0
              ? fetchLiveWithCap(fetchLiveCrypto(cryptoIds), emptyLive)
              : Promise.resolve(emptyLive),
            wantsWebSearch
              ? fetchLiveWithCap(fetchLiveWebContext(effectiveUserText, enabledSet), emptyLive)
              : Promise.resolve(emptyLive),
          ])
        : [emptyLive, emptyLive, emptyLive, emptyLive];

    const contextBlocks = [
      weatherRes.contextBlock,
      fxRes.contextBlock,
      cryptoRes.contextBlock,
      webRes.contextBlock,
    ].filter(Boolean);
    const mergedContextBlock = contextBlocks.join('\n\n');

    const pastedSources = useUrlContext ? extractUserUrls(effectiveUserText) : [];
    const mergedSourcesMap = new Map<string, SourceEntry>();
    for (const s of [
      ...pastedSources,
      ...weatherRes.sources,
      ...fxRes.sources,
      ...cryptoRes.sources,
      ...webRes.sources,
    ]) {
      if (!mergedSourcesMap.has(s.url) && mergedSourcesMap.size < MAX_SOURCES) {
        mergedSourcesMap.set(s.url, s);
      }
    }
    const preloadedSources = Array.from(mergedSourcesMap.values());
    if (!signal.aborted && preloadedSources.length > 0) {
      send({ type: 'sources', sources: preloadedSources });
    }

    const actuallyUsedExternal = contextBlocks.length > 0;
    const baseSystemInstruction = buildSystemInstruction(
      style,
      speedMode,
      analysis.intent,
      responseFormat,
      modelTier,
      customInstruction,
      actuallyUsedExternal,
      useUrlContext,
      hasFiles,
      rankedMemories,
      creativeBoost,
      emotion,
      customPluginInstructions,
      extraDirectives,
      verifiedHintsText,
      detectedLang
    );
    const systemInstruction = mergedContextBlock
      ? `${baseSystemInstruction}\n\n${mergedContextBlock}`
      : baseSystemInstruction;
    const messagesForApi = slashDetected
      ? messages.map((m, idx) =>
          idx === messages.length - 1
            ? {
                ...m,
                content:
                  slashDetected.command.id === 'quiz'
                    ? `Génère un quiz interactif de 4 questions QCM au format \`\`\`ems-quiz ... \`\`\` sur : ${effectiveUserText}`
                    : `[${slashDetected.command.label}] ${effectiveUserText}`,
              }
            : m
        )
      : messages;
    const input = buildInteractionInput(messagesForApi);

    try {
      let result = await runStreamAttempt(
        ai,
        useUrlContext ? FAST_MODEL : activeModel,
        input,
        systemInstruction,
        useUrlContext ? 'minimal' : effectiveThinking,
        tools,
        send,
        () => signal.aborted,
        startedAt,
        signal
      );

      if (
        !signal.aborted &&
        !result.emitted &&
        (effectiveThinking !== fallbackThinking || tools.length > 0)
      ) {
        const cleanSys = buildSystemInstruction(
          style,
          speedMode,
          analysis.intent,
          responseFormat,
          modelTier,
          customInstruction,
          actuallyUsedExternal,
          false,
          hasFiles,
          rankedMemories,
          creativeBoost,
          emotion,
          customPluginInstructions,
          extraDirectives,
          verifiedHintsText,
          detectedLang
        );
        result = await runStreamAttempt(
          ai,
          FAST_MODEL,
          input,
          mergedContextBlock ? `${cleanSys}\n\n${mergedContextBlock}` : cleanSys,
          fallbackThinking,
          [],
          send,
          () => signal.aborted,
          startedAt,
          signal
        );
      }

      if (!signal.aborted) {
        if (!result.emitted) {
          send({
            type: 'error',
            error: "EMS n'a renvoyé aucun texte pour cette demande. Essayez de reformuler.",
          });
        } else {
          send({
            type: 'done',
            ttftMs: result.ttftMs,
            durationMs: Date.now() - startedAt,
            intent: analysis.intent,
            modelTier,
            usedWebSearch: actuallyUsedExternal || result.sourcesCount > 0 || preloadedSources.length > 0,
            liveTools,
          });
        }
      }
    } catch (err) {
      if (!signal.aborted) {
        if (
          (effectiveThinking !== fallbackThinking || tools.length > 0) &&
          !isAuthOrQuotaError(err)
        ) {
          try {
            const cleanSys = buildSystemInstruction(
              style,
              speedMode,
              analysis.intent,
              responseFormat,
              modelTier,
              customInstruction,
              actuallyUsedExternal,
              false,
              hasFiles,
              memoryFacts,
              creativeBoost,
              emotion,
              customPluginInstructions
            );
            const fallbackResult = await runStreamAttempt(
              ai,
              FAST_MODEL,
              input,
              mergedContextBlock ? `${cleanSys}\n\n${mergedContextBlock}` : cleanSys,
              fallbackThinking,
              [],
              send,
              () => signal.aborted,
              startedAt,
              signal
            );
            if (!signal.aborted && fallbackResult.emitted) {
              send({
                type: 'done',
                ttftMs: fallbackResult.ttftMs,
                durationMs: Date.now() - startedAt,
                intent: analysis.intent,
                modelTier,
                usedWebSearch: actuallyUsedExternal || preloadedSources.length > 0,
                liveTools,
              });
              return;
            }
          } catch (retryErr) {
            err = retryErr;
          }
        }
        const friendly = formatFriendlyError(err);
        send({ type: 'error', error: friendly.message });
      }
    }
  });
}
