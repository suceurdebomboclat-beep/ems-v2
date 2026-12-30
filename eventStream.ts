type SendEvent = (payload: Record<string, unknown>) => void;

export function eventStream(
  requestSignal: AbortSignal,
  writeEvents: (send: SendEvent, signal: AbortSignal) => Promise<void>,
  extraHeaders?: HeadersInit,
): Response {
  const encoder = new TextEncoder();
  const cancellation = new AbortController();
  const signal = AbortSignal.any([requestSignal, cancellation.signal]);
  const body = new ReadableStream<Uint8Array>({
    async start(controller) {
      const send: SendEvent = (payload) => {
        if (!signal.aborted) {
          controller.enqueue(encoder.encode(`data: ${JSON.stringify(payload)}\n\n`));
        }
      };

      try {
        if (!signal.aborted) await writeEvents(send, signal);
      } catch {
        send({ type: 'error', error: 'Une erreur est survenue lors de la réponse. Veuillez réessayer.' });
      } finally {
        if (!cancellation.signal.aborted) controller.close();
      }
    },
    cancel() {
      cancellation.abort();
    },
  });

  const headers = new Headers(extraHeaders);
  headers.set('Content-Type', 'text/event-stream; charset=utf-8');
  headers.set('Cache-Control', 'no-store, no-transform');
  headers.set('X-Content-Type-Options', 'nosniff');
  return new Response(body, { headers });
}
