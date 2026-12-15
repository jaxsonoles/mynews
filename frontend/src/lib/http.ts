import { Connection } from "./connection"

const PROBE_TIMEOUT_MS = 4_000
const SLOW_MS = 6_000
/** Above the server's own 45 s limit for fetching an article. */
const REQUEST_TIMEOUT_MS = 60_000

export const connection = new Connection({
  probe: async () =>
    (await fetch("/api/health", { cache: "no-store", signal: AbortSignal.timeout(PROBE_TIMEOUT_MS) })).ok,
  now: Date.now,
  later: (run, ms) => void setTimeout(run, ms),
})

/** `fetch`, reporting to `connection` what each request says about the server. */
export async function send(path: string, init?: RequestInit): Promise<Response> {
  // With the tailnet down a request can hang instead of failing, so slowness counts.
  const slow = setTimeout(() => connection.suspect(), SLOW_MS)
  try {
    const res = await fetch(path, { signal: AbortSignal.timeout(REQUEST_TIMEOUT_MS), ...init })
    const sent = Date.parse(res.headers.get("date") ?? "")
    // The proxy answers 502 by itself while the app behind it is down.
    if (res.status >= 502 && res.status <= 504) connection.suspect()
    else if (res.headers.has("x-saved-copy")) connection.savedCopy(Number.isNaN(sent) ? null : sent)
    else connection.answered()
    return res
  } catch {
    connection.suspect()
    throw new Error("The server can't be reached.")
  } finally {
    clearTimeout(slow)
  }
}
