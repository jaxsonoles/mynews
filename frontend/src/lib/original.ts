import type { Reading, Story } from "./api"

export type Original = { url: string; domain: string }

/**
 * Where to send someone who wants the publisher's own page. A story can have a link yet
 * nothing the reader can open (Google News wrappers, videos, a publisher that timed
 * out), so without a `source` this falls back to the outlet that was picked, then to the
 * story's most trusted one, which the API lists first.
 */
export function originalOf(
  story: Pick<Story, "items"> | undefined,
  source?: Reading["source"],
  picked?: string
): Original | null {
  const found = source ?? story?.items.find((i) => i.domain === picked) ?? story?.items[0]
  return found ? { url: found.url, domain: found.domain } : null
}
