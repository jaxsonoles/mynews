import { send } from "./http"

export type Lane = "ai" | "labs" | "analysis" | "papers" | "code" | "world" | "ideas"
export type Slot = "big" | "for-you" | "adjacent" | "outside" | "wildcard"

export type StoryItem = {
  source: string
  url: string
  domain: string
  title: string
  published_at: string
  extra: { points?: number | null; comments?: number | null; discussion?: string }
}

export type Concept = {
  name: string
  wiki: { title: string; extract: string; url: string } | null
  video_url: string
}

export type Story = {
  id: number
  title: string
  lane: Lane
  sort_ts: string
  published_at: string
  last_item_at: string
  n_items: number
  n_domains: number
  saved: boolean
  vote: -1 | 0 | 1
  summary: string
  summarised: boolean
  why: string
  signals: string[]
  significance: number | null
  concepts: Concept[]
  reliability: "established" | "specialist" | "community" | "unverified"
  relevance: number | null
  impact: number | null
  match: string | null
  slot: Slot | null
  video_url: string
  items: StoryItem[]
  /** Big stories only: how widely the event is covered, across every story about it. */
  thread?: Thread
}

export type Thread = {
  outlets: number
  n_stories: number
  stories: { id: number; title: string; last_item_at: string }[]
}

/** `big` is absent from copies saved before the big stories existed. */
export type TopPage = { big?: Story[]; stories: Story[] }

export type Block = { t: "p" | "h" | "li" | "q"; x: string }

export type Reading = {
  story: Story
  status: "ok" | "partial" | "empty" | "unavailable" | "error"
  title: string
  byline: string
  blocks: Block[]
  words: number
  source: { item_id: number; domain: string; url: string; published_at: string } | null
  outlets: { item_id: number; domain: string; title: string }[]
}

export type RecentPage = { stories: Story[]; next_cursor: string | null; latest_id: number }

export type SourceHealth = {
  id: string
  lane: Lane
  every_min: number
  enabled: number
  last_fetch_at: string | null
  last_ok_at: string | null
  last_status: string | null
  fail_count: number
  items_total: number
}

export type ProfileEntry = {
  id: number
  kind: string
  text: string
  weight: number
  origin: "user" | "seed" | "llm"
  status: "active" | "suggested"
  note: string
  ready: boolean
}

export type Status = {
  counts: { stories: number; triaged: number; queued: number; sources: number; failing: number }
  model: Record<string, { used: number; cap: number }>
  paused_until: string | null
  pause_reason: string
  learning: {
    labels: number
    positive: number
    negative: number
    active: boolean
    auc: number | null
  } | null
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await send(path, init)
  if (!res.ok) throw new Error(`${res.status} ${res.statusText}`)
  return res.status === 204 ? (undefined as T) : res.json()
}

function query(params: Record<string, string | number | null | undefined>) {
  const q = new URLSearchParams()
  for (const [k, v] of Object.entries(params)) if (v != null && v !== "") q.set(k, String(v))
  const s = q.toString()
  return s ? `?${s}` : ""
}

const json = (method: string, body: unknown): RequestInit => ({
  method,
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(body),
})

export const api = {
  top: () => request<TopPage>("/api/top"),
  recent: (lane: Lane | null, before: string | null) =>
    request<RecentPage>(`/api/recent${query({ lane, before, limit: 30 })}`),
  countAfter: (afterId: number, lane: Lane | null) =>
    request<{ count: number }>(`/api/recent/count${query({ after_id: afterId, lane })}`),
  saved: () => request<{ stories: Story[] }>("/api/saved"),
  search: (q: string) => request<{ stories: Story[] }>(`/api/search${query({ q })}`),
  sources: () => request<{ sources: SourceHealth[] }>("/api/sources"),
  status: () => request<Status>("/api/status"),
  setSaved: (id: number, saved: boolean) =>
    request<{ saved: boolean }>(`/api/stories/${id}/saved`, { method: saved ? "PUT" : "DELETE" }),
  vote: (id: number, value: -1 | 0 | 1) =>
    request<{ vote: number }>(`/api/stories/${id}/vote`, json("PUT", { value })),
  dismiss: (id: number) =>
    request<{ dismissed: boolean }>(`/api/stories/${id}/dismissed`, { method: "PUT" }),
  profile: () => request<{ entries: ProfileEntry[]; kinds: string[] }>("/api/profile"),
  addProfile: (kind: string, text: string) =>
    request<{ id: number }>("/api/profile", json("POST", { kind, text })),
  patchProfile: (id: number, patch: { text?: string; weight?: number; status?: string }) =>
    request<{ ok: boolean }>(`/api/profile/${id}`, json("PATCH", patch)),
  story: (id: number) => request<Story>(`/api/stories/${id}`),
  read: (id: number, item: number | null) =>
    request<Reading>(`/api/stories/${id}/read${query({ item })}`),
  event: (
    kind: "open" | "video" | "read",
    storyId: number,
    surface: string,
    position: number,
    seconds?: number
  ) =>
    request<void>("/api/events", {
      ...json("POST", { kind, story_id: storyId, surface, position, seconds }),
      keepalive: true,
    }).catch(() => undefined),
}

export type IdeaStatus = "spark" | "thesis" | "validating" | "started" | "parked" | "killed"

export type Idea = {
  id: number
  title: string
  pitch: string
  problem: string
  who: string
  why_now: string
  build: string
  first_slice: string
  twist: string
  chain: string
  lens: "collision" | "need" | "two_steps" | "transplant" | "own" | ""
  obviousness: number
  status: IdeaStatus
  kill_reason: string
  created_at: string
  surfaced_on: string | null
  searched: boolean
  judged: boolean
  crowdedness: string
  neighbours: { kind: string; source: string; title: string; url: string; meta: string }[]
  scores: Record<string, { score: number; evidence: string }>
  gates: string[]
  objection: string
  cheapest_test: string
  fit: number | null
  searches: {
    run: number
    failed: number
    sources: string[]
    results: number
    log: { source: string; query: string | null; ok: boolean; hits: number }[]
  }
  stories: { id: number; title: string; url: string | null }[]
}

/** A refusal from the server carries its reason; show that, not a status code. */
async function refusable(res: Response) {
  if (res.ok) return
  const body = await res.json().catch(() => null)
  throw new Error(typeof body?.detail === "string" ? body.detail : `${res.status} ${res.statusText}`)
}

export const ideasApi = {
  list: () =>
    request<{
      ideas: Idea[]
      last_run: {
        lens: string
        at: string
        drafts: number
        proposed: number
        kept: number
        obvious: number
        duplicate: number
      } | null
      limits: { sparks_per_day: number; validating: number }
    }>("/api/ideas"),
  setStatus: async (id: number, status: IdeaStatus, reason = "") => {
    await refusable(await send(`/api/ideas/${id}`, json("PATCH", { status, reason })))
  },
  add: async (idea: { title: string; what: string; who: string; problem: string }) => {
    await refusable(await send("/api/ideas", json("POST", idea)))
  },
  signals: () => request<{ stories: Story[] }>("/api/signals"),
}

export type StoryRef = { id: number; title: string }

export type DailyBrief = {
  day: string
  created_at: string
  headline: string
  themes: { title: string; what_happened: string; why_it_matters: string; stories: StoryRef[] }[]
  watch: string[]
}

/** 1 common, 2 known to anyone who follows tech, 3 specialist; null until rated. */
export type ConceptLevel = 1 | 2 | 3 | null

type ConceptCard = {
  key: string
  name: string
  level: ConceptLevel
  wiki: { title: string; extract: string; url: string } | null
  video_url: string
}

export type LearnConcept = ConceptCard & { count: number; stories: StoryRef[] }
export type LearnedConcept = ConceptCard & { learned_at: string }

export type LearnData = {
  concepts: LearnConcept[]
  /** Rated common or known to anyone in tech: folded away under the concepts to learn.
   * `familiar` and `learned` are absent from copies saved before the learned shelf existed. */
  familiar?: LearnConcept[]
  learned?: LearnedConcept[]
  trends: { days: string[]; signals: { signal: string; total: number; by_day: number[] }[] }
  problems: { id: number; problem: string; stories: (StoryRef & { similarity: number; strong: boolean })[] }[]
}

export const learnApi = {
  brief: () => request<{ brief: DailyBrief | null }>("/api/brief"),
  learn: () => request<LearnData>("/api/learn"),
  setLearned: (name: string, learned: boolean) =>
    request<{ learned: boolean }>("/api/concepts/learned", json("PUT", { name, learned })),
}

export type NotifyKind = "big" | "problem" | "idea" | "brief" | "system"

export type NotifyPrefs = {
  kinds: Record<NotifyKind, boolean>
  quiet_start: number
  quiet_end: number
  tz: string
}

export type NotifySettings = {
  /** Null when the server could not load its push key. */
  public_key: string | null
  prefs: NotifyPrefs
  kinds: NotifyKind[]
  devices: { device: string; created_at: string; last_ok_at: string | null; last_error: string; fail_count: number }[]
  recent: {
    id: number
    kind: NotifyKind
    title: string
    body: string
    url: string
    created_at: string
    status: "pending" | "sending" | "sent" | "dropped"
    sent_at: string | null
    delivered: number | null
  }[]
  last_push: { sent_at: string; test: number; delivered: number; failed: number; error: string } | null
  limits: { per_day: number; gap_minutes: number }
}

export const notifyApi = {
  settings: () => request<NotifySettings>("/api/notifications"),
  subscribe: async (subscription: PushSubscriptionJSON) => {
    await refusable(await send("/api/notifications/subscription", json("PUT", subscription)))
  },
  unsubscribe: (endpoint: string) =>
    request<{ subscribed: boolean }>("/api/notifications/subscription", json("DELETE", { endpoint })),
  setPrefs: (prefs: NotifyPrefs) => request<NotifyPrefs>("/api/notifications/prefs", json("PUT", prefs)),
  test: async () => {
    await refusable(await send("/api/notifications/test", { method: "POST" }))
  },
}
