export type Lane = "ai" | "labs" | "analysis" | "papers" | "code" | "world" | "ideas"

export type StoryItem = {
  source: string
  url: string
  domain: string
  title: string
  published_at: string
  extra: { points?: number | null; comments?: number | null; discussion?: string }
}

export type Story = {
  id: number
  title: string
  lane: Lane
  sort_ts: string
  last_item_at: string
  n_items: number
  n_domains: number
  saved: boolean
  summary: string
  video_url: string
  items: StoryItem[]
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

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(path, init)
  if (!res.ok) throw new Error(`${res.status} ${res.statusText}`)
  return res.status === 204 ? (undefined as T) : res.json()
}

function query(params: Record<string, string | number | null | undefined>) {
  const q = new URLSearchParams()
  for (const [k, v] of Object.entries(params)) if (v != null && v !== "") q.set(k, String(v))
  const s = q.toString()
  return s ? `?${s}` : ""
}

export const api = {
  recent: (lane: Lane | null, before: string | null) =>
    request<RecentPage>(`/api/recent${query({ lane, before, limit: 30 })}`),
  countAfter: (afterId: number, lane: Lane | null) =>
    request<{ count: number }>(`/api/recent/count${query({ after_id: afterId, lane })}`),
  saved: () => request<{ stories: Story[] }>("/api/saved"),
  search: (q: string) => request<{ stories: Story[] }>(`/api/search${query({ q })}`),
  sources: () => request<{ sources: SourceHealth[] }>("/api/sources"),
  setSaved: (id: number, saved: boolean) =>
    request<{ saved: boolean }>(`/api/stories/${id}/saved`, { method: saved ? "PUT" : "DELETE" }),
  event: (kind: "open" | "video", storyId: number, surface: string, position: number) =>
    request<void>("/api/events", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ kind, story_id: storyId, surface, position }),
      keepalive: true,
    }).catch(() => undefined),
}
