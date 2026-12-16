import { type InfiniteData, type QueryKey, useMutation, useQuery, useQueryClient } from "@tanstack/react-query"

import { api, type RecentPage, type Story, type TopPage } from "@/lib/api"

type Cached = InfiniteData<RecentPage> | TopPage | { stories: Story[] } | undefined
type Change = (stories: Story[]) => Story[]

const KEY = ["stories"]

/**
 * One story on its own. It starts from a list already on the phone, so its links are
 * there at once and still there when the server cannot be reached.
 */
export function useStory(id: number) {
  const client = useQueryClient()
  return useQuery({
    queryKey: ["story", id],
    queryFn: () => api.story(id),
    initialData: () =>
      client
        .getQueriesData<Cached>({ queryKey: KEY })
        .flatMap(([, data]) =>
          !data
            ? []
            : "pages" in data
              ? data.pages.flatMap((p) => p.stories)
              : [...("big" in data ? (data.big ?? []) : []), ...data.stories]
        )
        .find((s) => s.id === id),
  })
}

let pending: ReturnType<typeof setTimeout> | undefined
/**
 * Fetch the first lists again so the copies the service worker keeps for offline use
 * include the change. What is on screen is left alone: it must not reorder mid-read.
 */
function refreshCopies() {
  clearTimeout(pending)
  pending = setTimeout(() => {
    api.top().catch(() => undefined)
    api.recent(null, null).catch(() => undefined)
  }, 2000)
}

/**
 * Apply a change to every cached list that may show a story, at once. Refetches in
 * flight are cancelled first so they cannot overwrite it, and the previous lists
 * come back if the request fails.
 */
function useStoryMutation<V>(run: (v: V) => Promise<unknown>, change: (v: V) => Change) {
  const client = useQueryClient()
  return useMutation({
    mutationFn: run,
    onMutate: async (v: V) => {
      await client.cancelQueries({ queryKey: KEY })
      const before = client.getQueriesData<Cached>({ queryKey: KEY })
      const apply = change(v)
      client.setQueriesData<Cached>({ queryKey: KEY }, (data) => {
        if (!data) return data
        if ("pages" in data) {
          return { ...data, pages: data.pages.map((p) => ({ ...p, stories: apply(p.stories) })) }
        }
        if ("big" in data && data.big) return { ...data, big: apply(data.big), stories: apply(data.stories) }
        return { ...data, stories: apply(data.stories) }
      })
      return { before }
    },
    onError: (_error, _v, context) => {
      for (const [key, data] of (context?.before ?? []) as [QueryKey, Cached][]) {
        client.setQueryData(key, data)
      }
    },
    onSettled: () => {
      refreshCopies()
      return client.invalidateQueries({ queryKey: [...KEY, "saved"] })
    },
  })
}

const patch =
  (id: number, fields: Partial<Story>): Change =>
  (stories) =>
    stories.map((s) => (s.id === id ? { ...s, ...fields } : s))

export const useSetSaved = () =>
  useStoryMutation(
    ({ id, saved }: { id: number; saved: boolean }) => api.setSaved(id, saved),
    ({ id, saved }) => patch(id, { saved })
  )

export const useVote = () =>
  useStoryMutation(
    ({ id, value }: { id: number; value: -1 | 0 | 1 }) => api.vote(id, value),
    ({ id, value }) => patch(id, { vote: value })
  )

export const useDismiss = () =>
  useStoryMutation(
    (id: number) => api.dismiss(id),
    (id) => (stories) => stories.filter((s) => s.id !== id)
  )
