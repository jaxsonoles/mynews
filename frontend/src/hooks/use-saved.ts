import { type InfiniteData, useMutation, useQueryClient } from "@tanstack/react-query"

import { api, type RecentPage, type Story } from "@/lib/api"

type Cached = InfiniteData<RecentPage> | { stories: Story[] } | undefined

/** Toggle a story's saved flag, updating every list that shows it straight away. */
export function useSetSaved() {
  const client = useQueryClient()
  return useMutation({
    mutationFn: ({ id, saved }: { id: number; saved: boolean }) => api.setSaved(id, saved),
    onMutate: ({ id, saved }) => {
      const flip = (s: Story) => (s.id === id ? { ...s, saved } : s)
      client.setQueriesData<Cached>({ queryKey: ["stories"] }, (data) => {
        if (!data) return data
        if ("pages" in data) {
          return { ...data, pages: data.pages.map((p) => ({ ...p, stories: p.stories.map(flip) })) }
        }
        return { ...data, stories: data.stories.map(flip) }
      })
    },
    onSettled: () => client.invalidateQueries({ queryKey: ["stories", "saved"] }),
  })
}
