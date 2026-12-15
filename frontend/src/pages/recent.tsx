import { useInfiniteQuery, useQuery, useQueryClient } from "@tanstack/react-query"
import { ArrowUp } from "lucide-react"
import { useEffect, useRef, useState } from "react"

import { Notice, StoryList, StoryListSkeleton } from "@/components/story-list"
import { Button } from "@/components/ui/button"
import { Tabs, TabsList, TabsTrigger } from "@/components/ui/tabs"
import { useLatestId } from "@/hooks/use-latest-id"
import { api, type Lane } from "@/lib/api"
import { LANES } from "@/lib/format"

export function Recent() {
  const [lane, setLane] = useState<Lane | null>(null)
  const client = useQueryClient()
  const key = ["stories", "recent", lane]

  const feed = useInfiniteQuery({
    queryKey: key,
    queryFn: ({ pageParam }) => api.recent(lane, pageParam),
    initialPageParam: null as string | null,
    getNextPageParam: (last) => last.next_cursor,
  })

  // What the page shows is frozen at its first load; newer stories wait behind a button
  // so the list never jumps while it is being read.
  const shownUpTo = feed.data?.pages[0]?.latest_id
  const latest = useLatestId()
  const behind = shownUpTo != null && latest != null && latest > shownUpTo
  const waiting = useQuery({
    queryKey: ["recent-count", lane, shownUpTo, latest],
    queryFn: () => api.countAfter(shownUpTo!, lane),
    enabled: behind,
  })
  const newCount = behind ? (waiting.data?.count ?? 0) : 0

  const sentinel = useRef<HTMLDivElement>(null)
  const { hasNextPage, isFetchingNextPage, fetchNextPage } = feed
  useEffect(() => {
    const node = sentinel.current
    if (!node || !hasNextPage) return
    const observer = new IntersectionObserver(
      ([entry]) => entry.isIntersecting && !isFetchingNextPage && fetchNextPage(),
      { rootMargin: "600px" }
    )
    observer.observe(node)
    return () => observer.disconnect()
  }, [hasNextPage, isFetchingNextPage, fetchNextPage])

  const showNew = () => {
    client.resetQueries({ queryKey: key })
    window.scrollTo({ top: 0 })
  }

  const stories = feed.data?.pages.flatMap((p) => p.stories) ?? []

  return (
    <div>
      <Tabs
        value={lane ?? "all"}
        onValueChange={(v) => setLane(v === "all" ? null : (v as Lane))}
        className="-mx-4 overflow-x-auto px-4"
      >
        <TabsList variant="line">
          <TabsTrigger value="all">All</TabsTrigger>
          {LANES.map((l) => (
            <TabsTrigger key={l.id} value={l.id}>
              {l.label}
            </TabsTrigger>
          ))}
        </TabsList>
      </Tabs>

      {newCount > 0 && (
        <div className="sticky top-16 z-10 flex justify-center py-2">
          <Button size="sm" onClick={showNew} className="shadow-md">
            <ArrowUp />
            {newCount} new {newCount === 1 ? "story" : "stories"}
          </Button>
        </div>
      )}

      {feed.isPending ? (
        <StoryListSkeleton />
      ) : feed.isError ? (
        <Notice>Could not load stories. {String(feed.error.message)}</Notice>
      ) : stories.length === 0 ? (
        <Notice>Nothing here yet. Stories appear as sources are polled.</Notice>
      ) : (
        <StoryList stories={stories} surface="recent" />
      )}

      <div ref={sentinel} />
      {isFetchingNextPage && <StoryListSkeleton rows={2} />}
    </div>
  )
}
