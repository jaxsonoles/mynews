import { useQuery } from "@tanstack/react-query"

import { DailyBriefCard } from "@/components/daily-brief"
import { Notice, StoryList, StoryListSkeleton } from "@/components/story-list"
import { TodaysIdea } from "@/components/todays-idea"
import { useMediaQuery } from "@/hooks/use-media-query"
import { api } from "@/lib/api"

export function Top() {
  const rail = useMediaQuery("(min-width: 80rem)")
  const top = useQuery({ queryKey: ["stories", "top"], queryFn: api.top, staleTime: 5 * 60_000 })
  if (top.isPending) return <StoryListSkeleton />
  if (top.isError) return <Notice>Could not load Top. {top.error.message}</Notice>
  const { stories } = top.data
  if (stories.length === 0) {
    return <Notice>Nothing ranked yet. Top fills in a minute or two after the first stories arrive.</Notice>
  }
  if (rail) {
    return (
      <div className="grid grid-cols-[minmax(0,1fr)_22rem] gap-10">
        <StoryList stories={stories} surface="top" lead />
        {/* Stays beside the feed as it scrolls, and scrolls by itself when the brief is open. */}
        <aside className="sticky top-11 max-h-[calc(100svh-2.75rem)] self-start overflow-y-auto pb-4">
          <DailyBriefCard />
          <TodaysIdea />
        </aside>
      </div>
    )
  }
  return (
    <>
      <DailyBriefCard />
      <StoryList stories={stories.slice(0, 2)} surface="top" />
      <TodaysIdea />
      <StoryList stories={stories.slice(2)} surface="top" from={2} />
    </>
  )
}
