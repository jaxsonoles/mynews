import { useQuery } from "@tanstack/react-query"

import { DailyBriefCard } from "@/components/daily-brief"
import { Notice, StoryList, StoryListSkeleton } from "@/components/story-list"
import { TodaysIdea } from "@/components/todays-idea"
import { api } from "@/lib/api"

export function Top() {
  const top = useQuery({ queryKey: ["stories", "top"], queryFn: api.top, staleTime: 5 * 60_000 })
  if (top.isPending) return <StoryListSkeleton />
  if (top.isError) return <Notice>Could not load Top. {top.error.message}</Notice>
  const { stories } = top.data
  if (stories.length === 0) {
    return <Notice>Nothing ranked yet. Top fills in a minute or two after the first stories arrive.</Notice>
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
