import { useQuery } from "@tanstack/react-query"

import { DailyBriefCard } from "@/components/daily-brief"
import { Notice, StoryList, StoryListSkeleton } from "@/components/story-list"
import { TodaysIdea } from "@/components/todays-idea"
import { useMediaQuery } from "@/hooks/use-media-query"
import { api } from "@/lib/api"

/** A ruled heading between the parts of Top. */
function Section({ title, note }: { title: string; note: string }) {
  return (
    <header className="mt-6 border-b border-foreground pb-1 first:mt-2">
      <h2 className="kicker text-base font-bold">{title}</h2>
      <p className="text-sm text-muted-foreground">{note}</p>
    </header>
  )
}

const BIG_NOTE = "The most widely covered right now, whatever your interests."
const FOR_YOU_NOTE = "Ranked for you, with a few from outside your interests."

export function Top() {
  const rail = useMediaQuery("(min-width: 80rem)")
  const top = useQuery({ queryKey: ["stories", "top"], queryFn: api.top, staleTime: 5 * 60_000 })
  if (top.isPending) return <StoryListSkeleton />
  if (top.isError) return <Notice>Could not load Top. {top.error.message}</Notice>
  const { stories } = top.data
  const big = top.data.big ?? []
  if (stories.length === 0 && big.length === 0) {
    return <Notice>Nothing ranked yet. Top fills in a minute or two after the first stories arrive.</Notice>
  }
  const bigList = big.length > 0 && (
    <>
      <Section title="The big stories" note={BIG_NOTE} />
      <StoryList stories={big} surface="big" lead={rail} />
    </>
  )
  const forYou = stories.length > 0 && (
    <>
      {big.length > 0 && <Section title="For you" note={FOR_YOU_NOTE} />}
      <StoryList stories={stories} surface="top" lead={rail && big.length === 0} />
    </>
  )
  if (rail) {
    return (
      <div className="grid grid-cols-[minmax(0,1fr)_22rem] gap-10">
        <div>
          {bigList}
          {forYou}
        </div>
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
      {bigList}
      <TodaysIdea />
      {forYou}
    </>
  )
}
