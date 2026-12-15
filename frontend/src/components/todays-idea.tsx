import { useQuery } from "@tanstack/react-query"

import { CROWD, LENS } from "@/components/idea-card"
import { Kicker } from "@/components/kicker"
import { ideasApi } from "@/lib/api"

/** The newest surfaced idea, boxed into the feed like an editor's note. */
export function TodaysIdea() {
  const { data } = useQuery({ queryKey: ["ideas"], queryFn: ideasApi.list })
  const idea = data?.ideas
    .filter((i) => i.surfaced_on && i.lens !== "own" && i.status === "spark")
    .sort((a, b) => b.surfaced_on!.localeCompare(a.surfaced_on!) || (b.fit ?? 0) - (a.fit ?? 0))[0]
  if (!idea) return null
  const isToday = idea.surfaced_on === new Date().toISOString().slice(0, 10)
  return (
    <aside className="my-4 border border-foreground bg-card p-3.5">
      <Kicker
        className="text-foreground"
        parts={[
          isToday ? "Today's idea" : "Latest idea",
          idea.lens && LENS[idea.lens],
          idea.fit != null && `Fit ${idea.fit.toFixed(1)} of 5`,
        ]}
      />
      <h2 className="mt-0.5 text-[1.35rem] leading-[1.2] font-bold text-balance">
        <a href="#ideas" className="underline-offset-4 hover:underline">
          {idea.title}
        </a>
      </h2>
      <p className="mt-1.5 text-base leading-normal">{idea.pitch}</p>
      {CROWD[idea.crowdedness] && (
        <p className="mt-1.5 text-[0.95rem] italic">
          {CROWD[idea.crowdedness].label}. Based on {idea.searches.run} index searches and a web search,
          which can miss things.
        </p>
      )}
    </aside>
  )
}
