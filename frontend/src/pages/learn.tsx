import { useQuery } from "@tanstack/react-query"

import { Notice, StoryListSkeleton } from "@/components/story-list"
import { Badge } from "@/components/ui/badge"
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs"
import { type LearnData, learnApi, type StoryRef } from "@/lib/api"
import { SIGNAL_LABEL } from "@/lib/format"

function Stories({ stories }: { stories: StoryRef[] }) {
  return (
    <ul className="mt-0.5 flex flex-col gap-1.5 text-sm leading-snug">
      {stories.map((s) => (
        <li key={s.id}>
          <a href={`#read/${s.id}`} className="underline decoration-border underline-offset-4 hover:decoration-foreground">
            {s.title}
          </a>
        </li>
      ))}
    </ul>
  )
}

function Concepts({ concepts }: { concepts: LearnData["concepts"] }) {
  if (concepts.length === 0) {
    return <Notice>No concepts yet. They are collected as the model reads the day's stories.</Notice>
  }
  return (
    <ul className="broadsheet max-lg:flex max-lg:flex-col max-lg:divide-y">
      {concepts.map((c) => (
        <li key={c.name} className="flex flex-col gap-1.5 py-4 text-base">
          <div className="flex items-baseline justify-between gap-3">
            <h2 className="text-lg leading-tight font-bold">{c.wiki?.title ?? c.name}</h2>
            <span className="shrink-0 text-sm text-muted-foreground">
              in {c.count} {c.count === 1 ? "story" : "stories"}
            </span>
          </div>
          {c.wiki && <p className="leading-normal">{c.wiki.extract}</p>}
          <div className="flex gap-3 text-sm">
            {c.wiki && (
              <a href={c.wiki.url} target="_blank" rel="noreferrer" className="underline decoration-border underline-offset-4 hover:decoration-foreground">
                Wikipedia
              </a>
            )}
            <a href={c.video_url} target="_blank" rel="noreferrer" className="underline decoration-border underline-offset-4 hover:decoration-foreground">
              Explainer videos
            </a>
          </div>
          <Stories stories={c.stories} />
        </li>
      ))}
    </ul>
  )
}

function Trends({ trends }: { trends: LearnData["trends"] }) {
  const live = trends.signals.filter((s) => s.total > 0)
  if (live.length === 0) return <Notice>No signals recorded this week yet.</Notice>
  const peak = Math.max(...live.flatMap((s) => s.by_day), 1)
  return (
    <div className="flex flex-col gap-4 py-4 text-base lg:grid lg:grid-cols-[repeat(auto-fill,minmax(28rem,1fr))] lg:gap-x-12 lg:gap-y-8">
      <p className="text-muted-foreground lg:col-span-full">
        Stories per day carrying each kind of change, over the last {trends.days.length} days. A kind
        that keeps turning up is where to look for something to build.
      </p>
      {live.map((s) => (
        <div key={s.signal} className="flex items-end gap-3">
          <div className="w-40 shrink-0">
            <div className="font-medium">{SIGNAL_LABEL[s.signal] ?? s.signal}</div>
            <div className="text-sm text-muted-foreground">{s.total} this week</div>
          </div>
          <div
            className="flex h-10 flex-1 items-end gap-1"
            role="img"
            aria-label={`${SIGNAL_LABEL[s.signal] ?? s.signal}: ${s.by_day.join(", ")} per day`}
          >
            {s.by_day.map((n, i) => (
              <div
                key={i}
                title={`${trends.days[i]}: ${n}`}
                className="flex-1 bg-kicker"
                style={{ height: `${Math.max(4, (100 * n) / peak)}%`, opacity: n === 0 ? 0.15 : 1 }}
              />
            ))}
          </div>
        </div>
      ))}
    </div>
  )
}

function Problems({ problems }: { problems: LearnData["problems"] }) {
  if (problems.length === 0) {
    return (
      <Notice>
        You have no open problems in your profile yet. Add a few under Profile, and the news that
        touches each one will be collected here.
      </Notice>
    )
  }
  return (
    <ul className="broadsheet max-lg:flex max-lg:flex-col max-lg:divide-y">
      {problems.map((p) => (
        <li key={p.id} className="flex flex-col gap-2 py-4 text-base">
          <h2 className="text-lg leading-tight font-bold">{p.problem}</h2>
          {p.stories.length === 0 ? (
            <p className="text-muted-foreground">Nothing in the last three days stands out for this.</p>
          ) : (
            <ul className="flex flex-col gap-1">
              {p.stories.map((s) => (
                <li key={s.id} className="flex items-baseline gap-2">
                  <a href={`#read/${s.id}`} className="underline decoration-border underline-offset-4 hover:decoration-foreground">
                    {s.title}
                  </a>
                  {s.strong && <Badge variant="secondary">strong match</Badge>}
                </li>
              ))}
            </ul>
          )}
        </li>
      ))}
    </ul>
  )
}

export function Learn() {
  const q = useQuery({ queryKey: ["learn"], queryFn: learnApi.learn, staleTime: 5 * 60_000 })
  return (
    <Tabs defaultValue="concepts">
      <TabsList variant="line">
        <TabsTrigger className="flex-none" value="concepts">Concepts</TabsTrigger>
        <TabsTrigger className="flex-none" value="trends">Trends</TabsTrigger>
        <TabsTrigger className="flex-none" value="problems">Your problems</TabsTrigger>
      </TabsList>
      {q.isPending ? (
        <StoryListSkeleton rows={4} />
      ) : q.isError ? (
        <Notice>Could not load this page.</Notice>
      ) : (
        <>
          <TabsContent value="concepts">
            <Concepts concepts={q.data.concepts} />
          </TabsContent>
          <TabsContent value="trends">
            <Trends trends={q.data.trends} />
          </TabsContent>
          <TabsContent value="problems">
            <Problems problems={q.data.problems} />
          </TabsContent>
        </>
      )}
    </Tabs>
  )
}
