import { useMutation, useMutationState, useQuery, useQueryClient } from "@tanstack/react-query"
import { Check, ChevronDown, Undo2 } from "lucide-react"
import { type ReactNode, useState } from "react"

import { Kicker } from "@/components/kicker"
import { Notice, StoryListSkeleton } from "@/components/story-list"
import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from "@/components/ui/collapsible"
import { Input } from "@/components/ui/input"
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs"
import {
  type ConceptLevel,
  type LearnConcept,
  type LearnData,
  type LearnedConcept,
  learnApi,
  type StoryRef,
} from "@/lib/api"
import { SIGNAL_LABEL } from "@/lib/format"
import { filterShelf, markLearned, revert, unmarkLearned } from "@/lib/learned"

const LEARN_KEY = ["learn"]
const MOVE_KEY = ["learned"]

const LEVEL_LABEL: Record<Exclude<ConceptLevel, null>, string> = { 3: "Specialist", 2: "Tech", 1: "Everyday" }

const link = "underline decoration-border underline-offset-4 hover:decoration-foreground"

/** Move a concept to the shelf or back, at once; it moves back if the request fails. */
function useSetLearned() {
  const client = useQueryClient()
  return useMutation({
    mutationKey: MOVE_KEY,
    mutationFn: ({ name, learned }: { key: string; name: string; learned: boolean }) =>
      learnApi.setLearned(name, learned),
    onMutate: async ({ key, learned }) => {
      await client.cancelQueries({ queryKey: LEARN_KEY })
      const before = client.getQueryData<LearnData>(LEARN_KEY)
      if (before) {
        client.setQueryData<LearnData>(
          LEARN_KEY,
          learned ? markLearned(before, key, new Date().toISOString()) : unmarkLearned(before, key)
        )
      }
      return { before }
    },
    onError: (_error, { key }, context) => {
      const now = client.getQueryData<LearnData>(LEARN_KEY)
      if (context?.before && now) client.setQueryData(LEARN_KEY, revert(now, context.before, key))
    },
    // Fetched again once the last tap is answered: an earlier one's answer would bring back a
    // page without the later moves. This also refreshes the copy the service worker keeps.
    onSettled: () =>
      client.isMutating({ mutationKey: MOVE_KEY }) === 1
        ? client.invalidateQueries({ queryKey: LEARN_KEY })
        : undefined,
  })
}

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

/** Concepts whose move is still waiting for the server: their buttons wait too. */
function useMoving(): Set<string> {
  const keys = useMutationState({
    filters: { mutationKey: MOVE_KEY, status: "pending" },
    select: (m) => (m.state.variables as { key: string } | undefined)?.key ?? "",
  })
  return new Set(keys)
}

/** The explanation and the links: the same on a concept to learn and on the shelf. */
function ConceptBody({ c, kicker, action }: { c: LearnConcept | LearnedConcept; kicker: ReactNode[]; action: ReactNode }) {
  return (
    <>
      <Kicker parts={kicker} />
      <h2 className="text-lg leading-tight font-bold">{c.wiki?.title ?? c.name}</h2>
      {c.wiki && <p className="leading-normal">{c.wiki.extract}</p>}
      <div className="flex flex-wrap items-center gap-x-3.5 text-sm">
        {c.wiki && (
          <a href={c.wiki.url} target="_blank" rel="noreferrer" className={link}>
            Wikipedia
          </a>
        )}
        <a href={c.video_url} target="_blank" rel="noreferrer" className={link}>
          Explainer videos
        </a>
        {action}
      </div>
    </>
  )
}

function ConceptList({ concepts }: { concepts: LearnConcept[] }) {
  const setLearned = useSetLearned()
  const moving = useMoving()
  return (
    <ul className="broadsheet max-lg:flex max-lg:flex-col max-lg:divide-y">
      {concepts.map((c) => (
        <li key={c.key} className="flex flex-col gap-1.5 py-4 text-base">
          <ConceptBody
            c={c}
            kicker={[c.level && LEVEL_LABEL[c.level], `in ${c.count} ${c.count === 1 ? "story" : "stories"}`]}
            action={
              <Button
                variant="text"
                size="text"
                aria-label={`I know ${c.name}: move it to Learned`}
                disabled={moving.has(c.key)}
                onClick={() => setLearned.mutate({ key: c.key, name: c.name, learned: true })}
              >
                <Check /> Learned
              </Button>
            }
          />
          <Stories stories={c.stories} />
        </li>
      ))}
    </ul>
  )
}

function Concepts({ concepts, familiar }: { concepts: LearnConcept[]; familiar: LearnConcept[] }) {
  if (concepts.length === 0 && familiar.length === 0) {
    return <Notice>No concepts yet. They are collected as the model reads the day's stories.</Notice>
  }
  return (
    <>
      {concepts.length === 0 ? (
        <Notice>Nothing new to learn from this week's news. The familiar terms are below.</Notice>
      ) : (
        <ConceptList concepts={concepts} />
      )}
      {familiar.length > 0 && (
        <Collapsible className="border-t py-2">
          <CollapsibleTrigger asChild>
            <Button variant="text" size="text" className="group">
              Familiar terms ({familiar.length})
              <ChevronDown className="transition-transform group-data-[state=open]:rotate-180" />
            </Button>
          </CollapsibleTrigger>
          <CollapsibleContent>
            <ConceptList concepts={familiar} />
          </CollapsibleContent>
        </Collapsible>
      )}
    </>
  )
}

function Learned({ learned }: { learned: LearnedConcept[] }) {
  const setLearned = useSetLearned()
  const moving = useMoving()
  const [filter, setFilter] = useState("")
  if (learned.length === 0) {
    return (
      <Notice>
        Nothing here yet. Mark a concept as learned and it moves here, out of your way, for when you
        want to look it up again.
      </Notice>
    )
  }
  const shown = filterShelf(learned, filter)
  return (
    <div>
      {learned.length > 6 && (
        <div className="pt-4">
          <Input
            type="search"
            value={filter}
            onChange={(e) => setFilter(e.target.value)}
            placeholder={`Find among ${learned.length} learned`}
            aria-label="Find a learned concept"
          />
        </div>
      )}
      {shown.length === 0 ? (
        <Notice>Nothing you have learned matches “{filter.trim()}”.</Notice>
      ) : (
        <ul className="broadsheet max-lg:flex max-lg:flex-col max-lg:divide-y">
          {shown.map((c) => (
            <li key={c.key} className="flex flex-col gap-1.5 py-4 text-base">
              <ConceptBody
                c={c}
                kicker={[
                  c.level && LEVEL_LABEL[c.level],
                  `learned ${new Date(c.learned_at).toLocaleDateString(undefined, { day: "numeric", month: "short" })}`,
                ]}
                action={
                  <Button
                    variant="text"
                    size="text"
                    aria-label={`Put ${c.name} back to learn`}
                    disabled={moving.has(c.key)}
                    onClick={() => setLearned.mutate({ key: c.key, name: c.name, learned: false })}
                  >
                    <Undo2 /> Learn again
                  </Button>
                }
              />
            </li>
          ))}
        </ul>
      )}
    </div>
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
        <TabsTrigger className="flex-none" value="learned">
          Learned{q.data?.learned?.length ? ` (${q.data.learned.length})` : ""}
        </TabsTrigger>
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
            <Concepts concepts={q.data.concepts} familiar={q.data.familiar ?? []} />
          </TabsContent>
          <TabsContent value="learned">
            <Learned learned={q.data.learned ?? []} />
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
