import { useQuery } from "@tanstack/react-query"

import { IdeaCard } from "@/components/idea-card"
import { OwnIdeaForm } from "@/components/own-idea-form"
import { Notice, StoryList, StoryListSkeleton } from "@/components/story-list"
import { Separator } from "@/components/ui/separator"
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs"
import { type Idea, ideasApi } from "@/lib/api"
import { timeAgo } from "@/lib/format"

function Group({ title, hint, ideas }: { title: string; hint?: string; ideas: Idea[] }) {
  if (ideas.length === 0) return null
  return (
    <section className="pt-4 xl:mt-4 xl:grid xl:grid-cols-[14rem_minmax(0,1fr)] xl:gap-10 xl:border-t xl:border-foreground">
      <div>
        <h2 className="text-xl leading-tight font-bold">{title}</h2>
        {hint && <p className="text-sm text-muted-foreground xl:mt-1">{hint}</p>}
      </div>
      <div className="broadsheet max-xl:lg:mt-3 lg:grid-cols-[repeat(auto-fit,minmax(26rem,1fr))] xl:-mt-3.5">
        {ideas.map((idea, i) => (
          <div key={idea.id}>
            {i > 0 && <Separator className="lg:hidden" />}
            <IdeaCard idea={idea} />
          </div>
        ))}
      </div>
    </section>
  )
}

export function Ideas() {
  const ideas = useQuery({ queryKey: ["ideas"], queryFn: ideasApi.list, refetchInterval: 120_000 })
  const signals = useQuery({ queryKey: ["stories", "signals"], queryFn: ideasApi.signals })

  const all = ideas.data?.ideas ?? []
  const today = new Date().toISOString().slice(0, 10)
  const mine = all.filter((i) => i.status === "spark" && i.lens === "own")
  const sparks = all.filter((i) => i.status === "spark" && i.lens !== "own")
  const by = (status: Idea["status"]) => all.filter((i) => i.status === status)

  return (
    <Tabs defaultValue="sparks">
      <TabsList variant="line">
        <TabsTrigger className="flex-none" value="sparks">Sparks</TabsTrigger>
        <TabsTrigger className="flex-none" value="board">Board</TabsTrigger>
        <TabsTrigger className="flex-none" value="archive">Archive</TabsTrigger>
        <TabsTrigger className="flex-none" value="signals">Signals</TabsTrigger>
      </TabsList>

      <TabsContent value="sparks">
        <OwnIdeaForm />
        <Group title="Yours" hint="Checked the same way as the generated ones." ideas={mine} />
        {ideas.isPending ? (
          <StoryListSkeleton rows={3} />
        ) : ideas.isError ? (
          <Notice>Could not load ideas.</Notice>
        ) : sparks.length === 0 ? (
          <Notice>
            No sparks yet. Ideas are generated twice a day once enough stories carry a signal, then
            checked against what already exists.
          </Notice>
        ) : (
          <>
            <Group
              title="Today"
              hint={`At most ${ideas.data.limits.sparks_per_day} a day, chosen for fit and surprise.`}
              ideas={sparks.filter((i) => i.surfaced_on === today)}
            />
            <Group title="Earlier" ideas={sparks.filter((i) => i.surfaced_on && i.surfaced_on !== today)} />
            <Group
              title="Not shortlisted"
              hint="Generated but ranked lower, or still being checked."
              ideas={sparks.filter((i) => !i.surfaced_on)}
            />
          </>
        )}
        {ideas.data?.last_run && (
          <p className="pt-6 text-xs text-muted-foreground">
            Last generation ({timeAgo(ideas.data.last_run.at)}): {ideas.data.last_run.drafts} drafts,{" "}
            {ideas.data.last_run.proposed} proposed, {ideas.data.last_run.kept} kept.{" "}
            {ideas.data.last_run.obvious} dropped as essentially what a quick first pass
            suggested, {ideas.data.last_run.duplicate} as repeats.
          </p>
        )}
      </TabsContent>

      <TabsContent value="board">
        {by("thesis").length + by("validating").length + by("started").length === 0 ? (
          <Notice>Nothing kept yet. Keep a spark to start a thesis.</Notice>
        ) : (
          <>
            <Group
              title="Validating"
              hint={`Up to ${ideas.data?.limits.validating ?? 3} at once.`}
              ideas={by("validating")}
            />
            <Group title="Theses" ideas={by("thesis")} />
            <Group title="Started" ideas={by("started")} />
          </>
        )}
      </TabsContent>

      <TabsContent value="archive">
        {by("parked").length + by("killed").length === 0 ? (
          <Notice>Nothing parked or killed. Kill reasons are fed back so the same idea is not proposed again.</Notice>
        ) : (
          <>
            <Group title="Parked" ideas={by("parked")} />
            <Group title="Killed" ideas={by("killed")} />
          </>
        )}
      </TabsContent>

      <TabsContent value="signals">
        {signals.isPending ? (
          <StoryListSkeleton />
        ) : signals.isError ? (
          <Notice>Could not load signals.</Notice>
        ) : signals.data.stories.length === 0 ? (
          <Notice>No signals yet. They appear as the model reads the day's stories.</Notice>
        ) : (
          <StoryList stories={signals.data.stories} surface="signals" />
        )}
      </TabsContent>
    </Tabs>
  )
}
