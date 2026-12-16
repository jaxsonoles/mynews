import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query"
import { Check, Plus, X } from "lucide-react"
import { useState } from "react"

import { Notice, StoryListSkeleton } from "@/components/story-list"
import { useTheme } from "@/components/theme-provider"
import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"
import { Progress } from "@/components/ui/progress"
import { Separator } from "@/components/ui/separator"
import { Slider } from "@/components/ui/slider"
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs"
import { api, type ProfileEntry } from "@/lib/api"
import { timeAgo } from "@/lib/format"
import { Notifications } from "@/pages/notifications"
import { Sources } from "@/pages/sources"

const SECTIONS: { kind: string; title: string; hint: string; weighted?: boolean }[] = [
  {
    kind: "interest",
    title: "Interests",
    hint: "Stories are ranked by how closely they match these lines. Slide a line down to see less of it.",
    weighted: true,
  },
  {
    kind: "problem",
    title: "Open problems",
    hint: "Questions you keep coming back to. News that touches one is pulled up, and ideas are generated against them.",
    weighted: true,
  },
  { kind: "mute", title: "Muted topics", hint: "Hidden unless a story is a very big deal." },
  { kind: "anti", title: "Less of this", hint: "Not hidden, but ranked lower." },
  { kind: "build", title: "What I build", hint: "Shapes the project ideas, not the news ranking." },
  { kind: "beneficiary", title: "Who it should help", hint: "Shapes the project ideas." },
  { kind: "skill", title: "Skills and tools", hint: "Used to judge whether an idea fits you." },
]

export function Profile() {
  return (
    <Tabs defaultValue="profile">
      <TabsList variant="line">
        <TabsTrigger className="flex-none" value="profile">Profile</TabsTrigger>
        <TabsTrigger className="flex-none" value="usage">Usage</TabsTrigger>
        <TabsTrigger className="flex-none" value="sources">Sources</TabsTrigger>
        <TabsTrigger className="flex-none" value="alerts">Alerts</TabsTrigger>
      </TabsList>
      <TabsContent value="profile">
        <Lines />
      </TabsContent>
      <TabsContent value="usage">
        <Usage />
      </TabsContent>
      <TabsContent value="sources">
        <Sources />
      </TabsContent>
      <TabsContent value="alerts">
        <Notifications />
      </TabsContent>
    </Tabs>
  )
}

function Lines() {
  const client = useQueryClient()
  const profile = useQuery({ queryKey: ["profile"], queryFn: api.profile })
  const refresh = () => client.invalidateQueries({ queryKey: ["profile"] })
  const patch = useMutation({
    mutationFn: ({ id, ...body }: { id: number; weight?: number; status?: string }) =>
      api.patchProfile(id, body),
    onSettled: refresh,
  })

  if (profile.isPending) return <StoryListSkeleton rows={4} />
  if (profile.isError) return <Notice>Could not load the profile.</Notice>
  const entries = profile.data.entries
  const suggested = entries.filter((e) => e.status === "suggested")

  return (
    <div className="flex flex-col gap-8 py-4 lg:block lg:columns-[26rem] lg:gap-12 lg:*:mb-10 lg:*:break-inside-avoid">
      {suggested.length > 0 && (
        <section className="flex flex-col gap-2">
          <h2 className="text-xl leading-tight font-bold">Suggested by the model</h2>
          <p className="text-sm text-muted-foreground">
            Nothing here affects ranking until you accept it.
          </p>
          <ul className="flex flex-col">
            {suggested.map((e) => (
              <li key={e.id} className="flex items-center gap-2 py-1.5 text-sm">
                <Badge variant="outline">{e.kind}</Badge>
                <div className="min-w-0 flex-1">
                  <div>{e.text}</div>
                  {e.note && <div className="text-xs text-muted-foreground">{e.note}</div>}
                </div>
                <Button
                  variant="ghost"
                  size="icon-sm"
                  aria-label={`Accept: ${e.text}`}
                  onClick={() => patch.mutate({ id: e.id, status: "active" })}
                >
                  <Check />
                </Button>
                <Button
                  variant="ghost"
                  size="icon-sm"
                  aria-label={`Dismiss: ${e.text}`}
                  onClick={() => patch.mutate({ id: e.id, status: "dismissed" })}
                >
                  <X />
                </Button>
              </li>
            ))}
          </ul>
        </section>
      )}

      <Appearance />
      {SECTIONS.map((section) => (
        <section key={section.kind} className="flex flex-col gap-2">
          <h2 className="text-xl leading-tight font-bold">{section.title}</h2>
          <p className="text-sm text-muted-foreground">{section.hint}</p>
          <ul className="flex flex-col">
            {entries
              .filter((e) => e.kind === section.kind && e.status === "active")
              .map((e) => (
                <Line
                  key={e.id}
                  entry={e}
                  weighted={section.weighted}
                  onWeight={(weight) => patch.mutate({ id: e.id, weight })}
                  onRemove={() => patch.mutate({ id: e.id, status: "dismissed" })}
                />
              ))}
          </ul>
          <AddLine kind={section.kind} title={section.title} onAdded={refresh} />
        </section>
      ))}
    </div>
  )
}

const THEMES = [
  { id: "light", label: "Paper" },
  { id: "dark", label: "Night" },
  { id: "system", label: "Match device" },
] as const

function Appearance() {
  const { theme, setTheme } = useTheme()
  return (
    <section className="flex flex-col gap-2">
      <h2 className="text-xl leading-tight font-bold">Appearance</h2>
      <div className="flex gap-2">
        {THEMES.map(({ id, label }) => (
          <Button
            key={id}
            size="sm"
            variant={theme === id ? "default" : "outline"}
            aria-pressed={theme === id}
            onClick={() => setTheme(id)}
          >
            {label}
          </Button>
        ))}
      </div>
    </section>
  )
}

function Line(props: {
  entry: ProfileEntry
  weighted?: boolean
  onWeight: (weight: number) => void
  onRemove: () => void
}) {
  const { entry } = props
  const [weight, setWeight] = useState(entry.weight)
  return (
    <li className="flex items-center gap-3 py-1.5 text-sm">
      <span className="min-w-0 flex-1">{entry.text}</span>
      {props.weighted && (
        <Slider
          className="w-24 shrink-0"
          min={0}
          max={2}
          step={0.25}
          value={[weight]}
          aria-label={`Weight of: ${entry.text}`}
          onValueChange={([v]) => setWeight(v)}
          onValueCommit={([v]) => props.onWeight(v)}
        />
      )}
      <Button variant="ghost" size="icon-sm" aria-label={`Remove: ${entry.text}`} onClick={props.onRemove}>
        <X />
      </Button>
    </li>
  )
}

function AddLine({ kind, title, onAdded }: { kind: string; title: string; onAdded: () => void }) {
  const [text, setText] = useState("")
  const add = useMutation({
    mutationFn: () => api.addProfile(kind, text.trim()),
    onSuccess: () => {
      setText("")
      onAdded()
    },
  })
  return (
    <form
      className="flex gap-2"
      onSubmit={(e) => {
        e.preventDefault()
        if (text.trim()) add.mutate()
      }}
    >
      <Input
        value={text}
        onChange={(e) => setText(e.target.value)}
        placeholder="Add a line"
        aria-label={`Add to ${title}`}
        maxLength={300}
      />
      <Button type="submit" variant="outline" size="icon" aria-label={`Add to ${title}`} disabled={add.isPending}>
        <Plus />
      </Button>
      {add.isError && <span className="self-center text-xs text-destructive">Already there</span>}
    </form>
  )
}

function Usage() {
  const status = useQuery({ queryKey: ["status"], queryFn: api.status, refetchInterval: 30_000 })
  if (status.isPending) return <StoryListSkeleton rows={3} />
  if (status.isError) return <Notice>Could not load status.</Notice>
  const s = status.data
  const learning = s.learning

  return (
    <div className="flex flex-col gap-6 py-4 text-sm lg:grid lg:grid-cols-2 lg:gap-x-12">
      <section className="flex flex-col gap-3">
        <h2 className="text-xl leading-tight font-bold">Model calls today</h2>
        <p className="text-muted-foreground">
          These share your own Claude limits, so each model has a hard daily cap.
        </p>
        {Object.entries(s.model).map(([model, m]) => (
          <div key={model} className="flex items-center gap-3">
            <span className="w-16 shrink-0 capitalize">{model}</span>
            <Progress value={(100 * m.used) / Math.max(m.cap, 1)} aria-label={`${model} calls used`} />
            <span className="w-16 shrink-0 text-right tabular-nums text-muted-foreground">
              {m.used} / {m.cap}
            </span>
          </div>
        ))}
        {s.paused_until && (
          <p>
            <Badge variant="destructive">Paused</Badge> until {timeAgo(s.paused_until)}: {s.pause_reason}
          </p>
        )}
        <p className="text-muted-foreground">
          {s.counts.queued} jobs waiting. {s.counts.triaged} of {s.counts.stories} stories read by the model.
        </p>
      </section>
      <Separator className="lg:hidden" />
      <section className="flex flex-col gap-2">
        <h2 className="text-xl leading-tight font-bold">Learning from your feedback</h2>
        {learning ? (
          <p className="text-muted-foreground">
            {learning.labels} stories with feedback ({learning.positive} liked, {learning.negative} not).{" "}
            {learning.active
              ? `The personal model is on${learning.auc != null ? `; on your newest feedback it ranked liked above not-liked ${Math.round(learning.auc * 100)}% of the time` : ""}.`
              : "The personal model switches on at 20, with at least 5 of each. Until then ranking uses your profile lines only."}
          </p>
        ) : (
          <p className="text-muted-foreground">No ranking pass has run yet.</p>
        )}
      </section>
      <Separator className="lg:hidden" />
      <p className="text-muted-foreground lg:col-span-full">
        {s.counts.sources} sources polled, {s.counts.failing} failing.
      </p>
    </div>
  )
}
