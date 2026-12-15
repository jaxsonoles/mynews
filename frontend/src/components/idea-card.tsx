import { useMutation, useQueryClient } from "@tanstack/react-query"
import { ChevronDown, Download } from "lucide-react"
import { useState } from "react"

import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from "@/components/ui/collapsible"
import { Input } from "@/components/ui/input"
import { type Idea, ideasApi, type IdeaStatus } from "@/lib/api"

const CROWD: Record<string, { label: string; variant: "secondary" | "outline" | "destructive" }> = {
  open: { label: "Nothing like it found", variant: "secondary" },
  "suspicious-empty": { label: "Nothing found, weak why-now", variant: "outline" },
  "likely-exists": { label: "Probably exists already", variant: "outline" },
  emerging: { label: "A few early attempts", variant: "secondary" },
  contested: { label: "Contested", variant: "outline" },
  saturated: { label: "Saturated", variant: "destructive" },
  graveyard: { label: "Graveyard", variant: "destructive" },
}
const LENS: Record<string, string> = {
  collision: "Two stories collided",
  need: "From one person's need",
  two_steps: "Two steps from the news",
  transplant: "Borrowed mechanism",
  own: "Your idea",
}
const DIMENSION: Record<string, string> = {
  why_now: "Why now",
  severity: "Problem severity",
  impact: "Impact",
  neglectedness: "Neglectedness",
  fit: "Fit with you",
  tractability: "First slice in two weeks",
  distribution: "Way to first users",
}
const GATE: Record<string, string> = {
  legal: "Legal exposure",
  personal_data: "Personal data",
  harm: "Could cause harm",
  platform_dependency: "Depends on one platform",
  ops_burden: "Heavy to run",
  tarpit: "Tarpit",
}
const NEXT: Partial<Record<IdeaStatus, { to: IdeaStatus; label: string }>> = {
  spark: { to: "thesis", label: "Keep" },
  thesis: { to: "validating", label: "Start validating" },
  validating: { to: "started", label: "Started building" },
  parked: { to: "thesis", label: "Revive" },
}

export function IdeaCard({ idea }: { idea: Idea }) {
  const client = useQueryClient()
  const [killing, setKilling] = useState(false)
  const [reason, setReason] = useState("")
  const move = useMutation({
    mutationFn: ({ to, why }: { to: IdeaStatus; why?: string }) => ideasApi.setStatus(idea.id, to, why),
    onSuccess: () => {
      setKilling(false)
      client.invalidateQueries({ queryKey: ["ideas"] })
    },
  })
  const crowd = CROWD[idea.crowdedness]
  const next = NEXT[idea.status]
  const closed = idea.status === "killed" || idea.status === "started"

  return (
    <article className="flex flex-col gap-2 py-4">
      <div className="flex flex-wrap items-center gap-1.5 text-xs text-muted-foreground">
        {crowd ? (
          <Badge variant={crowd.variant}>{crowd.label}</Badge>
        ) : (
          <Badge variant="outline">
            {idea.searched ? "Searched, waiting for the reviewer" : "Not yet checked"}
          </Badge>
        )}
        {idea.lens && <Badge variant="outline">{LENS[idea.lens]}</Badge>}
        {idea.fit != null && <span className="tabular-nums">Fit {idea.fit.toFixed(1)} / 5</span>}
        {idea.gates.map((g) => (
          <Badge key={g} variant="outline">
            {GATE[g] ?? g}
          </Badge>
        ))}
      </div>

      <h2 className="text-base leading-snug font-medium text-balance">{idea.title}</h2>
      <p className="text-sm text-muted-foreground">{idea.pitch}</p>
      {idea.kill_reason && (
        <p className="text-sm">
          <span className="font-medium">{idea.status === "killed" ? "Killed. " : "Parked. "}</span>
          {idea.kill_reason}
        </p>
      )}

      <div className="text-sm" hidden={!idea.why_now && idea.stories.length === 0}>
        <span className="font-medium">Why now. </span>
        {idea.why_now}
        <ul className="mt-1 flex flex-col gap-0.5 text-xs text-muted-foreground">
          {idea.stories.map((s) => (
            <li key={s.id}>
              {s.url ? (
                <a href={s.url} target="_blank" rel="noreferrer" className="underline underline-offset-4">
                  {s.title}
                </a>
              ) : (
                s.title
              )}
            </li>
          ))}
        </ul>
      </div>

      <Collapsible>
        <div className="-ml-2 flex flex-wrap items-center gap-0.5">
          {next && (
            <Button
              variant="ghost"
              size="sm"
              disabled={move.isPending}
              onClick={() => move.mutate({ to: next.to })}
            >
              {next.label}
            </Button>
          )}
          {!closed && idea.status !== "parked" && (
            <Button variant="ghost" size="sm" disabled={move.isPending} onClick={() => move.mutate({ to: "parked" })}>
              Park
            </Button>
          )}
          {!closed && (
            <Button variant="ghost" size="sm" onClick={() => setKilling((k) => !k)}>
              Kill
            </Button>
          )}
          <Button variant="ghost" size="sm" asChild>
            <a href={`/api/ideas/${idea.id}/brief.md`} download>
              <Download />
              Brief
            </a>
          </Button>
          <CollapsibleTrigger asChild>
            <Button variant="ghost" size="sm" className="group">
              Details
              <ChevronDown className="transition-transform group-data-[state=open]:rotate-180" />
            </Button>
          </CollapsibleTrigger>
        </div>

        {killing && (
          <form
            className="mt-2 flex gap-2"
            onSubmit={(e) => {
              e.preventDefault()
              if (reason.trim()) move.mutate({ to: "killed", why: reason.trim() })
            }}
          >
            <Input
              autoFocus
              value={reason}
              onChange={(e) => setReason(e.target.value)}
              placeholder="Why? Future ideas avoid this."
              aria-label="Reason for killing this idea"
              maxLength={300}
            />
            <Button type="submit" variant="outline" size="sm" disabled={!reason.trim() || move.isPending}>
              Kill it
            </Button>
          </form>
        )}
        {move.isError && <p className="mt-1 text-xs text-destructive">{move.error.message}</p>}

        <CollapsibleContent>
          <div className="mt-2 flex flex-col gap-4 border-l pl-3 text-sm">
            <Field label="From the news to this need" text={idea.chain} />
            <Field label="Problem" text={idea.problem} />
            <Field label="Who it is for" text={idea.who} />
            <Field label="What to build" text={idea.build} />
            <Field label="First slice" text={idea.first_slice} />
            <Field label="What is non-obvious" text={idea.twist} />

            {idea.judged ? (
              <>
                <section className="flex flex-col gap-2">
                  <h3 className="text-xs font-medium text-muted-foreground">Does it already exist?</h3>
                  <p className="text-muted-foreground">
                    This is what the searches below and the reviewer's own web search found. It is not
                    proof that nothing else exists.
                  </p>
                  {idea.neighbours.length === 0 && <p>Nothing similar was found.</p>}
                  <ul className="flex flex-col gap-1.5">
                    {idea.neighbours.map((n, i) => (
                      <li key={i} className="flex flex-wrap items-baseline gap-x-2">
                        <Badge variant={n.kind === "direct" ? "secondary" : "outline"}>{n.kind}</Badge>
                        {n.url ? (
                          <a href={n.url} target="_blank" rel="noreferrer" className="underline underline-offset-4">
                            {n.title}
                          </a>
                        ) : (
                          <span>{n.title} (named by the reviewer, no link)</span>
                        )}
                        <span className="text-xs text-muted-foreground">
                          {n.source}
                          {n.meta ? `: ${n.meta}` : ""}
                        </span>
                      </li>
                    ))}
                  </ul>
                  <Collapsible>
                    <CollapsibleTrigger asChild>
                      <Button variant="ghost" size="sm" className="group -ml-2">
                        {idea.searches.run} index searches
                        {idea.searches.failed > 0 ? `, ${idea.searches.failed} failed` : ""}
                        <ChevronDown className="transition-transform group-data-[state=open]:rotate-180" />
                      </Button>
                    </CollapsibleTrigger>
                    <CollapsibleContent>
                      <ul className="flex flex-col gap-0.5 text-xs text-muted-foreground">
                        {idea.searches.log.map((e, i) => (
                          <li key={i}>
                            {e.source}: “{e.query}” {e.ok ? `→ ${e.hits} results` : "→ failed"}
                          </li>
                        ))}
                      </ul>
                    </CollapsibleContent>
                  </Collapsible>
                </section>

                <section className="flex flex-col gap-2">
                  <h3 className="text-xs font-medium text-muted-foreground">Assessment</h3>
                  <dl className="flex flex-col gap-2">
                    {Object.entries(DIMENSION).map(([key, label]) => {
                      const s = idea.scores[key]
                      if (!s) return null
                      return (
                        <div key={key} className="flex gap-3">
                          <dt className="w-8 shrink-0 font-medium tabular-nums">{s.score}/5</dt>
                          <dd>
                            {label}.{" "}
                            <span className="text-muted-foreground">
                              {s.evidence === "unknown" ? "No evidence yet: find out before trusting this." : s.evidence}
                            </span>
                          </dd>
                        </div>
                      )
                    })}
                  </dl>
                </section>
                <Field label="Strongest objection" text={idea.objection} />
                <Field label="Cheapest real-world test" text={idea.cheapest_test} />
              </>
            ) : (
              <p className="text-muted-foreground">
                {(idea.objection &&
                  idea.objection + (idea.lens === "own" ? " Enter it again under the same name to retry." : "")) ||
                  (idea.searched
                    ? `${idea.searches.run} index searches found ${idea.searches.results} results to go through. The reviewer, which also searches the web, runs a few times a day: on a busy day that can mean tomorrow.`
                    : "Not yet searched for existing versions or scored. The search starts within a minute or two.")}
              </p>
            )}
          </div>
        </CollapsibleContent>
      </Collapsible>
    </article>
  )
}

function Field({ label, text }: { label: string; text: string }) {
  if (!text) return null
  return (
    <section className="flex flex-col gap-1">
      <h3 className="text-xs font-medium text-muted-foreground">{label}</h3>
      <p>{text}</p>
    </section>
  )
}
