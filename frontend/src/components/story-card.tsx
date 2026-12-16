import { ChevronDown, ExternalLink } from "lucide-react"

import { Kicker } from "@/components/kicker"
import { Button } from "@/components/ui/button"
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from "@/components/ui/collapsible"
import { Progress } from "@/components/ui/progress"
import { useDismiss, useSetSaved, useVote } from "@/hooks/use-story-actions"
import { api, type Story } from "@/lib/api"
import { laneLabel, percent, SIGNAL_LABEL, SLOT_LABEL, timeAgo } from "@/lib/format"
import { cn } from "@/lib/utils"

type Props = { story: Story; surface: string; position: number; lead?: boolean }

export function StoryCard({ story, surface, position, lead: isLead = false }: Props) {
  const setSaved = useSetSaved()
  const vote = useVote()
  const dismiss = useDismiss()
  const lead = story.items[0]
  const discussion = story.items.find((i) => i.extra.discussion)
  const slot = story.slot ? SLOT_LABEL[story.slot] : null
  const toggleVote = (value: -1 | 1) =>
    vote.mutate({ id: story.id, value: story.vote === value ? 0 : value })

  return (
    <article className="flex flex-col gap-1.5 pt-3.5 pb-1.5">
      <Kicker
        parts={[
          laneLabel(story.lane),
          slot,
          lead?.domain,
          <time dateTime={story.published_at}>{timeAgo(story.published_at)}</time>,
          story.thread
            ? `${story.thread.outlets} outlets${story.thread.n_stories > 1 ? ` · ${story.thread.n_stories} stories` : ""}`
            : story.n_domains > 1 && `${story.n_domains} outlets`,
          story.reliability === "unverified" && "Unverified source",
          ...story.signals.map((s) => SIGNAL_LABEL[s] ?? s),
        ]}
      />
      <h2
        className={cn(
          "text-[1.35rem] leading-[1.2] font-bold text-balance",
          isLead && "lg:text-[2.5rem] lg:leading-[1.08] lg:tracking-tight"
        )}
      >
        <a href={`#read/${story.id}`} className="underline-offset-4 hover:underline">
          {story.title}
        </a>
      </h2>
      {story.summary && (
        <p
          className={cn("text-base leading-normal", !story.summarised && "line-clamp-3", isLead && "lg:text-lg")}
        >
          {story.summary}
        </p>
      )}
      {story.why && <p className="text-[0.95rem] leading-snug italic">Why it matters: {story.why}</p>}

      <Collapsible>
        <div className="flex flex-wrap items-center gap-x-3.5">
          <Button
            variant="text"
            size="text"
            aria-pressed={story.saved}
            onClick={() => setSaved.mutate({ id: story.id, saved: !story.saved })}
          >
            {story.saved ? "Saved" : "Save"}
          </Button>
          <Button
            variant="text"
            size="text"
            aria-label="More like this"
            aria-pressed={story.vote === 1}
            onClick={() => toggleVote(1)}
          >
            More
          </Button>
          <Button
            variant="text"
            size="text"
            aria-label="Less like this"
            aria-pressed={story.vote === -1}
            onClick={() => toggleVote(-1)}
          >
            Less
          </Button>
          <Button
            variant="text"
            size="text"
            aria-label="Hide this story"
            onClick={() => dismiss.mutate(story.id)}
          >
            Hide
          </Button>
          <Button variant="text" size="text" asChild>
            <a
              href={story.video_url}
              target="_blank"
              rel="noreferrer"
              onClick={() => api.event("video", story.id, surface, position)}
            >
              Videos
            </a>
          </Button>
          {discussion && (
            <Button variant="text" size="text" asChild>
              <a href={discussion.extra.discussion} target="_blank" rel="noreferrer">
                {discussion.extra.comments ?? 0} comments
              </a>
            </Button>
          )}
          <CollapsibleTrigger asChild>
            <Button variant="text" size="text" className="group">
              Details
              <ChevronDown className="transition-transform group-data-[state=open]:rotate-180" />
            </Button>
          </CollapsibleTrigger>
        </div>
        <CollapsibleContent>
          <div className="mt-1 mb-3 flex flex-col gap-4 border-l border-foreground pl-3 text-[0.95rem]">
            {story.concepts.length > 0 && (
              <section className="flex flex-col gap-3">
                <h3 className="kicker text-sm text-kicker">Explain</h3>
                {story.concepts.map((c) => (
                  <div key={c.name} className="flex flex-col gap-1">
                    <span className="font-medium">{c.wiki?.title ?? c.name}</span>
                    {c.wiki && <p className="text-muted-foreground">{c.wiki.extract}</p>}
                    <div className="flex gap-3 text-xs">
                      {c.wiki && (
                        <a
                          href={c.wiki.url}
                          target="_blank"
                          rel="noreferrer"
                          className="inline-flex items-center gap-1 underline decoration-border underline-offset-4 hover:decoration-foreground"
                        >
                          Wikipedia <ExternalLink className="size-3" />
                        </a>
                      )}
                      <a
                        href={c.video_url}
                        target="_blank"
                        rel="noreferrer"
                        className="inline-flex items-center gap-1 underline decoration-border underline-offset-4 hover:decoration-foreground"
                      >
                        Explainer videos <ExternalLink className="size-3" />
                      </a>
                    </div>
                  </div>
                ))}
              </section>
            )}

            {story.items.length > 1 && (
              <section className="flex flex-col gap-2">
                <h3 className="kicker text-sm text-kicker">
                  Also reported by
                </h3>
                <ul className="flex flex-col gap-2">
                  {story.items.slice(1).map((item, i) => (
                    <li key={i} className="flex flex-col">
                      <a
                        href={item.url}
                        target="_blank"
                        rel="noreferrer"
                        className="underline-offset-4 hover:underline"
                      >
                        {item.title}
                      </a>
                      <span className="text-xs text-muted-foreground">
                        {item.domain} · {timeAgo(item.published_at)}
                      </span>
                    </li>
                  ))}
                  {story.n_items > story.items.length && (
                    <li className="text-xs text-muted-foreground">
                      and {story.n_items - story.items.length} more
                    </li>
                  )}
                </ul>
              </section>
            )}

            {story.thread && story.thread.stories.length > 0 && (
              <section className="flex flex-col gap-2">
                <h3 className="kicker text-sm text-kicker">More on this</h3>
                <ul className="flex flex-col gap-2">
                  {story.thread.stories.map((s) => (
                    <li key={s.id} className="flex flex-col">
                      <a href={`#read/${s.id}`} className="underline-offset-4 hover:underline">
                        {s.title}
                      </a>
                      <span className="text-xs text-muted-foreground">{timeAgo(s.last_item_at)}</span>
                    </li>
                  ))}
                  {story.thread.n_stories - 1 > story.thread.stories.length && (
                    <li className="text-xs text-muted-foreground">
                      and {story.thread.n_stories - 1 - story.thread.stories.length} more
                    </li>
                  )}
                </ul>
              </section>
            )}

            {story.relevance != null && (
              <section className="flex flex-col gap-2">
                <h3 className="kicker text-sm text-kicker">Why you are seeing this</h3>
                <Meter label="Fit with your profile" value={story.relevance} />
                <Meter label="Impact" value={story.impact} />
                <p className="text-xs text-muted-foreground">
                  {story.match ? `Closest profile line: “${story.match}”. ` : ""}
                  {story.significance != null
                    ? `Model significance ${story.significance}/10. `
                    : "Not yet read by the model. "}
                  {story.reliability === "unverified"
                    ? "Reported only by outlets not on the trusted list."
                    : `Best source tier: ${story.reliability}.`}
                </p>
              </section>
            )}
          </div>
        </CollapsibleContent>
      </Collapsible>
    </article>
  )
}

function Meter({ label, value }: { label: string; value: number | null }) {
  return (
    <div className="flex items-center gap-3 text-xs">
      <span className="w-36 shrink-0">{label}</span>
      <Progress value={percent(value)} aria-label={label} className="h-1.5" />
      <span className="w-8 shrink-0 text-right tabular-nums text-muted-foreground">
        {percent(value)}
      </span>
    </div>
  )
}
