import {
  Bookmark,
  ChevronDown,
  ExternalLink,
  MessageSquare,
  PlayCircle,
  ThumbsDown,
  ThumbsUp,
  X,
} from "lucide-react"

import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from "@/components/ui/collapsible"
import { Progress } from "@/components/ui/progress"
import { useDismiss, useSetSaved, useVote } from "@/hooks/use-story-actions"
import { api, type Story } from "@/lib/api"
import { laneLabel, percent, SIGNAL_LABEL, SLOT_LABEL, timeAgo } from "@/lib/format"
import { cn } from "@/lib/utils"

type Props = { story: Story; surface: string; position: number }

export function StoryCard({ story, surface, position }: Props) {
  const setSaved = useSetSaved()
  const vote = useVote()
  const dismiss = useDismiss()
  const lead = story.items[0]
  const discussion = story.items.find((i) => i.extra.discussion)
  const slot = story.slot ? SLOT_LABEL[story.slot] : null
  const toggleVote = (value: -1 | 1) =>
    vote.mutate({ id: story.id, value: story.vote === value ? 0 : value })

  return (
    <article className="flex flex-col gap-2 py-4">
      <div className="flex flex-wrap items-center gap-x-2 gap-y-1 text-xs text-muted-foreground">
        <Badge variant="secondary">{laneLabel(story.lane)}</Badge>
        {slot && <Badge variant="outline">{slot}</Badge>}
        <span>{lead?.domain}</span>
        <span aria-hidden>·</span>
        <time dateTime={story.published_at}>{timeAgo(story.published_at)}</time>
        {story.n_domains > 1 && (
          <>
            <span aria-hidden>·</span>
            <span className="font-medium text-foreground">{story.n_domains} outlets</span>
          </>
        )}
        {story.reliability === "unverified" && <Badge variant="outline">Unverified source</Badge>}
      </div>

      <h2 className="text-base leading-snug font-medium text-balance">
        <a
          href={lead?.url}
          target="_blank"
          rel="noreferrer"
          className="underline-offset-4 hover:underline"
          onClick={() => api.event("open", story.id, surface, position)}
        >
          {story.title}
        </a>
      </h2>

      {story.summary && (
        <p className={cn("text-sm text-muted-foreground", !story.summarised && "line-clamp-3")}>
          {story.summary}
        </p>
      )}
      {story.why && (
        <p className="text-sm">
          <span className="font-medium">Why it matters. </span>
          {story.why}
        </p>
      )}
      {story.signals.length > 0 && (
        <div className="flex flex-wrap gap-1">
          {story.signals.map((s) => (
            <Badge key={s} variant="outline">
              {SIGNAL_LABEL[s] ?? s}
            </Badge>
          ))}
        </div>
      )}

      <Collapsible>
        <div className="-ml-2 flex flex-wrap items-center gap-0.5">
          <Button
            variant="ghost"
            size="sm"
            aria-pressed={story.saved}
            onClick={() => setSaved.mutate({ id: story.id, saved: !story.saved })}
          >
            <Bookmark className={cn(story.saved && "fill-current")} />
            {story.saved ? "Saved" : "Save"}
          </Button>
          <Button
            variant="ghost"
            size="icon-sm"
            aria-label="More like this"
            aria-pressed={story.vote === 1}
            onClick={() => toggleVote(1)}
          >
            <ThumbsUp className={cn(story.vote === 1 && "fill-current")} />
          </Button>
          <Button
            variant="ghost"
            size="icon-sm"
            aria-label="Less like this"
            aria-pressed={story.vote === -1}
            onClick={() => toggleVote(-1)}
          >
            <ThumbsDown className={cn(story.vote === -1 && "fill-current")} />
          </Button>
          <Button
            variant="ghost"
            size="icon-sm"
            aria-label="Hide this story"
            onClick={() => dismiss.mutate(story.id)}
          >
            <X />
          </Button>
          <Button variant="ghost" size="sm" asChild>
            <a
              href={story.video_url}
              target="_blank"
              rel="noreferrer"
              onClick={() => api.event("video", story.id, surface, position)}
            >
              <PlayCircle />
              Videos
            </a>
          </Button>
          {discussion && (
            <Button variant="ghost" size="sm" asChild>
              <a href={discussion.extra.discussion} target="_blank" rel="noreferrer">
                <MessageSquare />
                {discussion.extra.comments ?? 0}
              </a>
            </Button>
          )}
          <CollapsibleTrigger asChild>
            <Button variant="ghost" size="sm" className="group">
              Details
              <ChevronDown className="transition-transform group-data-[state=open]:rotate-180" />
            </Button>
          </CollapsibleTrigger>
        </div>
        <CollapsibleContent>
          <div className="mt-2 flex flex-col gap-4 border-l pl-3 text-sm">
            {story.concepts.length > 0 && (
              <section className="flex flex-col gap-3">
                <h3 className="text-xs font-medium text-muted-foreground">Explain</h3>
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
                          className="inline-flex items-center gap-1 underline underline-offset-4"
                        >
                          Wikipedia <ExternalLink className="size-3" />
                        </a>
                      )}
                      <a
                        href={c.video_url}
                        target="_blank"
                        rel="noreferrer"
                        className="inline-flex items-center gap-1 underline underline-offset-4"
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
                <h3 className="text-xs font-medium text-muted-foreground">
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

            {story.relevance != null && (
              <section className="flex flex-col gap-2">
                <h3 className="text-xs font-medium text-muted-foreground">Why you are seeing this</h3>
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
