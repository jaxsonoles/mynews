import { Bookmark, ChevronDown, MessageSquare, PlayCircle } from "lucide-react"

import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from "@/components/ui/collapsible"
import { useSetSaved } from "@/hooks/use-saved"
import { api, type Story } from "@/lib/api"
import { laneLabel, timeAgo } from "@/lib/format"
import { cn } from "@/lib/utils"

type Props = { story: Story; surface: string; position: number }

export function StoryCard({ story, surface, position }: Props) {
  const setSaved = useSetSaved()
  const lead = story.items[0]
  const discussion = story.items.find((i) => i.extra.discussion)
  const others = story.n_items - 1

  return (
    <article className="flex flex-col gap-2 py-4">
      <div className="flex flex-wrap items-center gap-x-2 gap-y-1 text-xs text-muted-foreground">
        <Badge variant="secondary">{laneLabel(story.lane)}</Badge>
        <span>{lead?.domain}</span>
        <span aria-hidden>·</span>
        <time dateTime={story.sort_ts}>{timeAgo(story.sort_ts)}</time>
        {story.n_domains > 1 && (
          <>
            <span aria-hidden>·</span>
            <span className="font-medium text-foreground">{story.n_domains} outlets</span>
          </>
        )}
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
        <p className="line-clamp-3 text-sm text-muted-foreground">{story.summary}</p>
      )}

      <Collapsible>
        <div className="-ml-2 flex flex-wrap items-center gap-1">
          <Button
            variant="ghost"
            size="sm"
            aria-pressed={story.saved}
            onClick={() => setSaved.mutate({ id: story.id, saved: !story.saved })}
          >
            <Bookmark className={cn(story.saved && "fill-current")} />
            {story.saved ? "Saved" : "Save"}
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
          {others > 0 && (
            <CollapsibleTrigger asChild>
              <Button variant="ghost" size="sm" className="group">
                {others} more {others === 1 ? "source" : "sources"}
                <ChevronDown className="transition-transform group-data-[state=open]:rotate-180" />
              </Button>
            </CollapsibleTrigger>
          )}
        </div>
        <CollapsibleContent>
          <ul className="mt-2 flex flex-col gap-2 border-l pl-3 text-sm">
            {story.items.slice(1).map((item) => (
              <li key={item.url} className="flex flex-col">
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
        </CollapsibleContent>
      </Collapsible>
    </article>
  )
}
