import { useQuery } from "@tanstack/react-query"
import { ArrowLeft, ExternalLink } from "lucide-react"
import { useEffect, useState } from "react"

import { Kicker } from "@/components/kicker"
import { Notice, StoryListSkeleton } from "@/components/story-list"
import { Button } from "@/components/ui/button"
import { Separator } from "@/components/ui/separator"
import { useSetSaved, useVote } from "@/hooks/use-story-actions"
import { api, type Block, type Reading } from "@/lib/api"
import { laneLabel, SIGNAL_LABEL, timeAgo } from "@/lib/format"

/** A story as one article, in the same layout whoever published it. */
export function Reader({ storyId, onClose }: { storyId: number; onClose: () => void }) {
  const [item, setItem] = useState<number | null>(null)
  const reading = useQuery({
    queryKey: ["read", storyId, item],
    queryFn: () => api.read(storyId, item),
    staleTime: Infinity,
  })

  // Time spent here is the one implicit signal worth having: it is sent once, on leaving.
  useEffect(() => {
    const opened = Date.now()
    window.scrollTo({ top: 0 })
    return () => {
      api.event("read", storyId, "reader", 0, Math.round((Date.now() - opened) / 1000))
    }
  }, [storyId])

  return (
    <div className="mx-auto flex min-h-svh max-w-2xl flex-col px-4">
      <header className="sticky top-0 z-20 flex h-12 items-center justify-between gap-2 border-b border-foreground bg-background">
        <Button variant="text" size="text" onClick={onClose}>
          <ArrowLeft />
          Back
        </Button>
        {reading.data?.source && (
          <Button variant="text" size="text" asChild>
            <a
              href={reading.data.source.url}
              target="_blank"
              rel="noreferrer"
              onClick={() => api.event("open", storyId, "reader", 0)}
            >
              {reading.data.source.domain}
              <ExternalLink />
            </a>
          </Button>
        )}
      </header>
      <main className="flex-1 pt-4 pb-24">
        {reading.isPending ? (
          <StoryListSkeleton rows={4} />
        ) : reading.isError ? (
          <Notice>Could not open this story. {reading.error.message}</Notice>
        ) : (
          <Article data={reading.data} item={item} onPick={setItem} />
        )}
      </main>
    </div>
  )
}

function Article({
  data,
  item,
  onPick,
}: {
  data: Reading
  item: number | null
  onPick: (id: number) => void
}) {
  const { story, source } = data
  const setSaved = useSetSaved()
  const vote = useVote()
  // Votes and saves made here update the lists underneath; mirror them locally too.
  const [saved, setSavedLocal] = useState(story.saved)
  const [voted, setVoted] = useState(story.vote)
  const cast = (value: -1 | 1) => {
    const next = voted === value ? 0 : value
    setVoted(next)
    vote.mutate({ id: story.id, value: next })
  }
  const current = item ?? source?.item_id ?? null

  return (
    <article className="flex flex-col gap-4">
      <Kicker
        parts={[
          laneLabel(story.lane),
          source?.domain,
          <time dateTime={source?.published_at ?? story.published_at}>
            {timeAgo(source?.published_at ?? story.published_at)}
          </time>,
          story.n_domains > 1 && `${story.n_domains} outlets`,
          story.reliability === "unverified" && "Unverified source",
          ...story.signals.map((s) => SIGNAL_LABEL[s] ?? s),
        ]}
      />
      <h1 className="-mt-2.5 text-[1.9rem] leading-[1.12] font-bold tracking-tight text-balance">
        {data.title || story.title}
      </h1>
      {data.byline && <p className="-mt-1.5 text-[0.95rem] italic">{data.byline}</p>}

      {(story.summarised || story.why) && (
        <section className="flex flex-col gap-2 border border-foreground bg-card p-3.5 text-base leading-normal">
          {story.summarised && (
            <p>
              <span className="font-bold">In brief. </span>
              {story.summary}
            </p>
          )}
          {story.why && (
            <p className="italic">Why it matters: {story.why}</p>
          )}
        </section>
      )}

      <div className="-my-2 flex flex-wrap items-center gap-x-3.5">
        <Button
          variant="text"
          size="text"
          aria-pressed={saved}
          onClick={() => {
            setSavedLocal(!saved)
            setSaved.mutate({ id: story.id, saved: !saved })
          }}
        >
          {saved ? "Saved" : "Save"}
        </Button>
        <Button variant="text" size="text" aria-pressed={voted === 1} onClick={() => cast(1)}>
          More like this
        </Button>
        <Button variant="text" size="text" aria-pressed={voted === -1} onClick={() => cast(-1)}>
          Less like this
        </Button>
      </div>

      {data.status === "ok" || data.status === "partial" ? (
        <div className="flex flex-col gap-4 border-t pt-4 text-[1.1rem] leading-[1.6]">
          {data.blocks.map((b, i) => (
            <TextBlock key={i} block={b} />
          ))}
          {data.status === "partial" && (
            <p className="text-sm text-muted-foreground">
              Only this much is freely available from {source?.domain}. Try another outlet below, or
              open the original.
            </p>
          )}
        </div>
      ) : (
        <p className="text-sm text-muted-foreground">
          The full text could not be read here
          {story.summarised ? "; the summary above is what the model wrote from the headline and feed" : ""}.
          Open the original, or try another outlet below.
        </p>
      )}

      {data.outlets.length > 1 && (
        <>
          <Separator />
          <section className="flex flex-col gap-2">
            <h2 className="kicker text-sm text-kicker">Read it from</h2>
            <div className="flex flex-wrap gap-1.5">
              {data.outlets.map((o) => (
                <Button
                  key={o.item_id}
                  size="sm"
                  variant={o.item_id === current ? "secondary" : "outline"}
                  onClick={() => onPick(o.item_id)}
                >
                  {o.domain}
                </Button>
              ))}
            </div>
          </section>
        </>
      )}

      {story.concepts.length > 0 && (
        <>
          <Separator />
          <section className="flex flex-col gap-3 text-sm">
            <h2 className="kicker text-sm text-kicker">Explain</h2>
            {story.concepts.map((c) => (
              <div key={c.name} className="flex flex-col gap-1">
                <span className="font-medium">{c.wiki?.title ?? c.name}</span>
                {c.wiki && <p className="text-muted-foreground">{c.wiki.extract}</p>}
                <div className="flex gap-3 text-xs">
                  {c.wiki && (
                    <a href={c.wiki.url} target="_blank" rel="noreferrer" className="underline decoration-border underline-offset-4 hover:decoration-foreground">
                      Wikipedia
                    </a>
                  )}
                  <a href={c.video_url} target="_blank" rel="noreferrer" className="underline decoration-border underline-offset-4 hover:decoration-foreground">
                    Explainer videos
                  </a>
                </div>
              </div>
            ))}
          </section>
        </>
      )}
    </article>
  )
}

function TextBlock({ block }: { block: Block }) {
  if (block.t === "h") return <h2 className="pt-2 text-xl leading-snug font-bold">{block.x}</h2>
  if (block.t === "li") return <p className="pl-4 before:mr-2 before:content-['•']">{block.x}</p>
  if (block.t === "q") {
    return <blockquote className="border-l border-kicker pl-4 italic">{block.x}</blockquote>
  }
  return <p>{block.x}</p>
}
