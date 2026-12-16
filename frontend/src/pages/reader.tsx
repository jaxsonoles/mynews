import { useQuery } from "@tanstack/react-query"
import { ArrowLeft, ExternalLink } from "lucide-react"
import { useEffect, useState } from "react"

import { Kicker } from "@/components/kicker"
import { Notice, StoryListSkeleton } from "@/components/story-list"
import { Button } from "@/components/ui/button"
import { Separator } from "@/components/ui/separator"
import { useSetSaved, useStory, useVote } from "@/hooks/use-story-actions"
import { api, type Block, type Reading } from "@/lib/api"
import { laneLabel, SIGNAL_LABEL, timeAgo } from "@/lib/format"
import { type Original, originalOf } from "@/lib/original"
import { cn } from "@/lib/utils"

type Outlet = Reading["outlets"][number]

/** A story as one article, in the same layout whoever published it. */
export function Reader({ storyId, onClose }: { storyId: number; onClose: () => void }) {
  const [picked, setPicked] = useState<Outlet | null>(null)
  const item = picked?.item_id ?? null
  const story = useStory(storyId)
  const reading = useQuery({
    queryKey: ["read", storyId, item],
    queryFn: () => api.read(storyId, item),
    staleTime: Infinity,
  })

  // Known before the article arrives and when it never does: the original is on the open
  // web, so it can be read even while this server is out of reach.
  const original = originalOf(reading.data?.story ?? story.data, reading.data?.source, picked?.domain)
  const onOpenOriginal = () => api.event("open", storyId, "reader", 0)

  // Time spent here is the one implicit signal worth having: it is sent once, on leaving.
  useEffect(() => {
    const opened = Date.now()
    window.scrollTo({ top: 0 })
    return () => {
      api.event("read", storyId, "reader", 0, Math.round((Date.now() - opened) / 1000))
    }
  }, [storyId])

  return (
    <div className="mx-auto flex min-h-svh max-w-2xl flex-col px-4 lg:max-w-none lg:px-10">
      <header className="sticky top-0 z-20 flex h-12 items-center justify-between gap-2 border-b border-foreground bg-background">
        <Button variant="text" size="text" onClick={onClose}>
          <ArrowLeft />
          Back
        </Button>
        {original && (
          <Button variant="text" size="text" asChild>
            <a
              href={original.url}
              target="_blank"
              rel="noreferrer"
              aria-label={`Open the original on ${original.domain}`}
              onClick={onOpenOriginal}
            >
              {original.domain}
              <ExternalLink />
            </a>
          </Button>
        )}
      </header>
      <main className="flex-1 pt-4 pb-24">
        {reading.isPending ? (
          <StoryListSkeleton rows={4} />
        ) : reading.isError ? (
          <>
            <Notice>Could not open this story. {reading.error.message}</Notice>
            <OriginalButton original={original} onOpen={onOpenOriginal} />
          </>
        ) : (
          <Article
            data={reading.data}
            item={item}
            onPick={setPicked}
            original={<OriginalButton original={original} onOpen={onOpenOriginal} />}
          />
        )}
      </main>
    </div>
  )
}

/** The way out when the text cannot be shown here: large, and where the text would be. */
function OriginalButton({ original, onOpen }: { original: Original | null; onOpen: () => void }) {
  if (!original) return null
  return (
    <Button asChild className="h-11 w-full text-base">
      <a href={original.url} target="_blank" rel="noreferrer" onClick={onOpen}>
        <span className="truncate">Open the original on {original.domain}</span>
        <ExternalLink />
      </a>
    </Button>
  )
}

/** One column on a phone, where the wrappers below dissolve and the parts follow in reading
 *  order. On a computer the headline runs the full width, the text keeps a readable
 *  measure, and the rest stands beside it: in one column, or on either side if there is room. */
const LAYOUT = cn(
  "flex flex-col gap-4 lg:grid lg:grid-cols-[minmax(0,46rem)_minmax(20rem,1fr)] lg:grid-rows-[auto_auto_1fr] lg:gap-x-12 lg:gap-y-6",
  "2xl:grid-cols-[minmax(0,1fr)_minmax(0,46rem)_minmax(0,1fr)] 2xl:grid-rows-none"
)
const SIDE = "max-lg:contents lg:flex lg:flex-col lg:gap-5 lg:self-start"

// Where the parts are only on a phone: on a computer they stand at the side.
const ABOVE = <span className="lg:hidden"> above</span>
const BELOW = <span className="lg:hidden"> below</span>

function Article({
  data,
  item,
  onPick,
  original,
}: {
  data: Reading
  item: number | null
  onPick: (outlet: Outlet) => void
  original: React.ReactNode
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
    <article className={LAYOUT}>
      <header className="max-lg:contents lg:col-span-full lg:border-b lg:pb-5">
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
        <h1 className="-mt-2.5 text-[1.9rem] leading-[1.12] font-bold tracking-tight text-balance lg:mt-1 lg:text-[3.25rem] lg:leading-[1.05]">
          {data.title || story.title}
        </h1>
        {data.byline && <p className="-mt-1.5 text-[0.95rem] italic lg:mt-2 lg:text-base">{data.byline}</p>}
      </header>

      <aside className={cn(SIDE, "lg:col-start-2 2xl:sticky 2xl:top-18 2xl:col-start-1")}>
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
      </aside>

      <div className="max-lg:contents lg:col-start-1 lg:row-span-2 lg:row-start-2 2xl:col-start-2">
        {data.status === "ok" || data.status === "partial" ? (
          <div className="flex flex-col gap-4 border-t pt-4 text-[1.1rem] leading-[1.6] lg:border-t-0 lg:pt-0 lg:text-[1.2rem]">
            {data.blocks.map((b, i) => (
              <TextBlock key={i} block={b} />
            ))}
            {data.status === "partial" && (
              <>
                <p className="text-sm text-muted-foreground">
                  Only this much is freely available from {source?.domain}
                  {data.outlets.length > 1 ? <>. Open the original, or try another outlet{BELOW}.</> : "."}
                </p>
                {original}
              </>
            )}
          </div>
        ) : (
          <div className="flex flex-col gap-4 border-t pt-4 lg:border-t-0 lg:pt-0">
            <p className="text-sm text-muted-foreground">
              The full text could not be read here
              {story.summarised && <>; the summary{ABOVE} is what the model wrote from the headline and feed</>}.
              {data.outlets.length > 1 && <> Open the original, or try another outlet{BELOW}.</>}
            </p>
            {original}
          </div>
        )}
      </div>

      <aside
        className={cn(
          SIDE,
          "lg:sticky lg:top-18 lg:col-start-2 lg:max-h-[calc(100svh-5.5rem)] lg:overflow-y-auto 2xl:col-start-3 2xl:row-start-2"
        )}
      >
        {data.outlets.length > 1 && (
          <>
            <Separator className="lg:hidden" />
            <section className="flex flex-col gap-2">
              <h2 className="kicker text-sm text-kicker">Read it from</h2>
              <div className="flex flex-wrap gap-1.5">
                {data.outlets.map((o) => (
                  <Button
                    key={o.item_id}
                    size="sm"
                    variant={o.item_id === current ? "secondary" : "outline"}
                    onClick={() => onPick(o)}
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
            <Separator className="lg:hidden" />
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
      </aside>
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
