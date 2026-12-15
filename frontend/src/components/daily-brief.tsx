import { useQuery } from "@tanstack/react-query"
import { ChevronDown } from "lucide-react"
import { useState } from "react"

import { Button } from "@/components/ui/button"
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from "@/components/ui/collapsible"
import { learnApi } from "@/lib/api"
import { timeAgo } from "@/lib/format"

/** The day in a few themes, each resting on stories you can open. Closed, it is the
 *  headline and the theme titles, so the feed below stays within reach on a phone. */
export function DailyBriefCard() {
  const [open, setOpen] = useState(false)
  const q = useQuery({ queryKey: ["brief"], queryFn: learnApi.brief, staleTime: 10 * 60_000 })
  const brief = q.data?.brief
  if (!brief) return null

  return (
    <Collapsible open={open} onOpenChange={setOpen} className="mt-2 rounded-lg bg-muted p-4">
      <CollapsibleTrigger asChild>
        <Button variant="ghost" className="group -m-2 h-auto w-[calc(100%+1rem)] justify-between gap-3 p-2 text-left whitespace-normal">
          <span className="flex flex-col gap-0.5">
            <span className="text-xs font-medium text-muted-foreground">
              Daily brief · written {timeAgo(brief.created_at)}
            </span>
            <span className="text-base leading-snug font-medium">{brief.headline}</span>
          </span>
          <ChevronDown className="shrink-0 transition-transform group-data-[state=open]:rotate-180" />
        </Button>
      </CollapsibleTrigger>
      {!open && (
        <ul className="mt-3 flex list-disc flex-col gap-1 pl-5 text-sm text-muted-foreground">
          {brief.themes.map((t, i) => (
            <li key={i}>{t.title}</li>
          ))}
        </ul>
      )}
      <CollapsibleContent>
        <ol className="mt-4 flex flex-col gap-4 text-sm">
          {brief.themes.map((t, i) => (
            <li key={i} className="flex flex-col gap-1">
              <h3 className="font-medium">{t.title}</h3>
              <p>{t.what_happened}</p>
              {t.why_it_matters && <p className="text-muted-foreground">{t.why_it_matters}</p>}
              <ul className="flex flex-col gap-0.5 text-xs">
                {t.stories.map((s) => (
                  <li key={s.id}>
                    <a href={`#read/${s.id}`} className="underline underline-offset-4">
                      {s.title}
                    </a>
                  </li>
                ))}
              </ul>
            </li>
          ))}
        </ol>
        {brief.watch.length > 0 && (
          <div className="mt-4 text-sm">
            <h3 className="font-medium">Worth checking again</h3>
            <ul className="mt-1 flex flex-col gap-1 text-muted-foreground">
              {brief.watch.map((w, i) => (
                <li key={i}>{w}</li>
              ))}
            </ul>
          </div>
        )}
      </CollapsibleContent>
    </Collapsible>
  )
}
