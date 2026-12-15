import { useQuery } from "@tanstack/react-query"
import { ChevronDown } from "lucide-react"
import { useState } from "react"

import { Kicker } from "@/components/kicker"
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
    <Collapsible open={open} onOpenChange={setOpen} className="border-b pt-3.5 pb-4">
      <Kicker parts={["Daily brief", `written ${timeAgo(brief.created_at)}`]} />
      <h2 className="mt-1 text-[1.7rem] leading-[1.12] font-bold tracking-tight text-balance">{brief.headline}</h2>
      {!open && (
        <ul className="mt-2.5 flex flex-col gap-1 text-base leading-snug">
          {brief.themes.map((t, i) => (
            <li key={i} className="border-l border-kicker pl-2.5">{t.title}</li>
          ))}
        </ul>
      )}
      <CollapsibleContent>
        <ol className="mt-4 flex flex-col gap-5 text-base">
          {brief.themes.map((t, i) => (
            <li key={i} className="flex flex-col gap-1">
              <h3 className="text-lg leading-tight font-bold">{t.title}</h3>
              <p>{t.what_happened}</p>
              {t.why_it_matters && <p className="text-[0.95rem] italic">{t.why_it_matters}</p>}
              <ul className="flex flex-col gap-1 text-sm">
                {t.stories.map((s) => (
                  <li key={s.id}>
                    <a href={`#read/${s.id}`} className="underline decoration-border underline-offset-4 hover:decoration-foreground">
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
            <h3 className="text-lg leading-tight font-bold">Worth checking again</h3>
            <ul className="mt-1 flex flex-col gap-1 text-muted-foreground">
              {brief.watch.map((w, i) => (
                <li key={i}>{w}</li>
              ))}
            </ul>
          </div>
        )}
      </CollapsibleContent>
      <CollapsibleTrigger asChild>
        <Button variant="text" size="text" className="group mt-1">
          {open ? "Close the brief" : "Read the brief"}
          <ChevronDown className="transition-transform group-data-[state=open]:rotate-180" />
        </Button>
      </CollapsibleTrigger>
    </Collapsible>
  )
}
