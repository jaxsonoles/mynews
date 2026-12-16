import { useQuery } from "@tanstack/react-query"

import { Notice, StoryListSkeleton } from "@/components/story-list"
import { Badge } from "@/components/ui/badge"
import { api, type SourceHealth } from "@/lib/api"
import { laneLabel, timeAgo } from "@/lib/format"

function status(s: SourceHealth): { label: string; variant: "secondary" | "destructive" | "outline" } {
  if (!s.enabled) return { label: "off", variant: "outline" }
  if (s.fail_count > 0) return { label: s.last_status ?? "failing", variant: "destructive" }
  if (!s.last_fetch_at) return { label: "waiting", variant: "outline" }
  return { label: "ok", variant: "secondary" }
}

export function Sources() {
  const sources = useQuery({
    queryKey: ["sources"],
    queryFn: api.sources,
    refetchInterval: 60_000,
  })
  if (sources.isPending) return <StoryListSkeleton />
  if (sources.isError) return <Notice>Could not load sources.</Notice>

  const rows = sources.data.sources
  const failing = rows.filter((s) => s.enabled && s.fail_count > 0).length
  const active = rows.filter((s) => s.enabled).length

  return (
    <div className="py-4">
      <p className="pb-3 text-sm text-muted-foreground">
        {active} sources polled, {failing} failing.
      </p>
      <ul className="broadsheet text-sm max-lg:divide-y lg:[--column:24rem]">
        {rows.map((s) => {
          const st = status(s)
          return (
            <li key={s.id} className="flex items-center justify-between gap-3 py-2">
              <div className="min-w-0">
                <div className="truncate font-medium">{s.id}</div>
                <div className="text-xs text-muted-foreground">
                  {laneLabel(s.lane)} · every {s.every_min} min · {s.items_total} items · checked{" "}
                  {timeAgo(s.last_fetch_at)}
                </div>
              </div>
              <Badge variant={st.variant} className="max-w-40 shrink-0 truncate">
                {st.label}
              </Badge>
            </li>
          )
        })}
      </ul>
    </div>
  )
}
