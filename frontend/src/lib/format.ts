import type { Lane } from "./api"

export const LANES: { id: Lane; label: string }[] = [
  { id: "ai", label: "AI" },
  { id: "labs", label: "Labs" },
  { id: "analysis", label: "Analysis" },
  { id: "papers", label: "Papers" },
  { id: "code", label: "Code" },
  { id: "world", label: "World" },
  { id: "ideas", label: "Signals" },
]

export const laneLabel = (lane: Lane) => LANES.find((l) => l.id === lane)?.label ?? lane

const UNITS: [Intl.RelativeTimeFormatUnit, number][] = [
  ["day", 86400],
  ["hour", 3600],
  ["minute", 60],
]
const relative = new Intl.RelativeTimeFormat(undefined, { numeric: "auto", style: "narrow" })

export function timeAgo(iso: string | null, now = Date.now()): string {
  if (!iso) return "never"
  const seconds = Math.round((new Date(iso).getTime() - now) / 1000)
  for (const [unit, size] of UNITS) {
    if (Math.abs(seconds) >= size) return relative.format(Math.round(seconds / size), unit)
  }
  return "now"
}
