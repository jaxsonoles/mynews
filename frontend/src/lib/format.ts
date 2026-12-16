import type { Lane, Slot } from "./api"

export const LANES: { id: Lane; label: string }[] = [
  { id: "ai", label: "AI" },
  { id: "labs", label: "Labs" },
  { id: "analysis", label: "Analysis" },
  { id: "papers", label: "Papers" },
  { id: "code", label: "Code" },
  { id: "world", label: "World" },
  { id: "ideas", label: "Launches" },
]

export const laneLabel = (lane: Lane) => LANES.find((l) => l.id === lane)?.label ?? lane

export const SLOT_LABEL: Record<Slot, string | null> = {
  big: null,
  "for-you": null,
  adjacent: "Near your interests",
  outside: "Outside your interests",
  wildcard: "Wildcard",
}

export const SIGNAL_LABEL: Record<string, string> = {
  new_capability: "New capability",
  cost_collapse: "Cost collapse",
  regulation_deadline: "New rule or deadline",
  new_dataset_api: "New data or API",
  pain_point: "Pain point",
  behaviour_shift: "Behaviour shift",
  platform_opening: "Platform opening",
  incumbent_failure: "Incumbent failure",
  funding_heat: "Funding heat",
  underserved_group: "Underserved group",
  crisis_need: "Crisis need",
  research_gap: "Research without a tool",
  security_failure: "Security failure",
  second_order: "Second-order effect",
}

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

export const percent = (x: number | null) => (x == null ? 0 : Math.round(x * 100))
