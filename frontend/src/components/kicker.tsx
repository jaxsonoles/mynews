import { Fragment, type ReactNode } from "react"

import { cn } from "@/lib/utils"

/** The line above a headline: whatever applies, separated by dots. */
export function Kicker({ parts, className }: { parts: ReactNode[]; className?: string }) {
  const shown = parts.filter((p) => p != null && p !== false && p !== "")
  return (
    <p className={cn("kicker text-sm text-kicker", className)}>
      {shown.map((part, i) => (
        <Fragment key={i}>
          {i > 0 && <span aria-hidden> · </span>}
          {part}
        </Fragment>
      ))}
    </p>
  )
}
