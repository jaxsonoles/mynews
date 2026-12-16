import { Separator } from "@/components/ui/separator"
import { Skeleton } from "@/components/ui/skeleton"
import type { Story } from "@/lib/api"
import { cn } from "@/lib/utils"

import { StoryCard } from "./story-card"

type ListProps = { stories: Story[]; surface: string; from?: number; lead?: boolean }

/** `from` is where this part starts when one feed is shown in parts. `lead` gives the first
 *  story two columns and a larger headline where the list is set in columns. */
export function StoryList({ stories, surface, from = 0, lead = false }: ListProps) {
  return (
    <div className="broadsheet">
      {stories.map((story, i) => (
        <div key={story.id} className={cn(lead && i === 0 && "lg:col-span-2")}>
          {i > 0 && <Separator className="lg:hidden" />}
          <StoryCard story={story} surface={surface} position={from + i} lead={lead && i === 0} />
        </div>
      ))}
    </div>
  )
}

export function StoryListSkeleton({ rows = 6 }: { rows?: number }) {
  return (
    <div className="flex flex-col gap-6 py-4 lg:grid lg:grid-cols-[repeat(auto-fill,minmax(20rem,1fr))] lg:gap-10" aria-busy>
      {Array.from({ length: rows }, (_, i) => (
        <div key={i} className="flex flex-col gap-2">
          <Skeleton className="h-4 w-40" />
          <Skeleton className="h-5 w-full" />
          <Skeleton className="h-4 w-3/4" />
        </div>
      ))}
    </div>
  )
}

export function Notice({ children }: { children: React.ReactNode }) {
  return <p className="py-12 text-center text-base text-balance text-muted-foreground italic">{children}</p>
}
