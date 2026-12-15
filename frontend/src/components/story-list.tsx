import { Separator } from "@/components/ui/separator"
import { Skeleton } from "@/components/ui/skeleton"
import type { Story } from "@/lib/api"

import { StoryCard } from "./story-card"

export function StoryList({ stories, surface }: { stories: Story[]; surface: string }) {
  return (
    <div>
      {stories.map((story, i) => (
        <div key={story.id}>
          {i > 0 && <Separator />}
          <StoryCard story={story} surface={surface} position={i} />
        </div>
      ))}
    </div>
  )
}

export function StoryListSkeleton({ rows = 6 }: { rows?: number }) {
  return (
    <div className="flex flex-col gap-6 py-4" aria-busy>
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
  return <p className="py-12 text-center text-sm text-muted-foreground">{children}</p>
}
