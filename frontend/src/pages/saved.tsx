import { useQuery } from "@tanstack/react-query"

import { Notice, StoryList, StoryListSkeleton } from "@/components/story-list"
import { api } from "@/lib/api"

export function Saved() {
  const saved = useQuery({ queryKey: ["stories", "saved"], queryFn: api.saved })
  if (saved.isPending) return <StoryListSkeleton />
  if (saved.isError) return <Notice>Could not load saved stories.</Notice>
  if (saved.data.stories.length === 0) {
    return <Notice>Nothing saved yet. Use Save on any story to keep it here.</Notice>
  }
  return <StoryList stories={saved.data.stories} surface="saved" />
}
