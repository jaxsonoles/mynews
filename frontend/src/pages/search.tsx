import { keepPreviousData, useQuery } from "@tanstack/react-query"
import { Search as SearchIcon } from "lucide-react"
import { useEffect, useState } from "react"

import { Notice, StoryList, StoryListSkeleton } from "@/components/story-list"
import { Input } from "@/components/ui/input"
import { api } from "@/lib/api"

export function Search() {
  const [text, setText] = useState("")
  const [term, setTerm] = useState("")
  useEffect(() => {
    const timer = setTimeout(() => setTerm(text.trim()), 250)
    return () => clearTimeout(timer)
  }, [text])

  const results = useQuery({
    queryKey: ["stories", "search", term],
    queryFn: () => api.search(term),
    enabled: term.length > 0,
    placeholderData: keepPreviousData,
  })

  return (
    <div>
      <div className="relative pt-4 lg:mb-3">
        <SearchIcon className="absolute top-1/2 left-3 mt-2 size-4 -translate-y-1/2 text-muted-foreground" />
        <Input
          autoFocus
          type="search"
          value={text}
          onChange={(e) => setText(e.target.value)}
          placeholder="Search every story"
          aria-label="Search every story"
          className="pl-9"
        />
      </div>
      {term.length === 0 ? (
        <Notice>Search titles and summaries across everything collected.</Notice>
      ) : results.isPending ? (
        <StoryListSkeleton rows={3} />
      ) : results.isError ? (
        <Notice>Search failed.</Notice>
      ) : results.data.stories.length === 0 ? (
        <Notice>No stories match “{term}”.</Notice>
      ) : (
        <StoryList stories={results.data.stories} surface="search" />
      )}
    </div>
  )
}
