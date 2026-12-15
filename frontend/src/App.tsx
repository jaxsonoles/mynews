import { Bookmark, Newspaper, Radio, Search as SearchIcon } from "lucide-react"
import { useEffect, useState } from "react"

import { Tabs, TabsList, TabsTrigger } from "@/components/ui/tabs"
import { Recent } from "@/pages/recent"
import { Saved } from "@/pages/saved"
import { Search } from "@/pages/search"
import { Sources } from "@/pages/sources"

const VIEWS = [
  { id: "recent", label: "Recent", icon: Radio, page: Recent },
  { id: "saved", label: "Saved", icon: Bookmark, page: Saved },
  { id: "search", label: "Search", icon: SearchIcon, page: Search },
  { id: "sources", label: "Sources", icon: Newspaper, page: Sources },
] as const

type ViewId = (typeof VIEWS)[number]["id"]

const fromHash = (): ViewId =>
  VIEWS.find((v) => v.id === window.location.hash.slice(1))?.id ?? "recent"

export function App() {
  const [view, setView] = useState<ViewId>(fromHash)
  useEffect(() => {
    const onHash = () => setView(fromHash())
    window.addEventListener("hashchange", onHash)
    return () => window.removeEventListener("hashchange", onHash)
  }, [])

  const Page = VIEWS.find((v) => v.id === view)!.page

  return (
    <div className="mx-auto flex min-h-svh max-w-2xl flex-col px-4">
      <header className="sticky top-0 z-20 flex h-16 items-center justify-between gap-4 bg-background">
        <h1 className="text-lg font-semibold tracking-tight">MyNews</h1>
        <Tabs value={view} onValueChange={(v) => (window.location.hash = v)}>
          <TabsList>
            {VIEWS.map(({ id, label, icon: Icon }) => (
              <TabsTrigger key={id} value={id} aria-label={label}>
                <Icon />
                <span className="hidden sm:inline">{label}</span>
              </TabsTrigger>
            ))}
          </TabsList>
        </Tabs>
      </header>
      <main className="flex-1 pb-16">
        <Page />
      </main>
    </div>
  )
}

export default App
