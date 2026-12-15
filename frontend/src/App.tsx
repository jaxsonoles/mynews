import { Bookmark, Lightbulb, Radio, Search as SearchIcon, Star, User } from "lucide-react"
import { useEffect, useState } from "react"

import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs"
import { Ideas } from "@/pages/ideas"
import { Profile } from "@/pages/profile"
import { Recent } from "@/pages/recent"
import { Saved } from "@/pages/saved"
import { Search } from "@/pages/search"
import { Top } from "@/pages/top"

const VIEWS = [
  { id: "top", label: "Top", icon: Star, page: Top },
  { id: "recent", label: "Recent", icon: Radio, page: Recent },
  { id: "ideas", label: "Ideas", icon: Lightbulb, page: Ideas },
  { id: "saved", label: "Saved", icon: Bookmark, page: Saved },
  { id: "search", label: "Search", icon: SearchIcon, page: Search },
  { id: "profile", label: "Profile", icon: User, page: Profile },
] as const

type ViewId = (typeof VIEWS)[number]["id"]

const fromHash = (): ViewId =>
  VIEWS.find((v) => v.id === window.location.hash.slice(1))?.id ?? "top"

export function App() {
  const [view, setView] = useState<ViewId>(fromHash)
  useEffect(() => {
    const onHash = () => setView(fromHash())
    window.addEventListener("hashchange", onHash)
    return () => window.removeEventListener("hashchange", onHash)
  }, [])

  return (
    <Tabs
      value={view}
      onValueChange={(v) => (window.location.hash = v)}
      className="mx-auto flex min-h-svh max-w-2xl flex-col gap-0 px-4"
    >
      <header className="sticky top-0 z-20 flex h-16 items-center justify-between gap-4 bg-background">
        <h1 className="text-lg font-semibold tracking-tight">MyNews</h1>
        <TabsList>
          {VIEWS.map(({ id, label, icon: Icon }) => (
            <TabsTrigger key={id} value={id} aria-label={label}>
              <Icon />
              <span className="hidden sm:inline">{label}</span>
            </TabsTrigger>
          ))}
        </TabsList>
      </header>
      <main className="flex-1 pb-16">
        {VIEWS.map(({ id, page: Page }) => (
          <TabsContent key={id} value={id}>
            <Page />
          </TabsContent>
        ))}
      </main>
    </Tabs>
  )
}

export default App
