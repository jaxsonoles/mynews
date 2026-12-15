import { Bookmark, GraduationCap, Lightbulb, Radio, Search as SearchIcon, Star, User } from "lucide-react"
import { useEffect, useState } from "react"

import { ConnectionNotice } from "@/components/connection-notice"
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs"
import { cn } from "@/lib/utils"
import { Ideas } from "@/pages/ideas"
import { Learn } from "@/pages/learn"
import { Profile } from "@/pages/profile"
import { Reader } from "@/pages/reader"
import { Recent } from "@/pages/recent"
import { Saved } from "@/pages/saved"
import { Search } from "@/pages/search"
import { Top } from "@/pages/top"

const VIEWS = [
  { id: "top", label: "Top", icon: Star, page: Top },
  { id: "recent", label: "Recent", icon: Radio, page: Recent },
  { id: "ideas", label: "Ideas", icon: Lightbulb, page: Ideas },
  { id: "learn", label: "Learn", icon: GraduationCap, page: Learn },
  { id: "saved", label: "Saved", icon: Bookmark, page: Saved },
  { id: "search", label: "Search", icon: SearchIcon, page: Search },
  { id: "profile", label: "Profile", icon: User, page: Profile },
] as const

type ViewId = (typeof VIEWS)[number]["id"]

const viewOf = (hash: string): ViewId | null => VIEWS.find((v) => v.id === hash)?.id ?? null
const readingOf = (hash: string): number | null => {
  const m = /^read\/(\d+)$/.exec(hash)
  return m ? Number(m[1]) : null
}

export function App() {
  const [hash, setHash] = useState(() => window.location.hash.slice(1))
  // The tab underneath stays mounted while an article is open, so going back lands
  // on the same list at the same scroll position.
  const [view, setView] = useState<ViewId>(() => viewOf(window.location.hash.slice(1)) ?? "top")
  const reading = readingOf(hash)

  useEffect(() => {
    const onHash = () => {
      const next = window.location.hash.slice(1)
      setHash(next)
      const v = viewOf(next)
      if (v) setView(v)
    }
    window.addEventListener("hashchange", onHash)
    return () => window.removeEventListener("hashchange", onHash)
  }, [])

  const close = () => {
    if (window.history.length > 1) window.history.back()
    else window.location.hash = view
  }

  return (
    <>
      <ConnectionNotice />
      {reading !== null && <Reader key={reading} storyId={reading} onClose={close} />}
      <Tabs
        value={view}
        onValueChange={(v) => (window.location.hash = v)}
        className={cn("mx-auto flex min-h-svh max-w-2xl flex-col gap-0 px-4", reading !== null && "hidden")}
      >
        <header className="sticky top-0 z-20 flex h-16 items-center justify-between gap-4 bg-background">
          <h1 className="text-lg font-semibold tracking-tight">MyNews</h1>
          <TabsList>
            {VIEWS.map(({ id, label, icon: Icon }) => (
              <TabsTrigger key={id} value={id} aria-label={label}>
                <Icon />
                <span className="hidden md:inline">{label}</span>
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
    </>
  )
}

export default App
