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
  { id: "top", label: "Top", page: Top },
  { id: "recent", label: "Recent", page: Recent },
  { id: "ideas", label: "Ideas", page: Ideas },
  { id: "learn", label: "Learn", page: Learn },
  { id: "saved", label: "Saved", page: Saved },
  { id: "search", label: "Search", page: Search },
  { id: "profile", label: "Profile", page: Profile },
] as const

const TODAY = new Intl.DateTimeFormat(undefined, { weekday: "long", day: "numeric", month: "long" })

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
        className={cn("mx-auto flex min-h-svh max-w-2xl flex-col gap-0 px-4 lg:max-w-none lg:px-10", reading !== null && "hidden")}
      >
        <header className="flex items-baseline justify-between gap-4 border-b-3 border-double border-foreground pt-5 pb-1.5 lg:pt-7 lg:pb-3">
          <h1 className="text-[1.75rem] leading-none font-bold tracking-tight lg:text-[3.25rem]">MyNews</h1>
          <time className="kicker text-sm lg:text-lg" dateTime={new Date().toLocaleDateString("en-CA")}>
            {TODAY.format(new Date())}
          </time>
        </header>
        <div className="sticky top-0 z-20 -mx-4 overflow-x-auto bg-background px-4">
          <TabsList variant="line" className="w-full min-w-fit justify-between gap-1.5 border-b border-foreground group-data-horizontal/tabs:h-11 sm:justify-start sm:gap-5 lg:gap-8">
            {VIEWS.map(({ id, label }) => (
              <TabsTrigger key={id} value={id} className="flex-none text-sm tracking-wide sm:text-base lg:text-lg">
                {label}
              </TabsTrigger>
            ))}
          </TabsList>
        </div>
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
