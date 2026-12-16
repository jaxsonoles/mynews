import { WifiOff } from "lucide-react"
import { useEffect, useState, useSyncExternalStore } from "react"

import { Alert, AlertAction, AlertDescription, AlertTitle } from "@/components/ui/alert"
import { Button } from "@/components/ui/button"
import { timeAgo } from "@/lib/format"
import { connection } from "@/lib/http"

/** Back after this long, the views are old enough to reload. */
const AWAY_MS = 15 * 60_000

/** Says that the server is out of reach, what is on screen instead, and what to do. */
export function ConnectionNotice() {
  const { offline, lastContact } = useSyncExternalStore(connection.subscribe, connection.get)
  const [trying, setTrying] = useState(false)

  useEffect(() => {
    // A page opened from fresh copies makes no request that would show the server is gone.
    connection.suspect()
    let hiddenAt = Date.now()
    const onVisible = () => {
      if (document.hidden) hiddenAt = Date.now()
      else {
        connection.suspect(Date.now() - hiddenAt >= AWAY_MS)
        if (connection.get().offline) void connection.check()
      }
    }
    const onNetwork = () => void connection.check()
    document.addEventListener("visibilitychange", onVisible)
    window.addEventListener("online", onNetwork)
    window.addEventListener("offline", onNetwork)
    return () => {
      document.removeEventListener("visibilitychange", onVisible)
      window.removeEventListener("online", onNetwork)
      window.removeEventListener("offline", onNetwork)
    }
  }, [])

  if (!offline) return null
  const retry = async () => {
    setTrying(true)
    await connection.check()
    setTrying(false)
  }
  return (
    <div className="mx-auto max-w-2xl px-4 pt-4 lg:max-w-none lg:px-10">
      <Alert>
        <WifiOff />
        <AlertTitle>Can't reach your server</AlertTitle>
        <AlertDescription>
          Check that Tailscale is on. If it is, the server may be restarting. This page reconnects by itself.
          {lastContact !== null && ` Until then you see saved copies, last updated ${timeAgo(new Date(lastContact).toISOString())}.`}
        </AlertDescription>
        <AlertAction>
          <Button variant="outline" size="sm" onClick={retry} disabled={trying}>
            {trying ? "Trying" : "Try again"}
          </Button>
        </AlertAction>
      </Alert>
    </div>
  )
}
