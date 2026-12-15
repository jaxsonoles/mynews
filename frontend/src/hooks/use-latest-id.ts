import { useEffect, useState } from "react"

import { connection } from "@/lib/http"

/**
 * The newest story id on the server, pushed over server-sent events.
 *
 * The server ends each stream after a few minutes and the browser reconnects by
 * itself. A failed reconnect (the API restarting behind the proxy) closes the
 * stream for good, so that case is reopened here.
 */
export function useLatestId(): number | null {
  const [latest, setLatest] = useState<number | null>(null)
  useEffect(() => {
    let stream: EventSource | null = null
    let retry: ReturnType<typeof setTimeout> | undefined
    let stopped = false

    const open = () => {
      stream = new EventSource("/api/stream")
      stream.onmessage = (e) => {
        try {
          const id = JSON.parse(e.data).latest_id
          if (typeof id === "number") setLatest(id)
        } catch {
          // ignore a malformed frame; the next one replaces it
        }
      }
      stream.onerror = () => {
        // Also fires at each routine end of the stream; the probe tells the two apart.
        connection.suspect()
        if (stream?.readyState === EventSource.CLOSED && !stopped) {
          retry = setTimeout(open, 5000)
        }
      }
    }
    open()
    return () => {
      stopped = true
      clearTimeout(retry)
      stream?.close()
    }
  }, [])
  return latest
}
