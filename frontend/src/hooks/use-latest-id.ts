import { useEffect, useState } from "react"

/** The newest story id on the server, pushed over server-sent events. */
export function useLatestId(): number | null {
  const [latest, setLatest] = useState<number | null>(null)
  useEffect(() => {
    const stream = new EventSource("/api/stream")
    stream.onmessage = (e) => {
      try {
        const id = JSON.parse(e.data).latest_id
        if (typeof id === "number") setLatest(id)
      } catch {
        // ignore a malformed frame; the next one replaces it
      }
    }
    return () => stream.close()
  }, [])
  return latest
}
