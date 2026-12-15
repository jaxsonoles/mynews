// Imported by the generated service worker (see vite.config.ts).

// What the app needs to open without a connection. Saved at install, because the first
// visit loads all of this before the service worker is in charge.
const WARM = {
  "mynews-shell": ["/"],
  "mynews-api": ["/api/top", "/api/recent?limit=30", "/api/saved", "/api/brief", "/api/ideas"],
}

self.addEventListener("install", (event) => {
  event.waitUntil(
    Promise.all(
      Object.entries(WARM).map(async ([name, paths]) => {
        const cache = await caches.open(name)
        // One failure must not stop the install; the copy is saved on a later visit.
        await Promise.all(paths.map((path) => cache.add(path).catch(() => undefined)))
      })
    )
  )
})

// The first version cached the page itself and kept serving it. Remove that cache and
// reload the tabs it was showing.
self.addEventListener("activate", (event) => {
  event.waitUntil(
    (async () => {
      const old = (await caches.keys()).filter((name) => name.startsWith("workbox-precache"))
      if (old.length === 0) return
      await Promise.all(old.map((name) => caches.delete(name)))
      await self.clients.claim()
      const tabs = await self.clients.matchAll({ type: "window" })
      // Not awaited: the reload waits for this worker to finish activating.
      tabs.forEach((tab) => tab.navigate(tab.url).catch(() => undefined))
    })()
  )
})
