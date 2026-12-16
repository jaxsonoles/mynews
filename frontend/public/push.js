// Imported by the generated service worker (see vite.config.ts): notifications sent by
// the worker on homeserver (mynews/notify.py), relayed by the phone's push service.

/** A path in this app, or the front page. A notification can never open another site. */
function inApp(url) {
  if (typeof url !== "string" || !url.startsWith("/")) return "/"
  try {
    // Resolved, then checked: the URL parser drops tabs and newlines, so "/\t/evil" is "//evil".
    const resolved = new URL(url, self.location.origin)
    if (resolved.origin !== self.location.origin) return "/"
    return resolved.pathname + resolved.search + resolved.hash
  } catch {
    return "/"
  }
}

function text(value, limit) {
  return typeof value === "string" ? value.slice(0, limit) : ""
}

self.addEventListener("push", (event) => {
  // Every push must show something: Safari withdraws permission from a page that
  // receives one and shows nothing. So a message that cannot be read still says so.
  let msg = {}
  try {
    msg = event.data ? event.data.json() : {}
  } catch {
    msg = {}
  }
  if (msg === null || typeof msg !== "object") msg = {}
  const title = text(msg.title, 120) || "MyNews"
  event.waitUntil(
    self.registration.showNotification(title, {
      body: text(msg.body, 700) || "Something new in MyNews.",
      tag: text(msg.tag, 40) || "mynews",
      icon: "/pwa-192x192.png",
      badge: "/pwa-64x64.png",
      data: { url: inApp(msg.url) },
    })
  )
})

self.addEventListener("notificationclick", (event) => {
  event.notification.close()
  const target = new URL(inApp(event.notification.data && event.notification.data.url), self.location.origin).href
  event.waitUntil(
    (async () => {
      const open = await self.clients.matchAll({ type: "window", includeUncontrolled: true })
      const mine = open.find((c) => new URL(c.url).origin === self.location.origin)
      if (mine) {
        await mine.focus()
        // Off the tailnet the app opens its saved copies; the hash still picks the page.
        if ("navigate" in mine) return mine.navigate(target).catch(() => undefined)
        return undefined
      }
      return self.clients.openWindow(target)
    })()
  )
})

// The browser replaced the subscription (keys rotated, or it expired): tell the server
// the new one. Off the tailnet this fails, and the settings page re-sends it on its next
// visit, so nothing is lost but the notifications in between.
self.addEventListener("pushsubscriptionchange", (event) => {
  event.waitUntil(
    (async () => {
      const old = event.oldSubscription
      const key = old && old.options && old.options.applicationServerKey
      const next =
        event.newSubscription ||
        (key ? await self.registration.pushManager.subscribe({ userVisibleOnly: true, applicationServerKey: key }) : null)
      if (!next) return
      await fetch("/api/notifications/subscription", {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(next.toJSON()),
      }).catch(() => undefined)
    })()
  )
})
