import { notifyApi } from "./api"

/** What this device can do. On an iPhone, notifications need the app on the Home Screen. */
export type PushSupport = "ready" | "install-first" | "unsupported"

export function pushSupport(): PushSupport {
  const capable = "serviceWorker" in navigator && "PushManager" in window && "Notification" in window
  if (capable) return "ready"
  const iOS = /iPhone|iPad|iPod/.test(navigator.userAgent)
  const standalone = window.matchMedia?.("(display-mode: standalone)").matches
  return iOS && !standalone ? "install-first" : "unsupported"
}

/** The server's public key, base64url, as the bytes `pushManager.subscribe` wants. */
export function keyBytes(base64url: string): Uint8Array<ArrayBuffer> {
  const b64 = base64url.replace(/-/g, "+").replace(/_/g, "/")
  const raw = atob(b64 + "=".repeat((4 - (b64.length % 4)) % 4))
  return Uint8Array.from(raw, (c) => c.charCodeAt(0))
}

export function sameKey(a: ArrayBuffer | null | undefined, b: Uint8Array): boolean {
  if (!a || a.byteLength !== b.byteLength) return false
  const x = new Uint8Array(a)
  return x.every((v, i) => v === b[i])
}

export async function registration(): Promise<ServiceWorkerRegistration | null> {
  return pushSupport() === "ready" ? navigator.serviceWorker.ready : null
}

/** Ask for permission and subscribe. Must start from a tap, with the registration already
 * in hand: Safari only lets `subscribe` through if little else happens between the tap
 * and the call. */
export async function turnOn(reg: ServiceWorkerRegistration, publicKey: string): Promise<PushSubscription> {
  const permission = await Notification.requestPermission()
  if (permission !== "granted") throw new Error("Notifications are blocked for this app in the device's settings.")
  const key = keyBytes(publicKey)
  let sub: PushSubscription
  try {
    sub = await reg.pushManager.subscribe({ userVisibleOnly: true, applicationServerKey: key })
  } catch (e) {
    // A subscription made with another server key is still there: replace it.
    const old = await reg.pushManager.getSubscription()
    if (!old || sameKey(old.options.applicationServerKey, key)) throw e
    await old.unsubscribe()
    sub = await reg.pushManager.subscribe({ userVisibleOnly: true, applicationServerKey: key })
  }
  await notifyApi.subscribe(sub.toJSON())
  return sub
}

export async function turnOff(reg: ServiceWorkerRegistration): Promise<void> {
  const sub = await reg.pushManager.getSubscription()
  if (!sub) return
  const endpoint = sub.endpoint
  await sub.unsubscribe()
  await notifyApi.unsubscribe(endpoint)
}

/** On each visit, tell the server this device's subscription again: it may have missed a
 * change made while the phone was off the tailnet. A subscription made with an old server
 * key can never be delivered to, so it is dropped here and on the server. Returns whether
 * this device is on. */
export async function resync(reg: ServiceWorkerRegistration, publicKey: string): Promise<boolean> {
  const sub = await reg.pushManager.getSubscription()
  if (!sub) return false
  if (!sameKey(sub.options.applicationServerKey, keyBytes(publicKey))) {
    await notifyApi.unsubscribe(sub.endpoint).catch(() => undefined)
    await sub.unsubscribe()
    return false
  }
  await notifyApi.subscribe(sub.toJSON())
  return true
}

export function localTimeZone(): string {
  return Intl.DateTimeFormat().resolvedOptions().timeZone || "UTC"
}
