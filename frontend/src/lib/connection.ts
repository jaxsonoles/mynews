/**
 * Whether the server can be reached, worked out from what requests do.
 *
 * The phone reaches the server over Tailscale, so "the internet works" says nothing
 * here. A failed, slow or saved-copy response only raises a suspicion; a small probe
 * the service worker never answers settles it. While offline the probe repeats, and
 * when the server answers again the views are told to reload.
 */
export type ConnectionState = {
  offline: boolean
  /** When the server last answered, in ms; null if it never has on this device. */
  lastContact: number | null
}

export type Deps = {
  probe: () => Promise<boolean>
  now: () => number
  later: (run: () => void, ms: number) => void
}

/** A response this old was not sent just now: it is a copy saved on the device. */
export const SAVED_COPY_MS = 2 * 60_000
export const RETRY_MS = [3_000, 5_000, 10_000]
/** Between reloads for a server that was slow rather than gone, so they cannot loop. */
export const RELOAD_GAP_MS = 60_000

export class Connection {
  private state: ConnectionState = { offline: false, lastContact: null }
  private listeners = new Set<() => void>()
  private reloaders = new Set<() => void>()
  private probing: Promise<void> | null = null
  private wantsReload = false
  private retryPending = false
  private failures = 0
  private lastReload = -Infinity
  private deps: Deps

  constructor(deps: Deps) {
    this.deps = deps
  }

  get = () => this.state

  subscribe = (listener: () => void) => {
    this.listeners.add(listener)
    return () => void this.listeners.delete(listener)
  }

  /** Called when views hold old data and the server can be reached again. */
  onReload = (reload: () => void) => {
    this.reloaders.add(reload)
    return () => void this.reloaders.delete(reload)
  }

  /** A response arrived, sent by the server at `sentAt`: just now, or long ago and saved. */
  answered(sentAt: number | null) {
    const now = this.deps.now()
    if (sentAt === null || now - sentAt < SAVED_COPY_MS) return this.contact(now)
    this.contact(sentAt)
    this.wantsReload = true
    void this.check()
  }

  /** A request failed, hung, or a live stream dropped. */
  suspect(dataIsOld = false) {
    if (dataIsOld) this.wantsReload = true
    void this.check()
  }

  check(): Promise<void> {
    this.probing ??= this.deps.probe().then(
      (ok) => this.settle(ok),
      () => this.settle(false)
    )
    return this.probing
  }

  private settle(ok: boolean) {
    this.probing = null
    const now = this.deps.now()
    if (!ok) {
      this.set({ ...this.state, offline: true })
      this.scheduleRetry()
      return
    }
    const wasOffline = this.state.offline
    this.failures = 0
    this.set({ offline: false, lastContact: now })
    const due = wasOffline || (this.wantsReload && now - this.lastReload >= RELOAD_GAP_MS)
    this.wantsReload = false
    if (!due) return
    this.lastReload = now
    this.reloaders.forEach((reload) => reload())
  }

  private scheduleRetry() {
    if (this.retryPending) return
    this.retryPending = true
    const wait = RETRY_MS[Math.min(this.failures, RETRY_MS.length - 1)]
    this.failures += 1
    this.deps.later(() => {
      this.retryPending = false
      if (this.state.offline) void this.check()
    }, wait)
  }

  private contact(at: number) {
    if (at > (this.state.lastContact ?? -Infinity)) this.set({ ...this.state, lastContact: at })
  }

  private set(next: ConnectionState) {
    const same = next.offline === this.state.offline && next.lastContact === this.state.lastContact
    if (same) return
    this.state = next
    this.listeners.forEach((listener) => listener())
  }
}
