/** Returning to the app and a new version arriving within this long: reload right away. */
const JUST_OPENED_MS = 10_000

const typing = () =>
  [...document.querySelectorAll<HTMLInputElement | HTMLTextAreaElement>("input, textarea")].some(
    (field) => field.value !== ""
  )

/**
 * A home-screen app is resumed rather than reopened, so without this it would run the
 * old code until it is killed. Looks for a new version on every return, and reloads
 * into it only when that interrupts nothing: just after opening, or once out of sight.
 */
export function followNewVersions() {
  const workers = navigator.serviceWorker
  // No controller yet means this is the first visit, which already runs the new code.
  if (!workers?.controller) return
  let openedAt = Date.now()
  let outdated = false

  const reloadIfQuiet = () => {
    const quiet = document.hidden || Date.now() - openedAt < JUST_OPENED_MS
    if (!outdated || !quiet || typing()) return
    outdated = false
    window.location.reload()
  }
  workers.addEventListener("controllerchange", () => {
    outdated = true
    reloadIfQuiet()
  })
  document.addEventListener("visibilitychange", () => {
    if (!document.hidden) {
      openedAt = Date.now()
      workers.getRegistration().then((r) => r?.update()).catch(() => undefined)
    }
    reloadIfQuiet()
  })
}
