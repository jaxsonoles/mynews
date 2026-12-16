import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query"
import { useEffect, useState } from "react"

import { Kicker } from "@/components/kicker"
import { Notice, StoryListSkeleton } from "@/components/story-list"
import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Checkbox } from "@/components/ui/checkbox"
import { Label } from "@/components/ui/label"
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select"
import { notifyApi, type NotifyKind, type NotifyPrefs, type NotifySettings } from "@/lib/api"
import { timeAgo } from "@/lib/format"
import { localTimeZone, pushSupport, registration, resync, turnOff, turnOn } from "@/lib/push"

const KIND: Record<NotifyKind, { label: string; hint: string }> = {
  big: { label: "Big stories", hint: "When one event is covered by a dozen outlets or more." },
  problem: { label: "Your open problems", hint: "A new story that closely matches one of them." },
  idea: { label: "Today's idea", hint: "When the day's idea has been reviewed." },
  brief: { label: "The daily brief", hint: "When the morning brief is written." },
  system: {
    label: "Problems with MyNews",
    hint: "The claude CLI needs you to log in again, or a source has failed for a day.",
  },
}

const STATUS = { sent: "sent", sending: "sending", pending: "waiting", dropped: "not sent" } as const

const HOURS = Array.from({ length: 24 }, (_, h) => h)
const hourLabel = (h: number) => new Date(2000, 0, 1, h).toLocaleTimeString([], { hour: "numeric" })

export function Notifications() {
  const client = useQueryClient()
  const settings = useQuery({ queryKey: ["notifications"], queryFn: notifyApi.settings, refetchInterval: 60_000 })
  const refresh = () => client.invalidateQueries({ queryKey: ["notifications"] })
  const save = useMutation({ mutationFn: notifyApi.setPrefs, onSettled: refresh })

  if (settings.isPending) return <StoryListSkeleton rows={4} />
  if (settings.isError) return <Notice>Could not load the notification settings.</Notice>
  const s = settings.data
  const update = (change: Partial<NotifyPrefs>) => save.mutate({ ...s.prefs, ...change, tz: localTimeZone() })

  return (
    <div className="flex flex-col gap-8 py-4 lg:block lg:columns-[26rem] lg:gap-12 lg:*:mb-10 lg:*:break-inside-avoid">
      <ThisDevice settings={s} onChange={refresh} saveZone={() => update({})} />

      <section className="flex flex-col gap-3">
        <h2 className="text-xl leading-tight font-bold">What to send</h2>
        <p className="text-sm text-muted-foreground">
          At most {s.limits.per_day} a day and {s.limits.gap_minutes} minutes apart. What arrives in between comes
          as one notification.
        </p>
        <ul className="flex flex-col gap-3">
          {s.kinds.map((kind) => (
            <li key={kind} className="flex items-start gap-3">
              <Checkbox
                id={`notify-${kind}`}
                className="mt-0.5"
                checked={s.prefs.kinds[kind]}
                onCheckedChange={(on) => update({ kinds: { ...s.prefs.kinds, [kind]: on === true } })}
              />
              <Label htmlFor={`notify-${kind}`} className="flex-col items-start gap-1 leading-snug">
                <span>{KIND[kind].label}</span>
                <span className="font-normal text-muted-foreground">{KIND[kind].hint}</span>
              </Label>
            </li>
          ))}
        </ul>
      </section>

      <QuietHours prefs={s.prefs} onChange={update} />

      <Lately settings={s} />
    </div>
  )
}

function ThisDevice(props: { settings: NotifySettings; onChange: () => void; saveZone: () => void }) {
  const { settings: s } = props
  const support = pushSupport()
  const key = s.public_key
  // Fetched ahead, so a tap on Turn on goes straight to the permission prompt (see turnOn).
  const [reg, setReg] = useState<ServiceWorkerRegistration | null>(null)
  const [on, setOn] = useState<boolean | null>(null)
  const [error, setError] = useState("")
  const [testSent, setTestSent] = useState(false)

  useEffect(() => {
    if (support !== "ready" || !key) return
    let live = true
    registration()
      .then(async (r) => {
        if (!r || !live) return
        setReg(r)
        setOn(await resync(r, key).catch(() => false))
      })
      .catch(() => setOn(false))
    return () => {
      live = false
    }
  }, [support, key])

  const act = useMutation({
    mutationFn: async (what: "on" | "off" | "test") => {
      setError("")
      setTestSent(false)
      if (!reg || !key) return
      if (what === "on") {
        await turnOn(reg, key)
        props.saveZone() // quiet hours are kept in this device's time
        setOn(true)
      } else if (what === "off") {
        await turnOff(reg)
        setOn(false)
      } else {
        await notifyApi.test()
        setTestSent(true)
      }
    },
    onError: (e) => setError(e instanceof Error ? e.message : String(e)),
    onSettled: props.onChange,
  })

  return (
    <section className="flex flex-col gap-3">
      <h2 className="text-xl leading-tight font-bold">On this device</h2>
      {support === "install-first" && (
        <p className="text-sm">
          On an iPhone or iPad, add MyNews to the Home Screen first (Share, then Add to Home Screen), and open it
          from there. Safari only lets an installed app send notifications.
        </p>
      )}
      {support === "unsupported" && (
        <p className="text-sm">This browser cannot receive notifications from a web app.</p>
      )}
      {support === "ready" && !key && (
        <p className="text-sm text-destructive">
          Notifications are not set up on the server: it could not load its push key. The API's log says why.
        </p>
      )}
      {support === "ready" && key && (
        <>
          <p className="text-sm text-muted-foreground">
            {on === null
              ? "Checking…"
              : on
                ? "Notifications are on. They arrive even when the phone is off the tailnet; opening one needs it."
                : "Notifications are off on this device."}
          </p>
          <div className="flex flex-wrap gap-2">
            {on === false && (
              <Button size="sm" disabled={act.isPending} onClick={() => act.mutate("on")}>
                Turn on
              </Button>
            )}
            {on && (
              <>
                <Button size="sm" variant="outline" disabled={act.isPending} onClick={() => act.mutate("test")}>
                  Send a test
                </Button>
                <Button size="sm" variant="outline" disabled={act.isPending} onClick={() => act.mutate("off")}>
                  Turn off
                </Button>
              </>
            )}
          </div>
          {testSent && (
            <p className="text-sm text-muted-foreground">Asked for. It goes out on the worker's next pass, usually within a minute or two.</p>
          )}
          {error && <p className="text-sm text-destructive">{error}</p>}
        </>
      )}
      {s.devices.length > 0 && (
        <ul className="flex flex-col text-sm">
          {s.devices.map((d, i) => (
            <li key={i} className="flex items-baseline justify-between gap-3 py-1">
              <span>{d.device}</span>
              <span className="text-right text-muted-foreground">
                {d.last_error ? (
                  <span className="text-destructive">{d.last_error}</span>
                ) : (
                  `last delivered ${timeAgo(d.last_ok_at)}`
                )}
              </span>
            </li>
          ))}
        </ul>
      )}
    </section>
  )
}

function QuietHours({ prefs, onChange }: { prefs: NotifyPrefs; onChange: (change: Partial<NotifyPrefs>) => void }) {
  const quiet = prefs.quiet_start !== prefs.quiet_end
  return (
    <section className="flex flex-col gap-3">
      <h2 className="text-xl leading-tight font-bold">Quiet hours</h2>
      <div className="flex items-center gap-3">
        <Checkbox
          id="notify-quiet"
          checked={quiet}
          onCheckedChange={(v) => onChange(v === true ? { quiet_start: 22, quiet_end: 7 } : { quiet_start: 0, quiet_end: 0 })}
        />
        <Label htmlFor="notify-quiet" className="font-normal">
          Hold notifications overnight, and send what is still news in the morning.
        </Label>
      </div>
      {quiet && (
        <div className="flex items-center gap-2 text-sm">
          <span>From</span>
          <HourSelect label="Quiet from" value={prefs.quiet_start} onChange={(h) => onChange({ quiet_start: h })} />
          <span>until</span>
          <HourSelect label="Quiet until" value={prefs.quiet_end} onChange={(h) => onChange({ quiet_end: h })} />
        </div>
      )}
      {quiet && prefs.tz !== localTimeZone() && (
        <p className="text-sm text-muted-foreground">
          Kept in {prefs.tz}. Change either hour to use this device's time zone, {localTimeZone()}.
        </p>
      )}
    </section>
  )
}

function HourSelect(props: { label: string; value: number; onChange: (hour: number) => void }) {
  return (
    <Select value={String(props.value)} onValueChange={(v) => props.onChange(Number(v))}>
      <SelectTrigger size="sm" aria-label={props.label} className="w-28">
        <SelectValue />
      </SelectTrigger>
      <SelectContent>
        {HOURS.map((h) => (
          <SelectItem key={h} value={String(h)}>
            {hourLabel(h)}
          </SelectItem>
        ))}
      </SelectContent>
    </Select>
  )
}

function Lately({ settings: s }: { settings: NotifySettings }) {
  const last = s.last_push
  return (
    <section className="flex flex-col gap-3">
      <h2 className="text-xl leading-tight font-bold">Lately</h2>
      {last && last.failed > 0 && (
        <p className="text-sm">
          <Badge variant="destructive">Last delivery</Badge> {last.delivered} of {last.delivered + last.failed} devices
          took it {timeAgo(last.sent_at)}. {last.error}
        </p>
      )}
      {s.recent.length === 0 ? (
        <p className="text-sm text-muted-foreground">Nothing yet.</p>
      ) : (
        <ul className="flex flex-col divide-y">
          {s.recent.map((n) => (
            <li key={n.id} className="py-2">
              <Kicker
                parts={[
                  KIND[n.kind]?.label ?? n.kind,
                  n.status === "sent" ? `sent ${timeAgo(n.sent_at)}` : STATUS[n.status],
                  n.status !== "sent" && timeAgo(n.created_at),
                ]}
              />
              <a href={n.url} className="block leading-snug font-medium">
                {n.title}
              </a>
              <p className="text-sm text-muted-foreground">{n.body}</p>
            </li>
          ))}
        </ul>
      )}
    </section>
  )
}
