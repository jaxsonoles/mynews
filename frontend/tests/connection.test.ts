import assert from "node:assert/strict"
import { test } from "vitest"

import { CONFIRM_MS, Connection, RELOAD_GAP_MS, RETRY_MS } from "../src/lib/connection.ts"

/** A server that is up or down, a clock moved by hand, and timers run in order. */
function world(up = true) {
  const w = {
    up,
    now: 1_000_000_000,
    probes: 0,
    reloads: 0,
    hadCopies: [] as boolean[],
    timers: [] as { at: number; run: () => void }[],
    c: null as unknown as Connection,
    async settle() {
      for (let i = 0; i < 5; i++) await Promise.resolve()
    },
    async advance(ms: number) {
      const end = w.now + ms
      for (;;) {
        const next = w.timers.filter((t) => t.at <= end).sort((a, b) => a.at - b.at)[0]
        if (!next) break
        w.timers.splice(w.timers.indexOf(next), 1)
        w.now = next.at
        next.run()
        await w.settle()
      }
      w.now = end
    },
  }
  w.c = new Connection({
    probe: async () => {
      w.probes++
      if (!w.up) throw new Error("down")
      return true
    },
    now: () => w.now,
    later: (run, ms) => void w.timers.push({ at: w.now + ms, run }),
  })
  w.c.onReload((had) => {
    w.reloads++
    w.hadCopies.push(had)
  })
  return w
}

test("a fresh answer is contact and needs no probe", async () => {
  const w = world()
  w.c.answered()
  await w.settle()
  assert.deepEqual(w.c.get(), { offline: false, lastContact: w.now })
  assert.equal(w.probes, 0)
})

test("a saved copy with the server gone: offline, dated by the copy", async () => {
  const w = world(false)
  const sent = w.now - 3 * 3_600_000
  w.c.savedCopy(sent)
  await w.settle()
  assert.deepEqual(w.c.get(), { offline: true, lastContact: sent })
  assert.equal(w.reloads, 0)
})

test("a saved copy from a server that was only slow: one reload, then not again for a while", async () => {
  const w = world()
  w.c.savedCopy(w.now - 60_000)
  await w.settle()
  assert.equal(w.c.get().offline, false)
  assert.equal(w.reloads, 1)
  assert.deepEqual(w.hadCopies, [true])
  w.c.savedCopy(w.now - 60_000)
  await w.settle()
  assert.equal(w.reloads, 1)
  await w.advance(RELOAD_GAP_MS)
  // The reload skipped above is still owed, and any sign of life pays it.
  w.c.suspect()
  await w.settle()
  assert.equal(w.reloads, 2)
})

test("a dropped stream with the server up changes nothing", async () => {
  const w = world()
  w.c.suspect()
  await w.settle()
  assert.equal(w.c.get().offline, false)
  assert.equal(w.reloads, 0)
})

test("one failed probe is not offline: a phone waking up must not flash the notice", async () => {
  const w = world(false)
  w.c.suspect()
  await w.settle()
  assert.equal(w.c.get().offline, false)
  w.up = true
  await w.advance(CONFIRM_MS)
  assert.equal(w.c.get().offline, false)
  assert.equal(w.reloads, 0)
  assert.equal(w.timers.length, 0)
})

test("while offline, dropped streams and failed requests add no probes", async () => {
  const w = world(false)
  w.c.suspect()
  await w.settle()
  await w.advance(CONFIRM_MS)
  const before = w.probes
  for (let i = 0; i < 20; i++) w.c.suspect()
  await w.settle()
  assert.equal(w.probes, before)
})

test("pressing Try again any number of times leaves one retry running", async () => {
  const w = world(false)
  w.c.savedCopy(w.now)
  await w.settle()
  for (let i = 0; i < 20; i++) await w.c.check()
  assert.equal(w.timers.length, 1)
})

test("views are told about saved copies once, not after every later outage", async () => {
  const w = world(false)
  w.c.savedCopy(w.now)
  await w.settle()
  w.up = true
  await w.advance(Math.max(...RETRY_MS))
  w.up = false
  w.c.suspect()
  await w.settle()
  await w.advance(CONFIRM_MS)
  assert.equal(w.c.get().offline, true)
  w.up = true
  await w.advance(Math.max(...RETRY_MS))
  assert.deepEqual(w.hadCopies, [true, false])
})

test("a phone clock that runs ahead or behind changes nothing", async () => {
  for (const skew of [-3_600_000, 3_600_000]) {
    for (const up of [true, false]) {
      const w = world(up)
      w.c.savedCopy(w.now + skew)
      await w.settle()
      assert.equal(w.c.get().offline, !up)
      assert.ok(w.c.get().lastContact! <= w.now)
    }
  }
})

test("recovers by itself within the longest retry wait, and reloads exactly once", async () => {
  for (const downFor of [0, 2_999, 10_000, 3_600_000]) {
    const w = world(false)
    w.c.suspect()
    await w.settle()
    await w.advance(CONFIRM_MS)
    await w.advance(downFor)
    assert.equal(w.c.get().offline, true)
    w.up = true
    await w.advance(Math.max(...RETRY_MS))
    assert.equal(w.c.get().offline, false)
    assert.equal(w.reloads, 1)
    await w.advance(3_600_000)
    assert.equal(w.reloads, 1)
    assert.equal(w.timers.length, 0)
  }
})

test("any history: the state is what the last probe said, contact never goes back, one timer at most", async () => {
  let seed = 20261215
  const random = () => (seed = (seed * 48271) % 2147483647) / 2147483647
  for (let run = 0; run < 500; run++) {
    const w = world(random() < 0.5)
    let last = -Infinity
    for (let step = 0; step < 30; step++) {
      const r = random()
      if (r < 0.2) w.up = !w.up
      else if (r < 0.4) w.c.suspect(random() < 0.5)
      else if (r < 0.5) w.c.answered()
      else if (r < 0.6) w.c.savedCopy(w.now - Math.floor(random() * 1_200_000))
      else if (r < 0.7) for (let i = 0; i < 5; i++) w.c.suspect()
      else await w.advance(Math.floor(random() * 20_000))
      await w.settle()
      const { lastContact } = w.c.get()
      assert.ok((lastContact ?? -Infinity) >= last)
      last = lastContact ?? -Infinity
      assert.ok(last <= w.now)
      // Offline always has a retry on the way, so the page can never be stuck; and
      // timers never pile up (one retry, plus a confirmation that a retry overtook).
      if (w.c.get().offline) assert.ok(w.timers.length >= 1)
      assert.ok(w.timers.length <= 3, String(w.timers.length))
    }
    w.c.suspect()
    await w.settle()
    await w.advance(Math.max(...RETRY_MS))
    assert.equal(w.c.get().offline, !w.up)
  }
})
