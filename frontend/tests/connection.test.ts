import assert from "node:assert/strict"
import { test } from "vitest"

import { Connection, RELOAD_GAP_MS, RETRY_MS, SAVED_COPY_MS } from "../src/lib/connection.ts"

/** A server that is up or down, a clock moved by hand, and timers run in order. */
function world(up = true) {
  const w = {
    up,
    now: 1_000_000_000,
    probes: 0,
    reloads: 0,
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
  w.c.onReload(() => w.reloads++)
  return w
}

test("a fresh answer is contact and needs no probe", async () => {
  const w = world()
  w.c.answered(w.now)
  await w.settle()
  assert.deepEqual(w.c.get(), { offline: false, lastContact: w.now })
  assert.equal(w.probes, 0)
})

test("a saved copy with the server gone: offline, dated by the copy", async () => {
  const w = world(false)
  const sent = w.now - 3 * 3_600_000
  w.c.answered(sent)
  await w.settle()
  assert.deepEqual(w.c.get(), { offline: true, lastContact: sent })
  assert.equal(w.reloads, 0)
})

test("a saved copy from a server that was only slow: one reload, then not again for a while", async () => {
  const w = world()
  w.c.answered(w.now - SAVED_COPY_MS)
  await w.settle()
  assert.equal(w.c.get().offline, false)
  assert.equal(w.reloads, 1)
  w.c.answered(w.now - SAVED_COPY_MS)
  await w.settle()
  assert.equal(w.reloads, 1)
  await w.advance(RELOAD_GAP_MS)
  w.c.answered(w.now - SAVED_COPY_MS)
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

test("recovers by itself within the longest retry wait, and reloads exactly once", async () => {
  for (const downFor of [0, 2_999, 10_000, 3_600_000]) {
    const w = world(false)
    w.c.suspect()
    await w.settle()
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
      else if (r < 0.6) w.c.answered(w.now - Math.floor(random() * 10 * SAVED_COPY_MS))
      else if (r < 0.7) for (let i = 0; i < 5; i++) w.c.suspect()
      else await w.advance(Math.floor(random() * 20_000))
      await w.settle()
      const { lastContact } = w.c.get()
      assert.ok((lastContact ?? -Infinity) >= last)
      last = lastContact ?? -Infinity
      assert.ok(last <= w.now)
      assert.ok(w.timers.length <= 1)
      // Offline always has a retry on the way: the page can never be stuck.
      if (w.c.get().offline) assert.equal(w.timers.length, 1)
    }
    w.c.suspect()
    await w.settle()
    assert.equal(w.c.get().offline, !w.up)
  }
})
