import assert from "node:assert/strict"
import fc from "fast-check"
import { test } from "vitest"

import type { LearnConcept, LearnData } from "../src/lib/api.ts"
import { filterShelf, markLearned, revert, unmarkLearned } from "../src/lib/learned.ts"

const concept = (key: string, level: LearnConcept["level"]): LearnConcept => ({
  key,
  name: key.toUpperCase(),
  level,
  wiki: null,
  video_url: "v",
  count: 1,
  stories: [],
})

const page = fc
  .uniqueArray(fc.tuple(fc.stringMatching(/^[a-e]{1,2}$/), fc.constantFrom(1, 2, 3, null), fc.boolean()), {
    selector: (t) => t[0],
    maxLength: 10,
  })
  .map((rows): LearnData => ({
    concepts: rows.filter(([, l, d]) => !d && l !== 1).map(([k, l]) => concept(k, l as LearnConcept["level"])),
    familiar: rows.filter(([, l, d]) => !d && l === 1).map(([k]) => concept(k, 1)),
    learned: rows.filter(([, , d]) => d).map(([k, l]) => ({ ...concept(k, l as LearnConcept["level"]), learned_at: "t" })),
    trends: { days: [], signals: [] },
    problems: [],
  }))

const keys = (d: LearnData) => [...d.concepts, ...(d.familiar ?? []), ...(d.learned ?? [])].map((c) => c.key)

test("marking a concept learned moves it to the shelf: nothing lost, nothing twice", () => {
  fc.assert(
    fc.property(page, fc.stringMatching(/^[a-f]{1,2}$/), (d, key) => {
      const after = markLearned(d, key, "now")
      assert.deepEqual([...keys(after)].sort(), [...keys(d)].sort())
      const wasToLearn = [...d.concepts, ...(d.familiar ?? [])].some((c) => c.key === key)
      if (wasToLearn) assert.equal(after.learned?.[0].key, key)
      else assert.equal(after, d)
      assert.deepEqual(markLearned(after, key, "now"), after) // idempotent
    })
  )
})

test("off the shelf removes only that concept", () => {
  fc.assert(
    fc.property(page, fc.stringMatching(/^[a-f]{1,2}$/), (d, key) => {
      const after = unmarkLearned(d, key)
      assert.deepEqual(
        after.learned?.map((c) => c.key),
        d.learned?.filter((c) => c.key !== key).map((c) => c.key)
      )
      assert.equal(after.concepts, d.concepts)
    })
  )
})

test("pages saved before the shelf existed still work", () => {
  const old: LearnData = { concepts: [concept("moe", 3)], trends: { days: [], signals: [] }, problems: [] }
  const after = markLearned(old, "moe", "now")
  assert.deepEqual(after.learned?.map((c) => c.key), ["moe"])
  assert.deepEqual(unmarkLearned(after, "moe").learned, [])
})

test("the shelf filter needs every word, in the name or the explanation, any case", () => {
  const shelf = [
    { name: "Repo rate", wiki: { title: "Repurchase agreement", extract: "A short-term loan backed by bonds." } },
    { name: "Mixture of experts", wiki: null },
  ]
  assert.deepEqual(filterShelf(shelf, "  ").length, 2)
  assert.deepEqual(filterShelf(shelf, "LOAN repo").map((c) => c.name), ["Repo rate"])
  assert.deepEqual(filterShelf(shelf, "experts mixture").map((c) => c.name), ["Mixture of experts"])
  assert.deepEqual(filterShelf(shelf, "loan experts"), [])
})

const where = (d: LearnData, key: string) =>
  d.concepts.some((c) => c.key === key)
    ? "learn"
    : (d.familiar ?? []).some((c) => c.key === key)
      ? "familiar"
      : (d.learned ?? []).some((c) => c.key === key)
        ? "learned"
        : "nowhere"

test("taps in flight that the server refuses leave each concept where the server has it", () => {
  const tap = fc.record({ key: fc.stringMatching(/^[a-e]{1,2}$/), learned: fc.boolean(), ok: fc.boolean() })
  fc.assert(
    // A concept's button is disabled while its own move is in flight, so the keys differ.
    fc.property(page, fc.uniqueArray(tap, { selector: (t) => t.key, maxLength: 6 }), (start, taps) => {
      // Every tap moves the page at once; then the answers come back, refusals undone in turn.
      let shown = start
      const befores: LearnData[] = []
      for (const t of taps) {
        befores.push(shown)
        shown = t.learned ? markLearned(shown, t.key, "now") : unmarkLearned(shown, t.key)
      }
      taps.forEach((t, i) => {
        if (!t.ok) shown = revert(shown, befores[i], t.key)
      })
      // The server applied only the taps it accepted.
      let server = start
      for (const t of taps) {
        if (t.ok) server = t.learned ? markLearned(server, t.key, "now") : unmarkLearned(server, t.key)
      }
      const all = new Set(keys(start))
      for (const key of all) {
        // A concept taken off the shelf leaves the page until it is fetched again, on both sides.
        assert.equal(where(shown, key), where(server, key), key)
      }
    })
  )
})
