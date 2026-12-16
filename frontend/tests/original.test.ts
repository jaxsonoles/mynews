import assert from "node:assert/strict"
import { test } from "vitest"

import type { StoryItem } from "../src/lib/api.ts"
import { originalOf } from "../src/lib/original.ts"

const item = (domain: string): StoryItem => ({
  source: "s",
  url: `https://news.google.com/rss/articles/${domain}`,
  domain,
  title: "t",
  published_at: "2026-12-16T00:00:00Z",
  extra: {},
})
const story = { items: [item("reuters.com"), item("apnews.com")] }
const source = { item_id: 9, domain: "bbc.com", url: "https://bbc.com/a", published_at: "" }

test("a story with any link always has an original, whatever the reader managed", () => {
  for (const s of [null, undefined, source]) {
    for (const picked of [undefined, "apnews.com", "not-listed.com"]) {
      assert.ok(originalOf(story, s, picked)?.url)
    }
  }
})

test("the page that was read wins, then the outlet picked, then the most trusted", () => {
  assert.equal(originalOf(story, source, "apnews.com")?.url, "https://bbc.com/a")
  assert.equal(originalOf(story, null, "apnews.com")?.domain, "apnews.com")
  assert.equal(originalOf(story, null, "not-listed.com")?.domain, "reuters.com")
  assert.equal(originalOf(story, null)?.domain, "reuters.com")
})

test("nothing to link to is null, not a broken link", () => {
  assert.equal(originalOf(undefined), null)
  assert.equal(originalOf({ items: [] }, null), null)
})
