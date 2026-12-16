import assert from "node:assert/strict"
import { readFileSync } from "node:fs"
import { resolve } from "node:path"

import fc from "fast-check"
import { test } from "vitest"

import { keyBytes, sameKey } from "../src/lib/push.ts"

const base64url = (bytes: Uint8Array) =>
  Buffer.from(bytes).toString("base64").replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "")

test("a base64url key decodes to the bytes it encodes, padded or not", () => {
  fc.assert(
    fc.property(fc.uint8Array({ maxLength: 100 }), (bytes) => {
      const text = base64url(bytes)
      assert.deepEqual(Array.from(keyBytes(text)), Array.from(bytes))
      assert.deepEqual(Array.from(keyBytes(text + "=".repeat((4 - (text.length % 4)) % 4))), Array.from(bytes))
    })
  )
})

test("two keys are the same only byte for byte", () => {
  fc.assert(
    fc.property(fc.uint8Array({ maxLength: 70 }), fc.uint8Array({ maxLength: 70 }), (a, b) => {
      assert.equal(sameKey(a.slice().buffer, b), a.length === b.length && a.every((v, i) => v === b[i]))
      assert.equal(sameKey(a.slice().buffer, a), true)
    })
  )
  assert.equal(sameKey(null, new Uint8Array([1])), false)
})

/** The service worker's push file, run against a fake `self` that records what it is asked to do. */
function worker() {
  const listeners: Record<string, (e: unknown) => void> = {}
  const shown: { title: string; options: { body: string; data: { url: string } } }[] = []
  const opened: string[] = []
  const navigated: string[] = []
  const windows: { url: string; focus: () => Promise<void>; navigate: (u: string) => Promise<void> }[] = []
  const self = {
    location: { origin: "https://homeserver.example.ts.net:8444" },
    addEventListener: (name: string, fn: (e: unknown) => void) => (listeners[name] = fn),
    registration: {
      showNotification: async (title: string, options: (typeof shown)[number]["options"]) =>
        void shown.push({ title, options }),
    },
    clients: {
      matchAll: async () => windows,
      openWindow: async (url: string) => void opened.push(url),
    },
  }
  new Function("self", readFileSync(resolve(__dirname, "../public/push.js"), "utf8"))(self)
  const run = async (name: string, event: object) => {
    let done: Promise<unknown> = Promise.resolve()
    listeners[name]({ ...event, waitUntil: (p: Promise<unknown>) => (done = p) })
    await done
  }
  return { run, shown, opened, navigated, windows }
}

const pushOf = (data: unknown) => ({
  data: {
    json: () => {
      if (typeof data === "string") return JSON.parse(data)
      return data
    },
  },
})

test("whatever arrives, a notification is shown and its link stays in the app", async () => {
  await fc.assert(
    fc.asyncProperty(fc.oneof(fc.jsonValue(), fc.string(), fc.record({ title: fc.anything(), url: fc.string() })), async (data) => {
      const w = worker()
      await w.run("push", pushOf(data))
      assert.equal(w.shown.length, 1)
      const { title, options } = w.shown[0]
      assert.ok(typeof title === "string" && title.length > 0 && title.length <= 120)
      assert.ok(typeof options.body === "string" && options.body.length > 0)
      const url = options.data.url
      assert.ok(url.startsWith("/") && !url.startsWith("//") && !url.includes("\\"))
      assert.equal(new URL(url, "https://homeserver.example.ts.net:8444").origin, "https://homeserver.example.ts.net:8444")
    })
  )
})

test("a push with no data still shows something", async () => {
  const w = worker()
  await w.run("push", { data: null })
  assert.equal(w.shown[0].title, "MyNews")
})

test("tapping opens the app at the story, never another site", async () => {
  const w = worker()
  await w.run("notificationclick", { notification: { close() {}, data: { url: "/#read/42" } } })
  assert.deepEqual(w.opened, ["https://homeserver.example.ts.net:8444/#read/42"])
  for (const url of ["//evil.example/x", "/\t/evil.example/x", "/\n/evil.example", "/\\evil.example", "https://evil.example/", "javascript:alert(1)", 5]) {
    const v = worker()
    await v.run("notificationclick", { notification: { close() {}, data: { url } } })
    assert.deepEqual(v.opened, ["https://homeserver.example.ts.net:8444/"])
  }
})

test("tapping with the app already open moves that window instead of opening another", async () => {
  const w = worker()
  let focused = 0
  w.windows.push({
    url: "https://homeserver.example.ts.net:8444/#top",
    focus: async () => void focused++,
    navigate: async (u: string) => void w.navigated.push(u),
  })
  await w.run("notificationclick", { notification: { close() {}, data: { url: "/#ideas" } } })
  assert.equal(focused, 1)
  assert.deepEqual(w.navigated, ["https://homeserver.example.ts.net:8444/#ideas"])
  assert.deepEqual(w.opened, [])
})
