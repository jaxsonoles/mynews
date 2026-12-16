import { resolve } from "node:path"
import tailwindcss from "@tailwindcss/vite"
import react from "@vitejs/plugin-react"
import { defineConfig } from "vite"
import { VitePWA } from "vite-plugin-pwa"

/** Marks an answer that came from the phone's own copies (read in src/lib/http.ts). */
const markSavedCopy = {
  cachedResponseWillBeUsed: async ({ cachedResponse }: { cachedResponse?: Response }) => {
    if (!cachedResponse) return null
    const headers = new Headers(cachedResponse.headers)
    headers.set("x-saved-copy", "1")
    return new Response(cachedResponse.body, { status: cachedResponse.status, headers })
  },
}

/** The proxy's own error page while the app restarts counts as no answer. */
const proxyErrorIsFailure = {
  fetchDidSucceed: async ({ response }: { response: Response }) => {
    if (response.status >= 502 && response.status <= 504) throw new Error("app not running")
    return response
  },
}

// https://vite.dev/config/
export default defineConfig({
  plugins: [
    react(),
    tailwindcss(),
    VitePWA({
      registerType: "autoUpdate",
      // Not a separate file: fetching one would block the page while the server hangs.
      injectRegister: "inline",
      includeAssets: [],
      includeManifestIcons: false,
      // Network first, always: a saved copy is used only when the server does not answer,
      // so a deploy shows on the next load. Never precache index.html: the first version
      // did, and phones kept showing it. `offline.js` clears that one out.
      workbox: {
        cacheId: "mynews",
        // A new version takes over at once. The plugin sets these itself only when
        // injectRegister is "auto"; without them a phone keeps the old version for as
        // long as any tab stays open.
        skipWaiting: true,
        clientsClaim: true,
        importScripts: ["offline.js", "push.js"],
        globPatterns: ["assets/*.{js,css}", "assets/source-serif-4-latin-wght-*.woff2"],
        navigateFallback: null,
        dontCacheBustURLsMatching: /^assets\//,
        runtimeCaching: [
          {
            urlPattern: ({ request }) => request.mode === "navigate",
            handler: "NetworkFirst",
            options: { cacheName: "mynews-shell", networkTimeoutSeconds: 3, plugins: [proxyErrorIsFailure] },
          },
          {
            // The files of whichever version the saved page belongs to, so the two always
            // match even if a newer service worker is only half installed.
            urlPattern: /\/assets\//,
            handler: "CacheFirst",
            options: { cacheName: "mynews-assets", expiration: { maxEntries: 40 } },
          },
          {
            // Only what is worth reading offline. Never the health probe or the stream.
            urlPattern:
              /\/api\/(top|recent|saved|brief|learn|ideas|signals|profile|stories\/\d+\/read)(\?[^/]*)?$/,
            handler: "NetworkFirst",
            options: {
              cacheName: "mynews-api",
              networkTimeoutSeconds: 4,
              expiration: { maxEntries: 150, maxAgeSeconds: 7 * 24 * 3600 },
              cacheableResponse: { statuses: [200] },
              plugins: [markSavedCopy, proxyErrorIsFailure],
            },
          },
        ],
      },
      manifest: {
        name: "MyNews",
        short_name: "MyNews",
        description: "Personal news intelligence",
        display: "standalone",
        start_url: "/",
        background_color: "#f5efe2",
        theme_color: "#f5efe2",
        icons: [
          { src: "pwa-192x192.png", sizes: "192x192", type: "image/png" },
          { src: "pwa-512x512.png", sizes: "512x512", type: "image/png" },
          { src: "maskable-icon-512x512.png", sizes: "512x512", type: "image/png", purpose: "maskable" },
        ],
      },
    }),
  ],
  resolve: {
    alias: {
      "@": resolve(import.meta.dirname, "./src"),
    },
  },
  server: { proxy: { "/api": "http://127.0.0.1:8940" } },
})
