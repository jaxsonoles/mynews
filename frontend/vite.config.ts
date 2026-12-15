import { resolve } from "node:path"
import tailwindcss from "@tailwindcss/vite"
import react from "@vitejs/plugin-react"
import { defineConfig } from "vite"
import { VitePWA } from "vite-plugin-pwa"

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
        importScripts: ["offline.js"],
        globPatterns: ["assets/*.{js,css}", "assets/geist-latin-wght-*.woff2"],
        navigateFallback: null,
        dontCacheBustURLsMatching: /^assets\//,
        runtimeCaching: [
          {
            urlPattern: ({ request }) => request.mode === "navigate",
            handler: "NetworkFirst",
            options: { cacheName: "mynews-shell", networkTimeoutSeconds: 3 },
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
        background_color: "#ffffff",
        theme_color: "#ffffff",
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
