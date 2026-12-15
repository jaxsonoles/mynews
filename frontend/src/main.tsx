import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { StrictMode } from "react"
import { createRoot } from "react-dom/client"

import "./index.css"
import App from "./App.tsx"
import { ThemeProvider } from "@/components/theme-provider.tsx"
import { connection } from "@/lib/http.ts"
import { followNewVersions } from "@/lib/new-version.ts"

const queryClient = new QueryClient({
  defaultOptions: {
    // "always": the browser's own online flag must not hold a request back, because the
    // service worker can answer from saved copies when there is no network at all.
    queries: { staleTime: 30_000, refetchOnWindowFocus: false, retry: 1, networkMode: "always" },
    mutations: { networkMode: "always" },
  },
})

connection.onReload((hadCopies) => {
  // Recent keeps its place, because its own button offers what is newer, unless it may
  // be showing a saved copy from before a save, a vote or a dismissal.
  queryClient.invalidateQueries({
    predicate: ({ queryKey, state }) =>
      hadCopies || !(queryKey[1] === "recent" && state.status === "success"),
  })
})

followNewVersions()

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <ThemeProvider defaultTheme="light">
      <QueryClientProvider client={queryClient}>
        <App />
      </QueryClientProvider>
    </ThemeProvider>
  </StrictMode>
)
