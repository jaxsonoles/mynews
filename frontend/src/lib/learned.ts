import type { LearnData } from "./api"

/**
 * The Learn page as it will be once a concept is marked learned: out of the lists to learn
 * and at the top of the shelf. Unchanged if the concept is not in either list.
 */
export function markLearned(data: LearnData, key: string, at: string): LearnData {
  const concept = [...data.concepts, ...(data.familiar ?? [])].find((c) => c.key === key)
  if (!concept) return data
  const card = {
    key: concept.key,
    name: concept.name,
    level: concept.level,
    wiki: concept.wiki,
    video_url: concept.video_url,
  }
  return {
    ...data,
    concepts: data.concepts.filter((c) => c.key !== key),
    familiar: (data.familiar ?? []).filter((c) => c.key !== key),
    learned: [{ ...card, learned_at: at }, ...(data.learned ?? []).filter((c) => c.key !== key)],
  }
}

/**
 * Off the shelf. Where it goes back to depends on whether the week's stories still name it,
 * which only the server knows, so the page is fetched again afterwards.
 */
export function unmarkLearned(data: LearnData, key: string): LearnData {
  return { ...data, learned: (data.learned ?? []).filter((c) => c.key !== key) }
}

/**
 * Undo one move that the server refused: the concept goes back to the list and place it had
 * in `before`, and every other concept stays as `current` has it. Restoring `before` whole
 * would also undo a second tap made while the first was still in flight.
 */
export function revert(current: LearnData, before: LearnData, key: string): LearnData {
  function place<T extends { key: string }>(now: T[] | undefined, then: T[] | undefined): T[] {
    const rest = (now ?? []).filter((c) => c.key !== key)
    const at = (then ?? []).findIndex((c) => c.key === key)
    return at < 0 ? rest : [...rest.slice(0, at), then![at], ...rest.slice(at)]
  }
  return {
    ...current,
    concepts: place(current.concepts, before.concepts),
    familiar: place(current.familiar, before.familiar),
    learned: place(current.learned, before.learned),
  }
}

/** The shelf entries whose name or explanation contains every word of `filter`. */
export function filterShelf<T extends { name: string; wiki: { title: string; extract: string } | null }>(
  shelf: T[],
  filter: string
): T[] {
  const words = filter.toLowerCase().split(/\s+/).filter(Boolean)
  if (words.length === 0) return shelf
  return shelf.filter((c) => {
    const text = [c.name, c.wiki?.title ?? "", c.wiki?.extract ?? ""].join(" ").toLowerCase()
    return words.every((w) => text.includes(w))
  })
}
