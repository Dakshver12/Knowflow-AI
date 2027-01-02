/** Date grouping and labels for the conversation list in the sidebar. */

export interface GroupedItems<T> {
  label: string
  items: T[]
}

type HasTimestamp = { updated_at?: string | null }

const DAY_MS = 24 * 60 * 60 * 1000

function startOfLocalDay(d: Date): number {
  return new Date(d.getFullYear(), d.getMonth(), d.getDate()).getTime()
}

/** Whole calendar days between `d` and `now` in the viewer's timezone (0 = today). */
function daysAgo(d: Date, now: Date): number {
  return Math.round((startOfLocalDay(now) - startOfLocalDay(d)) / DAY_MS)
}

function parse(value: string | null | undefined): Date | null {
  if (!value) return null
  const d = new Date(value)
  return Number.isNaN(d.getTime()) ? null : d
}

/**
 * Group items under Today / Yesterday / Previous 7 days / Earlier, keeping the incoming
 * order (the server already sorts by most recent activity). Empty groups are omitted.
 * Items with a missing or unreadable timestamp go under "Earlier".
 */
export function groupByDate<T extends HasTimestamp>(
  items: T[],
  now: Date = new Date(),
): GroupedItems<T>[] {
  const buckets: GroupedItems<T>[] = [
    { label: 'Today', items: [] },
    { label: 'Yesterday', items: [] },
    { label: 'Previous 7 days', items: [] },
    { label: 'Earlier', items: [] },
  ]
  for (const item of items) {
    const d = parse(item.updated_at)
    if (!d) {
      buckets[3].items.push(item)
      continue
    }
    const n = daysAgo(d, now)
    if (n <= 0) buckets[0].items.push(item) // includes small clock skew into the future
    else if (n === 1) buckets[1].items.push(item)
    else if (n <= 7) buckets[2].items.push(item)
    else buckets[3].items.push(item)
  }
  return buckets.filter((b) => b.items.length > 0)
}

/** Short label for a row: a time for today/yesterday, otherwise the date. */
export function formatSessionTime(value: string | null | undefined, now: Date = new Date()): string {
  const d = parse(value)
  if (!d) return ''
  if (daysAgo(d, now) <= 1) {
    return d.toLocaleTimeString([], { hour: 'numeric', minute: '2-digit' })
  }
  const sameYear = d.getFullYear() === now.getFullYear()
  return d.toLocaleDateString([], sameYear ? { month: 'short', day: 'numeric' } : { month: 'short', day: 'numeric', year: 'numeric' })
}

/** Case-insensitive title filter; an empty query returns everything. */
export function filterByTitle<T extends { title: string }>(items: T[], query: string): T[] {
  const q = query.trim().toLowerCase()
  if (!q) return items
  return items.filter((i) => i.title.toLowerCase().includes(q))
}
