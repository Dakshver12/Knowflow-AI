import { describe, expect, it } from 'vitest'
import { filterByTitle, formatSessionTime, groupByDate } from './sessionGroups'

// Fixed "now": Wednesday 14 Jan 2026, 15:00 local time
const NOW = new Date(2026, 0, 14, 15, 0, 0)
const at = (y: number, m: number, d: number, h = 9) => new Date(y, m, d, h, 0, 0).toISOString()

describe('groupByDate', () => {
  it('buckets by local calendar day and keeps the incoming order', () => {
    const items = [
      { id: 1, title: 'a', updated_at: at(2026, 0, 14, 8) }, // today, earlier this morning
      { id: 2, title: 'b', updated_at: at(2026, 0, 13, 23) }, // yesterday late evening
      { id: 3, title: 'c', updated_at: at(2026, 0, 10) }, // 4 days ago
      { id: 4, title: 'd', updated_at: at(2026, 0, 7) }, // exactly 7 days ago
      { id: 5, title: 'e', updated_at: at(2026, 0, 6) }, // 8 days ago
      { id: 6, title: 'f', updated_at: at(2025, 5, 1) }, // last year
    ]
    const groups = groupByDate(items, NOW)
    expect(groups.map((g) => g.label)).toEqual(['Today', 'Yesterday', 'Previous 7 days', 'Earlier'])
    expect(groups.map((g) => g.items.map((i) => i.id))).toEqual([[1], [2], [3, 4], [5, 6]])
  })

  it('omits empty groups', () => {
    const groups = groupByDate([{ updated_at: at(2026, 0, 14, 1) }], NOW)
    expect(groups.map((g) => g.label)).toEqual(['Today'])
  })

  it('puts missing or unreadable timestamps under Earlier instead of crashing', () => {
    const groups = groupByDate([{ updated_at: null }, {}, { updated_at: 'not a date' }], NOW)
    expect(groups).toHaveLength(1)
    expect(groups[0].label).toBe('Earlier')
    expect(groups[0].items).toHaveLength(3)
  })

  it('treats a slightly-future timestamp (clock skew) as today', () => {
    const groups = groupByDate([{ updated_at: new Date(NOW.getTime() + 60_000).toISOString() }], NOW)
    expect(groups[0].label).toBe('Today')
  })
})

describe('formatSessionTime', () => {
  it('shows a time for today and yesterday', () => {
    expect(formatSessionTime(at(2026, 0, 14, 9), NOW)).toMatch(/9:00/)
    expect(formatSessionTime(at(2026, 0, 13, 17), NOW)).toMatch(/5:00/)
  })

  it('shows the date for older items, with the year only when it differs', () => {
    expect(formatSessionTime(at(2026, 0, 5), NOW)).toMatch(/Jan\s+5/)
    expect(formatSessionTime(at(2026, 0, 5), NOW)).not.toMatch(/2026/)
    expect(formatSessionTime(at(2025, 11, 30), NOW)).toMatch(/2025/)
  })

  it('returns an empty string for a missing date', () => {
    expect(formatSessionTime(undefined, NOW)).toBe('')
  })
})

describe('filterByTitle', () => {
  const items = [{ title: 'ERP modules overview' }, { title: 'Gradient descent' }]
  it('matches case-insensitively and ignores surrounding spaces', () => {
    expect(filterByTitle(items, '  erp ')).toEqual([items[0]])
  })
  it('returns everything for an empty query', () => {
    expect(filterByTitle(items, '')).toBe(items)
  })
  it('returns nothing when there is no match', () => {
    expect(filterByTitle(items, 'zzz')).toEqual([])
  })
})
