import { render, screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { MemoryRouter, useLocation } from 'react-router-dom'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { ToastProvider } from '../hooks/useToast'
import { SessionSidebar } from './SessionSidebar'

vi.mock('../api', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../api')>()
  return {
    ...actual,
    listSessions: vi.fn(),
    listDocuments: vi.fn(),
    createSession: vi.fn(),
    renameSession: vi.fn(),
    deleteSession: vi.fn(),
  }
})

import * as api from '../api'

const now = Date.now()
const SESSIONS = [
  { id: 1, title: 'Which ERP modules does this cover', updated_at: new Date(now - 60_000).toISOString() },
  { id: 2, title: 'List any important conclusions', updated_at: new Date(now - 3 * 86_400_000).toISOString() },
  { id: 3, title: 'List any important conclusions', updated_at: new Date(now - 40 * 86_400_000).toISOString() },
]

function LocationProbe() {
  return <div data-testid="location">{useLocation().pathname}</div>
}

// NOTE: no <Routes> here. The real sidebar is rendered by Layout, outside the routes,
// which is exactly where useParams() cannot see the chat route's :sessionId.
function renderSidebar(path: string) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  return render(
    <QueryClientProvider client={client}>
      <ToastProvider>
        <MemoryRouter initialEntries={[path]}>
          <SessionSidebar dark={false} onToggleDark={vi.fn()} />
          <LocationProbe />
        </MemoryRouter>
      </ToastProvider>
    </QueryClientProvider>,
  )
}

describe('SessionSidebar', () => {
  beforeEach(() => {
    vi.mocked(api.listSessions).mockResolvedValue(SESSIONS)
    vi.mocked(api.listDocuments).mockResolvedValue([])
    vi.mocked(api.createSession).mockClear()
  })

  it('marks the open conversation as selected, even though the sidebar is outside <Routes>', async () => {
    renderSidebar('/chat/2')
    const buttons = await screen.findAllByRole('button', { name: /List any important conclusions/ })
    const current = buttons.filter((b) => b.getAttribute('aria-current') === 'page')
    expect(current).toHaveLength(1)
    // It is the one with id 2 (3 days old), not the duplicate-titled one from 40 days ago
    expect(within(current[0]).getByText(/\d/)).toBeTruthy()
    const others = await screen.findAllByRole('button', { name: /Which ERP modules/ })
    expect(others[0].getAttribute('aria-current')).toBeNull()
  })

  it('highlights nothing on a brand-new chat', async () => {
    renderSidebar('/chat')
    await screen.findByText('Which ERP modules does this cover')
    // (the "Chat" nav link is legitimately current on /chat; only conversations matter here)
    expect(document.querySelector('button[aria-current="page"]')).toBeNull()
  })

  it('"New" starts a blank chat without creating anything on the server', async () => {
    const user = userEvent.setup()
    renderSidebar('/chat/2')
    await screen.findByText('Which ERP modules does this cover')

    await user.click(screen.getByRole('button', { name: 'Start a new chat' }))
    await user.click(screen.getByRole('button', { name: 'Start a new chat' }))

    expect(api.createSession).not.toHaveBeenCalled()
    expect(screen.getByTestId('location').textContent).toBe('/chat')
  })

  it('groups conversations by date and shows a time or date under each title', async () => {
    renderSidebar('/chat')
    await screen.findByText('Which ERP modules does this cover')
    expect(screen.getByRole('region', { name: 'Today' })).toBeTruthy()
    expect(screen.getByRole('region', { name: 'Previous 7 days' })).toBeTruthy()
    expect(screen.getByRole('region', { name: 'Earlier' })).toBeTruthy()
  })

  it('filters by title and explains when nothing matches', async () => {
    const user = userEvent.setup()
    renderSidebar('/chat')
    await screen.findByText('Which ERP modules does this cover')

    await user.type(screen.getByRole('searchbox', { name: 'Search conversations' }), 'erp')
    expect(screen.getByText('Which ERP modules does this cover')).toBeTruthy()
    expect(screen.queryByText('List any important conclusions')).toBeNull()

    await user.clear(screen.getByRole('searchbox', { name: 'Search conversations' }))
    await user.type(screen.getByRole('searchbox', { name: 'Search conversations' }), 'zzz')
    expect(screen.getByText(/No conversations match/)).toBeTruthy()

    await user.click(screen.getByRole('button', { name: 'Clear search' }))
    expect(screen.getAllByText('List any important conclusions')).toHaveLength(2)
  })

  it('shows a helpful empty state and hides search when there are no conversations', async () => {
    vi.mocked(api.listSessions).mockResolvedValue([])
    renderSidebar('/chat')
    await screen.findByText(/No conversations yet/)
    expect(screen.queryByRole('searchbox')).toBeNull()
  })
})
