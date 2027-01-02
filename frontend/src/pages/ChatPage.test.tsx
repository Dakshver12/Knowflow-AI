import { render, screen } from '@testing-library/react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { MemoryRouter, Route, Routes } from 'react-router-dom'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { ToastProvider } from '../hooks/useToast'
import { ChatPage } from './ChatPage'

vi.mock('../api', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../api')>()
  return {
    ...actual,
    listDocuments: vi.fn(),
    listIngestionJobs: vi.fn(),
    getSession: vi.fn(),
  }
})

import * as api from '../api'

const doc = {
  id: 1,
  filename: 'a.pdf',
  original_name: 'Training report.pdf',
  file_type: 'pdf',
  total_pages: 10,
  total_chunks: 40,
  created_at: '2026-01-01T00:00:00',
}

function renderChat(path = '/') {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  return render(
    <QueryClientProvider client={client}>
      <ToastProvider>
        <MemoryRouter initialEntries={[path]}>
          <Routes>
            <Route path="/" element={<ChatPage onCitationClick={vi.fn()} />} />
            <Route path="/chat/:sessionId" element={<ChatPage onCitationClick={vi.fn()} />} />
          </Routes>
        </MemoryRouter>
      </ToastProvider>
    </QueryClientProvider>,
  )
}

describe('ChatPage layout', () => {
  beforeEach(() => {
    window.HTMLElement.prototype.scrollIntoView = vi.fn()
    vi.mocked(api.listIngestionJobs).mockResolvedValue([])
  })

  it('vertically centres the welcome block on a new chat', async () => {
    vi.mocked(api.listDocuments).mockResolvedValue([doc])
    renderChat()
    await screen.findByText('Ask a question about your notes')
    expect(screen.getByTestId('chat-content').className).toContain('my-auto')
  })

  it('centres the upload prompt too when there are no documents', async () => {
    vi.mocked(api.listDocuments).mockResolvedValue([])
    renderChat()
    await screen.findByText('Start by uploading a document')
    expect(screen.getByTestId('chat-content').className).toContain('my-auto')
  })

  it('top-aligns an existing conversation so it scrolls normally', async () => {
    vi.mocked(api.listDocuments).mockResolvedValue([doc])
    vi.mocked(api.getSession).mockResolvedValue({
      id: 7,
      title: 'Earlier chat',
      messages: [
        {
          id: 1,
          role: 'user',
          content: 'What is covered?',
          rewritten_query: null,
          citations: [],
          is_refusal: false,
          input_tokens: 0,
          output_tokens: 0,
          latency_ms: 0,
        },
      ],
    })
    renderChat('/chat/7')
    await screen.findByText('What is covered?')
    expect(screen.getByTestId('chat-content').className).not.toContain('my-auto')
  })
})
