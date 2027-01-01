import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { describe, expect, it, vi } from 'vitest'
import { MessageBubble } from './MessageBubble'
import type { Citation, UiMessage } from '../types'

const sampleCitation: Citation = {
  label: 1,
  chunk_id: 42,
  doc_id: 3,
  doc_name: 'attention.pdf',
  page: 5,
  snippet: 'Scaled dot-product attention divides by sqrt(d_k).',
}

describe('MessageBubble', () => {
  it('renders [n] markers as focusable clickable citation chips', async () => {
    const user = userEvent.setup()
    const onCitationClick = vi.fn()
    const message: UiMessage = {
      id: 'm1',
      role: 'assistant',
      content: 'Attention scales dot products by sqrt(d_k) [1].',
      citations: [sampleCitation],
      isRefusal: false,
      streaming: false,
      originalQuery: 'How does attention scale?',
      rewrittenQuery: 'How does scaled dot-product attention scale?',
      inputTokens: 120,
      outputTokens: 32,
      latencyMs: 410,
      model: 'claude-test',
      cacheHit: true,
    }

    render(<MessageBubble message={message} onCitationClick={onCitationClick} />)

    const chips = screen.getAllByRole('button', {
      name: /View source 1: attention\.pdf, page 5/i,
    })
    expect(chips.length).toBeGreaterThanOrEqual(1)
    await user.click(chips[0])
    expect(onCitationClick).toHaveBeenCalledWith(sampleCitation)

    expect(screen.getByText('410 ms')).toBeInTheDocument()
    expect(screen.getByText('120 in / 32 out')).toBeInTheDocument()
    expect(screen.getByText('claude-test')).toBeInTheDocument()
    expect(screen.getByText('Cache hit')).toBeInTheDocument()
    expect(
      screen.getByText(/Rewritten query: “How does scaled dot-product attention scale\?”/),
    ).toBeInTheDocument()
  })

  it('does not treat code spans containing [1] as citation chips', () => {
    const onCitationClick = vi.fn()
    const message: UiMessage = {
      id: 'm2',
      role: 'assistant',
      content: 'Index an array like `items[1]` while citing [1].',
      citations: [sampleCitation],
      isRefusal: false,
      streaming: false,
    }

    render(<MessageBubble message={message} onCitationClick={onCitationClick} />)

    // One inline chip + one in the Sources footer (not inside <code>)
    expect(screen.getByText('items[1]').tagName).toBe('CODE')
    expect(
      screen.getAllByRole('button', { name: /View source 1:/i }),
    ).toHaveLength(2)
  })

  it('renders a distinct refusal state when isRefusal is true', () => {
    const message: UiMessage = {
      id: 'm3',
      role: 'assistant',
      content: "I can't find this in your documents.",
      citations: [],
      isRefusal: true,
      streaming: false,
    }

    render(<MessageBubble message={message} onCitationClick={vi.fn()} />)

    expect(screen.getByText('Not found in your documents')).toBeInTheDocument()
    expect(
      screen.getByText("I can't find this in your documents."),
    ).toBeInTheDocument()
  })
  it('warns when an answer was cut off at the output limit', () => {
    const base: UiMessage = {
      id: 'm2',
      role: 'assistant',
      content: 'Photosynthesis has three stages: the light reactions, electron',
      citations: [],
      isRefusal: false,
      streaming: false,
    }
    const { rerender } = render(
      <MessageBubble message={{ ...base, truncated: true }} onCitationClick={vi.fn()} />,
    )
    expect(screen.getByRole('status').textContent).toMatch(/cut off/i)
    expect(screen.getByRole('status').textContent).toMatch(/LLM_MAX_TOKENS/)

    rerender(<MessageBubble message={{ ...base, truncated: false }} onCitationClick={vi.fn()} />)
    expect(screen.queryByRole('status')).toBeNull()
  })
})
