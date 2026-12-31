import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { describe, expect, it, vi } from 'vitest'
import { QuizQuestionCard } from './QuizQuestionCard'
import type { QuizQuestion } from '../types'

const citation = {
  chunk_id: 7,
  doc_id: 2,
  doc_name: 'bio.pdf',
  page: 3,
  snippet: 'Photosynthesis takes place in chloroplasts.',
}

const mcq: QuizQuestion = {
  id: 1,
  type: 'mcq',
  question: 'Where does photosynthesis mainly occur?',
  options: ['Chloroplasts', 'Mitochondria', 'Nucleus', 'Ribosomes'],
  answer: 'Chloroplasts',
  answer_index: 0,
  explanation: 'Chlorophyll in chloroplasts absorbs sunlight.',
  evidence: 'It takes place mainly in the chloroplasts',
  citation,
}

const short: QuizQuestion = {
  id: 2,
  type: 'short',
  question: 'What gas is released as a by-product?',
  options: null,
  answer: 'Oxygen',
  answer_index: null,
  explanation: 'Oxygen is released.',
  evidence: 'Oxygen is released as a by-product',
  citation,
}

describe('QuizQuestionCard', () => {
  it('hides the answer until an MCQ option is chosen, then reports correctness once', async () => {
    const user = userEvent.setup()
    const onMcqAnswered = vi.fn()
    render(
      <QuizQuestionCard
        question={mcq}
        index={0}
        onCitationClick={vi.fn()}
        onMcqAnswered={onMcqAnswered}
      />,
    )

    expect(screen.queryByText(/Chlorophyll in chloroplasts/)).toBeNull()

    await user.click(screen.getByRole('radio', { name: 'Mitochondria' }))
    expect(onMcqAnswered).toHaveBeenCalledWith(1, false)
    expect(screen.getByText(/Chlorophyll in chloroplasts/)).toBeTruthy()
    expect(screen.getByLabelText('Correct answer')).toBeTruthy()

    // Options are locked after answering
    const correct = screen.getByRole('radio', { name: /Chloroplasts/ })
    expect((correct as HTMLButtonElement).disabled).toBe(true)
    await user.click(correct)
    expect(onMcqAnswered).toHaveBeenCalledTimes(1)
  })

  it('reveals a short answer only after clicking Reveal answer', async () => {
    const user = userEvent.setup()
    render(<QuizQuestionCard question={short} index={1} onCitationClick={vi.fn()} />)

    expect(screen.queryByText('Oxygen')).toBeNull()
    await user.click(screen.getByRole('button', { name: 'Reveal answer' }))
    expect(screen.getByText('Oxygen')).toBeTruthy()
  })

  it('opens the source panel with the cited chunk', async () => {
    const user = userEvent.setup()
    const onCitationClick = vi.fn()
    render(<QuizQuestionCard question={short} index={1} onCitationClick={onCitationClick} />)

    await user.click(screen.getByRole('button', { name: 'Reveal answer' }))
    await user.click(screen.getByRole('button', { name: /bio\.pdf · p\.3/ }))
    expect(onCitationClick).toHaveBeenCalledWith(
      expect.objectContaining({ chunk_id: 7, doc_name: 'bio.pdf', page: 3, label: 2 }),
    )
  })
})
