import { useState } from 'react'
import { BookOpen, CheckCircle2, XCircle } from 'lucide-react'
import type { Citation, QuizQuestion } from '../types'

interface QuizQuestionCardProps {
  question: QuizQuestion
  index: number
  onCitationClick: (citation: Citation) => void
  /** Called once when an MCQ is answered, so the page can keep a score. */
  onMcqAnswered?: (questionId: number, correct: boolean) => void
}

export function QuizQuestionCard({
  question,
  index,
  onCitationClick,
  onMcqAnswered,
}: QuizQuestionCardProps) {
  const [selected, setSelected] = useState<number | null>(null)
  const [shortDraft, setShortDraft] = useState('')
  const [revealed, setRevealed] = useState(false)

  const isMcq = question.type === 'mcq'
  const answered = isMcq ? selected !== null : revealed

  const choose = (optionIndex: number) => {
    if (selected !== null) return
    setSelected(optionIndex)
    onMcqAnswered?.(question.id, optionIndex === question.answer_index)
  }

  const openSource = () =>
    onCitationClick({
      label: index + 1,
      chunk_id: question.citation.chunk_id,
      doc_id: question.citation.doc_id,
      doc_name: question.citation.doc_name,
      page: question.citation.page,
      snippet: question.citation.snippet,
    })

  return (
    <article
      className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm dark:border-slate-800 dark:bg-slate-900"
      aria-label={`Question ${index + 1}`}
    >
      <div className="mb-2 flex items-center justify-between text-xs text-slate-500 dark:text-slate-400">
        <span className="font-semibold uppercase tracking-wide">
          Question {index + 1} · {isMcq ? 'Multiple choice' : 'Short answer'}
        </span>
      </div>
      <p className="text-sm font-medium text-slate-900 dark:text-slate-100">{question.question}</p>

      {isMcq && question.options && (
        <ul className="mt-3 space-y-2" role="radiogroup" aria-label="Answer options">
          {question.options.map((option, i) => {
            const isCorrect = i === question.answer_index
            const isChosen = i === selected
            let style =
              'border-slate-200 hover:border-indigo-400 dark:border-slate-700 dark:hover:border-indigo-500'
            if (selected !== null) {
              if (isCorrect) {
                style =
                  'border-green-500 bg-green-50 dark:border-green-600 dark:bg-green-950/30'
              } else if (isChosen) {
                style = 'border-red-500 bg-red-50 dark:border-red-600 dark:bg-red-950/30'
              } else {
                style = 'border-slate-200 opacity-70 dark:border-slate-700'
              }
            }
            return (
              <li key={i}>
                <button
                  type="button"
                  role="radio"
                  aria-checked={isChosen}
                  disabled={selected !== null}
                  onClick={() => choose(i)}
                  className={`flex w-full items-center justify-between gap-3 rounded-lg border px-3 py-2 text-left text-sm text-slate-800 transition focus:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500 dark:text-slate-200 ${style}`}
                >
                  <span>{option}</span>
                  {selected !== null && isCorrect && (
                    <CheckCircle2 className="h-4 w-4 shrink-0 text-green-600" aria-label="Correct answer" />
                  )}
                  {selected !== null && isChosen && !isCorrect && (
                    <XCircle className="h-4 w-4 shrink-0 text-red-600" aria-label="Your answer, incorrect" />
                  )}
                </button>
              </li>
            )
          })}
        </ul>
      )}

      {!isMcq && (
        <div className="mt-3 space-y-2">
          <label className="sr-only" htmlFor={`short-${question.id}`}>
            Your answer
          </label>
          <textarea
            id={`short-${question.id}`}
            value={shortDraft}
            onChange={(e) => setShortDraft(e.target.value)}
            disabled={revealed}
            rows={2}
            placeholder="Type your answer, then reveal the model answer to compare."
            className="w-full rounded-lg border border-slate-300 bg-white p-2 text-sm text-slate-900 focus:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500 dark:border-slate-700 dark:bg-slate-950 dark:text-slate-100"
          />
          {!revealed && (
            <button
              type="button"
              onClick={() => setRevealed(true)}
              className="rounded-lg bg-indigo-600 px-3 py-1.5 text-sm font-medium text-white hover:bg-indigo-500 focus:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500"
            >
              Reveal answer
            </button>
          )}
        </div>
      )}

      {answered && (
        <div className="mt-4 space-y-2 border-t border-slate-200 pt-3 text-sm dark:border-slate-800">
          {!isMcq && (
            <p className="text-slate-800 dark:text-slate-200">
              <span className="font-semibold">Answer: </span>
              {question.answer}
            </p>
          )}
          {question.explanation && (
            <p className="text-slate-700 dark:text-slate-300">{question.explanation}</p>
          )}
          <blockquote className="border-l-2 border-indigo-400 pl-3 text-xs italic text-slate-600 dark:text-slate-400">
            “{question.evidence}”
          </blockquote>
          <button
            type="button"
            onClick={openSource}
            className="inline-flex items-center gap-1.5 rounded-md border border-slate-300 px-2 py-1 text-xs font-medium text-slate-700 hover:bg-slate-100 focus:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500 dark:border-slate-700 dark:text-slate-300 dark:hover:bg-slate-800"
          >
            <BookOpen className="h-3.5 w-3.5" />
            {question.citation.doc_name} · p.{question.citation.page}
          </button>
        </div>
      )}
    </article>
  )
}
