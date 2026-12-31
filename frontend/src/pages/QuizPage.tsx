import { useState } from 'react'
import { Link, useSearchParams } from 'react-router-dom'
import { useMutation, useQuery } from '@tanstack/react-query'
import { AlertTriangle, GraduationCap, Loader2 } from 'lucide-react'
import { ApiError, generateQuiz, listDocuments } from '../api'
import { QuizQuestionCard } from '../components/QuizQuestionCard'
import { Skeleton } from '../components/Skeleton'
import { useToast } from '../hooks/useToast'
import type { Citation, QuizQuestionType, QuizResponse } from '../types'

interface QuizPageProps {
  onCitationClick: (citation: Citation) => void
}

const COUNT_OPTIONS = [3, 5, 8, 10]

export function QuizPage({ onCitationClick }: QuizPageProps) {
  const { pushToast } = useToast()
  const [searchParams] = useSearchParams()
  const initialDocParam = searchParams.get('doc')
  const [selectedDocs, setSelectedDocs] = useState<number[]>(() => {
    const parsed = initialDocParam ? Number(initialDocParam) : NaN
    return Number.isInteger(parsed) && parsed > 0 ? [parsed] : []
  })
  const [count, setCount] = useState(5)
  const [types, setTypes] = useState<QuizQuestionType[]>(['mcq', 'short'])
  const [quiz, setQuiz] = useState<QuizResponse | null>(null)
  const [results, setResults] = useState<Record<number, boolean>>({})
  const [runKey, setRunKey] = useState(0)

  const docsQuery = useQuery({ queryKey: ['documents'], queryFn: listDocuments })
  const docs = docsQuery.data ?? []
  const validDocIds = new Set(docs.map((d) => d.id))
  const activeSelectedDocs = selectedDocs.filter((id) => validDocIds.has(id))

  const mutation = useMutation({
    mutationFn: () =>
      generateQuiz({
        doc_ids: activeSelectedDocs.length > 0 ? activeSelectedDocs : undefined,
        num_questions: count,
        question_types: types,
      }),
    onSuccess: (data) => {
      setQuiz(data)
      setResults({})
      setRunKey((k) => k + 1)
      if (data.questions.length === 0) {
        pushToast('No valid questions could be generated. Try again.', 'error')
      }
    },
    onError: (err) => {
      pushToast(err instanceof ApiError ? err.detail : 'Failed to generate quiz.', 'error')
    },
  })

  const toggleDoc = (id: number) =>
    setSelectedDocs((prev) => (prev.includes(id) ? prev.filter((d) => d !== id) : [...prev, id]))

  const toggleType = (t: QuizQuestionType) =>
    setTypes((prev) => {
      if (prev.includes(t)) return prev.length === 1 ? prev : prev.filter((x) => x !== t)
      return [...prev, t]
    })

  const mcqTotal = quiz?.questions.filter((q) => q.type === 'mcq').length ?? 0
  const mcqAnswered = Object.keys(results).length
  const mcqCorrect = Object.values(results).filter(Boolean).length

  return (
    <div className="flex-1 overflow-y-auto p-4 sm:p-6">
      <div className="mx-auto max-w-3xl space-y-6">
        <div>
          <h1 className="text-xl font-semibold text-slate-900 dark:text-slate-100">Quiz</h1>
          <p className="mt-1 text-sm text-slate-600 dark:text-slate-400">
            Generate practice questions from your documents. Every question is checked against
            the source text: its evidence quote must appear word for word in the cited passage,
            otherwise the question is discarded.
          </p>
        </div>

        {docsQuery.isLoading && <Skeleton className="h-40 w-full rounded-xl" />}

        {!docsQuery.isLoading && docs.length === 0 && (
          <div className="rounded-2xl border border-dashed border-slate-300 bg-white p-10 text-center dark:border-slate-700 dark:bg-slate-900">
            <GraduationCap className="mx-auto h-8 w-8 text-slate-400" />
            <p className="mt-3 text-sm text-slate-600 dark:text-slate-400">
              Upload a document first to generate a quiz.
            </p>
            <Link
              to="/documents"
              className="mt-3 inline-block text-sm font-medium text-indigo-600 hover:underline dark:text-indigo-400"
            >
              Go to Documents
            </Link>
          </div>
        )}

        {docs.length > 0 && (
          <section
            className="space-y-4 rounded-xl border border-slate-200 bg-white p-4 shadow-sm dark:border-slate-800 dark:bg-slate-900"
            aria-label="Quiz settings"
          >
            <fieldset>
              <legend className="text-sm font-medium text-slate-900 dark:text-slate-100">
                Documents{' '}
                <span className="font-normal text-slate-500">
                  ({activeSelectedDocs.length === 0 ? 'all' : `${activeSelectedDocs.length} selected`})
                </span>
              </legend>
              <div className="mt-2 flex flex-wrap gap-2">
                {docs.map((d) => (
                  <label
                    key={d.id}
                    className="flex cursor-pointer items-center gap-2 rounded-lg border border-slate-200 px-3 py-1.5 text-sm text-slate-800 dark:border-slate-700 dark:text-slate-200"
                  >
                    <input
                      type="checkbox"
                      checked={activeSelectedDocs.includes(d.id)}
                      onChange={() => toggleDoc(d.id)}
                    />
                    {d.original_name}
                  </label>
                ))}
              </div>
            </fieldset>

            <div className="flex flex-wrap items-end gap-6">
              <div>
                <label
                  htmlFor="quiz-count"
                  className="block text-sm font-medium text-slate-900 dark:text-slate-100"
                >
                  Questions
                </label>
                <select
                  id="quiz-count"
                  value={count}
                  onChange={(e) => setCount(Number(e.target.value))}
                  className="mt-1 rounded-lg border border-slate-300 bg-white px-2 py-1.5 text-sm dark:border-slate-700 dark:bg-slate-950 dark:text-slate-100"
                >
                  {COUNT_OPTIONS.map((n) => (
                    <option key={n} value={n}>
                      {n}
                    </option>
                  ))}
                </select>
              </div>

              <fieldset>
                <legend className="text-sm font-medium text-slate-900 dark:text-slate-100">
                  Types
                </legend>
                <div className="mt-1 flex gap-3 text-sm text-slate-800 dark:text-slate-200">
                  <label className="flex items-center gap-1.5">
                    <input
                      type="checkbox"
                      checked={types.includes('mcq')}
                      onChange={() => toggleType('mcq')}
                    />
                    Multiple choice
                  </label>
                  <label className="flex items-center gap-1.5">
                    <input
                      type="checkbox"
                      checked={types.includes('short')}
                      onChange={() => toggleType('short')}
                    />
                    Short answer
                  </label>
                </div>
              </fieldset>

              <button
                type="button"
                onClick={() => mutation.mutate()}
                disabled={mutation.isPending}
                className="inline-flex items-center gap-2 rounded-lg bg-indigo-600 px-4 py-2 text-sm font-medium text-white hover:bg-indigo-500 focus:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500 disabled:opacity-60"
              >
                {mutation.isPending && <Loader2 className="h-4 w-4 animate-spin" />}
                {mutation.isPending ? 'Generating…' : quiz ? 'Generate new quiz' : 'Generate quiz'}
              </button>
            </div>
          </section>
        )}

        {mutation.isPending && (
          <div className="space-y-3">
            <Skeleton className="h-28 w-full rounded-xl" />
            <Skeleton className="h-28 w-full rounded-xl" />
          </div>
        )}

        {quiz && !mutation.isPending && (
          <section className="space-y-4" aria-label="Generated quiz">
            <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-slate-500 dark:text-slate-400">
              <span>
                {quiz.generated} of {quiz.requested} questions · {quiz.model} ·{' '}
                {(quiz.latency_ms / 1000).toFixed(1)}s
              </span>
              {mcqTotal > 0 && (
                <span className="font-medium text-slate-700 dark:text-slate-300" aria-live="polite">
                  MCQ score: {mcqCorrect}/{mcqAnswered} answered ({mcqTotal} total)
                </span>
              )}
            </div>

            {quiz.dropped > 0 && (
              <div className="flex items-start gap-2 rounded-xl border border-amber-200 bg-amber-50 p-3 text-xs text-amber-900 dark:border-amber-900/60 dark:bg-amber-950/30 dark:text-amber-200">
                <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" />
                <span>
                  {quiz.dropped} generated question{quiz.dropped === 1 ? ' was' : 's were'}{' '}
                  discarded because they failed validation (for example, the evidence quote was
                  not found in the source). Generate again for more.
                </span>
              </div>
            )}

            {quiz.questions.map((q, i) => (
              <QuizQuestionCard
                key={`${runKey}-${q.id}`}
                question={q}
                index={i}
                onCitationClick={onCitationClick}
                onMcqAnswered={(id, correct) =>
                  setResults((prev) => (id in prev ? prev : { ...prev, [id]: correct }))
                }
              />
            ))}
          </section>
        )}
      </div>
    </div>
  )
}
