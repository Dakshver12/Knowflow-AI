import { Link } from 'react-router-dom'
import { CheckCircle2, FileUp, GraduationCap, Loader2, MessageSquare } from 'lucide-react'

interface OnboardingFlowBarProps {
  docCount: number
  isIndexing: boolean
  activePage: 'documents' | 'chat'
}

export function OnboardingFlowBar({
  docCount,
  isIndexing,
  activePage,
}: OnboardingFlowBarProps) {
  const hasDocs = docCount > 0
  const step1Done = hasDocs || isIndexing
  const step2Done = hasDocs && !isIndexing
  const step2Active = isIndexing

  return (
    <div
      className="rounded-xl border border-slate-200 bg-white p-3.5 shadow-sm dark:border-slate-800 dark:bg-slate-900"
      aria-label="Study workflow steps"
    >
      <div className="grid gap-3 sm:grid-cols-3">
        {/* Step 1 */}
        <Link
          to="/documents"
          className={`flex items-start gap-2.5 rounded-lg p-2 transition ${
            activePage === 'documents' && !step1Done
              ? 'bg-indigo-50 ring-1 ring-indigo-200 dark:bg-indigo-950/50 dark:ring-indigo-800'
              : 'hover:bg-slate-50 dark:hover:bg-slate-800/50'
          }`}
        >
          <span
            className={`mt-0.5 flex h-5 w-5 shrink-0 items-center justify-center rounded-full text-[11px] font-semibold ${
              step1Done
                ? 'bg-emerald-600 text-white'
                : 'bg-indigo-600 text-white'
            }`}
          >
            {step1Done ? <CheckCircle2 className="h-3.5 w-3.5" /> : '1'}
          </span>
          <div className="min-w-0">
            <p className="flex items-center gap-1.5 text-xs font-semibold text-slate-900 dark:text-slate-100">
              <FileUp className="h-3.5 w-3.5 text-indigo-600 dark:text-indigo-400" />
              Upload notes
            </p>
            <p className="mt-0.5 text-[11px] text-slate-500 dark:text-slate-400">
              {hasDocs
                ? `${docCount} file${docCount === 1 ? '' : 's'} added`
                : 'PDF, TXT, or Markdown'}
            </p>
          </div>
        </Link>

        {/* Step 2 */}
        <div
          className={`flex items-start gap-2.5 rounded-lg p-2 ${
            step2Active
              ? 'bg-indigo-50 ring-1 ring-indigo-200 dark:bg-indigo-950/50 dark:ring-indigo-800'
              : ''
          }`}
        >
          <span
            className={`mt-0.5 flex h-5 w-5 shrink-0 items-center justify-center rounded-full text-[11px] font-semibold ${
              step2Done
                ? 'bg-emerald-600 text-white'
                : step2Active
                  ? 'bg-indigo-600 text-white'
                  : 'bg-slate-200 text-slate-600 dark:bg-slate-700 dark:text-slate-300'
            }`}
          >
            {step2Done ? (
              <CheckCircle2 className="h-3.5 w-3.5" />
            ) : step2Active ? (
              <Loader2 className="h-3 w-3 animate-spin" />
            ) : (
              '2'
            )}
          </span>
          <div className="min-w-0">
            <p className="text-xs font-semibold text-slate-900 dark:text-slate-100">
              {step2Active ? 'Indexing…' : step2Done ? 'Ready to study' : 'Auto-indexed'}
            </p>
            <p className="mt-0.5 text-[11px] text-slate-500 dark:text-slate-400">
              {step2Active
                ? 'Extracting & embedding text'
                : step2Done
                  ? 'Searchable with citations'
                  : 'Text is chunked & embedded'}
            </p>
          </div>
        </div>

        {/* Step 3 */}
        <div
          className={`flex items-start gap-2.5 rounded-lg p-2 ${
            activePage === 'chat' && step2Done
              ? 'bg-indigo-50 ring-1 ring-indigo-200 dark:bg-indigo-950/50 dark:ring-indigo-800'
              : ''
          }`}
        >
          <span
            className={`mt-0.5 flex h-5 w-5 shrink-0 items-center justify-center rounded-full text-[11px] font-semibold ${
              step2Done
                ? 'bg-indigo-600 text-white'
                : 'bg-slate-200 text-slate-600 dark:bg-slate-700 dark:text-slate-300'
            }`}
          >
            3
          </span>
          <div className="min-w-0">
            <p className="text-xs font-semibold text-slate-900 dark:text-slate-100">
              Ask or quiz
            </p>
            <div className="mt-1 flex flex-wrap items-center gap-2 text-[11px]">
              <Link
                to="/chat"
                className="inline-flex items-center gap-1 font-medium text-indigo-600 hover:underline dark:text-indigo-400"
              >
                <MessageSquare className="h-3 w-3" />
                Chat
              </Link>
              <span className="text-slate-300 dark:text-slate-600">·</span>
              <Link
                to="/quiz"
                className="inline-flex items-center gap-1 font-medium text-indigo-600 hover:underline dark:text-indigo-400"
              >
                <GraduationCap className="h-3 w-3" />
                Quiz
              </Link>
            </div>
          </div>
        </div>
      </div>
    </div>
  )
}
