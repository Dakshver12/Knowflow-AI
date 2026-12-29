import type { Citation } from '../types'

interface CitationChipProps {
  label: number
  citation: Citation
  onClick: (citation: Citation) => void
}

export function CitationChip({ label, citation, onClick }: CitationChipProps) {
  return (
    <button
      type="button"
      onClick={() => onClick(citation)}
      aria-label={`View source ${label}: ${citation.doc_name}, page ${citation.page}`}
      title={`${citation.doc_name} (p. ${citation.page})`}
      className="mx-0.5 inline-flex h-5 min-w-[1.25rem] items-center justify-center rounded-full border border-indigo-200 bg-indigo-50 px-1.5 align-baseline text-[11px] font-semibold leading-none text-indigo-700 transition hover:border-indigo-400 hover:bg-indigo-100 focus:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500 focus-visible:ring-offset-1 dark:border-indigo-800 dark:bg-indigo-950/70 dark:text-indigo-300 dark:hover:border-indigo-600 dark:hover:bg-indigo-900/60"
    >
      {label}
    </button>
  )
}
