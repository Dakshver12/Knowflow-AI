import { SlidersHorizontal, X } from 'lucide-react'
import type { QueryOverrides } from '../types'

interface AdvancedSettingsDrawerProps {
  open: boolean
  value: QueryOverrides
  onChange: (next: QueryOverrides) => void
  onClose: () => void
}

export function AdvancedSettingsDrawer({
  open,
  value,
  onChange,
  onClose,
}: AdvancedSettingsDrawerProps) {
  if (!open) return null

  return (
    <div
      className="border-t border-slate-200 bg-slate-50/90 px-4 py-3 dark:border-slate-800 dark:bg-slate-900/80"
      role="region"
      aria-label="Advanced retrieval settings"
    >
      <div className="mx-auto flex max-w-3xl flex-col gap-3">
        <div className="flex items-center justify-between">
          <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wide text-slate-600 dark:text-slate-300">
            <SlidersHorizontal className="h-3.5 w-3.5" />
            Query Retrieval Overrides
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close advanced settings"
            className="rounded p-1 text-slate-500 transition hover:bg-slate-200 hover:text-slate-800 dark:hover:bg-slate-800 dark:hover:text-slate-200"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
          <label className="flex flex-col gap-1 text-xs text-slate-700 dark:text-slate-300">
            <span className="flex items-center justify-between font-medium">
              <span>Top K</span>
              <span className="font-mono text-indigo-600 dark:text-indigo-400">
                {value.top_k}
              </span>
            </span>
            <input
              type="range"
              min={1}
              max={20}
              step={1}
              value={value.top_k}
              onChange={(e) => onChange({ ...value, top_k: Number(e.target.value) })}
              className="accent-indigo-600"
            />
          </label>

          <label className="flex flex-col gap-1 text-xs text-slate-700 dark:text-slate-300">
            <span className="flex items-center justify-between font-medium">
              <span>Min score</span>
              <span className="font-mono text-indigo-600 dark:text-indigo-400">
                {value.min_score.toFixed(2)}
              </span>
            </span>
            <input
              type="range"
              min={0}
              max={1}
              step={0.05}
              value={value.min_score}
              onChange={(e) => onChange({ ...value, min_score: Number(e.target.value) })}
              className="accent-indigo-600"
            />
          </label>

          <label className="flex items-center justify-between rounded-lg border border-slate-200 bg-white px-3 py-2 text-xs font-medium text-slate-700 dark:border-slate-700 dark:bg-slate-950 dark:text-slate-200">
            <span>Hybrid retrieval</span>
            <input
              type="checkbox"
              checked={value.use_hybrid}
              onChange={(e) => onChange({ ...value, use_hybrid: e.target.checked })}
              className="h-4 w-4 rounded accent-indigo-600"
            />
          </label>

          <label className="flex items-center justify-between rounded-lg border border-slate-200 bg-white px-3 py-2 text-xs font-medium text-slate-700 dark:border-slate-700 dark:bg-slate-950 dark:text-slate-200">
            <span>Cross-encoder reranker</span>
            <input
              type="checkbox"
              checked={value.use_reranker}
              onChange={(e) => onChange({ ...value, use_reranker: e.target.checked })}
              className="h-4 w-4 rounded accent-indigo-600"
            />
          </label>
        </div>
      </div>
    </div>
  )
}
