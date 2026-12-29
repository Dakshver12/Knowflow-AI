import { useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import { AlertTriangle, BarChart3, Terminal } from 'lucide-react'
import { ApiError, listEvalRuns } from '../api'
import { EvalCharts } from '../components/eval/EvalCharts'
import { RunComparisonTable } from '../components/eval/RunComparisonTable'
import { Skeleton } from '../components/Skeleton'
import type { EvalRunSummary } from '../types'

function isLikelyDryRun(run: EvalRunSummary): boolean {
  if (run.dry_run === true) return true
  if (run.dry_run === false) return false
  const g = run.groundedness['groundedness_score'] ?? 0
  const h = run.groundedness['hallucination_rate'] ?? 0
  const a = run.abstention.abstention_accuracy ?? 0
  const f = run.abstention.false_refusal_rate ?? 0
  return g === 0 && h === 0 && a === 0 && f === 0
}

function fmtPct(val: number | undefined): string {
  if (val === undefined || Number.isNaN(val)) return '—'
  return `${(val * 100).toFixed(1)}%`
}

export function EvalPage() {
  const [selectedIds, setSelectedIds] = useState<string[]>([])

  const runsQuery = useQuery({
    queryKey: ['eval-runs'],
    queryFn: listEvalRuns,
  })

  const toggleRun = (runId: string) => {
    setSelectedIds((prev) =>
      prev.includes(runId) ? prev.filter((id) => id !== runId) : [...prev, runId],
    )
  }

  const runs = runsQuery.data ?? []
  const selectedRuns = runs.filter((r) => selectedIds.includes(r.run_id))

  return (
    <div className="flex-1 overflow-y-auto p-4 sm:p-6">
      <div className="mx-auto max-w-6xl space-y-6">
        <div>
          <h1 className="text-xl font-semibold text-slate-900 dark:text-slate-100">
            Evaluation Dashboard
          </h1>
          <p className="mt-1 text-sm text-slate-600 dark:text-slate-400">
            Inspect retrieval, groundedness, and abstention metrics across saved runs. Select 2 or more runs to compare configs side by side.
          </p>
        </div>

        {runsQuery.isLoading && (
          <div className="space-y-4">
            <Skeleton className="h-44 w-full rounded-xl" />
            <div className="grid grid-cols-1 gap-4 xl:grid-cols-2">
              <Skeleton className="h-72 w-full rounded-xl" />
              <Skeleton className="h-72 w-full rounded-xl" />
            </div>
          </div>
        )}

        {runsQuery.isError && (
          <div className="rounded-xl border border-red-200 bg-red-50 p-4 text-sm text-red-800 dark:border-red-900/60 dark:bg-red-950/35 dark:text-red-200">
            Failed to load evaluation runs:{' '}
            {runsQuery.error instanceof ApiError
              ? runsQuery.error.detail
              : 'Backend unreachable.'}
          </div>
        )}

        {runsQuery.data && runs.length === 0 && (
          <div className="rounded-2xl border border-dashed border-slate-300 bg-white p-10 text-center dark:border-slate-700 dark:bg-slate-900">
            <BarChart3 className="mx-auto h-10 w-10 text-indigo-500" />
            <h2 className="mt-3 text-base font-semibold text-slate-900 dark:text-slate-100">
              No evaluation runs found
            </h2>
            <p className="mx-auto mt-1.5 max-w-md text-sm text-slate-600 dark:text-slate-400">
              Run the evaluation harness from the repository root to generate results under{' '}
              <code className="rounded bg-slate-100 px-1 py-0.5 font-mono text-xs dark:bg-slate-800">
                eval/results/
              </code>
              .
            </p>
            <div className="mx-auto mt-4 inline-flex items-center gap-2 rounded-lg bg-slate-900 px-4 py-2.5 font-mono text-xs text-slate-100 dark:bg-slate-950">
              <Terminal className="h-3.5 w-3.5 text-emerald-400" />
              python -m eval.run
            </div>
          </div>
        )}

        {runs.length > 0 && (
          <>
            <EvalCharts runs={runs} />

            {/* Side-by-side comparison */}
            {selectedRuns.length >= 2 && <RunComparisonTable runs={selectedRuns} />}

            {/* Runs table */}
            <section className="rounded-xl border border-slate-200 bg-white shadow-sm dark:border-slate-800 dark:bg-slate-900">
              <div className="flex items-center justify-between border-b border-slate-200 px-4 py-3 dark:border-slate-800">
                <h2 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
                  Saved Runs ({runs.length})
                </h2>
                {selectedIds.length > 0 && (
                  <button
                    type="button"
                    onClick={() => setSelectedIds([])}
                    className="text-xs font-medium text-indigo-600 hover:underline dark:text-indigo-400"
                  >
                    Clear selection ({selectedIds.length})
                  </button>
                )}
              </div>

              <div className="overflow-x-auto">
                <table className="w-full min-w-[780px] border-collapse text-left text-xs">
                  <thead>
                    <tr className="border-b border-slate-100 uppercase tracking-wide text-slate-500 dark:border-slate-800 dark:text-slate-400">
                      <th className="px-4 py-2.5 font-medium">Compare</th>
                      <th className="px-4 py-2.5 font-medium">Run</th>
                      <th className="px-4 py-2.5 font-medium">Recall@5</th>
                      <th className="px-4 py-2.5 font-medium">MRR</th>
                      <th className="px-4 py-2.5 font-medium">nDCG@5</th>
                      <th className="px-4 py-2.5 font-medium">Groundedness</th>
                      <th className="px-4 py-2.5 font-medium">Abstention</th>
                      <th className="px-4 py-2.5 font-medium">Avg Latency</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
                    {runs.map((run) => {
                      const dry = isLikelyDryRun(run)
                      const checked = selectedIds.includes(run.run_id)
                      return (
                        <tr
                          key={run.run_id}
                          className={
                            checked
                              ? 'bg-indigo-50/60 dark:bg-indigo-950/30'
                              : 'hover:bg-slate-50 dark:hover:bg-slate-800/40'
                          }
                        >
                          <td className="px-4 py-3">
                            <input
                              type="checkbox"
                              checked={checked}
                              onChange={() => toggleRun(run.run_id)}
                              aria-label={`Select ${run.run_id} for comparison`}
                              className="h-4 w-4 rounded accent-indigo-600"
                            />
                          </td>
                          <td className="px-4 py-3">
                            <div className="font-medium text-slate-900 dark:text-slate-100">
                              {run.name}
                            </div>
                            <div className="font-mono text-[10px] text-slate-500 dark:text-slate-400">
                              {run.run_id}
                            </div>
                            {dry && (
                              <span className="mt-1 inline-flex items-center gap-1 rounded-full border border-amber-300 bg-amber-100 px-2 py-0.5 text-[10px] font-medium text-amber-900 dark:border-amber-700 dark:bg-amber-900/50 dark:text-amber-200">
                                <AlertTriangle className="h-3 w-3" />
                                dry run: groundedness not meaningful
                              </span>
                            )}
                          </td>
                          <td className="px-4 py-3 font-mono">{fmtPct(run.retrieval['recall@5'])}</td>
                          <td className="px-4 py-3 font-mono">{fmtPct(run.retrieval['mrr'])}</td>
                          <td className="px-4 py-3 font-mono">{fmtPct(run.retrieval['ndcg@5'])}</td>
                          <td className="px-4 py-3 font-mono">
                            {fmtPct(run.groundedness['groundedness_score'])}
                          </td>
                          <td className="px-4 py-3 font-mono">
                            {fmtPct(run.abstention.abstention_accuracy)}
                          </td>
                          <td className="px-4 py-3 font-mono">
                            {run.latency_ms.avg_per_question !== undefined
                              ? `${run.latency_ms.avg_per_question.toFixed(1)} ms`
                              : '—'}
                          </td>
                        </tr>
                      )
                    })}
                  </tbody>
                </table>
              </div>
            </section>
          </>
        )}
      </div>
    </div>
  )
}
