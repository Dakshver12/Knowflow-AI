import type { EvalRunSummary } from '../../types'

interface RunComparisonTableProps {
  runs: EvalRunSummary[]
}

function fmtPct(val: number | undefined): string {
  if (val === undefined || Number.isNaN(val)) return '—'
  return `${(val * 100).toFixed(1)}%`
}

function fmtVal(val: string | number | boolean | null | undefined): string {
  if (val === undefined || val === null) return '—'
  if (typeof val === 'boolean') return val ? 'true' : 'false'
  return String(val)
}

export function RunComparisonTable({ runs }: RunComparisonTableProps) {
  if (runs.length < 2) return null

  const configKeys = Array.from(
    new Set(runs.flatMap((r) => Object.keys(r.config ?? {}))),
  ).sort()

  const metricRows: Array<{ label: string; value: (r: EvalRunSummary) => string }> = [
    { label: 'Recall@1', value: (r) => fmtPct(r.retrieval['recall@1']) },
    { label: 'Recall@3', value: (r) => fmtPct(r.retrieval['recall@3']) },
    { label: 'Recall@5', value: (r) => fmtPct(r.retrieval['recall@5']) },
    { label: 'MRR', value: (r) => fmtPct(r.retrieval['mrr']) },
    { label: 'nDCG@5', value: (r) => fmtPct(r.retrieval['ndcg@5']) },
    { label: 'Groundedness', value: (r) => fmtPct(r.groundedness['groundedness_score']) },
    { label: 'Hallucination rate', value: (r) => fmtPct(r.groundedness['hallucination_rate']) },
    { label: 'Abstention accuracy', value: (r) => fmtPct(r.abstention.abstention_accuracy) },
    {
      label: 'Avg latency (ms)',
      value: (r) =>
        r.latency_ms.avg_per_question !== undefined
          ? r.latency_ms.avg_per_question.toFixed(1)
          : '—',
    },
    {
      label: 'Tokens (in / out)',
      value: (r) => `${r.tokens.total_input ?? 0} / ${r.tokens.total_output ?? 0}`,
    },
  ]

  return (
    <section className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm dark:border-slate-800 dark:bg-slate-900">
      <div className="mb-3">
        <h3 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
          Side-by-Side Comparison ({runs.length} runs)
        </h3>
        <p className="text-xs text-slate-500 dark:text-slate-400">
          Config differences across selected runs are highlighted.
        </p>
      </div>

      <div className="overflow-x-auto">
        <table className="w-full min-w-[520px] border-collapse text-left text-xs">
          <thead>
            <tr className="border-b border-slate-200 dark:border-slate-800">
              <th className="py-2 pr-4 font-semibold text-slate-600 dark:text-slate-300">
                Field
              </th>
              {runs.map((r) => (
                <th
                  key={r.run_id}
                  className="px-3 py-2 font-semibold text-slate-900 dark:text-slate-100"
                >
                  <div>{r.name}</div>
                  <div className="font-mono text-[10px] font-normal text-slate-500 dark:text-slate-400">
                    {r.run_id}
                  </div>
                </th>
              ))}
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-100 dark:divide-slate-800/70">
            <tr className="bg-slate-50 dark:bg-slate-800/40">
              <td
                colSpan={runs.length + 1}
                className="py-1.5 text-[10px] font-semibold uppercase tracking-wide text-slate-500 dark:text-slate-400"
              >
                Configuration
              </td>
            </tr>
            {configKeys.map((key) => {
              const values = runs.map((r) => fmtVal(r.config[key]))
              const differs = new Set(values).size > 1
              return (
                <tr
                  key={key}
                  className={
                    differs
                      ? 'bg-amber-50/80 dark:bg-amber-950/30'
                      : undefined
                  }
                >
                  <td className="py-2 pr-4 font-mono text-slate-600 dark:text-slate-300">
                    {key}
                    {differs && (
                      <span className="ml-2 rounded bg-amber-200 px-1.5 py-0.5 font-sans text-[10px] font-semibold text-amber-900 dark:bg-amber-900/70 dark:text-amber-200">
                        diff
                      </span>
                    )}
                  </td>
                  {values.map((val, idx) => (
                    <td
                      key={`${runs[idx].run_id}-${key}`}
                      className="px-3 py-2 font-mono text-slate-900 dark:text-slate-100"
                    >
                      {val}
                    </td>
                  ))}
                </tr>
              )
            })}

            <tr className="bg-slate-50 dark:bg-slate-800/40">
              <td
                colSpan={runs.length + 1}
                className="py-1.5 text-[10px] font-semibold uppercase tracking-wide text-slate-500 dark:text-slate-400"
              >
                Metrics
              </td>
            </tr>
            {metricRows.map((row) => (
              <tr key={row.label}>
                <td className="py-2 pr-4 text-slate-600 dark:text-slate-300">
                  {row.label}
                </td>
                {runs.map((r) => (
                  <td
                    key={`${r.run_id}-${row.label}`}
                    className="px-3 py-2 font-mono text-slate-900 dark:text-slate-100"
                  >
                    {row.value(r)}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  )
}
