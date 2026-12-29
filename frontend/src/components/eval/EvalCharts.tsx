import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import type { EvalRunSummary } from '../../types'

interface EvalChartsProps {
  runs: EvalRunSummary[]
}

function shortLabel(run: EvalRunSummary): string {
  const ts = run.timestamp ? run.timestamp.slice(4, 15).replace('_', ' ') : ''
  return ts ? `${run.name} (${ts})` : run.name
}

export function EvalCharts({ runs }: EvalChartsProps) {
  // Show oldest → newest for trend charts
  const ordered = [...runs].reverse()

  const retrievalData = ordered.map((r) => ({
    label: shortLabel(r),
    'Recall@1': Number(((r.retrieval['recall@1'] ?? 0) * 100).toFixed(1)),
    'Recall@3': Number(((r.retrieval['recall@3'] ?? 0) * 100).toFixed(1)),
    'Recall@5': Number(((r.retrieval['recall@5'] ?? 0) * 100).toFixed(1)),
    MRR: Number(((r.retrieval['mrr'] ?? 0) * 100).toFixed(1)),
    'nDCG@5': Number(((r.retrieval['ndcg@5'] ?? 0) * 100).toFixed(1)),
  }))

  const qualityData = ordered.map((r) => ({
    label: shortLabel(r),
    Groundedness: Number(((r.groundedness['groundedness_score'] ?? 0) * 100).toFixed(1)),
    'Hallucination Rate': Number(((r.groundedness['hallucination_rate'] ?? 0) * 100).toFixed(1)),
    'Abstention Accuracy': Number(((r.abstention.abstention_accuracy ?? 0) * 100).toFixed(1)),
  }))

  return (
    <div className="grid grid-cols-1 gap-6 xl:grid-cols-2">
      <section className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm dark:border-slate-800 dark:bg-slate-900">
        <h3 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
          Retrieval Metrics (%)
        </h3>
        <p className="mt-0.5 text-xs text-slate-500 dark:text-slate-400">
          Recall@k, MRR, and nDCG@5 across evaluation runs
        </p>
        <div className="mt-4 h-64 w-full">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={retrievalData}>
              <CartesianGrid strokeDasharray="3 3" stroke="#94a3b8" strokeOpacity={0.25} />
              <XAxis dataKey="label" tick={{ fontSize: 11 }} />
              <YAxis domain={[0, 100]} tick={{ fontSize: 11 }} unit="%" />
              <Tooltip />
              <Legend wrapperStyle={{ fontSize: 11 }} />
              <Bar dataKey="Recall@1" fill="#6366f1" radius={[3, 3, 0, 0]} />
              <Bar dataKey="Recall@3" fill="#8b5cf6" radius={[3, 3, 0, 0]} />
              <Bar dataKey="Recall@5" fill="#10b981" radius={[3, 3, 0, 0]} />
              <Bar dataKey="MRR" fill="#f59e0b" radius={[3, 3, 0, 0]} />
              <Bar dataKey="nDCG@5" fill="#0ea5e9" radius={[3, 3, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </section>

      <section className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm dark:border-slate-800 dark:bg-slate-900">
        <h3 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
          Answer Quality & Abstention (%)
        </h3>
        <p className="mt-0.5 text-xs text-slate-500 dark:text-slate-400">
          Groundedness, hallucination rate, and abstention accuracy
        </p>
        <div className="mt-4 h-64 w-full">
          <ResponsiveContainer width="100%" height="100%">
            <LineChart data={qualityData}>
              <CartesianGrid strokeDasharray="3 3" stroke="#94a3b8" strokeOpacity={0.25} />
              <XAxis dataKey="label" tick={{ fontSize: 11 }} />
              <YAxis domain={[0, 100]} tick={{ fontSize: 11 }} unit="%" />
              <Tooltip />
              <Legend wrapperStyle={{ fontSize: 11 }} />
              <Line type="monotone" dataKey="Groundedness" stroke="#10b981" strokeWidth={2} />
              <Line type="monotone" dataKey="Hallucination Rate" stroke="#ef4444" strokeWidth={2} />
              <Line type="monotone" dataKey="Abstention Accuracy" stroke="#6366f1" strokeWidth={2} />
            </LineChart>
          </ResponsiveContainer>
        </div>
      </section>
    </div>
  )
}
