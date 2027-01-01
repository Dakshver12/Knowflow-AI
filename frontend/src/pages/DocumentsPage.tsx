import { useEffect, useMemo, useRef, useState, type DragEvent } from 'react'
import { Link } from 'react-router-dom'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import {
  AlertCircle,
  AlertTriangle,
  CheckCircle2,
  FileText,
  GraduationCap,
  Loader2,
  MessageSquare,
  Trash2,
  UploadCloud,
} from 'lucide-react'
import {
  ApiError,
  deleteDocument,
  listDocuments,
  listIngestionJobs,
  startDocumentUploadWithProgress,
} from '../api'
import { ConfirmDialog } from '../components/ConfirmDialog'
import { OnboardingFlowBar } from '../components/OnboardingFlowBar'
import { Skeleton } from '../components/Skeleton'
import { useToast } from '../hooks/useToast'
import type { DocumentItem, IngestionJob, IngestionStage } from '../types'

interface UploadEntry {
  id: string
  jobId?: string
  filename: string
  uploadProgress: number
  stage: 'uploading' | IngestionStage
  chunksDone?: number
  chunksTotal?: number
  warning?: string | null
  error?: string
  duplicate?: boolean
  elapsedMs?: number
  document?: DocumentItem | null
}

function stageLabel(u: UploadEntry): string {
  switch (u.stage) {
    case 'uploading':
      return `Uploading file… ${u.uploadProgress}%`
    case 'queued':
      return 'Queued for processing…'
    case 'extracting':
      return 'Extracting text from pages…'
    case 'chunking':
      return 'Splitting into searchable chunks…'
    case 'embedding':
      return u.chunksTotal && u.chunksTotal > 0
        ? `Embedding chunks… ${u.chunksDone ?? 0} / ${u.chunksTotal}`
        : 'Loading model & embedding chunks…'
    case 'indexing':
      return 'Saving to FAISS & BM25 index…'
    case 'done': {
      const secs = u.elapsedMs ? ` in ${(u.elapsedMs / 1000).toFixed(1)}s` : ''
      return `${u.chunksTotal ?? u.document?.total_chunks ?? 0} chunks ready${secs}`
    }
    case 'error':
      return u.duplicate ? 'Already indexed' : 'Failed'
  }
}

function stagePercent(u: UploadEntry): number {
  switch (u.stage) {
    case 'uploading':
      return Math.min(10, Math.round(u.uploadProgress * 0.1))
    case 'queued':
      return 12
    case 'extracting':
      return 20
    case 'chunking':
      return 28
    case 'embedding':
      if (u.chunksTotal && u.chunksTotal > 0) {
        return 30 + Math.round(((u.chunksDone ?? 0) / u.chunksTotal) * 60)
      }
      return 35
    case 'indexing':
      return 94
    case 'done':
      return 100
    case 'error':
      return 0
  }
}

function jobToEntry(job: IngestionJob): UploadEntry {
  return {
    id: `job-${job.job_id}`,
    jobId: job.job_id,
    filename: job.filename,
    uploadProgress: 100,
    stage: job.stage,
    chunksDone: job.chunks_done,
    chunksTotal: job.chunks_total,
    warning: job.warning,
    error: job.error ?? undefined,
    elapsedMs: job.elapsed_ms,
    document: job.document,
  }
}

function formatUploadError(err: unknown): { message: string; duplicate: boolean } {
  if (err instanceof ApiError) {
    if (err.status === 409) return { message: err.detail, duplicate: true }
    if (err.status === 415) return { message: `Unsupported file type (415): ${err.detail}`, duplicate: false }
    if (err.status === 413) return { message: `File too large (413): ${err.detail}`, duplicate: false }
    if (err.status === 422) return { message: `Could not process file (422): ${err.detail}`, duplicate: false }
    return { message: `${err.detail} (${err.status})`, duplicate: false }
  }
  return { message: err instanceof Error ? err.message : 'Upload failed.', duplicate: false }
}

export function DocumentsPage() {
  const inputRef = useRef<HTMLInputElement | null>(null)
  const queryClient = useQueryClient()
  const { pushToast } = useToast()

  const [dragActive, setDragActive] = useState(false)
  const [localUploads, setLocalUploads] = useState<UploadEntry[]>([])
  const [dismissedIds, setDismissedIds] = useState<Set<string>>(() => new Set())
  const [pendingDelete, setPendingDelete] = useState<DocumentItem | null>(null)
  const seenDoneRef = useRef<Set<string>>(new Set())

  const docsQuery = useQuery({
    queryKey: ['documents'],
    queryFn: listDocuments,
  })

  const jobsQuery = useQuery({
    queryKey: ['ingestion-jobs'],
    queryFn: listIngestionJobs,
    refetchInterval: (query) => {
      const jobs = query.state.data ?? []
      const hasActive = jobs.some((j) => j.stage !== 'done' && j.stage !== 'error')
      return hasActive ? 800 : false
    },
  })

  // Refresh documents list and show a toast once each background job finishes
  useEffect(() => {
    const jobs = jobsQuery.data ?? []
    let newlyFinished = false
    for (const job of jobs) {
      if (job.stage === 'done' && !seenDoneRef.current.has(job.job_id)) {
        seenDoneRef.current.add(job.job_id)
        newlyFinished = true
        pushToast(`'${job.filename}' is indexed and ready to query.`, 'success')
      } else if (job.stage === 'error' && !seenDoneRef.current.has(job.job_id)) {
        seenDoneRef.current.add(job.job_id)
        pushToast(`${job.filename}: ${job.error ?? 'Indexing failed.'}`, 'error')
      }
    }
    if (newlyFinished) {
      void queryClient.invalidateQueries({ queryKey: ['documents'] })
    }
  }, [jobsQuery.data, pushToast, queryClient])

  const deleteMutation = useMutation({
    mutationFn: (id: number) => deleteDocument(id),
    onSuccess: () => {
      setPendingDelete(null)
      void queryClient.invalidateQueries({ queryKey: ['documents'] })
      pushToast('Document deleted.', 'success')
    },
    onError: (err) => {
      pushToast(err instanceof ApiError ? err.detail : 'Failed to delete document.', 'error')
    },
  })

  const entries = useMemo(() => {
    const jobEntries = (jobsQuery.data ?? []).map(jobToEntry)
    const activeJobIds = new Set(jobEntries.map((j) => j.jobId).filter(Boolean))
    const pendingLocal = localUploads.filter(
      (u) => !u.jobId || !activeJobIds.has(u.jobId),
    )
    return [...pendingLocal, ...jobEntries].filter((e) => !dismissedIds.has(e.id))
  }, [dismissedIds, jobsQuery.data, localUploads])

  const hasActiveJobs = entries.some(
    (e) => e.stage !== 'done' && e.stage !== 'error',
  )

  const handleFiles = async (fileList: FileList | null) => {
    if (!fileList || fileList.length === 0) return
    const files = Array.from(fileList)

    for (const file of files) {
      const uploadId = `local-${Date.now()}-${Math.random().toString(36).slice(2, 8)}`
      setLocalUploads((prev) => [
        {
          id: uploadId,
          filename: file.name,
          uploadProgress: 0,
          stage: 'uploading',
        },
        ...prev,
      ])

      try {
        const job = await startDocumentUploadWithProgress(file, (percent) => {
          setLocalUploads((prev) =>
            prev.map((u) => (u.id === uploadId ? { ...u, uploadProgress: percent } : u)),
          )
        })
        setLocalUploads((prev) =>
          prev.map((u) =>
            u.id === uploadId
              ? {
                  ...u,
                  jobId: job.job_id,
                  uploadProgress: 100,
                  stage: job.stage,
                }
              : u,
          ),
        )
        void queryClient.invalidateQueries({ queryKey: ['ingestion-jobs'] })
      } catch (err) {
        const { message, duplicate } = formatUploadError(err)
        setLocalUploads((prev) =>
          prev.map((u) =>
            u.id === uploadId
              ? { ...u, stage: 'error', error: message, duplicate }
              : u,
          ),
        )
        pushToast(`${file.name}: ${message}`, duplicate ? 'info' : 'error')
      }
    }
  }

  const clearFinished = () => {
    const toDismiss = entries
      .filter((e) => e.stage === 'done' || e.stage === 'error')
      .map((e) => e.id)
    setDismissedIds((prev) => {
      const next = new Set(prev)
      for (const id of toDismiss) next.add(id)
      return next
    })
    setLocalUploads((prev) =>
      prev.filter((u) => u.stage !== 'done' && u.stage !== 'error'),
    )
  }

  const onDrop = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault()
    setDragActive(false)
    void handleFiles(e.dataTransfer.files)
  }

  const docCount = docsQuery.data?.length ?? 0

  return (
    <div className="flex-1 overflow-y-auto p-4 sm:p-6">
      <div className="mx-auto max-w-4xl space-y-6">
        <div>
          <h1 className="text-xl font-semibold text-slate-900 dark:text-slate-100">
            Documents
          </h1>
          <p className="mt-1 text-sm text-slate-600 dark:text-slate-400">
            Upload PDF, TXT, or Markdown study materials. Processing runs in the background with
            live chunk progress so you can keep navigating.
          </p>
        </div>

        <OnboardingFlowBar
          docCount={docCount}
          isIndexing={hasActiveJobs}
          activePage="documents"
        />

        {/* Drag-and-drop zone */}
        <div
          onDragOver={(e) => {
            e.preventDefault()
            setDragActive(true)
          }}
          onDragLeave={() => setDragActive(false)}
          onDrop={onDrop}
          onClick={() => inputRef.current?.click()}
          onKeyDown={(e) => {
            if (e.key === 'Enter' || e.key === ' ') {
              e.preventDefault()
              inputRef.current?.click()
            }
          }}
          role="button"
          tabIndex={0}
          aria-label="Upload documents"
          className={`flex cursor-pointer flex-col items-center justify-center rounded-xl border-2 border-dashed p-8 text-center transition focus:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500 ${
            dragActive
              ? 'border-indigo-500 bg-indigo-50 dark:bg-indigo-950/30'
              : 'border-slate-300 bg-white hover:border-indigo-400 hover:bg-slate-50 dark:border-slate-700 dark:bg-slate-900 dark:hover:border-indigo-600 dark:hover:bg-slate-800/60'
          }`}
        >
          <UploadCloud className="h-9 w-9 text-indigo-600 dark:text-indigo-400" />
          <p className="mt-3 text-sm font-medium text-slate-900 dark:text-slate-100">
            Drag &amp; drop files here, or click to browse
          </p>
          <p className="mt-1 text-xs text-slate-500 dark:text-slate-400">
            Supports selectable-text PDF, TXT, and MD files (exact duplicates are skipped)
          </p>
          <input
            ref={inputRef}
            type="file"
            multiple
            accept=".pdf,.txt,.md,application/pdf,text/plain,text/markdown"
            className="hidden"
            onChange={(e) => {
              void handleFiles(e.target.files)
              e.target.value = ''
            }}
          />
        </div>

        {/* Upload & background indexing progress */}
        {entries.length > 0 && (
          <section className="space-y-2" aria-label="Upload status">
            <div className="flex items-center justify-between">
              <h2 className="text-xs font-semibold uppercase tracking-wide text-slate-500 dark:text-slate-400">
                Processing Status
              </h2>
              {entries.some((e) => e.stage === 'done' || e.stage === 'error') && (
                <button
                  type="button"
                  onClick={clearFinished}
                  className="text-xs text-slate-500 hover:text-slate-800 dark:hover:text-slate-200"
                >
                  Clear finished
                </button>
              )}
            </div>
            <div className="space-y-2">
              {entries.map((u) => {
                const isActive = u.stage !== 'done' && u.stage !== 'error'
                const percent = stagePercent(u)
                return (
                  <div
                    key={u.id}
                    className={`rounded-lg border px-3.5 py-2.5 text-sm ${
                      u.stage === 'error' && !u.duplicate
                        ? 'border-red-200 bg-red-50 dark:border-red-900/60 dark:bg-red-950/35'
                        : u.stage === 'error' && u.duplicate
                          ? 'border-amber-200 bg-amber-50 dark:border-amber-900/60 dark:bg-amber-950/30'
                          : u.stage === 'done'
                            ? 'border-emerald-200 bg-emerald-50 dark:border-emerald-900/60 dark:bg-emerald-950/30'
                            : 'border-indigo-200 bg-white dark:border-indigo-900/60 dark:bg-slate-900'
                    }`}
                  >
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <span className="truncate font-medium text-slate-900 dark:text-slate-100">
                        {u.filename}
                      </span>
                      {isActive && (
                        <span className="inline-flex items-center gap-1.5 text-xs font-medium text-indigo-600 dark:text-indigo-400">
                          <Loader2 className="h-3.5 w-3.5 animate-spin" />
                          {stageLabel(u)}
                        </span>
                      )}
                      {u.stage === 'done' && (
                        <span className="inline-flex items-center gap-1 text-xs font-medium text-emerald-700 dark:text-emerald-300">
                          <CheckCircle2 className="h-3.5 w-3.5" />
                          {stageLabel(u)}
                        </span>
                      )}
                      {u.stage === 'error' && (
                        <span
                          className={`inline-flex items-center gap-1 text-xs font-medium ${
                            u.duplicate
                              ? 'text-amber-700 dark:text-amber-300'
                              : 'text-red-700 dark:text-red-300'
                          }`}
                        >
                          {u.duplicate ? (
                            <AlertTriangle className="h-3.5 w-3.5" />
                          ) : (
                            <AlertCircle className="h-3.5 w-3.5" />
                          )}
                          {stageLabel(u)}
                        </span>
                      )}
                    </div>

                    {isActive && (
                      <div className="mt-2 h-1.5 w-full overflow-hidden rounded-full bg-slate-200 dark:bg-slate-800">
                        <div
                          className="h-full rounded-full bg-indigo-600 transition-all duration-300"
                          style={{ width: `${percent}%` }}
                        />
                      </div>
                    )}

                    {u.warning && (
                      <p className="mt-1.5 flex items-start gap-1.5 text-xs text-amber-800 dark:text-amber-300">
                        <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0" />
                        <span>{u.warning}</span>
                      </p>
                    )}

                    {u.error && (
                      <p
                        className={`mt-1 text-xs ${
                          u.duplicate
                            ? 'text-amber-800 dark:text-amber-300'
                            : 'text-red-700 dark:text-red-300'
                        }`}
                      >
                        {u.error}
                      </p>
                    )}

                    {u.stage === 'done' && (
                      <div className="mt-2 flex flex-wrap gap-2">
                        <Link
                          to={u.document ? `/chat?doc=${u.document.id}` : '/chat'}
                          className="inline-flex items-center gap-1 rounded-md bg-emerald-700 px-2.5 py-1 text-xs font-medium text-white transition hover:bg-emerald-800"
                        >
                          <MessageSquare className="h-3 w-3" />
                          Chat with this
                        </Link>
                        <Link
                          to={u.document ? `/quiz?doc=${u.document.id}` : '/quiz'}
                          className="inline-flex items-center gap-1 rounded-md border border-emerald-300 bg-white px-2.5 py-1 text-xs font-medium text-emerald-800 transition hover:bg-emerald-100 dark:border-emerald-800 dark:bg-slate-900 dark:text-emerald-300 dark:hover:bg-emerald-950"
                        >
                          <GraduationCap className="h-3 w-3" />
                          Generate quiz
                        </Link>
                      </div>
                    )}
                  </div>
                )
              })}
            </div>
          </section>
        )}

        {/* Document list */}
        <section className="rounded-xl border border-slate-200 bg-white shadow-sm dark:border-slate-800 dark:bg-slate-900">
          <div className="flex items-center justify-between border-b border-slate-200 px-4 py-3 dark:border-slate-800">
            <h2 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
              Indexed Documents
              {docsQuery.data ? ` (${docsQuery.data.length})` : ''}
            </h2>
            {docCount > 0 && (
              <Link
                to="/chat"
                className="inline-flex items-center gap-1.5 rounded-lg bg-indigo-600 px-3 py-1.5 text-xs font-medium text-white transition hover:bg-indigo-700"
              >
                <MessageSquare className="h-3.5 w-3.5" />
                Go to Chat
              </Link>
            )}
          </div>

          {docsQuery.isLoading && (
            <div className="space-y-2.5 p-4">
              <Skeleton className="h-10 w-full" />
              <Skeleton className="h-10 w-full" />
              <Skeleton className="h-10 w-3/4" />
            </div>
          )}

          {docsQuery.isError && (
            <div className="p-4 text-sm text-red-600 dark:text-red-400">
              Failed to load documents:{' '}
              {docsQuery.error instanceof ApiError
                ? docsQuery.error.detail
                : 'Backend unreachable.'}
            </div>
          )}

          {docsQuery.data && docsQuery.data.length === 0 && (
            <div className="p-8 text-center text-sm text-slate-500 dark:text-slate-400">
              No documents uploaded yet. Drop a PDF, TXT, or MD file above to get started.
            </div>
          )}

          {docsQuery.data && docsQuery.data.length > 0 && (
            <div className="overflow-x-auto">
              <table className="w-full border-collapse text-left text-sm">
                <thead>
                  <tr className="border-b border-slate-100 text-xs uppercase tracking-wide text-slate-500 dark:border-slate-800 dark:text-slate-400">
                    <th className="px-4 py-2.5 font-medium">Name</th>
                    <th className="px-4 py-2.5 font-medium">Type</th>
                    <th className="px-4 py-2.5 font-medium">Pages</th>
                    <th className="px-4 py-2.5 font-medium">Chunks</th>
                    <th className="px-4 py-2.5 text-right font-medium">Actions</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
                  {docsQuery.data.map((doc) => (
                    <tr key={doc.id} className="hover:bg-slate-50 dark:hover:bg-slate-800/40">
                      <td className="px-4 py-3 font-medium text-slate-900 dark:text-slate-100">
                        <span className="inline-flex items-center gap-2">
                          <FileText className="h-4 w-4 shrink-0 text-indigo-600 dark:text-indigo-400" />
                          <span className="max-w-[260px] truncate">{doc.original_name}</span>
                        </span>
                      </td>
                      <td className="px-4 py-3">
                        <span className="rounded bg-slate-100 px-2 py-0.5 font-mono text-xs uppercase text-slate-700 dark:bg-slate-800 dark:text-slate-300">
                          {doc.file_type}
                        </span>
                      </td>
                      <td className="px-4 py-3 font-mono text-xs text-slate-600 dark:text-slate-300">
                        {doc.total_pages}
                      </td>
                      <td className="px-4 py-3 font-mono text-xs text-slate-600 dark:text-slate-300">
                        {doc.total_chunks}
                      </td>
                      <td className="px-4 py-3 text-right">
                        <div className="inline-flex items-center gap-1">
                          <Link
                            to={`/chat?doc=${doc.id}`}
                            className="inline-flex items-center gap-1 rounded-lg px-2 py-1 text-xs font-medium text-emerald-700 transition hover:bg-emerald-50 dark:text-emerald-400 dark:hover:bg-emerald-950/60"
                          >
                            <MessageSquare className="h-3.5 w-3.5" />
                            Chat
                          </Link>
                          <Link
                            to={`/quiz?doc=${doc.id}`}
                            className="inline-flex items-center gap-1 rounded-lg px-2 py-1 text-xs font-medium text-indigo-600 transition hover:bg-indigo-50 dark:text-indigo-400 dark:hover:bg-indigo-950/60"
                          >
                            <GraduationCap className="h-3.5 w-3.5" />
                            Quiz
                          </Link>
                          <button
                            type="button"
                            onClick={() => setPendingDelete(doc)}
                            aria-label={`Delete ${doc.original_name}`}
                            className="inline-flex items-center gap-1 rounded-lg px-2 py-1 text-xs font-medium text-red-600 transition hover:bg-red-50 dark:text-red-400 dark:hover:bg-red-950/60"
                          >
                            <Trash2 className="h-3.5 w-3.5" />
                            Delete
                          </button>
                        </div>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </section>
      </div>

      <ConfirmDialog
        open={pendingDelete !== null}
        title="Delete document?"
        description={
          pendingDelete
            ? `This will permanently remove "${pendingDelete.original_name}" and all ${pendingDelete.total_chunks} indexed chunks.`
            : ''
        }
        busy={deleteMutation.isPending}
        onConfirm={() => {
          if (pendingDelete) deleteMutation.mutate(pendingDelete.id)
        }}
        onCancel={() => setPendingDelete(null)}
      />
    </div>
  )
}
