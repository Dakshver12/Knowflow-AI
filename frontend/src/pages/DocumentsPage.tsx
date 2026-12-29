import { useRef, useState, type DragEvent } from 'react'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import {
  AlertCircle,
  CheckCircle2,
  FileText,
  Trash2,
  UploadCloud,
} from 'lucide-react'
import {
  ApiError,
  deleteDocument,
  listDocuments,
  uploadDocumentWithProgress,
} from '../api'
import { ConfirmDialog } from '../components/ConfirmDialog'
import { Skeleton } from '../components/Skeleton'
import { useToast } from '../hooks/useToast'
import type { DocumentItem } from '../types'

interface UploadEntry {
  id: string
  filename: string
  progress: number
  status: 'uploading' | 'done' | 'error'
  error?: string
  chunksCreated?: number
}

function formatUploadError(err: unknown): string {
  if (err instanceof ApiError) {
    if (err.status === 415) return `Unsupported file type (415): ${err.detail}`
    if (err.status === 413) return `File too large (413): ${err.detail}`
    if (err.status === 422) return `Could not process file (422): ${err.detail}`
    return `${err.detail} (${err.status})`
  }
  return err instanceof Error ? err.message : 'Upload failed.'
}

export function DocumentsPage() {
  const inputRef = useRef<HTMLInputElement | null>(null)
  const queryClient = useQueryClient()
  const { pushToast } = useToast()

  const [dragActive, setDragActive] = useState(false)
  const [uploads, setUploads] = useState<UploadEntry[]>([])
  const [pendingDelete, setPendingDelete] = useState<DocumentItem | null>(null)

  const docsQuery = useQuery({
    queryKey: ['documents'],
    queryFn: listDocuments,
  })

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

  const handleFiles = async (fileList: FileList | null) => {
    if (!fileList || fileList.length === 0) return
    const files = Array.from(fileList)

    for (const file of files) {
      const uploadId = `${Date.now()}-${Math.random().toString(36).slice(2, 8)}`
      setUploads((prev) => [
        { id: uploadId, filename: file.name, progress: 0, status: 'uploading' },
        ...prev,
      ])

      try {
        const result = await uploadDocumentWithProgress(file, (percent) => {
          setUploads((prev) =>
            prev.map((u) => (u.id === uploadId ? { ...u, progress: percent } : u)),
          )
        })
        setUploads((prev) =>
          prev.map((u) =>
            u.id === uploadId
              ? {
                  ...u,
                  progress: 100,
                  status: 'done',
                  chunksCreated: result.chunks_created,
                }
              : u,
          ),
        )
        void queryClient.invalidateQueries({ queryKey: ['documents'] })
      } catch (err) {
        const msg = formatUploadError(err)
        setUploads((prev) =>
          prev.map((u) =>
            u.id === uploadId ? { ...u, status: 'error', error: msg } : u,
          ),
        )
        pushToast(`${file.name}: ${msg}`, 'error')
      }
    }
  }

  const onDrop = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault()
    setDragActive(false)
    void handleFiles(e.dataTransfer.files)
  }

  return (
    <div className="flex-1 overflow-y-auto p-4 sm:p-6">
      <div className="mx-auto max-w-4xl space-y-6">
        <div>
          <h1 className="text-xl font-semibold text-slate-900 dark:text-slate-100">
            Documents
          </h1>
          <p className="mt-1 text-sm text-slate-600 dark:text-slate-400">
            Upload PDF, TXT, or Markdown study materials to index them for grounded Q&amp;A.
          </p>
        </div>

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
            Supports PDF, TXT, and MD files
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

        {/* Upload progress & per-file errors */}
        {uploads.length > 0 && (
          <section className="space-y-2" aria-label="Upload status">
            <div className="flex items-center justify-between">
              <h2 className="text-xs font-semibold uppercase tracking-wide text-slate-500 dark:text-slate-400">
                Recent Uploads
              </h2>
              <button
                type="button"
                onClick={() => setUploads([])}
                className="text-xs text-slate-500 hover:text-slate-800 dark:hover:text-slate-200"
              >
                Clear
              </button>
            </div>
            <div className="space-y-2">
              {uploads.map((u) => (
                <div
                  key={u.id}
                  className={`rounded-lg border px-3.5 py-2.5 text-sm ${
                    u.status === 'error'
                      ? 'border-red-200 bg-red-50 dark:border-red-900/60 dark:bg-red-950/35'
                      : u.status === 'done'
                        ? 'border-emerald-200 bg-emerald-50 dark:border-emerald-900/60 dark:bg-emerald-950/30'
                        : 'border-slate-200 bg-white dark:border-slate-800 dark:bg-slate-900'
                  }`}
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="truncate font-medium text-slate-900 dark:text-slate-100">
                      {u.filename}
                    </span>
                    {u.status === 'uploading' && (
                      <span className="text-xs font-mono text-indigo-600 dark:text-indigo-400">
                        {u.progress}%
                      </span>
                    )}
                    {u.status === 'done' && (
                      <span className="inline-flex items-center gap-1 text-xs text-emerald-700 dark:text-emerald-300">
                        <CheckCircle2 className="h-3.5 w-3.5" />
                        {u.chunksCreated} chunks indexed
                      </span>
                    )}
                    {u.status === 'error' && (
                      <span className="inline-flex items-center gap-1 text-xs text-red-700 dark:text-red-300">
                        <AlertCircle className="h-3.5 w-3.5" />
                        Failed
                      </span>
                    )}
                  </div>
                  {u.status === 'uploading' && (
                    <div className="mt-2 h-1.5 w-full overflow-hidden rounded-full bg-slate-200 dark:bg-slate-800">
                      <div
                        className="h-full rounded-full bg-indigo-600 transition-all"
                        style={{ width: `${u.progress}%` }}
                      />
                    </div>
                  )}
                  {u.error && (
                    <p className="mt-1 text-xs text-red-700 dark:text-red-300">
                      {u.error}
                    </p>
                  )}
                </div>
              ))}
            </div>
          </section>
        )}

        {/* Document list */}
        <section className="rounded-xl border border-slate-200 bg-white shadow-sm dark:border-slate-800 dark:bg-slate-900">
          <div className="border-b border-slate-200 px-4 py-3 dark:border-slate-800">
            <h2 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
              Indexed Documents
              {docsQuery.data ? ` (${docsQuery.data.length})` : ''}
            </h2>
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
                        <button
                          type="button"
                          onClick={() => setPendingDelete(doc)}
                          aria-label={`Delete ${doc.original_name}`}
                          className="inline-flex items-center gap-1 rounded-lg px-2.5 py-1 text-xs font-medium text-red-600 transition hover:bg-red-50 dark:text-red-400 dark:hover:bg-red-950/60"
                        >
                          <Trash2 className="h-3.5 w-3.5" />
                          Delete
                        </button>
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
