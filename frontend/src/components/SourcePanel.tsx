import { useEffect, useState, type ReactNode } from 'react'
import { useQuery } from '@tanstack/react-query'
import { AlertCircle, ChevronDown, ChevronRight, FileText, X } from 'lucide-react'
import { ApiError, getChunk } from '../api'
import type { Citation } from '../types'
import { Skeleton } from './Skeleton'

interface SourcePanelProps {
  citation: Citation | null
  onClose: () => void
}

function highlightSnippet(fullText: string, snippet: string): ReactNode {
  const needle = snippet.trim()
  if (!needle) return fullText
  const idx = fullText.toLowerCase().indexOf(needle.toLowerCase())
  if (idx === -1) return fullText
  return (
    <>
      {fullText.slice(0, idx)}
      <mark className="rounded bg-amber-200/80 px-0.5 text-slate-950 dark:bg-amber-500/35 dark:text-amber-50">
        {fullText.slice(idx, idx + needle.length)}
      </mark>
      {fullText.slice(idx + needle.length)}
    </>
  )
}

export function SourcePanel({ citation, onClose }: SourcePanelProps) {
  const [prevChunkId, setPrevChunkId] = useState<number | null>(null)
  const [nextChunkId, setNextChunkId] = useState<number | null>(null)
  const showPrev = citation !== null && prevChunkId === citation.chunk_id
  const showNext = citation !== null && nextChunkId === citation.chunk_id

  useEffect(() => {
    if (!citation) return
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose()
    }
    window.addEventListener('keydown', onKeyDown)
    return () => window.removeEventListener('keydown', onKeyDown)
  }, [citation, onClose])

  const chunkQuery = useQuery({
    queryKey: ['chunk', citation?.chunk_id],
    queryFn: () => getChunk(citation!.chunk_id),
    enabled: citation !== null,
  })

  if (!citation) return null

  return (
    <>
      <div
        className="fixed inset-0 z-30 bg-slate-950/30 backdrop-blur-[1px] lg:hidden"
        onClick={onClose}
        aria-hidden="true"
      />
      <aside
        role="complementary"
        aria-label="Source chunk viewer"
        className="fixed inset-y-0 right-0 z-40 flex w-full max-w-md flex-col border-l border-slate-200 bg-white shadow-2xl dark:border-slate-800 dark:bg-slate-900 lg:static lg:w-96 lg:shadow-none"
      >
        <div className="flex items-start justify-between gap-3 border-b border-slate-200 px-4 py-3 dark:border-slate-800">
          <div className="min-w-0">
            <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wide text-indigo-600 dark:text-indigo-400">
              <FileText className="h-3.5 w-3.5" />
              Source [{citation.label}]
            </div>
            <h2 className="mt-1 truncate text-sm font-semibold text-slate-900 dark:text-slate-100">
              {chunkQuery.data?.doc_name ?? citation.doc_name}
            </h2>
            <p className="text-xs text-slate-500 dark:text-slate-400">
              Page {chunkQuery.data?.page ?? citation.page}
              {chunkQuery.data ? ` · Chunk #${chunkQuery.data.chunk_index}` : ''}
            </p>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close source panel"
            className="rounded-lg p-1.5 text-slate-500 transition hover:bg-slate-100 hover:text-slate-800 focus:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500 dark:hover:bg-slate-800 dark:hover:text-slate-100"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <div className="flex-1 space-y-3 overflow-y-auto p-4 text-sm">
          {chunkQuery.isLoading && (
            <div className="space-y-2.5">
              <Skeleton className="h-4 w-2/3" />
              <Skeleton className="h-24 w-full" />
              <Skeleton className="h-16 w-full" />
            </div>
          )}

          {chunkQuery.isError && (
            <div className="rounded-lg border border-red-200 bg-red-50 p-3 text-xs text-red-800 dark:border-red-900/60 dark:bg-red-950/40 dark:text-red-200">
              <div className="flex items-center gap-1.5 font-medium">
                <AlertCircle className="h-4 w-4 shrink-0" />
                Could not load full chunk
              </div>
              <p className="mt-1">
                {chunkQuery.error instanceof ApiError
                  ? chunkQuery.error.detail
                  : 'Showing the saved citation snippet instead.'}
              </p>
              <p className="mt-2 whitespace-pre-wrap rounded bg-white/70 p-2 text-slate-800 dark:bg-slate-900/70 dark:text-slate-200">
                {citation.snippet}
              </p>
            </div>
          )}

          {chunkQuery.data && (
            <>
              {chunkQuery.data.prev_chunk && (
                <div className="rounded-lg border border-slate-200 dark:border-slate-800">
                  <button
                    type="button"
                    onClick={() =>
                      setPrevChunkId((id) =>
                        id === citation.chunk_id ? null : citation.chunk_id,
                      )
                    }
                    aria-expanded={showPrev}
                    className="flex w-full items-center justify-between px-3 py-2 text-xs font-medium text-slate-600 transition hover:bg-slate-50 dark:text-slate-400 dark:hover:bg-slate-800/50"
                  >
                    <span>
                      Previous chunk (p. {chunkQuery.data.prev_chunk.page})
                    </span>
                    {showPrev ? (
                      <ChevronDown className="h-3.5 w-3.5" />
                    ) : (
                      <ChevronRight className="h-3.5 w-3.5" />
                    )}
                  </button>
                  {showPrev && (
                    <div className="border-t border-slate-200 px-3 py-2 text-xs leading-relaxed text-slate-600 whitespace-pre-wrap dark:border-slate-800 dark:text-slate-400">
                      {chunkQuery.data.prev_chunk.text}
                    </div>
                  )}
                </div>
              )}

              <div className="rounded-lg border border-indigo-200 bg-indigo-50/40 p-3.5 leading-relaxed text-slate-900 whitespace-pre-wrap dark:border-indigo-900/70 dark:bg-indigo-950/20 dark:text-slate-100">
                {highlightSnippet(chunkQuery.data.text, citation.snippet)}
              </div>

              {chunkQuery.data.next_chunk && (
                <div className="rounded-lg border border-slate-200 dark:border-slate-800">
                  <button
                    type="button"
                    onClick={() =>
                      setNextChunkId((id) =>
                        id === citation.chunk_id ? null : citation.chunk_id,
                      )
                    }
                    aria-expanded={showNext}
                    className="flex w-full items-center justify-between px-3 py-2 text-xs font-medium text-slate-600 transition hover:bg-slate-50 dark:text-slate-400 dark:hover:bg-slate-800/50"
                  >
                    <span>
                      Next chunk (p. {chunkQuery.data.next_chunk.page})
                    </span>
                    {showNext ? (
                      <ChevronDown className="h-3.5 w-3.5" />
                    ) : (
                      <ChevronRight className="h-3.5 w-3.5" />
                    )}
                  </button>
                  {showNext && (
                    <div className="border-t border-slate-200 px-3 py-2 text-xs leading-relaxed text-slate-600 whitespace-pre-wrap dark:border-slate-800 dark:text-slate-400">
                      {chunkQuery.data.next_chunk.text}
                    </div>
                  )}
                </div>
              )}
            </>
          )}
        </div>
      </aside>
    </>
  )
}
