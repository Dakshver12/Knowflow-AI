import { useEffect, useRef, useState, type FormEvent } from 'react'
import { Link, useNavigate, useParams, useSearchParams } from 'react-router-dom'
import { useQuery } from '@tanstack/react-query'
import {
  BookOpenCheck,
  FileText,
  FileUp,
  Loader2,
  SendHorizontal,
  SlidersHorizontal,
  Square,
} from 'lucide-react'
import { getSession, listDocuments, listIngestionJobs } from '../api'
import { AdvancedSettingsDrawer } from '../components/AdvancedSettingsDrawer'
import { MessageBubble } from '../components/MessageBubble'
import { OnboardingFlowBar } from '../components/OnboardingFlowBar'
import { Skeleton } from '../components/Skeleton'
import { mapSessionMessages, useStreamingChat } from '../hooks/useStreamingChat'
import type { Citation, QueryOverrides } from '../types'

interface ChatPageProps {
  onCitationClick: (citation: Citation) => void
}

const DEFAULT_OVERRIDES: QueryOverrides = {
  top_k: 5,
  min_score: 0.3,
  use_hybrid: true,
  use_reranker: false,
}

const STARTER_PROMPTS = [
  'Summarize the main topics covered in my documents.',
  'What are the key takeaways and definitions?',
  'List any important conclusions or recommendations.',
  'Explain the main architecture or process described.',
]

export function ChatPage({ onCitationClick }: ChatPageProps) {
  const navigate = useNavigate()
  const [searchParams] = useSearchParams()
  const initialDocParam = searchParams.get('doc')
  const { sessionId: paramSessionId } = useParams<{ sessionId?: string }>()
  const parsedSessionId = paramSessionId ? Number(paramSessionId) : null
  const activeSessionId =
    parsedSessionId !== null && Number.isFinite(parsedSessionId) ? parsedSessionId : null

  const [input, setInput] = useState('')
  const [selectedDocs, setSelectedDocs] = useState<number[]>(() => {
    const parsed = initialDocParam ? Number(initialDocParam) : NaN
    return Number.isInteger(parsed) && parsed > 0 ? [parsed] : []
  })
  const [settingsOpen, setSettingsOpen] = useState(false)
  const [overrides, setOverrides] = useState<QueryOverrides>(DEFAULT_OVERRIDES)
  const bottomRef = useRef<HTMLDivElement | null>(null)
  const skipNextHydrateRef = useRef<number | null>(null)

  const docsQuery = useQuery({
    queryKey: ['documents'],
    queryFn: listDocuments,
  })

  const jobsQuery = useQuery({
    queryKey: ['ingestion-jobs'],
    queryFn: listIngestionJobs,
    refetchInterval: (query) => {
      const jobs = query.state.data ?? []
      return jobs.some((j) => j.stage !== 'done' && j.stage !== 'error') ? 1000 : false
    },
  })

  const sessionQuery = useQuery({
    queryKey: ['session', activeSessionId],
    queryFn: () => getSession(activeSessionId!),
    enabled: activeSessionId !== null,
  })

  const { messages, isStreaming, sendMessage, stopGeneration, resetMessages } =
    useStreamingChat({
      activeSessionId,
      onSessionCreated: (createdId) => {
        skipNextHydrateRef.current = createdId
        const query = activeSelectedDocs.length > 0 ? `?doc=${activeSelectedDocs[0]}` : ''
        navigate(`/chat/${createdId}${query}`, { replace: true })
      },
    })

  // Hydrate messages when switching sessions (skip when we just auto-created during send)
  useEffect(() => {
    if (activeSessionId === null) {
      resetMessages([])
      return
    }
    if (skipNextHydrateRef.current === activeSessionId) {
      skipNextHydrateRef.current = null
      return
    }
    if (sessionQuery.data && !isStreaming) {
      resetMessages(mapSessionMessages(sessionQuery.data.messages))
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [activeSessionId, sessionQuery.data])

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [messages])

  const docs = docsQuery.data ?? []
  const validDocIds = new Set(docs.map((d) => d.id))
  const activeSelectedDocs = selectedDocs.filter((id) => validDocIds.has(id))
  const noDocuments = docsQuery.data !== undefined && docs.length === 0
  // A brand-new chat (nothing to show yet): the welcome block is centred vertically.
  const isEmptyChat =
    messages.length === 0 && !(activeSessionId !== null && sessionQuery.isLoading)
  const activeJobs = (jobsQuery.data ?? []).filter(
    (j) => j.stage !== 'done' && j.stage !== 'error',
  )

  const toggleDoc = (id: number) => {
    setSelectedDocs((prev) =>
      prev.includes(id) ? prev.filter((item) => item !== id) : [...prev, id],
    )
  }

  const handleSubmit = (e: FormEvent) => {
    e.preventDefault()
    if (!input.trim() || isStreaming) return
    const next = input
    setInput('')
    void sendMessage(next, overrides, activeSelectedDocs)
  }

  return (
    <div className="flex min-h-0 flex-1 flex-col">
      {/* Header */}
      <div className="flex items-center justify-between border-b border-slate-200 bg-white px-4 py-3 dark:border-slate-800 dark:bg-slate-900">
        <div className="min-w-0">
          <h1 className="truncate text-sm font-semibold text-slate-900 dark:text-slate-100">
            {sessionQuery.data?.title ?? 'New conversation'}
          </h1>
          <p className="text-xs text-slate-500 dark:text-slate-400">
            {docsQuery.data
              ? activeSelectedDocs.length > 0
                ? `Searching ${activeSelectedDocs.length} of ${docs.length} document${docs.length === 1 ? '' : 's'}`
                : `${docs.length} document${docs.length === 1 ? '' : 's'} indexed`
              : 'Loading document index…'}
          </p>
        </div>
        <div className="flex items-center gap-2">
          <Link
            to="/documents"
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 px-2.5 py-1.5 text-xs font-medium text-slate-700 transition hover:bg-slate-100 dark:border-slate-700 dark:text-slate-300 dark:hover:bg-slate-800"
          >
            <FileUp className="h-3.5 w-3.5" />
            Manage docs
          </Link>
          <button
            type="button"
            onClick={() => setSettingsOpen((v) => !v)}
            aria-expanded={settingsOpen}
            className={`inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1.5 text-xs font-medium transition ${
              settingsOpen
                ? 'border-indigo-400 bg-indigo-50 text-indigo-700 dark:border-indigo-700 dark:bg-indigo-950/60 dark:text-indigo-300'
                : 'border-slate-200 text-slate-700 hover:bg-slate-100 dark:border-slate-700 dark:text-slate-300 dark:hover:bg-slate-800'
            }`}
          >
            <SlidersHorizontal className="h-3.5 w-3.5" />
            Settings
          </button>
        </div>
      </div>

      {/* Live background indexing notice */}
      {activeJobs.length > 0 && (
        <Link
          to="/documents"
          className="flex items-center justify-between gap-2 border-b border-indigo-200 bg-indigo-50 px-4 py-2 text-xs text-indigo-800 transition hover:bg-indigo-100 dark:border-indigo-900/60 dark:bg-indigo-950/40 dark:text-indigo-200"
        >
          <span className="inline-flex items-center gap-2 truncate">
            <Loader2 className="h-3.5 w-3.5 shrink-0 animate-spin" />
            <span className="truncate">
              Indexing <strong>{activeJobs[0].filename}</strong>
              {activeJobs[0].chunks_total > 0
                ? ` (${activeJobs[0].chunks_done}/${activeJobs[0].chunks_total} chunks)`
                : ` (${activeJobs[0].stage}…)`}
            </span>
          </span>
          <span className="shrink-0 font-medium underline">View status</span>
        </Link>
      )}

      {/* Messages area */}
      <div className="flex flex-1 flex-col overflow-y-auto px-4 py-6">
        <div
          data-testid="chat-content"
          className={`mx-auto w-full max-w-3xl space-y-4 ${isEmptyChat ? 'my-auto' : ''}`}
        >
          {activeSessionId !== null && sessionQuery.isLoading && messages.length === 0 && (
            <div className="space-y-3">
              <Skeleton className="ml-auto h-10 w-1/2 rounded-2xl" />
              <Skeleton className="h-24 w-3/4 rounded-2xl" />
            </div>
          )}

          {noDocuments && messages.length === 0 && (
            <div className="space-y-4">
              <OnboardingFlowBar
                docCount={0}
                isIndexing={activeJobs.length > 0}
                activePage="chat"
              />
              <div className="mx-auto max-w-md rounded-2xl border border-dashed border-slate-300 bg-white p-8 text-center dark:border-slate-700 dark:bg-slate-900">
                <FileUp className="mx-auto h-10 w-10 text-indigo-600 dark:text-indigo-400" />
                <h2 className="mt-3 text-base font-semibold text-slate-900 dark:text-slate-100">
                  Start by uploading a document
                </h2>
                <p className="mt-1.5 text-sm text-slate-600 dark:text-slate-400">
                  KnowFlow answers strictly from your uploaded PDF, TXT, or Markdown notes with
                  verifiable source citations.
                </p>
                <Link
                  to="/documents"
                  className="mt-4 inline-flex items-center gap-2 rounded-lg bg-indigo-600 px-4 py-2 text-sm font-medium text-white transition hover:bg-indigo-700"
                >
                  Upload documents
                </Link>
              </div>
            </div>
          )}

          {!noDocuments && messages.length === 0 && !sessionQuery.isLoading && (
            <div className="mx-auto max-w-xl space-y-5 text-center">
              <div>
                <BookOpenCheck className="mx-auto h-10 w-10 text-indigo-500" />
                <h2 className="mt-3 text-base font-semibold text-slate-900 dark:text-slate-100">
                  Ask a question about your notes
                </h2>
                <p className="mt-1 text-sm text-slate-500 dark:text-slate-400">
                  Answers stream live with clickable <span className="font-mono">[n]</span> citation
                  chips linked to source chunks.
                </p>
              </div>

              {docs.length > 0 && (
                <div className="flex flex-wrap items-center justify-center gap-1.5">
                  {docs.slice(0, 5).map((doc) => (
                    <Link
                      key={doc.id}
                      to="/documents"
                      className="inline-flex items-center gap-1.5 rounded-full border border-slate-200 bg-white px-2.5 py-1 text-xs text-slate-700 transition hover:border-indigo-300 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-300"
                    >
                      <FileText className="h-3 w-3 text-indigo-600 dark:text-indigo-400" />
                      <span className="max-w-[180px] truncate">{doc.original_name}</span>
                    </Link>
                  ))}
                  {docs.length > 5 && (
                    <Link
                      to="/documents"
                      className="text-xs text-slate-500 hover:underline dark:text-slate-400"
                    >
                      +{docs.length - 5} more
                    </Link>
                  )}
                </div>
              )}

              <div className="grid gap-2 text-left sm:grid-cols-2">
                {STARTER_PROMPTS.map((prompt) => (
                  <button
                    key={prompt}
                    type="button"
                    disabled={isStreaming}
                    onClick={() => void sendMessage(prompt, overrides, activeSelectedDocs)}
                    className="rounded-xl border border-slate-200 bg-white px-3.5 py-2.5 text-xs font-medium text-slate-700 transition hover:border-indigo-400 hover:bg-indigo-50/50 dark:border-slate-800 dark:bg-slate-900 dark:text-slate-300 dark:hover:border-indigo-700 dark:hover:bg-indigo-950/30"
                  >
                    {prompt}
                  </button>
                ))}
              </div>
            </div>
          )}

          {messages.map((msg) => (
            <MessageBubble
              key={msg.id}
              message={msg}
              onCitationClick={onCitationClick}
            />
          ))}
          <div ref={bottomRef} />
        </div>
      </div>

      {/* Advanced settings drawer */}
      <AdvancedSettingsDrawer
        open={settingsOpen}
        value={overrides}
        onChange={setOverrides}
        onClose={() => setSettingsOpen(false)}
      />

      {/* Composer */}
      <form
        onSubmit={handleSubmit}
        className="border-t border-slate-200 bg-white px-4 py-3 dark:border-slate-800 dark:bg-slate-900"
      >
        {docs.length > 0 && (
          <div
            className="mx-auto mb-2 flex max-w-3xl flex-wrap items-center gap-1.5"
            aria-label="Document search scope"
          >
            <span className="mr-0.5 text-[11px] font-medium text-slate-500 dark:text-slate-400">
              Scope:
            </span>
            <button
              type="button"
              onClick={() => setSelectedDocs([])}
              aria-pressed={activeSelectedDocs.length === 0}
              className={`rounded-full border px-2.5 py-0.5 text-[11px] font-medium transition ${
                activeSelectedDocs.length === 0
                  ? 'border-indigo-500 bg-indigo-600 text-white'
                  : 'border-slate-200 bg-slate-50 text-slate-600 hover:border-indigo-300 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-300'
              }`}
            >
              All docs
            </button>
            {docs.map((doc) => {
              const selected = activeSelectedDocs.includes(doc.id)
              return (
                <button
                  key={doc.id}
                  type="button"
                  onClick={() => toggleDoc(doc.id)}
                  aria-pressed={selected}
                  title={`Toggle ${doc.original_name}`}
                  className={`inline-flex max-w-[200px] items-center gap-1 rounded-full border px-2.5 py-0.5 text-[11px] font-medium transition ${
                    selected
                      ? 'border-indigo-500 bg-indigo-50 text-indigo-700 dark:border-indigo-500 dark:bg-indigo-950/70 dark:text-indigo-200'
                      : 'border-slate-200 bg-white text-slate-600 hover:border-indigo-300 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-300'
                  }`}
                >
                  <FileText className="h-3 w-3 shrink-0" />
                  <span className="truncate">{doc.original_name}</span>
                </button>
              )
            })}
          </div>
        )}
        <div className="mx-auto flex max-w-3xl items-end gap-2">
          <textarea
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === 'Enter' && !e.shiftKey) {
                e.preventDefault()
                if (input.trim() && !isStreaming && !noDocuments) {
                  const next = input
                  setInput('')
                  void sendMessage(next, overrides, activeSelectedDocs)
                }
              }
            }}
            rows={1}
            placeholder={
              noDocuments
                ? 'Upload a document first to start asking questions…'
                : 'Ask a question… (Enter to send, Shift+Enter for newline)'
            }
            disabled={noDocuments}
            aria-label="Question input"
            className="max-h-36 flex-1 resize-none rounded-xl border border-slate-300 bg-slate-50 px-3.5 py-2.5 text-sm text-slate-900 placeholder:text-slate-400 focus:border-indigo-500 focus:bg-white focus:outline-none focus:ring-2 focus:ring-indigo-500/20 disabled:opacity-60 dark:border-slate-700 dark:bg-slate-950 dark:text-slate-100 dark:focus:bg-slate-950"
          />

          {isStreaming ? (
            <button
              type="button"
              onClick={stopGeneration}
              aria-label="Stop generation"
              className="inline-flex h-10 items-center gap-1.5 rounded-xl bg-red-600 px-3.5 text-sm font-medium text-white transition hover:bg-red-700"
            >
              <Square className="h-3.5 w-3.5 fill-current" />
              Stop
            </button>
          ) : (
            <button
              type="submit"
              disabled={!input.trim() || noDocuments}
              aria-label="Send question"
              className="inline-flex h-10 items-center gap-1.5 rounded-xl bg-indigo-600 px-4 text-sm font-medium text-white transition hover:bg-indigo-700 disabled:cursor-not-allowed disabled:opacity-50"
            >
              <SendHorizontal className="h-4 w-4" />
              Send
            </button>
          )}
        </div>
      </form>
    </div>
  )
}
