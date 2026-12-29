import { useEffect, useRef, useState, type FormEvent } from 'react'
import { Link, useNavigate, useParams } from 'react-router-dom'
import { useQuery } from '@tanstack/react-query'
import {
  FileUp,
  SendHorizontal,
  SlidersHorizontal,
  Square,
  BookOpenCheck,
} from 'lucide-react'
import { getSession, listDocuments } from '../api'
import { AdvancedSettingsDrawer } from '../components/AdvancedSettingsDrawer'
import { MessageBubble } from '../components/MessageBubble'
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

export function ChatPage({ onCitationClick }: ChatPageProps) {
  const navigate = useNavigate()
  const { sessionId: paramSessionId } = useParams<{ sessionId?: string }>()
  const parsedSessionId = paramSessionId ? Number(paramSessionId) : null
  const activeSessionId =
    parsedSessionId !== null && Number.isFinite(parsedSessionId) ? parsedSessionId : null

  const [input, setInput] = useState('')
  const [settingsOpen, setSettingsOpen] = useState(false)
  const [overrides, setOverrides] = useState<QueryOverrides>(DEFAULT_OVERRIDES)
  const bottomRef = useRef<HTMLDivElement | null>(null)
  const skipNextHydrateRef = useRef<number | null>(null)

  const docsQuery = useQuery({
    queryKey: ['documents'],
    queryFn: listDocuments,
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
        navigate(`/chat/${createdId}`, { replace: true })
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

  const handleSubmit = (e: FormEvent) => {
    e.preventDefault()
    if (!input.trim() || isStreaming) return
    const next = input
    setInput('')
    void sendMessage(next, overrides)
  }

  const noDocuments = docsQuery.data !== undefined && docsQuery.data.length === 0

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
              ? `${docsQuery.data.length} document${docsQuery.data.length === 1 ? '' : 's'} indexed`
              : 'Loading document index…'}
          </p>
        </div>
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

      {/* Messages area */}
      <div className="flex-1 overflow-y-auto px-4 py-6">
        <div className="mx-auto max-w-3xl space-y-4">
          {activeSessionId !== null && sessionQuery.isLoading && messages.length === 0 && (
            <div className="space-y-3">
              <Skeleton className="ml-auto h-10 w-1/2 rounded-2xl" />
              <Skeleton className="h-24 w-3/4 rounded-2xl" />
            </div>
          )}

          {noDocuments && messages.length === 0 && (
            <div className="mx-auto max-w-md rounded-2xl border border-dashed border-slate-300 bg-white p-8 text-center dark:border-slate-700 dark:bg-slate-900">
              <FileUp className="mx-auto h-10 w-10 text-indigo-600 dark:text-indigo-400" />
              <h2 className="mt-3 text-base font-semibold text-slate-900 dark:text-slate-100">
                No documents uploaded yet
              </h2>
              <p className="mt-1.5 text-sm text-slate-600 dark:text-slate-400">
                KnowFlow answers strictly from your uploaded study materials with verifiable citations.
              </p>
              <Link
                to="/documents"
                className="mt-4 inline-flex items-center gap-2 rounded-lg bg-indigo-600 px-4 py-2 text-sm font-medium text-white transition hover:bg-indigo-700"
              >
                Upload documents
              </Link>
            </div>
          )}

          {!noDocuments && messages.length === 0 && !sessionQuery.isLoading && (
            <div className="mx-auto max-w-md py-12 text-center">
              <BookOpenCheck className="mx-auto h-10 w-10 text-indigo-500" />
              <h2 className="mt-3 text-base font-semibold text-slate-900 dark:text-slate-100">
                Ask a question about your notes
              </h2>
              <p className="mt-1 text-sm text-slate-500 dark:text-slate-400">
                Answers stream live with clickable <span className="font-mono">[n]</span> citation chips linked to source chunks.
              </p>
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
                  void sendMessage(next, overrides)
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
