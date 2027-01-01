import { AlertCircle, AlertTriangle, Clock, Cpu, DatabaseZap, FileSearch, Sparkles } from 'lucide-react'
import type { Citation, UiMessage } from '../types'
import { CitationChip } from './CitationChip'
import { MessageMarkdown } from './MessageMarkdown'

interface MessageBubbleProps {
  message: UiMessage
  onCitationClick: (citation: Citation) => void
}

export function MessageBubble({ message, onCitationClick }: MessageBubbleProps) {
  if (message.role === 'user') {
    return (
      <div className="flex justify-end">
        <div className="max-w-[85%] rounded-2xl rounded-br-sm bg-indigo-600 px-4 py-2.5 text-sm text-white shadow-sm sm:max-w-[75%]">
          <p className="whitespace-pre-wrap leading-relaxed">{message.content}</p>
        </div>
      </div>
    )
  }

  const showRewritten =
    Boolean(message.rewrittenQuery) &&
    Boolean(message.originalQuery) &&
    message.rewrittenQuery!.trim().toLowerCase() !==
      message.originalQuery!.trim().toLowerCase()

  const hasFooter =
    !message.streaming &&
    (message.latencyMs !== undefined ||
      message.inputTokens !== undefined ||
      message.outputTokens !== undefined ||
      message.model ||
      message.cacheHit ||
      showRewritten)

  return (
    <div className="flex justify-start">
      <div
        className={`w-full max-w-[90%] rounded-2xl rounded-bl-sm border px-4 py-3 shadow-sm sm:max-w-[82%] ${
          message.isRefusal
            ? 'border-amber-300 bg-amber-50/90 text-amber-950 dark:border-amber-700/70 dark:bg-amber-950/35 dark:text-amber-100'
            : message.error
              ? 'border-red-200 bg-red-50 text-red-900 dark:border-red-900/60 dark:bg-red-950/40 dark:text-red-100'
              : 'border-slate-200 bg-white text-slate-900 dark:border-slate-800 dark:bg-slate-900 dark:text-slate-100'
        }`}
      >
        {message.isRefusal && (
          <div className="mb-2 inline-flex items-center gap-1.5 rounded-full border border-amber-300 bg-amber-100 px-2.5 py-0.5 text-xs font-medium text-amber-900 dark:border-amber-700 dark:bg-amber-900/50 dark:text-amber-200">
            <FileSearch className="h-3.5 w-3.5" />
            Not found in your documents
          </div>
        )}

        {message.content ? (
          <MessageMarkdown
            content={message.content}
            citations={message.citations}
            onCitationClick={onCitationClick}
          />
        ) : message.streaming ? (
          <div className="flex items-center gap-2 text-sm text-slate-500 dark:text-slate-400">
            <span className="inline-block h-2 w-2 animate-pulse rounded-full bg-indigo-500" />
            Searching documents and drafting answer…
          </div>
        ) : null}

        {message.streaming && message.content && (
          <span
            className="ml-0.5 inline-block h-4 w-1.5 animate-pulse rounded-sm bg-indigo-500 align-middle"
            aria-label="Generating"
          />
        )}

        {message.truncated && !message.streaming && (
          <div
            role="status"
            className="mt-3 flex items-start gap-2 rounded-lg border border-amber-300 bg-amber-50 px-3 py-2 text-xs text-amber-900 dark:border-amber-700/70 dark:bg-amber-950/35 dark:text-amber-200"
          >
            <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0" />
            <span>
              This answer was cut off because it reached the model&apos;s output limit, so it may be
              incomplete. Ask for it in smaller parts, or raise <code>LLM_MAX_TOKENS</code> in
              <code> backend/.env</code> (try 4096) and restart the backend.
            </span>
          </div>
        )}

        {message.error && (
          <div className="mt-2 flex items-center gap-1.5 text-xs text-red-700 dark:text-red-300">
            <AlertCircle className="h-3.5 w-3.5 shrink-0" />
            <span>{message.error}</span>
          </div>
        )}

        {!message.streaming && !message.isRefusal && message.citations.length > 0 && (
          <div className="mt-3 flex flex-wrap items-center gap-1.5 border-t border-slate-100 pt-2 dark:border-slate-800">
            <span className="text-[11px] font-medium uppercase tracking-wide text-slate-400 dark:text-slate-500">
              Sources
            </span>
            {message.citations.map((c) => (
              <span
                key={`${c.label}-${c.chunk_id}`}
                className="inline-flex items-center gap-1 text-xs text-slate-600 dark:text-slate-400"
              >
                <CitationChip label={c.label} citation={c} onClick={onCitationClick} />
                <span className="max-w-[140px] truncate">{c.doc_name}</span>
              </span>
            ))}
          </div>
        )}

        {hasFooter && (
          <div className="mt-2.5 flex flex-wrap items-center gap-x-3 gap-y-1 border-t border-slate-100 pt-2 text-[11px] text-slate-500 dark:border-slate-800 dark:text-slate-400">
            {message.latencyMs !== undefined && (
              <span className="inline-flex items-center gap-1">
                <Clock className="h-3 w-3" />
                {message.latencyMs} ms
              </span>
            )}
            {(message.inputTokens !== undefined || message.outputTokens !== undefined) && (
              <span className="inline-flex items-center gap-1">
                <Sparkles className="h-3 w-3" />
                {message.inputTokens ?? 0} in / {message.outputTokens ?? 0} out
              </span>
            )}
            {message.model && (
              <span className="inline-flex items-center gap-1">
                <Cpu className="h-3 w-3" />
                {message.model}
              </span>
            )}
            {message.cacheHit && (
              <span className="inline-flex items-center gap-1 rounded-full bg-emerald-100 px-2 py-0.5 font-medium text-emerald-800 dark:bg-emerald-900/50 dark:text-emerald-200">
                <DatabaseZap className="h-3 w-3" />
                Cache hit
              </span>
            )}
            {showRewritten && (
              <span className="w-full truncate text-[11px] italic text-slate-500 dark:text-slate-400">
                Rewritten query: “{message.rewrittenQuery}”
              </span>
            )}
          </div>
        )}
      </div>
    </div>
  )
}
