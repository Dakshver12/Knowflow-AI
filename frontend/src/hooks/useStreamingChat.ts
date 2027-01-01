import { useCallback, useRef, useState } from 'react'
import { useQueryClient } from '@tanstack/react-query'
import { ApiError, createSession, streamQuery } from '../api'
import type { ChatMessageItem, QueryOverrides, UiMessage } from '../types'
import { useToast } from './useToast'

function makeLocalId(prefix: string): string {
  return `${prefix}-${Date.now()}-${Math.random().toString(36).slice(2, 8)}`
}

export function mapSessionMessages(messages: ChatMessageItem[]): UiMessage[] {
  let lastUserQuery = ''
  return messages.map((m) => {
    if (m.role === 'user') {
      lastUserQuery = m.content
      return {
        id: `db-${m.id}`,
        role: 'user',
        content: m.content,
        citations: [],
        isRefusal: false,
        streaming: false,
        rewrittenQuery: m.rewritten_query,
      }
    }
    return {
      id: `db-${m.id}`,
      role: 'assistant',
      content: m.content,
      citations: m.citations ?? [],
      isRefusal: m.is_refusal,
      streaming: false,
      originalQuery: lastUserQuery,
      inputTokens: m.input_tokens,
      outputTokens: m.output_tokens,
      latencyMs: m.latency_ms,
    }
  })
}

interface UseStreamingChatOptions {
  activeSessionId: number | null
  onSessionCreated: (sessionId: number) => void
}

export function useStreamingChat({
  activeSessionId,
  onSessionCreated,
}: UseStreamingChatOptions) {
  const [messages, setMessages] = useState<UiMessage[]>([])
  const [isStreaming, setIsStreaming] = useState(false)
  const abortRef = useRef<AbortController | null>(null)
  const queryClient = useQueryClient()
  const { pushToast } = useToast()

  const stopGeneration = useCallback(() => {
    abortRef.current?.abort()
    abortRef.current = null
    setIsStreaming(false)
    setMessages((prev) =>
      prev.map((m) => (m.streaming ? { ...m, streaming: false } : m)),
    )
  }, [])

  const resetMessages = useCallback((next: UiMessage[]) => {
    abortRef.current?.abort()
    abortRef.current = null
    setIsStreaming(false)
    setMessages(next)
  }, [])

  const sendMessage = useCallback(
    async (rawQuery: string, overrides: QueryOverrides, docIds?: number[]) => {
      const query = rawQuery.trim()
      if (!query || isStreaming) return

      let sessionId = activeSessionId
      if (sessionId === null) {
        try {
          const created = await createSession()
          sessionId = created.id
          onSessionCreated(created.id)
          await queryClient.invalidateQueries({ queryKey: ['sessions'] })
        } catch (err) {
          const msg = err instanceof ApiError ? err.detail : 'Failed to create chat session.'
          pushToast(msg, 'error')
          return
        }
      }

      const userMsgId = makeLocalId('user')
      const assistantMsgId = makeLocalId('assistant')

      setMessages((prev) => [
        ...prev,
        {
          id: userMsgId,
          role: 'user',
          content: query,
          citations: [],
          isRefusal: false,
          streaming: false,
        },
        {
          id: assistantMsgId,
          role: 'assistant',
          content: '',
          citations: [],
          isRefusal: false,
          streaming: true,
          originalQuery: query,
        },
      ])

      const controller = new AbortController()
      abortRef.current = controller
      setIsStreaming(true)

      try {
        for await (const event of streamQuery(
          {
            query,
            session_id: sessionId,
            doc_ids: docIds && docIds.length > 0 ? docIds : undefined,
            top_k: overrides.top_k,
            min_score: overrides.min_score,
            use_hybrid: overrides.use_hybrid,
            use_reranker: overrides.use_reranker,
          },
          controller.signal,
        )) {
          if (event.type === 'metadata') {
            setMessages((prev) =>
              prev.map((m) =>
                m.id === assistantMsgId
                  ? {
                      ...m,
                      citations: event.citations,
                      rewrittenQuery: event.rewritten_query,
                      isRefusal: event.is_refusal,
                      cacheHit: event.cache_hit,
                      model: event.model || undefined,
                    }
                  : m,
              ),
            )
          } else if (event.type === 'token') {
            setMessages((prev) =>
              prev.map((m) =>
                m.id === assistantMsgId
                  ? { ...m, content: m.content + event.text }
                  : m,
              ),
            )
          } else if (event.type === 'done') {
            setMessages((prev) =>
              prev.map((m) =>
                m.id === assistantMsgId
                  ? {
                      ...m,
                      citations: event.citations,
                      isRefusal: event.is_refusal,
                      inputTokens: event.input_tokens,
                      outputTokens: event.output_tokens,
                      latencyMs: event.latency_ms,
                      model: event.model,
                      cacheHit: event.cache_hit,
                      truncated: event.truncated ?? false,
                      streaming: false,
                    }
                  : m,
              ),
            )
          } else if (event.type === 'error') {
            setMessages((prev) =>
              prev.map((m) =>
                m.id === assistantMsgId
                  ? { ...m, streaming: false, error: event.message }
                  : m,
              ),
            )
            pushToast(event.message, 'error')
          }
        }
      } catch (err) {
        if (err instanceof DOMException && err.name === 'AbortError') {
          return
        }
        const message =
          err instanceof ApiError
            ? err.detail
            : err instanceof Error
              ? err.message
              : 'Streaming failed.'
        setMessages((prev) =>
          prev.map((m) =>
            m.id === assistantMsgId ? { ...m, streaming: false, error: message } : m,
          ),
        )
        pushToast(message, 'error')
      } finally {
        if (abortRef.current === controller) {
          abortRef.current = null
        }
        setIsStreaming(false)
        setMessages((prev) =>
          prev.map((m) => (m.id === assistantMsgId ? { ...m, streaming: false } : m)),
        )
        void queryClient.invalidateQueries({ queryKey: ['sessions'] })
        if (sessionId !== null) {
          void queryClient.invalidateQueries({ queryKey: ['session', sessionId] })
        }
      }
    },
    [activeSessionId, isStreaming, onSessionCreated, pushToast, queryClient],
  )

  return {
    messages,
    isStreaming,
    sendMessage,
    stopGeneration,
    resetMessages,
  }
}
