import { useState } from 'react'
import { NavLink, useMatch, useNavigate } from 'react-router-dom'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import {
  BarChart3,
  BookOpen,
  Check,
  FileText,
  GraduationCap,
  MessageSquare,
  Moon,
  Pencil,
  Plus,
  Search,
  Sun,
  Trash2,
  X,
} from 'lucide-react'
import { ApiError, deleteSession, listDocuments, listSessions, renameSession } from '../api'
import { useToast } from '../hooks/useToast'
import { filterByTitle, formatSessionTime, groupByDate } from '../lib/sessionGroups'
import type { SessionItem } from '../types'
import { ConfirmDialog } from './ConfirmDialog'
import { Skeleton } from './Skeleton'

interface SessionSidebarProps {
  dark: boolean
  onToggleDark: () => void
  onNavigate?: () => void
}

export function SessionSidebar({ dark, onToggleDark, onNavigate }: SessionSidebarProps) {
  const navigate = useNavigate()
  // The sidebar is rendered by Layout, outside <Routes>, so useParams() cannot see the
  // :sessionId of the chat route. Matching the URL directly works from anywhere.
  const chatMatch = useMatch('/chat/:sessionId')
  const parsedId = chatMatch?.params.sessionId ? Number(chatMatch.params.sessionId) : null
  const activeSessionId = parsedId !== null && Number.isFinite(parsedId) ? parsedId : null
  const queryClient = useQueryClient()
  const { pushToast } = useToast()

  const [editingId, setEditingId] = useState<number | null>(null)
  const [editTitle, setEditTitle] = useState('')
  const [pendingDelete, setPendingDelete] = useState<SessionItem | null>(null)
  const [search, setSearch] = useState('')

  const docsQuery = useQuery({
    queryKey: ['documents'],
    queryFn: listDocuments,
  })

  const sessionsQuery = useQuery({
    queryKey: ['sessions'],
    queryFn: listSessions,
  })

  const docCount = docsQuery.data?.length ?? null

  const allSessions = sessionsQuery.data ?? []
  const visibleSessions = filterByTitle(allSessions, search)
  const groups = groupByDate(visibleSessions)

  // Starting a chat creates nothing on the server. The conversation is saved when the
  // first question is sent, so clicking "New" repeatedly cannot litter the list with
  // empty "New conversation" entries.
  const startNewChat = () => {
    setSearch('')
    navigate('/chat')
    onNavigate?.()
  }

  const renameMutation = useMutation({
    mutationFn: ({ id, title }: { id: number; title: string }) => renameSession(id, title),
    onSuccess: () => {
      setEditingId(null)
      void queryClient.invalidateQueries({ queryKey: ['sessions'] })
    },
    onError: (err) => {
      pushToast(err instanceof ApiError ? err.detail : 'Failed to rename conversation.', 'error')
    },
  })

  const deleteMutation = useMutation({
    mutationFn: (id: number) => deleteSession(id),
    onSuccess: (_data, deletedId) => {
      setPendingDelete(null)
      void queryClient.invalidateQueries({ queryKey: ['sessions'] })
      if (activeSessionId === deletedId) {
        navigate('/chat')
      }
      pushToast('Conversation deleted.', 'success')
    },
    onError: (err) => {
      pushToast(err instanceof ApiError ? err.detail : 'Failed to delete conversation.', 'error')
    },
  })

  const startEditing = (session: SessionItem) => {
    setEditingId(session.id)
    setEditTitle(session.title)
  }

  const commitRename = () => {
    const trimmed = editTitle.trim()
    if (!editingId || !trimmed) {
      setEditingId(null)
      return
    }
    renameMutation.mutate({ id: editingId, title: trimmed })
  }

  const navClass = ({ isActive }: { isActive: boolean }) =>
    `flex items-center gap-2.5 rounded-lg px-3 py-2 text-sm font-medium transition ${
      isActive
        ? 'bg-indigo-50 text-indigo-700 dark:bg-indigo-950/60 dark:text-indigo-300'
        : 'text-slate-700 hover:bg-slate-100 dark:text-slate-300 dark:hover:bg-slate-800/70'
    }`

  return (
    <div className="flex h-full flex-col bg-white dark:bg-slate-900">
      <div className="flex items-center justify-between border-b border-slate-200 px-4 py-3.5 dark:border-slate-800">
        <div className="flex items-center gap-2">
          <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-indigo-600 text-white">
            <BookOpen className="h-4 w-4" />
          </div>
          <div>
            <p className="text-sm font-semibold leading-none text-slate-900 dark:text-slate-100">
              KnowFlow
            </p>
            <p className="mt-0.5 text-[11px] text-slate-500 dark:text-slate-400">
              RAG Study Assistant
            </p>
          </div>
        </div>
        <button
          type="button"
          onClick={onToggleDark}
          aria-label={dark ? 'Switch to light mode' : 'Switch to dark mode'}
          className="rounded-lg p-1.5 text-slate-500 transition hover:bg-slate-100 hover:text-slate-800 dark:text-slate-400 dark:hover:bg-slate-800 dark:hover:text-slate-100"
        >
          {dark ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
        </button>
      </div>

      <nav className="space-y-1 border-b border-slate-200 p-3 dark:border-slate-800" aria-label="Main navigation">
        <NavLink to="/chat" className={navClass} onClick={onNavigate}>
          <MessageSquare className="h-4 w-4" />
          Chat
        </NavLink>
        <NavLink to="/documents" className={navClass} onClick={onNavigate}>
          <FileText className="h-4 w-4" />
          <span className="flex-1">Documents</span>
          {docCount !== null && (
            <span
              className={`rounded-full px-1.5 py-0.5 text-[10px] font-semibold leading-none ${
                docCount === 0
                  ? 'bg-amber-100 text-amber-800 dark:bg-amber-950/70 dark:text-amber-300'
                  : 'bg-slate-200 text-slate-700 dark:bg-slate-700 dark:text-slate-200'
              }`}
              title={
                docCount === 0
                  ? 'Step 1: upload a document'
                  : `${docCount} indexed document${docCount === 1 ? '' : 's'}`
              }
            >
              {docCount === 0 ? 'Add' : docCount}
            </span>
          )}
        </NavLink>
        <NavLink to="/quiz" className={navClass} onClick={onNavigate}>
          <GraduationCap className="h-4 w-4" />
          Quiz
        </NavLink>
        <NavLink to="/eval" className={navClass} onClick={onNavigate}>
          <BarChart3 className="h-4 w-4" />
          Evaluation
        </NavLink>
      </nav>

      <div className="flex items-center justify-between px-4 pb-2 pt-3">
        <span className="text-[11px] font-semibold uppercase tracking-wide text-slate-500 dark:text-slate-400">
          Conversations
        </span>
        <button
          type="button"
          onClick={startNewChat}
          aria-label="Start a new chat"
          className="inline-flex items-center gap-1 rounded-md bg-indigo-600 px-2 py-1 text-xs font-medium text-white transition hover:bg-indigo-700 focus:outline-none focus-visible:ring-2 focus-visible:ring-indigo-400"
        >
          <Plus className="h-3.5 w-3.5" />
          New
        </button>
      </div>

      {allSessions.length > 0 && (
        <div className="relative px-3 pb-2">
          <Search
            className="pointer-events-none absolute left-5 top-2 h-3.5 w-3.5 text-slate-400"
            aria-hidden="true"
          />
          <input
            type="search"
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === 'Escape') setSearch('')
            }}
            placeholder="Search conversations"
            aria-label="Search conversations"
            className="w-full rounded-lg border border-slate-200 bg-slate-50 py-1.5 pl-8 pr-7 text-xs text-slate-900 placeholder:text-slate-500 focus:border-indigo-500 focus:bg-white focus:outline-none focus:ring-2 focus:ring-indigo-500/20 dark:border-slate-700 dark:bg-slate-950 dark:text-slate-100 dark:placeholder:text-slate-400"
          />
          {search && (
            <button
              type="button"
              onClick={() => setSearch('')}
              aria-label="Clear search"
              className="absolute right-4 top-1.5 rounded p-0.5 text-slate-500 hover:bg-slate-200 hover:text-slate-800 dark:hover:bg-slate-700 dark:hover:text-slate-100"
            >
              <X className="h-3.5 w-3.5" />
            </button>
          )}
        </div>
      )}

      <div className="flex-1 overflow-y-auto px-2 pb-3">
        {sessionsQuery.isLoading && (
          <div className="space-y-2 px-2 pt-1">
            <Skeleton className="h-8 w-full" />
            <Skeleton className="h-8 w-full" />
            <Skeleton className="h-8 w-4/5" />
          </div>
        )}

        {sessionsQuery.isError && (
          <p className="px-3 py-2 text-xs text-red-600 dark:text-red-400">
            Could not load conversations.
          </p>
        )}

        {sessionsQuery.data && allSessions.length === 0 && (
          <p className="px-3 py-2 text-xs text-slate-600 dark:text-slate-400">
            No conversations yet. Ask your first question and it will appear here.
          </p>
        )}

        {allSessions.length > 0 && visibleSessions.length === 0 && (
          <p className="px-3 py-2 text-xs text-slate-600 dark:text-slate-400">
            No conversations match &ldquo;{search.trim()}&rdquo;.
          </p>
        )}

        {groups.map((group) => (
          <section key={group.label} aria-label={group.label} className="mb-2">
            <h3 className="px-3 pb-1 pt-2 text-[10px] font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400">
              {group.label}
            </h3>
            <div className="space-y-0.5">
              {group.items.map((session) => {
                const isActive = activeSessionId === session.id
                const isEditing = editingId === session.id
                const when = formatSessionTime(session.updated_at)

                return (
                  <div
                    key={session.id}
                    className={`group flex items-center gap-1 rounded-lg border-l-2 px-2 py-1.5 text-sm transition ${
                      isActive
                        ? 'border-indigo-500 bg-indigo-50 text-indigo-950 dark:border-indigo-400 dark:bg-indigo-950/60 dark:text-indigo-50'
                        : 'border-transparent text-slate-700 hover:bg-slate-100 dark:text-slate-300 dark:hover:bg-slate-800/60'
                    }`}
                  >
                    {isEditing ? (
                      <div className="flex flex-1 items-center gap-1">
                        <input
                          type="text"
                          value={editTitle}
                          onChange={(e) => setEditTitle(e.target.value)}
                          onKeyDown={(e) => {
                            if (e.key === 'Enter') commitRename()
                            if (e.key === 'Escape') setEditingId(null)
                          }}
                          autoFocus
                          aria-label="Rename conversation"
                          className="w-full rounded border border-indigo-400 bg-white px-2 py-0.5 text-xs text-slate-900 focus:outline-none dark:bg-slate-950 dark:text-slate-100"
                        />
                        <button
                          type="button"
                          onClick={commitRename}
                          aria-label="Save conversation name"
                          className="rounded p-1 text-emerald-600 hover:bg-emerald-50 dark:hover:bg-emerald-950"
                        >
                          <Check className="h-3.5 w-3.5" />
                        </button>
                        <button
                          type="button"
                          onClick={() => setEditingId(null)}
                          aria-label="Cancel rename"
                          className="rounded p-1 text-slate-500 hover:bg-slate-200 dark:hover:bg-slate-700"
                        >
                          <X className="h-3.5 w-3.5" />
                        </button>
                      </div>
                    ) : (
                      <>
                        <button
                          type="button"
                          onClick={() => {
                            navigate(`/chat/${session.id}`)
                            onNavigate?.()
                          }}
                          aria-current={isActive ? 'page' : undefined}
                          className="min-w-0 flex-1 rounded px-1 py-0.5 text-left focus:outline-none focus-visible:ring-2 focus-visible:ring-indigo-400"
                          title={session.title}
                        >
                          <span
                            className={`block truncate text-xs ${isActive ? 'font-semibold' : 'font-medium'}`}
                          >
                            {session.title}
                          </span>
                          {when && (
                            <span className="block text-[10px] text-slate-500 dark:text-slate-400">
                              {when}
                            </span>
                          )}
                        </button>
                        <div className="flex shrink-0 items-center opacity-0 transition focus-within:opacity-100 group-hover:opacity-100">
                          <button
                            type="button"
                            onClick={() => startEditing(session)}
                            aria-label={`Rename ${session.title}`}
                            className="rounded p-1 text-slate-500 hover:bg-slate-200 hover:text-slate-800 dark:hover:bg-slate-700 dark:hover:text-slate-100"
                          >
                            <Pencil className="h-3 w-3" />
                          </button>
                          <button
                            type="button"
                            onClick={() => setPendingDelete(session)}
                            aria-label={`Delete ${session.title}`}
                            className="rounded p-1 text-slate-500 hover:bg-red-100 hover:text-red-600 dark:hover:bg-red-950 dark:hover:text-red-400"
                          >
                            <Trash2 className="h-3 w-3" />
                          </button>
                        </div>
                      </>
                    )}
                  </div>
                )
              })}
            </div>
          </section>
        ))}
      </div>

      <ConfirmDialog
        open={pendingDelete !== null}
        title="Delete conversation?"
        description={
          pendingDelete
            ? `This will permanently delete "${pendingDelete.title}" and all its messages.`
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
