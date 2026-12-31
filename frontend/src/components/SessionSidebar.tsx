import { useState } from 'react'
import { NavLink, useNavigate, useParams } from 'react-router-dom'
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
  Sun,
  Trash2,
  X,
} from 'lucide-react'
import { ApiError, createSession, deleteSession, listDocuments, listSessions, renameSession } from '../api'
import { useToast } from '../hooks/useToast'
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
  const { sessionId: paramSessionId } = useParams<{ sessionId?: string }>()
  const activeSessionId = paramSessionId ? Number(paramSessionId) : null
  const queryClient = useQueryClient()
  const { pushToast } = useToast()

  const [editingId, setEditingId] = useState<number | null>(null)
  const [editTitle, setEditTitle] = useState('')
  const [pendingDelete, setPendingDelete] = useState<SessionItem | null>(null)

  const docsQuery = useQuery({
    queryKey: ['documents'],
    queryFn: listDocuments,
  })

  const sessionsQuery = useQuery({
    queryKey: ['sessions'],
    queryFn: listSessions,
  })

  const docCount = docsQuery.data?.length ?? null

  const createMutation = useMutation({
    mutationFn: () => createSession(),
    onSuccess: (created) => {
      void queryClient.invalidateQueries({ queryKey: ['sessions'] })
      navigate(`/chat/${created.id}`)
      onNavigate?.()
    },
    onError: (err) => {
      pushToast(err instanceof ApiError ? err.detail : 'Failed to create chat.', 'error')
    },
  })

  const renameMutation = useMutation({
    mutationFn: ({ id, title }: { id: number; title: string }) => renameSession(id, title),
    onSuccess: () => {
      setEditingId(null)
      void queryClient.invalidateQueries({ queryKey: ['sessions'] })
    },
    onError: (err) => {
      pushToast(err instanceof ApiError ? err.detail : 'Failed to rename session.', 'error')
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
      pushToast('Session deleted.', 'success')
    },
    onError: (err) => {
      pushToast(err instanceof ApiError ? err.detail : 'Failed to delete session.', 'error')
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
          Sessions
        </span>
        <button
          type="button"
          onClick={() => createMutation.mutate()}
          disabled={createMutation.isPending}
          aria-label="New chat session"
          className="inline-flex items-center gap-1 rounded-md bg-indigo-600 px-2 py-1 text-xs font-medium text-white transition hover:bg-indigo-700 disabled:opacity-50"
        >
          <Plus className="h-3.5 w-3.5" />
          New
        </button>
      </div>

      <div className="flex-1 space-y-1 overflow-y-auto px-2 pb-3">
        {sessionsQuery.isLoading && (
          <div className="space-y-2 px-2 pt-1">
            <Skeleton className="h-8 w-full" />
            <Skeleton className="h-8 w-full" />
            <Skeleton className="h-8 w-4/5" />
          </div>
        )}

        {sessionsQuery.isError && (
          <p className="px-3 py-2 text-xs text-red-600 dark:text-red-400">
            Could not load sessions.
          </p>
        )}

        {sessionsQuery.data && sessionsQuery.data.length === 0 && (
          <p className="px-3 py-2 text-xs text-slate-500 dark:text-slate-400">
            No conversations yet.
          </p>
        )}

        {sessionsQuery.data?.map((session) => {
          const isActive = activeSessionId === session.id
          const isEditing = editingId === session.id

          return (
            <div
              key={session.id}
              className={`group flex items-center gap-1 rounded-lg px-2 py-1.5 text-sm transition ${
                isActive
                  ? 'bg-slate-100 font-medium text-slate-900 dark:bg-slate-800 dark:text-slate-100'
                  : 'text-slate-700 hover:bg-slate-100/70 dark:text-slate-300 dark:hover:bg-slate-800/50'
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
                    aria-label="Rename session"
                    className="w-full rounded border border-indigo-400 bg-white px-2 py-0.5 text-xs text-slate-900 focus:outline-none dark:bg-slate-950 dark:text-slate-100"
                  />
                  <button
                    type="button"
                    onClick={commitRename}
                    aria-label="Save session name"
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
                    className="flex-1 truncate px-1 py-0.5 text-left text-xs"
                    title={session.title}
                  >
                    {session.title}
                  </button>
                  <div className="flex shrink-0 items-center opacity-0 transition group-hover:opacity-100 focus-within:opacity-100">
                    <button
                      type="button"
                      onClick={() => startEditing(session)}
                      aria-label={`Rename ${session.title}`}
                      className="rounded p-1 text-slate-400 hover:bg-slate-200 hover:text-slate-700 dark:hover:bg-slate-700 dark:hover:text-slate-200"
                    >
                      <Pencil className="h-3 w-3" />
                    </button>
                    <button
                      type="button"
                      onClick={() => setPendingDelete(session)}
                      aria-label={`Delete ${session.title}`}
                      className="rounded p-1 text-slate-400 hover:bg-red-100 hover:text-red-600 dark:hover:bg-red-950 dark:hover:text-red-400"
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

      <ConfirmDialog
        open={pendingDelete !== null}
        title="Delete session?"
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
