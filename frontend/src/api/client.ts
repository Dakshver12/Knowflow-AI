import type {
  ChunkDetail,
  DeleteResponse,
  DocumentItem,
  EvalRunDetail,
  EvalRunSummary,
  IngestionJob,
  IngestResponse,
  QueryRequest,
  QueryResponse,
  QuizRequest,
  QuizResponse,
  SessionDetail,
  SessionItem,
  SseEvent,
} from '../types'
import { readSseStream } from './sse'

export const API_BASE_URL = (import.meta.env.VITE_API_URL ?? '').replace(/\/+$/, '')

export class ApiError extends Error {
  readonly status: number
  readonly detail: string

  constructor(status: number, detail: string) {
    super(detail)
    this.name = 'ApiError'
    this.status = status
    this.detail = detail
  }
}

function extractDetail(raw: string, fallback: string): string {
  if (!raw) return fallback
  try {
    const parsed: unknown = JSON.parse(raw)
    if (typeof parsed === 'object' && parsed !== null && 'detail' in parsed) {
      const detail = (parsed as { detail: unknown }).detail
      if (typeof detail === 'string') return detail
      return JSON.stringify(detail)
    }
  } catch {
    // Plain text error response
  }
  return raw
}

async function request<T>(
  method: string,
  path: string,
  body?: unknown,
  signal?: AbortSignal,
): Promise<T> {
  const headers: Record<string, string> = {}
  if (body !== undefined && !(body instanceof FormData)) {
    headers['Content-Type'] = 'application/json'
  }

  const res = await fetch(`${API_BASE_URL}${path}`, {
    method,
    headers,
    body: body instanceof FormData ? body : body !== undefined ? JSON.stringify(body) : undefined,
    signal,
  })

  if (!res.ok) {
    const raw = await res.text().catch(() => '')
    throw new ApiError(res.status, extractDetail(raw, `${res.status} ${res.statusText}`))
  }

  if (res.status === 204) {
    return undefined as T
  }

  return res.json() as Promise<T>
}

// ------------------------------------------------------------------ //
// Documents
// ------------------------------------------------------------------ //

export function listDocuments(): Promise<DocumentItem[]> {
  return request<DocumentItem[]>('GET', '/documents')
}

export function uploadDocumentWithProgress(
  file: File,
  onProgress: (percent: number) => void,
  signal?: AbortSignal,
): Promise<IngestResponse> {
  return new Promise<IngestResponse>((resolve, reject) => {
    const xhr = new XMLHttpRequest()
    xhr.open('POST', `${API_BASE_URL}/documents`)

    xhr.upload.onprogress = (event) => {
      if (event.lengthComputable) {
        onProgress(Math.round((event.loaded / event.total) * 100))
      }
    }

    xhr.onload = () => {
      if (xhr.status >= 200 && xhr.status < 300) {
        try {
          resolve(JSON.parse(xhr.responseText) as IngestResponse)
        } catch {
          reject(new ApiError(xhr.status, 'Invalid response from server.'))
        }
        return
      }
      reject(
        new ApiError(
          xhr.status,
          extractDetail(xhr.responseText, `${xhr.status} ${xhr.statusText}`),
        ),
      )
    }

    xhr.onerror = () => {
      reject(new ApiError(0, 'Network error while uploading file.'))
    }

    xhr.onabort = () => {
      reject(new DOMException('Upload aborted', 'AbortError'))
    }

    if (signal) {
      signal.addEventListener('abort', () => xhr.abort(), { once: true })
    }

    const form = new FormData()
    form.append('file', file)
    xhr.send(form)
  })
}

export function startDocumentUploadWithProgress(
  file: File,
  onProgress: (percent: number) => void,
  signal?: AbortSignal,
): Promise<IngestionJob> {
  return new Promise<IngestionJob>((resolve, reject) => {
    const xhr = new XMLHttpRequest()
    xhr.open('POST', `${API_BASE_URL}/documents/async`)

    xhr.upload.onprogress = (event) => {
      if (event.lengthComputable) {
        onProgress(Math.round((event.loaded / event.total) * 100))
      }
    }

    xhr.onload = () => {
      if (xhr.status >= 200 && xhr.status < 300) {
        try {
          resolve(JSON.parse(xhr.responseText) as IngestionJob)
        } catch {
          reject(new ApiError(xhr.status, 'Invalid response from server.'))
        }
        return
      }
      reject(
        new ApiError(
          xhr.status,
          extractDetail(xhr.responseText, `${xhr.status} ${xhr.statusText}`),
        ),
      )
    }

    xhr.onerror = () => {
      reject(new ApiError(0, 'Network error while uploading file.'))
    }

    xhr.onabort = () => {
      reject(new DOMException('Upload aborted', 'AbortError'))
    }

    if (signal) {
      signal.addEventListener('abort', () => xhr.abort(), { once: true })
    }

    const form = new FormData()
    form.append('file', file)
    xhr.send(form)
  })
}

export function listIngestionJobs(): Promise<IngestionJob[]> {
  return request<IngestionJob[]>('GET', '/documents/jobs')
}

export function getIngestionJob(jobId: string): Promise<IngestionJob> {
  return request<IngestionJob>('GET', `/documents/jobs/${encodeURIComponent(jobId)}`)
}

export function deleteDocument(id: number): Promise<DeleteResponse> {
  return request<DeleteResponse>('DELETE', `/documents/${id}`)
}

// ------------------------------------------------------------------ //
// Query & Streaming
// ------------------------------------------------------------------ //

export function queryDocuments(
  params: QueryRequest,
  signal?: AbortSignal,
): Promise<QueryResponse> {
  return request<QueryResponse>('POST', '/query', params, signal)
}

export async function* streamQuery(
  params: QueryRequest,
  signal?: AbortSignal,
): AsyncGenerator<SseEvent> {
  const res = await fetch(`${API_BASE_URL}/query/stream`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(params),
    signal,
  })

  if (!res.ok) {
    const raw = await res.text().catch(() => '')
    throw new ApiError(res.status, extractDetail(raw, `${res.status} ${res.statusText}`))
  }

  if (!res.body) {
    throw new ApiError(500, 'Streaming response body is empty.')
  }

  yield* readSseStream(res.body)
}

// ------------------------------------------------------------------ //
// Sessions
// ------------------------------------------------------------------ //

export function listSessions(): Promise<SessionItem[]> {
  return request<SessionItem[]>('GET', '/sessions')
}

export function createSession(title = 'New conversation'): Promise<SessionItem> {
  return request<SessionItem>('POST', '/sessions', { title })
}

export function getSession(id: number): Promise<SessionDetail> {
  return request<SessionDetail>('GET', `/sessions/${id}`)
}

export function renameSession(id: number, title: string): Promise<SessionItem> {
  return request<SessionItem>('PATCH', `/sessions/${id}`, { title })
}

export function deleteSession(id: number): Promise<void> {
  return request<void>('DELETE', `/sessions/${id}`)
}

// ------------------------------------------------------------------ //
// Chunks
// ------------------------------------------------------------------ //

export function getChunk(chunkId: number): Promise<ChunkDetail> {
  return request<ChunkDetail>('GET', `/chunks/${chunkId}`)
}

// ------------------------------------------------------------------ //
// Eval Runs
// ------------------------------------------------------------------ //

export function listEvalRuns(): Promise<EvalRunSummary[]> {
  return request<EvalRunSummary[]>('GET', '/eval/runs')
}

export function getEvalRun(runId: string): Promise<EvalRunDetail> {
  return request<EvalRunDetail>('GET', `/eval/runs/${encodeURIComponent(runId)}`)
}

// ------------------------------------------------------------------ //
// Quiz
// ------------------------------------------------------------------ //

export function generateQuiz(body: QuizRequest, signal?: AbortSignal): Promise<QuizResponse> {
  return request<QuizResponse>('POST', '/quiz', body, signal)
}
