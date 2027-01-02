/**
 * Strict TypeScript types mirroring the FastAPI backend schemas.
 */

export interface DocumentItem {
  id: number
  original_name: string
  file_type: string
  total_pages: number
  total_chunks: number
}

export interface IngestResponse {
  document: DocumentItem
  chunks_created: number
  message: string
  warning?: string | null
}

export type IngestionStage =
  | 'queued'
  | 'extracting'
  | 'chunking'
  | 'embedding'
  | 'indexing'
  | 'done'
  | 'error'

export interface IngestionJob {
  job_id: string
  filename: string
  stage: IngestionStage
  chunks_done: number
  chunks_total: number
  pages_total: number
  empty_pages: number
  document: DocumentItem | null
  warning: string | null
  error: string | null
  elapsed_ms: number
  created_at: number
}

export interface DeleteResponse {
  message: string
}

export interface Citation {
  label: number
  chunk_id: number
  doc_id: number
  doc_name: string
  page: number
  snippet: string
}

export interface QueryRequest {
  query: string
  session_id?: number | null
  doc_ids?: number[] | null
  top_k?: number | null
  min_score?: number | null
  use_hybrid?: boolean | null
  use_reranker?: boolean | null
}

export interface QueryResponse {
  answer: string
  citations: Citation[]
  is_refusal: boolean
  chunks_retrieved: number
  rewritten_query: string
  input_tokens: number
  output_tokens: number
  latency_ms: number
  model: string
  cache_hit: boolean
  session_id: number | null
  truncated?: boolean
}

export interface SseMetadataEvent {
  type: 'metadata'
  citations: Citation[]
  chunks_retrieved: number
  is_refusal: boolean
  rewritten_query: string
  input_tokens: number
  output_tokens: number
  model: string
  cache_hit: boolean
  session_id: number | null
}

export interface SseTokenEvent {
  type: 'token'
  text: string
}

export interface SseDoneEvent {
  type: 'done'
  citations: Citation[]
  is_refusal: boolean
  input_tokens: number
  output_tokens: number
  latency_ms: number
  model: string
  cache_hit: boolean
  session_id: number | null
  truncated?: boolean
}

export interface SseErrorEvent {
  type: 'error'
  message: string
}

export type SseEvent = SseMetadataEvent | SseTokenEvent | SseDoneEvent | SseErrorEvent

export interface SessionItem {
  id: number
  title: string
  /** Last activity, ISO 8601 with timezone. */
  updated_at?: string | null
}

export interface ChatMessageItem {
  id: number
  role: 'user' | 'assistant'
  content: string
  rewritten_query: string | null
  citations: Citation[]
  is_refusal: boolean
  input_tokens: number
  output_tokens: number
  latency_ms: number
}

export interface SessionDetail extends SessionItem {
  messages: ChatMessageItem[]
}

export interface NeighborChunk {
  chunk_id: number
  page: number
  chunk_index: number
  text: string
}

export interface ChunkDetail {
  chunk_id: number
  doc_id: number
  doc_name: string
  page: number
  chunk_index: number
  text: string
  prev_chunk: NeighborChunk | null
  next_chunk: NeighborChunk | null
}

export interface EvalConfig {
  chunk_size?: number
  chunk_overlap?: number
  hybrid_retrieval?: boolean
  reranker_enabled?: boolean
  retrieval_top_k?: number
  embedding_model?: string
  [key: string]: string | number | boolean | null | undefined
}

export interface EvalRunSummary {
  run_id: string
  name: string
  timestamp: string
  dry_run: boolean | null
  config: EvalConfig
  retrieval: Record<string, number>
  groundedness: Record<string, number>
  abstention: {
    abstention_accuracy?: number
    false_refusal_rate?: number
    correct_refusals?: number
    missed_refusals?: number
    false_refusals?: number
    [key: string]: number | undefined
  }
  tokens: {
    total_input?: number
    total_output?: number
    [key: string]: number | undefined
  }
  latency_ms: {
    total?: number
    avg_per_question?: number
    [key: string]: number | undefined
  }
}

export interface EvalRunDetail extends EvalRunSummary {
  [key: string]: unknown
}

export interface UiMessage {
  id: string
  role: 'user' | 'assistant'
  content: string
  citations: Citation[]
  isRefusal: boolean
  streaming: boolean
  originalQuery?: string
  rewrittenQuery?: string | null
  inputTokens?: number
  outputTokens?: number
  latencyMs?: number
  model?: string
  cacheHit?: boolean
  /** The model hit the output-token limit, so the answer may be incomplete. */
  truncated?: boolean
  error?: string
}

export interface QueryOverrides {
  top_k: number
  min_score: number
  use_hybrid: boolean
  use_reranker: boolean
}

// ------------------------------------------------------------------ //
// Quiz
// ------------------------------------------------------------------ //

export type QuizQuestionType = 'mcq' | 'short'

export interface QuizRequest {
  doc_ids?: number[]
  num_questions: number
  question_types: QuizQuestionType[]
}

export interface QuizCitation {
  chunk_id: number
  doc_id: number
  doc_name: string
  page: number
  snippet: string
}

export interface QuizQuestion {
  id: number
  type: QuizQuestionType
  question: string
  options: string[] | null
  answer: string
  answer_index: number | null
  explanation: string
  evidence: string
  citation: QuizCitation
}

export interface QuizResponse {
  questions: QuizQuestion[]
  requested: number
  generated: number
  dropped: number
  dropped_reasons: string[]
  model: string
  input_tokens: number
  output_tokens: number
  latency_ms: number
}
