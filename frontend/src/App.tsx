import { lazy, Suspense, useState } from 'react'
import { Navigate, Route, Routes } from 'react-router-dom'
import { Layout } from './components/Layout'
import { Skeleton } from './components/Skeleton'
import type { Citation } from './types'

const ChatPage = lazy(() =>
  import('./pages/ChatPage').then((mod) => ({ default: mod.ChatPage })),
)
const DocumentsPage = lazy(() =>
  import('./pages/DocumentsPage').then((mod) => ({ default: mod.DocumentsPage })),
)
const QuizPage = lazy(() =>
  import('./pages/QuizPage').then((mod) => ({ default: mod.QuizPage })),
)
const EvalPage = lazy(() =>
  import('./pages/EvalPage').then((mod) => ({ default: mod.EvalPage })),
)

function RouteFallback() {
  return (
    <div className="flex-1 space-y-4 p-6">
      <Skeleton className="h-8 w-48" />
      <Skeleton className="h-40 w-full rounded-xl" />
    </div>
  )
}

export default function App() {
  const [activeCitation, setActiveCitation] = useState<Citation | null>(null)

  return (
    <Layout
      activeCitation={activeCitation}
      onCloseCitation={() => setActiveCitation(null)}
    >
      <Suspense fallback={<RouteFallback />}>
        <Routes>
          <Route path="/" element={<Navigate to="/chat" replace />} />
          <Route
            path="/chat"
            element={<ChatPage onCitationClick={setActiveCitation} />}
          />
          <Route
            path="/chat/:sessionId"
            element={<ChatPage onCitationClick={setActiveCitation} />}
          />
          <Route path="/documents" element={<DocumentsPage />} />
          <Route path="/quiz" element={<QuizPage onCitationClick={setActiveCitation} />} />
          <Route path="/eval" element={<EvalPage />} />
          <Route path="*" element={<Navigate to="/chat" replace />} />
        </Routes>
      </Suspense>
    </Layout>
  )
}
