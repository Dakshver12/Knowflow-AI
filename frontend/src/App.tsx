import { useState } from 'react'
import { Navigate, Route, Routes } from 'react-router-dom'
import { Layout } from './components/Layout'
import { ChatPage } from './pages/ChatPage'
import { DocumentsPage } from './pages/DocumentsPage'
import { EvalPage } from './pages/EvalPage'
import type { Citation } from './types'

export default function App() {
  const [activeCitation, setActiveCitation] = useState<Citation | null>(null)

  return (
    <Layout
      activeCitation={activeCitation}
      onCloseCitation={() => setActiveCitation(null)}
    >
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
        <Route path="/eval" element={<EvalPage />} />
        <Route path="*" element={<Navigate to="/chat" replace />} />
      </Routes>
    </Layout>
  )
}
