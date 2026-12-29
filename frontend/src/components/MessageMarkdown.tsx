import { Children, cloneElement, isValidElement, type ReactNode } from 'react'
import ReactMarkdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import type { Citation } from '../types'
import { CitationChip } from './CitationChip'

interface MessageMarkdownProps {
  content: string
  citations: Citation[]
  onCitationClick: (citation: Citation) => void
}

const CITATION_SPLIT_RE = /(\[\d+\])/g
const CITATION_NUM_RE = /^\[(\d+)\]$/

function renderTextWithCitations(
  text: string,
  citationMap: Map<number, Citation>,
  onCitationClick: (citation: Citation) => void,
): ReactNode {
  const parts = text.split(CITATION_SPLIT_RE)
  if (parts.length === 1) return text

  return parts.map((part, idx) => {
    const match = CITATION_NUM_RE.exec(part)
    if (!match) return part
    const label = Number(match[1])
    const citation = citationMap.get(label)
    if (!citation) return part
    return (
      <CitationChip
        key={`${label}-${idx}`}
        label={label}
        citation={citation}
        onClick={onCitationClick}
      />
    )
  })
}

function injectCitations(
  children: ReactNode,
  citationMap: Map<number, Citation>,
  onCitationClick: (citation: Citation) => void,
): ReactNode {
  return Children.map(children, (child) => {
    if (typeof child === 'string') {
      return renderTextWithCitations(child, citationMap, onCitationClick)
    }
    if (isValidElement<{ children?: ReactNode }>(child)) {
      if (child.type === 'code' || child.type === 'pre') return child
      if (child.props.children === undefined) return child
      return cloneElement(child, {
        children: injectCitations(child.props.children, citationMap, onCitationClick),
      })
    }
    return child
  })
}

export function MessageMarkdown({
  content,
  citations,
  onCitationClick,
}: MessageMarkdownProps) {
  const citationMap = new Map<number, Citation>()
  for (const c of citations) {
    citationMap.set(c.label, c)
  }

  const wrap = (children: ReactNode) =>
    citationMap.size > 0 ? injectCitations(children, citationMap, onCitationClick) : children

  return (
    <div className="prose-chat text-sm">
      <ReactMarkdown
        remarkPlugins={[remarkGfm]}
        components={{
          p: ({ children }) => <p>{wrap(children)}</p>,
          li: ({ children }) => <li>{wrap(children)}</li>,
          td: ({ children }) => <td>{wrap(children)}</td>,
          blockquote: ({ children }) => <blockquote>{wrap(children)}</blockquote>,
          strong: ({ children }) => <strong>{wrap(children)}</strong>,
          em: ({ children }) => <em>{wrap(children)}</em>,
        }}
      >
        {content}
      </ReactMarkdown>
    </div>
  )
}
