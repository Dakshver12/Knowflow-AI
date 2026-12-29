import type { SseEvent } from '../types'

/**
 * Pure SSE frame parser.
 * Splits a buffered stream chunk on blank lines (\n\n or \r\n\r\n),
 * parses `data:` JSON payloads, and returns complete events plus
 * any trailing incomplete buffer to carry over to the next read.
 */
export function parseSseChunk(
  existingBuffer: string,
  incomingText: string,
): { events: SseEvent[]; remainder: string } {
  const combined = existingBuffer + incomingText.replace(/\r\n/g, '\n')
  const blocks = combined.split('\n\n')
  const remainder = blocks.pop() ?? ''
  const events: SseEvent[] = []

  for (const block of blocks) {
    const dataLines = block
      .split('\n')
      .map((line) => line.trim())
      .filter((line) => line.startsWith('data:'))
      .map((line) => line.slice(5).trim())

    if (dataLines.length === 0) continue
    const payload = dataLines.join('\n')
    if (!payload) continue

    try {
      const parsed: unknown = JSON.parse(payload)
      if (isValidSseEvent(parsed)) {
        events.push(parsed)
      }
    } catch {
      // Ignore malformed SSE JSON frames
    }
  }

  return { events, remainder }
}

function isValidSseEvent(value: unknown): value is SseEvent {
  if (typeof value !== 'object' || value === null || !('type' in value)) {
    return false
  }
  const eventType = (value as { type: unknown }).type
  return (
    eventType === 'metadata' ||
    eventType === 'token' ||
    eventType === 'done' ||
    eventType === 'error'
  )
}

/**
 * Reads a ReadableStream of bytes from a POST SSE response and yields typed SseEvents.
 */
export async function* readSseStream(
  body: ReadableStream<Uint8Array>,
): AsyncGenerator<SseEvent> {
  const reader = body.getReader()
  const decoder = new TextDecoder()
  let buffer = ''

  try {
    while (true) {
      const { done, value } = await reader.read()
      if (done) {
        const flushed = parseSseChunk(buffer, '\n\n')
        for (const event of flushed.events) {
          yield event
        }
        break
      }
      const chunk = decoder.decode(value, { stream: true })
      const parsed = parseSseChunk(buffer, chunk)
      buffer = parsed.remainder
      for (const event of parsed.events) {
        yield event
      }
    }
  } finally {
    reader.releaseLock()
  }
}
