import { describe, expect, it } from 'vitest'
import { parseSseChunk, readSseStream } from './sse'
import type { SseEvent } from '../types'

describe('parseSseChunk', () => {
  it('parses complete metadata, token, done, and error events', () => {
    const raw =
      'data: {"type":"metadata","citations":[],"chunks_retrieved":2,"is_refusal":false,"rewritten_query":"q","input_tokens":0,"output_tokens":0,"model":"","cache_hit":false,"session_id":1}\n\n' +
      'data: {"type":"token","text":"Hello "}\n\n' +
      'data: {"type":"done","citations":[],"is_refusal":false,"input_tokens":10,"output_tokens":5,"latency_ms":120,"model":"test","cache_hit":false,"session_id":1}\n\n' +
      'data: {"type":"error","message":"boom"}\n\n'

    const { events, remainder } = parseSseChunk('', raw)
    expect(remainder).toBe('')
    expect(events.map((e) => e.type)).toEqual(['metadata', 'token', 'done', 'error'])
    expect(events[1]).toEqual({ type: 'token', text: 'Hello ' })
    expect(events[3]).toEqual({ type: 'error', message: 'boom' })
  })

  it('buffers partial frames across chunks and normalizes CRLF', () => {
    const first = parseSseChunk('', 'data: {"type":"tok')
    expect(first.events).toEqual([])
    expect(first.remainder).toBe('data: {"type":"tok')

    const second = parseSseChunk(first.remainder, 'en","text":"world"}\r\n\r\n')
    expect(second.events).toEqual([{ type: 'token', text: 'world' }])
    expect(second.remainder).toBe('')
  })

  it('skips malformed JSON and unknown event types', () => {
    const raw =
      'data: not-json\n\n' +
      'data: {"type":"unknown","foo":"bar"}\n\n' +
      'data: {"type":"token","text":"ok"}\n\n'

    const { events } = parseSseChunk('', raw)
    expect(events).toEqual([{ type: 'token', text: 'ok' }])
  })
})

describe('readSseStream', () => {
  it('yields events across arbitrary byte boundaries and flushes trailing frame', async () => {
    const encoder = new TextEncoder()
    const chunks = [
      'data: {"type":"token","text":"A"}\n\n',
      'data: {"type":"token","text":"B"}\n',
      '\ndata: {"type":"done","citations":[],"is_refusal":false,"input_tokens":1,"output_tokens":2,"latency_ms":5,"model":"m","cache_hit":false,"session_id":null}',
    ]

    const stream = new ReadableStream<Uint8Array>({
      start(controller) {
        for (const c of chunks) {
          controller.enqueue(encoder.encode(c))
        }
        controller.close()
      },
    })

    const collected: SseEvent[] = []
    for await (const ev of readSseStream(stream)) {
      collected.push(ev)
    }

    expect(collected.map((e) => e.type)).toEqual(['token', 'token', 'done'])
  })
})
