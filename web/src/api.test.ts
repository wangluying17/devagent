import {
  afterEach,
  describe,
  expect,
  it,
  vi,
} from 'vitest'

import {
  ApiError,
  cancelTask,
  createTask,
  createSseParser,
  decideApproval,
  getHealth,
  getTask,
  listApprovals,
  listTasks,
  reconnectDelay,
  streamTaskEvents,
} from './api'
import viteConfig from '../vite.config'

describe('development proxy', () => {
  it('preserves the browser Host for backend same-origin checks', () => {
    const proxy = viteConfig.server?.proxy?.['/api']
    expect(typeof proxy).toBe('object')
    expect(proxy && typeof proxy === 'object' && proxy.changeOrigin).toBe(false)
  })
})

describe('SSE parser', () => {
  it('continues retries with a bounded delay', () => {
    expect(reconnectDelay(0)).toBe(500)
    expect(reconnectDelay(3)).toBe(2000)
    expect(reconnectDelay(100)).toBe(5000)
  })
  it('parses a complete event', () => {
    const onFrame = vi.fn()
    const parser = createSseParser(onFrame)

    parser.feed(
      'id: 1\n' +
      'event: task_created\n' +
      'data: {"status":"pending"}\n\n',
    )

    expect(onFrame).toHaveBeenCalledWith({
      id: '1',
      event: 'task_created',
      data: { status: 'pending' },
    })
  })

  it('handles frames split across chunks', () => {
    const onFrame = vi.fn()
    const parser = createSseParser(onFrame)

    parser.feed('id: 2\nevent: task_started\n')
    parser.feed('data: {"sta')
    parser.feed('tus":"running"}\n\n')

    expect(onFrame).toHaveBeenCalledTimes(1)

    expect(onFrame).toHaveBeenCalledWith({
      id: '2',
      event: 'task_started',
      data: { status: 'running' },
    })
  })

  it('ignores heartbeat comments', () => {
    const onFrame = vi.fn()
    const parser = createSseParser(onFrame)

    parser.feed(': heartbeat\n\n')

    expect(onFrame).not.toHaveBeenCalled()
  })

  it('handles CRLF and multiline JSON', () => {
    const onFrame = vi.fn()
    const parser = createSseParser(onFrame)

    parser.feed(
      'id: 3\r\n' +
      'event: task_completed\r\n' +
      'data: {"status":\r\n' +
      'data: "completed"}\r\n\r\n',
    )

    expect(onFrame).toHaveBeenCalledWith({
      id: '3',
      event: 'task_completed',
      data: { status: 'completed' },
    })
  })

  it('does not assign a lifecycle ID to stream_reset', () => {
    const onFrame = vi.fn()
    const parser = createSseParser(onFrame)

    parser.feed(
      'event: stream_reset\n' +
      'data: {"reason":"history unavailable"}\n\n',
    )

    expect(onFrame).toHaveBeenCalledWith({
      id: null,
      event: 'stream_reset',
      data: { reason: 'history unavailable' },
    })
  })

  it('rejects an oversized buffer', () => {
    const parser = createSseParser(vi.fn())

    expect(() => {
      parser.feed('x'.repeat(65537))
    }).toThrow()
  })
})

describe('API client', () => {
  afterEach(() => {
    vi.unstubAllGlobals()
  })

  it('sends the token only in the authorization header', async () => {
    const fetchMock = vi.fn().mockResolvedValue(
      new Response('[]', { status: 200 }),
    )

    vi.stubGlobal('fetch', fetchMock)

    await listTasks('synthetic-token')

    const [url, options] = fetchMock.mock.calls[0]

    expect(url).toBe('/api/v1/tasks')

    expect(
      options.headers.get('Authorization'),
    ).toBe('Bearer synthetic-token')

    expect(url).not.toContain('synthetic-token')
  })

  it('keeps health, task, approval and event requests on the same origin', async () => {
    const fetchMock = vi.fn().mockImplementation(async (url: string) => (
      url.endsWith('/events')
        ? new Response('', { headers: { 'Content-Type': 'text/event-stream' } })
        : new Response('{}')
    ))
    vi.stubGlobal('fetch', fetchMock)
    const token = 'synthetic-token'
    const approval = {
      approval_id: 'approval-1', task_id: 'task-1', operation: 'apply_patch',
      state: 'pending', operation_digest: 'a'.repeat(64), preview: 'Synthetic patch',
      expires_at: '2027-01-01T00:00:00Z',
    }
    await getHealth(token)
    await listTasks(token)
    await getTask(token, 'task-1')
    await createTask(token, { task: 'test', workspace: '.', editable_files: ['code.py'],
      strategy: 'single', max_attempts: 1, allow_model_data: false })
    await listApprovals(token, 'task-1')
    await decideApproval(token, approval, 'deny')
    await cancelTask(token, 'task-1')
    await streamTaskEvents(token, 'task-1', 1, new AbortController().signal, vi.fn())

    expect(fetchMock).toHaveBeenCalledTimes(8)
    for (const [url, options] of fetchMock.mock.calls) {
      expect(url).toMatch(/^\/(?!\/)/)
      expect(url).not.toContain(token)
      expect(options.headers.get('Authorization')).toBe(`Bearer ${token}`)
    }
  })

  it('binds approval decisions to the actual digest', async () => {
    const fetchMock = vi.fn().mockResolvedValue(
      new Response('{}', { status: 200 }),
    )

    vi.stubGlobal('fetch', fetchMock)

    await decideApproval(
      'synthetic-token',
      {
        approval_id: 'approval-1',
        task_id: 'task-1',
        operation: 'apply_patch',
        state: 'pending',
        operation_digest: 'a'.repeat(64),
        preview: 'synthetic patch',
        expires_at: '2027-01-01T00:00:00Z',
      },
      'approve',
    )

    const [url, options] = fetchMock.mock.calls[0]

    expect(url).toBe(
      '/api/v1/tasks/task-1/approvals/approval-1',
    )

    expect(options.method).toBe('POST')

    expect(JSON.parse(options.body)).toEqual({
      decision: 'approve',
      operation_digest: 'a'.repeat(64),
    })
  })
})

describe('simulated task requests and event streams', () => {
  afterEach(() => vi.unstubAllGlobals())

  it('submits task parameters as JSON and surfaces validation failures', async () => {
    const fetchMock = vi.fn()
      .mockResolvedValueOnce(new Response(JSON.stringify({ task_id: 'task-1', status: 'pending' }), { status: 201 }))
      .mockResolvedValueOnce(new Response('{}', { status: 422 }))
    vi.stubGlobal('fetch', fetchMock)
    const payload = {
      task: 'Fix addition', workspace: '.', editable_files: ['calculator.py'],
      strategy: 'single' as const, max_attempts: 3, allow_model_data: false,
    }
    expect((await createTask('', payload)).task_id).toBe('task-1')
    const [url, options] = fetchMock.mock.calls[0]
    expect(url).toBe('/api/v1/tasks')
    expect(options.method).toBe('POST')
    expect(options.headers.get('Content-Type')).toBe('application/json')
    expect(JSON.parse(options.body)).toEqual(payload)
    await expect(createTask('', payload)).rejects.toMatchObject({ status: 422 })
  })

  it('uses separate approval IDs and digests for each explicit decision', async () => {
    const patch = {
      approval_id: 'patch-1', task_id: 'task-1', operation: 'apply_patch',
      state: 'pending', operation_digest: 'a'.repeat(64), preview: 'Synthetic patch',
      expires_at: '2027-01-01T00:00:00Z',
    }
    const tests = { ...patch, approval_id: 'tests-1', operation: 'run_tests', operation_digest: 'b'.repeat(64), preview: 'Synthetic tests' }
    const fetchMock = vi.fn()
      .mockResolvedValueOnce(new Response(JSON.stringify([patch])))
      .mockResolvedValueOnce(new Response(JSON.stringify({ ...patch, state: 'approved' })))
      .mockResolvedValueOnce(new Response(JSON.stringify([patch, tests])))
      .mockResolvedValueOnce(new Response(JSON.stringify({ ...tests, state: 'approved' })))
    vi.stubGlobal('fetch', fetchMock)
    const first = (await listApprovals('', 'task-1'))[0]
    expect(first.operation).toBe('apply_patch')
    await decideApproval('', first, 'approve')
    const second = (await listApprovals('', 'task-1'))[1]
    expect(second.operation).toBe('run_tests')
    await decideApproval('', second, 'approve')
    expect(fetchMock).toHaveBeenCalledTimes(4)
    expect(fetchMock.mock.calls[1][0]).toBe('/api/v1/tasks/task-1/approvals/patch-1')
    expect(JSON.parse(fetchMock.mock.calls[1][1].body).operation_digest).toBe('a'.repeat(64))
    expect(fetchMock.mock.calls[3][0]).toBe('/api/v1/tasks/task-1/approvals/tests-1')
    expect(JSON.parse(fetchMock.mock.calls[3][1].body).operation_digest).toBe('b'.repeat(64))
  })

  it('sends explicit denial and cancellation without issuing an approval', async () => {
    const fetchMock = vi.fn().mockImplementation(async () => new Response('{}'))
    vi.stubGlobal('fetch', fetchMock)
    const approval = {
      approval_id: 'approval-1', task_id: 'task-1', operation: 'apply_patch',
      state: 'pending', operation_digest: 'a'.repeat(64), preview: 'Synthetic patch',
      expires_at: '2027-01-01T00:00:00Z',
    }
    await decideApproval('', approval, 'deny')
    await cancelTask('', 'task-1')
    expect(JSON.parse(fetchMock.mock.calls[0][1].body).decision).toBe('deny')
    expect(fetchMock.mock.calls[1][0]).toBe('/api/v1/tasks/task-1/cancel')
    expect(fetchMock.mock.calls[1][1].method).toBe('POST')
    expect(fetchMock).toHaveBeenCalledTimes(2)
  })

  it('reconnects with the last event ID and reads only later frames', async () => {
    const fetchMock = vi.fn()
      .mockResolvedValueOnce(new Response('id: 1\nevent: task_created\ndata: {"sequence":1}\n\n', {
        headers: { 'Content-Type': 'text/event-stream' },
      }))
      .mockResolvedValueOnce(new Response('id: 2\nevent: task_started\ndata: {"sequence":2}\n\n', {
        headers: { 'Content-Type': 'text/event-stream' },
      }))
    vi.stubGlobal('fetch', fetchMock)
    const received: number[] = []
    const controller = new AbortController()
    const collect = (frame: { id: string | null }) => { received.push(Number(frame.id)) }
    await streamTaskEvents('synthetic-token', 'task-1', 0, controller.signal, collect)
    await streamTaskEvents('synthetic-token', 'task-1', received.at(-1)!, controller.signal, collect)
    expect(received).toEqual([1, 2])
    expect(fetchMock.mock.calls[0][1].headers.get('Last-Event-ID')).toBeNull()
    expect(fetchMock.mock.calls[1][1].headers.get('Last-Event-ID')).toBe('1')
    expect(fetchMock.mock.calls[1][1].headers.get('Authorization')).toBe('Bearer synthetic-token')
  })

  it('reports a disconnected stream for retry handling', async () => {
    const fetchMock = vi.fn().mockResolvedValue(new Response('', { status: 503 }))
    vi.stubGlobal('fetch', fetchMock)
    await expect(streamTaskEvents('', 'task-1', 0, new AbortController().signal, vi.fn()))
      .rejects.toBeInstanceOf(ApiError)
  })

  it('keeps the last delivered event when a connection drops mid-stream', async () => {
    let pulls = 0
    const broken = new ReadableStream<Uint8Array>({
      pull(controller) {
        if (pulls++ === 0) {
          controller.enqueue(new TextEncoder().encode(
            'id: 1\nevent: task_created\ndata: {"sequence":1}\n\n',
          ))
        } else {
          controller.error(new Error('synthetic connection dropped'))
        }
      },
    })
    const fetchMock = vi.fn()
      .mockResolvedValueOnce(new Response(broken, { headers: { 'Content-Type': 'text/event-stream' } }))
      .mockResolvedValueOnce(new Response('id: 2\nevent: task_started\ndata: {"sequence":2}\n\n', {
        headers: { 'Content-Type': 'text/event-stream' },
      }))
    vi.stubGlobal('fetch', fetchMock)
    const received: number[] = []
    const signal = new AbortController().signal
    const collect = (frame: { id: string | null }) => { received.push(Number(frame.id)) }
    await expect(streamTaskEvents('', 'task-1', 0, signal, collect)).rejects.toThrow('synthetic connection dropped')
    await streamTaskEvents('', 'task-1', received.at(-1)!, signal, collect)
    expect(received).toEqual([1, 2])
    expect(fetchMock.mock.calls[1][1].headers.get('Last-Event-ID')).toBe('1')
    expect(fetchMock).toHaveBeenCalledTimes(2)
  })
})
