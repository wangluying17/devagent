export type TaskStatus =
  | 'pending'
  | 'running'
  | 'waiting_approval'
  | 'cancellation_requested'
  | 'completed'
  | 'failed'
  | 'cancelled'
  | 'interrupted'

export type Strategy = 'single' | 'multi'

export interface Usage {
  attempted: number
  complete: number
  actual_total_tokens: number | null
  known_total_tokens?: number | null
}

export interface RuntimeSummary {
  repair_status: string
  repair_verified: boolean
  model_attempts: number
  applied_patches: number
  write_attempted: boolean
  api_usage?: Usage
}

export interface Task {
  task_id: string
  kind: string
  status: TaskStatus
  strategy: Strategy
  model_call_limit: number
  created_at: string
  runtime_summary?: RuntimeSummary | null
}

export interface Health {
  status: string
  execution_enabled: boolean
  execution_mode?: string
}

export interface TaskCreate {
  task: string
  workspace: string
  editable_files: string[]
  strategy: Strategy
  max_attempts: number
  max_model_calls?: number
  allow_model_data: boolean
}

export interface Approval {
  approval_id: string
  task_id: string
  operation: string
  state: string
  operation_digest: string
  preview: string
  expires_at: string
}

export interface StreamFrame {
  id: string | null
  event: string
  data: unknown
}

export class ApiError extends Error {
  status: number

  constructor(status: number) {
    super(`API request failed: HTTP ${status}`)
    this.status = status
  }
}

export const terminalStates = new Set<TaskStatus>([
  'completed',
  'failed',
  'cancelled',
  'interrupted',
])

// Keep retrying after transient outages while bounding request frequency.
export function reconnectDelay(attempt: number): number {
  return Math.min(500 * (attempt + 1), 5000)
}

function headersFor(token: string): Headers {
  const headers = new Headers()

  if (token) {
    headers.set('Authorization', `Bearer ${token}`)
  }

  return headers
}

async function request<T>(
  path: string,
  token: string,
  options: RequestInit = {},
): Promise<T> {
  const headers = headersFor(token)

  if (options.body) {
    headers.set('Content-Type', 'application/json')
  }

  const response = await fetch(path, {
    ...options,
    headers,
    cache: 'no-store',
  })

  if (!response.ok) {
    throw new ApiError(response.status)
  }

  return response.json() as Promise<T>
}

export function getHealth(
  token: string,
  signal?: AbortSignal,
) {
  return request<Health>(
    '/health',
    token,
    { signal },
  )
}

export function listTasks(
  token: string,
  signal?: AbortSignal,
) {
  return request<Task[]>(
    '/api/v1/tasks',
    token,
    { signal },
  )
}

export function getTask(
  token: string,
  taskId: string,
  signal?: AbortSignal,
) {
  return request<Task>(
    `/api/v1/tasks/${encodeURIComponent(taskId)}`,
    token,
    { signal },
  )
}

export function createTask(
  token: string,
  payload: TaskCreate,
) {
  return request<Task>(
    '/api/v1/tasks',
    token,
    {
      method: 'POST',
      body: JSON.stringify(payload),
    },
  )
}

export function cancelTask(
  token: string,
  taskId: string,
) {
  return request<unknown>(
    `/api/v1/tasks/${encodeURIComponent(taskId)}/cancel`,
    token,
    { method: 'POST' },
  )
}

export function listApprovals(
  token: string,
  taskId: string,
  signal?: AbortSignal,
) {
  return request<Approval[]>(
    `/api/v1/tasks/${encodeURIComponent(taskId)}/approvals`,
    token,
    { signal },
  )
}

export function decideApproval(
  token: string,
  approval: Approval,
  decision: 'approve' | 'deny',
) {
  const taskId = encodeURIComponent(approval.task_id)
  const approvalId = encodeURIComponent(approval.approval_id)

  return request<Approval>(
    `/api/v1/tasks/${taskId}/approvals/${approvalId}`,
    token,
    {
      method: 'POST',

      body: JSON.stringify({
        decision,
        operation_digest: approval.operation_digest,
      }),
    },
  )
}

export function createSseParser(
  onFrame: (frame: StreamFrame) => void,
) {
  const maxSize = 65536

  let buffer = ''
  let id: string | null = null
  let event = 'message'
  let data: string[] = []
  let dataSize = 0

  function reset() {
    id = null
    event = 'message'
    data = []
    dataSize = 0
  }

  function parseLine(rawLine: string) {
    const line = rawLine.endsWith('\r')
      ? rawLine.slice(0, -1)
      : rawLine

    if (line.length > maxSize) {
      throw new Error('SSE line too large')
    }

    if (!line) {
      if (data.length) {
        onFrame({
          id,
          event,
          data: JSON.parse(data.join('\n')),
        })
      }

      reset()
      return
    }

    // ignore heartbeat comments
    if (line.startsWith(':')) {
      return
    }

    const separator = line.indexOf(':')

    const field = separator === -1
      ? line
      : line.slice(0, separator)

    let value = separator === -1
      ? ''
      : line.slice(separator + 1)

    if (value.startsWith(' ')) {
      value = value.slice(1)
    }

    if (field === 'id') {
      id = value
    } else if (field === 'event') {
      event = value
    } else if (field === 'data') {
      dataSize += value.length + 1

      if (dataSize > maxSize) {
        throw new Error('SSE data too large')
      }

      data.push(value)
    }
  }

  return {
    feed(chunk: string) {
      buffer += chunk

      let newline = buffer.indexOf('\n')

      while (newline !== -1) {
        const line = buffer.slice(0, newline)
        buffer = buffer.slice(newline + 1)

        parseLine(line)

        newline = buffer.indexOf('\n')
      }

      if (buffer.length > maxSize) {
        throw new Error('SSE buffer too large')
      }
    },
  }
}

export async function streamTaskEvents(
  token: string,
  taskId: string,
  lastEventId: number,
  signal: AbortSignal,
  onFrame: (frame: StreamFrame) => void,
) {
  const headers = headersFor(token)

  headers.set('Accept', 'text/event-stream')

  if (lastEventId > 0) {
    headers.set(
      'Last-Event-ID',
      String(lastEventId),
    )
  }

  const response = await fetch(
    `/api/v1/tasks/${encodeURIComponent(taskId)}/events`,
    {
      headers,
      signal,
      cache: 'no-store',
    },
  )

  if (!response.ok) {
    throw new ApiError(response.status)
  }

  if (!response.headers.get('content-type')?.includes(
    'text/event-stream',
  )) {
    throw new Error('invalid event stream')
  }

  if (!response.body) {
    throw new Error('event stream unavailable')
  }

  const reader = response.body.getReader()
  const decoder = new TextDecoder()
  const parser = createSseParser(onFrame)

  try {
    while (!signal.aborted) {
      const { value, done } = await reader.read()

      if (done) {
        parser.feed(decoder.decode())
        break
      }

      parser.feed(
        decoder.decode(value, { stream: true }),
      )
    }
  } finally {
    await reader.cancel().catch(() => {})
    reader.releaseLock()
  }
}
