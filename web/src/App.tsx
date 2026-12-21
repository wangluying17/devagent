import {
  useEffect,
  useRef,
  useState,
} from 'react'

import type { FormEvent } from 'react'

import {
  ApiError,
  cancelTask,
  createTask,
  decideApproval,
  getHealth,
  getTask,
  listApprovals,
  listTasks,
  reconnectDelay,
  streamTaskEvents,
  terminalStates,
} from './api'

import type {
  Approval,
  Health,
  Strategy,
  Task,
} from './api'


interface TimelineEvent {
  sequence: number
  type: string
  status: string
  timestamp: string
}

interface Connection {
  token: string
}

function errorMessage(error: unknown): string {
  if (error instanceof ApiError) {
    if (error.status === 401) {
      return 'Access denied. Check your service token.'
    }

    if (error.status === 403) {
      return 'Request rejected. Check service permissions and browser origin.'
    }

    if (error.status === 409) {
      return 'State conflict. Refresh the latest task or approval.'
    }

    if (error.status === 422) {
      return 'Invalid request. Check the form and workspace.'
    }

    if (error.status === 503) {
      return 'Service capacity reached.'
    }

    return `Request failed: HTTP ${error.status}`
  }

  return 'Service connection failed.'
}

function Status({ value }: { value: string }) {
  return (
    <span className={`status status-${value}`}>
      {value.replaceAll('_', ' ')}
    </span>
  )
}

function App() {
  const [token, setToken] = useState('')
  const [connection, setConnection] =
    useState<Connection | null>(null)

  const [health, setHealth] = useState<Health | null>(null)
  const [tasks, setTasks] = useState<Task[]>([])
  const [selectedId, setSelectedId] = useState('')
  const [detail, setDetail] = useState<Task | null>(null)

  const [approvals, setApprovals] =
    useState<Approval[]>([])

  const [events, setEvents] =
    useState<TimelineEvent[]>([])

  const [streamStatus, setStreamStatus] = useState('idle')
  const [error, setError] = useState('')
  const [formError, setFormError] = useState('')
  const [busy, setBusy] = useState(false)
  const busyRef = useRef(false)

  const [taskText, setTaskText] = useState('')
  const [workspace, setWorkspace] = useState('.')
  const [editable, setEditable] = useState('calculator.py')
  const [strategy, setStrategy] = useState<Strategy>('multi')
  const [maxAttempts, setMaxAttempts] = useState(3)
  const [maxCalls, setMaxCalls] = useState(10)
  const [allowModelData, setAllowModelData] = useState(false)

  const mode = health?.execution_mode
    ?? (health?.execution_enabled === false ? 'disabled' : 'unknown')

  function selectTask(taskId: string) {
    if (taskId === selectedId) return
    setSelectedId(taskId)
    setDetail(null)
    setApprovals([])
    setEvents([])
    setStreamStatus('connecting')
  }

  function connect() {
    if (busyRef.current) return

    setConnection({ token: token.trim() })
    setToken('')
    setHealth(null)
    setTasks([])
    setSelectedId('')
    setDetail(null)
    setApprovals([])
    setEvents([])
    setStreamStatus('idle')
    setError('')
  }

  function disconnect() {
    if (busyRef.current) return

    setConnection(null)
    setToken('')
    setHealth(null)
    setTasks([])
    setSelectedId('')
    setDetail(null)
    setApprovals([])
    setEvents([])
    setError('')
    setStreamStatus('idle')
  }

  // refresh service health and the task list
  useEffect(() => {
    if (!connection) return

    const controller = new AbortController()
    let timer: ReturnType<typeof setTimeout>

    async function refresh() {
      try {
        const [healthResult, taskResult] = await Promise.all([
          getHealth(connection!.token, controller.signal),
          listTasks(connection!.token, controller.signal),
        ])

        if (!controller.signal.aborted) {
          setHealth(healthResult)
          setTasks(taskResult)
        }
      } catch (error) {
        if (!controller.signal.aborted) {
          setError(errorMessage(error))
        }
      } finally {
        if (!controller.signal.aborted) {
          timer = setTimeout(refresh, 2000)
        }
      }
    }

    void refresh()

    return () => {
      controller.abort()
      clearTimeout(timer)
    }
  }, [connection])

  // refresh authoritative task and approval snapshots
  useEffect(() => {
    if (!connection || !selectedId) return

    const controller = new AbortController()
    let timer: ReturnType<typeof setTimeout>

    async function refresh() {
      try {
        const [taskResult, approvalResult] = await Promise.all([
          getTask(
            connection!.token,
            selectedId,
            controller.signal,
          ),

          listApprovals(
            connection!.token,
            selectedId,
            controller.signal,
          ),
        ])

        if (!controller.signal.aborted) {
          setDetail(taskResult)
          setApprovals(approvalResult)
        }
      } catch (error) {
        if (!controller.signal.aborted) {
          setError(errorMessage(error))
        }
      } finally {
        if (!controller.signal.aborted) {
          timer = setTimeout(refresh, 1500)
        }
      }
    }

    void refresh()

    return () => {
      controller.abort()
      clearTimeout(timer)
    }
  }, [connection, selectedId])

  // stream events and reconnect with the last observed sequence
  useEffect(() => {
    if (!connection || !selectedId) return

    const controller = new AbortController()

    let lastSequence = 0
    let historyUnavailable = false
    let activeRequest: AbortController | null = null
    const onOffline = () => {
      setStreamStatus('offline — reconnecting')
      activeRequest?.abort()
    }
    window.addEventListener('offline', onOffline)

    async function consume() {
      for (let attempt = 0; ; attempt++) {
        if (controller.signal.aborted) return
        const requestController = new AbortController()
        activeRequest = requestController
        const abortRequest = () => requestController.abort()
        controller.signal.addEventListener('abort', abortRequest, { once: true })

        try {
          setStreamStatus(
            attempt === 0 ? 'connecting' : 'reconnecting',
          )

          await streamTaskEvents(
            connection!.token,
            selectedId,
            lastSequence,
            requestController.signal,

            (frame) => {
              if (controller.signal.aborted) return

              if (frame.event === 'stream_reset') {
                historyUnavailable = true
                throw new Error('event history unavailable')
              }

              if (!frame.data || typeof frame.data !== 'object') {
                throw new Error('invalid event data')
              }

              const data = frame.data as Record<string, unknown>
              const sequence = Number(frame.id)

              if (
                !Number.isSafeInteger(sequence)
                || sequence <= 0
                || data.sequence !== sequence
                || data.task_id !== selectedId
              ) {
                throw new Error('invalid event sequence')
              }

              if (sequence <= lastSequence) return

              if (sequence !== lastSequence + 1) {
                historyUnavailable = true
                throw new Error('event sequence gap')
              }

              lastSequence = sequence

              const event: TimelineEvent = {
                sequence,
                type: frame.event,
                status: String(data.status ?? ''),
                timestamp: String(data.timestamp ?? ''),
              }

              setEvents((current) => [
                ...current,
                event,
              ].slice(-100))

              setStreamStatus('live')
            },
          )

          if (controller.signal.aborted) return

          const current = await getTask(
            connection!.token,
            selectedId,
            controller.signal,
          )

          if (terminalStates.has(current.status)) {
            setStreamStatus('finished')
            return
          }
        } catch (error) {
          if (controller.signal.aborted) return

          if (
            historyUnavailable
            || (error instanceof ApiError && error.status === 409)
          ) {
            setStreamStatus('history unavailable — polling')
            return
          }

          if (
            error instanceof ApiError
            && (error.status === 401 || error.status === 403)
          ) {
            setStreamStatus('access denied — polling')
            return
          }

          setStreamStatus(
            navigator.onLine ? 'disconnected — reconnecting' : 'offline — reconnecting',
          )
        } finally {
          controller.signal.removeEventListener('abort', abortRequest)
          if (activeRequest === requestController) activeRequest = null
        }

        await new Promise((resolve) =>
          setTimeout(resolve, reconnectDelay(attempt)),
        )
      }
    }

    void consume()

    return () => {
      window.removeEventListener('offline', onOffline)
      controller.abort()
    }
  }, [connection, selectedId])

  // prevent duplicate state-changing requests
  async function runAction(action: () => Promise<void>) {
    if (busyRef.current) return

    busyRef.current = true
    setBusy(true)
    setError('')

    try {
      await action()
    } catch (error) {
      setError(errorMessage(error))
    } finally {
      busyRef.current = false
      setBusy(false)
    }
  }

  async function submitTask(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()

    setFormError('')
    if (!connection || !health) {
      setFormError('Connect to the service before creating a task.')
      return
    }
    if (!taskText.trim()) {
      setFormError('Enter a task description.')
      return
    }

    await runAction(async () => {
      try {
        const editableFiles = editable
          .split(',')
          .map((path) => path.trim())
          .filter(Boolean)

        const created = await createTask(connection.token, {
          task: taskText.trim(),
          workspace,
          editable_files: editableFiles,
          strategy,
          max_attempts: maxAttempts,
          allow_model_data: allowModelData,

          ...(strategy === 'multi'
            ? { max_model_calls: maxCalls }
            : {}),
        })

        setTasks((current) => [
          ...current.filter((task) =>
            task.task_id !== created.task_id
          ),
          created,
        ])

        selectTask(created.task_id)
        setTaskText('')
      } catch (error) {
        setFormError(errorMessage(error))
        throw error
      }
    })
  }

  async function refreshSelected() {
    if (!connection || !selectedId) return

    const [taskResult, approvalResult] = await Promise.all([
      getTask(connection.token, selectedId),
      listApprovals(connection.token, selectedId),
    ])

    setDetail(taskResult)
    setApprovals(approvalResult)
  }

  async function handleApproval(
    approval: Approval,
    decision: 'approve' | 'deny',
  ) {
    if (!connection || approval.state !== 'pending') return

    if (approval.task_id !== selectedId) return

    await runAction(async () => {
      try {
        await decideApproval(
          connection.token,
          approval,
          decision,
        )
      } finally {
        await refreshSelected()
      }
    })
  }

  async function handleCancel() {
    if (!connection || !selectedId) return

    await runAction(async () => {
      await cancelTask(
        connection.token,
        selectedId,
      )

      await refreshSelected()
    })
  }

  const runningCount = tasks.filter((task) =>
    ['running', 'waiting_approval', 'cancellation_requested']
      .includes(task.status),
  ).length

  const verifiedCount = tasks.filter((task) =>
    task.runtime_summary?.repair_verified === true,
  ).length

  const summary = detail?.runtime_summary

  return (
    <div className="app">
      <header className="header">
        <div>
          <strong className="brand">DevAgent</strong>
          <span className="subtitle">Agent workspace</span>
        </div>

        <span className="mode">
          {connection ? `Mode: ${mode}` : 'Not connected'}
        </span>
      </header>

      <main className="main">
        <section className="panel connection-panel">
          <div>
            <h2>Service connection</h2>
            <p className="muted">
              Local FastAPI service · port 8000
            </p>
          </div>

          <div className="connection-controls">
            <input
              type="password"
              autoComplete="off"
              placeholder="Bearer token (runtime only)"
              value={token}
              onChange={(event) => setToken(event.target.value)}
            />

            <button disabled={busy} onClick={connect}>
              Connect
            </button>

            {connection && (
              <button
                className="secondary"
                disabled={busy}
                onClick={disconnect}
              >
                Disconnect
              </button>
            )}
          </div>
        </section>

        {error && (
          <div className="error" role="alert">
            {error}
            <button
              className="secondary"
              onClick={() => setError('')}
            >
              Dismiss
            </button>
          </div>
        )}

        <div className="metrics">
          <div className="panel metric">
            <span>Total tasks</span>
            <strong>{tasks.length}</strong>
          </div>

          <div className="panel metric">
            <span>Active tasks</span>
            <strong>{runningCount}</strong>
          </div>

          <div className="panel metric">
            <span>Verified repairs</span>
            <strong>{verifiedCount}</strong>
          </div>
        </div>

        <div className="layout">
          <aside>
            <section className="panel">
              <h2>New repair task</h2>

              <form
                onSubmit={submitTask}
                onInvalid={() => setFormError('Complete all required fields.')}
              >
                <label>
                  Task
                  <textarea
                    required
                    maxLength={4096}
                    placeholder="Describe the bug to repair..."
                    value={taskText}
                    onChange={(event) =>
                      setTaskText(event.target.value)}
                  />
                </label>

                <label>
                  Relative workspace
                  <input
                    required
                    value={workspace}
                    onChange={(event) =>
                      setWorkspace(event.target.value)}
                  />
                </label>

                <label>
                  Editable files
                  <input
                    required
                    placeholder="calculator.py, utils.py"
                    value={editable}
                    onChange={(event) =>
                      setEditable(event.target.value)}
                  />
                </label>

                <label>
                  Strategy
                  <select
                    value={strategy}
                    onChange={(event) =>
                      setStrategy(event.target.value as Strategy)}
                  >
                    <option value="single">Single agent</option>
                    <option value="multi">Multi-agent</option>
                  </select>
                </label>

                <div className="form-columns">
                  <label>
                    Max attempts
                    <input
                      type="number"
                      min={1}
                      max={5}
                      required
                      value={maxAttempts}
                      onChange={(event) =>
                        setMaxAttempts(Number(event.target.value))}
                    />
                  </label>

                  {strategy === 'multi' && (
                    <label>
                      Max model calls
                      <input
                        type="number"
                        min={1}
                        max={16}
                        required
                        value={maxCalls}
                        onChange={(event) =>
                          setMaxCalls(Number(event.target.value))}
                      />
                    </label>
                  )}
                </div>

                {mode === 'runtime' && (
                  <label className="consent">
                    <input
                      type="checkbox"
                      checked={allowModelData}
                      onChange={(event) =>
                        setAllowModelData(event.target.checked)}
                    />

                    <span>
                      I allow the task, selected source files and
                      bounded test feedback to be sent to the model
                      provider. Approved operations may modify files.
                    </span>
                  </label>
                )}

                <button
                  type="submit"
                  disabled={
                    !connection
                    || !health
                    || busy
                    || (mode === 'runtime' && !allowModelData)
                  }
                >
                  Create task
                </button>
                {formError && <p role="alert" className="form-error">{formError}</p>}
              </form>
            </section>

            <section className="panel task-list">
              <h2>Tasks</h2>

              {tasks.length === 0 && (
                <p className="muted">No tasks yet.</p>
              )}

              {tasks.map((task) => (
                <button
                  key={task.task_id}
                  disabled={busy}
                  className={
                    `task-item ${
                      selectedId === task.task_id
                        ? 'selected'
                        : ''
                    }`
                  }
                  onClick={() => selectTask(task.task_id)}
                >
                  <div>
                    <strong>
                      {task.task_id.slice(0, 8)}
                    </strong>
                    <small>{task.strategy}</small>
                  </div>

                  <Status value={task.status} />
                </button>
              ))}
            </section>
          </aside>

          <div className="detail">
            {!detail && (
              <section className="panel empty">
                <h2>Task workspace</h2>
                <p className="muted">
                  Create or select a task to view its execution.
                </p>
              </section>
            )}

            {detail && (
              <>
                <section className="panel">
                  <div className="panel-heading">
                    <div>
                      <h2>Task execution</h2>
                      <small>{detail.task_id}</small>
                    </div>

                    <Status value={detail.status} />
                  </div>

                  <div className="task-info">
                    <span>Strategy: {detail.strategy}</span>
                    <span>Call limit: {detail.model_call_limit}</span>
                  </div>

                  {!terminalStates.has(detail.status) && (
                    <button
                      className="danger-button"
                      disabled={
                        busy
                        || detail.status === 'cancellation_requested'
                      }
                      onClick={handleCancel}
                    >
                      Request cancellation
                    </button>
                  )}

                  {mode === 'simulated' && (
                    <p className="notice">
                      Simulated execution. No real patch or tests.
                    </p>
                  )}
                </section>

                <section className="panel">
                  <div className="panel-heading">
                    <h2>Approvals</h2>

                    <span className="muted">
                      {approvals.filter((item) =>
                        item.state === 'pending'
                      ).length} pending
                    </span>
                  </div>

                  {approvals.length === 0 && (
                    <p className="muted">
                      No approval requests.
                    </p>
                  )}

                  {approvals.map((approval) => (
                    <article
                      className="approval"
                      key={approval.approval_id}
                    >
                      <div className="panel-heading">
                        <strong>{approval.operation}</strong>
                        <Status value={approval.state} />
                      </div>

                      <pre className="preview">
                        {approval.preview}
                      </pre>

                      <small className="digest">
                        Digest: {approval.operation_digest}
                      </small>

                      <small>
                        Expires: {
                          new Date(approval.expires_at)
                            .toLocaleString()
                        }
                      </small>

                      {approval.state === 'pending' && (
                        <div className="actions">
                          <button
                            className="secondary"
                            disabled={busy}
                            onClick={() =>
                              handleApproval(approval, 'deny')}
                          >
                            Deny
                          </button>

                          <button
                            className="approve-button"
                            disabled={busy}
                            onClick={() =>
                              handleApproval(approval, 'approve')}
                          >
                            Approve
                          </button>
                        </div>
                      )}
                    </article>
                  ))}
                </section>

                <section className="panel">
                  <div className="panel-heading">
                    <h2>Execution timeline</h2>
                    <span className="muted">{streamStatus}</span>
                  </div>

                  {events.length === 0 && (
                    <p className="muted">No events received.</p>
                  )}

                  <div className="timeline">
                    {events.map((event) => (
                      <div
                        key={event.sequence}
                        className="timeline-event"
                      >
                        <span className="event-dot" />

                        <div>
                          <strong>
                            {event.type.replaceAll('_', ' ')}
                          </strong>

                          <small>
                            #{event.sequence} · {event.status}
                          </small>
                        </div>

                        <small className="event-time">
                          {event.timestamp
                            ? new Date(event.timestamp)
                                .toLocaleTimeString()
                            : ''}
                        </small>
                      </div>
                    ))}
                  </div>
                </section>

                <section className="panel">
                  <h2>Repair result</h2>

                  {!summary ? (
                    <p className="muted">
                      Runtime result not available.
                    </p>
                  ) : (
                    <dl className="result-grid">
                      <dt>Repair status</dt>
                      <dd>{summary.repair_status}</dd>

                      <dt>Verified</dt>
                      <dd>{summary.repair_verified ? 'Yes' : 'No'}</dd>

                      <dt>Model attempts</dt>
                      <dd>{summary.model_attempts}</dd>

                      <dt>Applied patches</dt>
                      <dd>{summary.applied_patches}</dd>

                      <dt>API total tokens</dt>
                      <dd>
                        {summary.api_usage?.actual_total_tokens
                          ?? 'Unavailable'}
                      </dd>

                      <dt>Usage coverage</dt>
                      <dd>
                        {summary.api_usage
                          ? `${summary.api_usage.complete}/${summary.api_usage.attempted}`
                          : 'Unavailable'}
                      </dd>
                    </dl>
                  )}
                </section>
              </>
            )}
          </div>
        </div>
      </main>
    </div>
  )
}

export default App
