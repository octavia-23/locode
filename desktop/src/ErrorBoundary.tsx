import { Component, type ErrorInfo, type ReactNode } from 'react'

export type ErrorBoundaryProps = {
  label: string
  children: ReactNode
  compact?: boolean
  onReset?: () => void
}

type ErrorBoundaryState = {
  error: Error | null
  copied: boolean
}

export class ErrorBoundary extends Component<ErrorBoundaryProps, ErrorBoundaryState> {
  state: ErrorBoundaryState = { error: null, copied: false }

  static getDerivedStateFromError(error: Error): ErrorBoundaryState {
    return { error, copied: false }
  }

  componentDidCatch(error: Error, info: ErrorInfo) {
    console.error(`[ErrorBoundary:${this.props.label}]`, error, info.componentStack)
  }

  private handleReset = () => {
    this.setState({ error: null, copied: false })
    this.props.onReset?.()
  }

  private handleCopy = async () => {
    const err = this.state.error
    if (!err) return
    const text = `${this.props.label}: ${err.name}: ${err.message}\n${err.stack || ''}`
    try {
      await navigator.clipboard.writeText(text)
      this.setState({ copied: true })
    } catch {
      // Clipboard may be unavailable in restricted contexts.
    }
  }

  render() {
    const { error, copied } = this.state
    if (!error) return this.props.children

    const isRoot = !this.props.compact
    return (
      <div
        role="alert"
        style={{
          display: 'flex',
          flexDirection: 'column',
          gap: '10px',
          padding: isRoot ? '28px' : '16px',
          margin: isRoot ? '24px auto' : '8px',
          maxWidth: isRoot ? '560px' : undefined,
          borderRadius: '10px',
          border: '1px solid rgba(220, 80, 60, 0.35)',
          background: 'rgba(180, 50, 35, 0.08)',
          color: 'inherit',
          fontSize: '13px',
          lineHeight: 1.45,
        }}
      >
        <strong style={{ fontSize: isRoot ? '15px' : '13px' }}>
          {this.props.label} encountered an error
        </strong>
        <code
          style={{
            display: 'block',
            padding: '8px 10px',
            borderRadius: '6px',
            background: 'rgba(0, 0, 0, 0.16)',
            whiteSpace: 'pre-wrap',
            wordBreak: 'break-word',
            fontSize: '12px',
          }}
        >
          {error.message || String(error)}
        </code>
        <div style={{ display: 'flex', gap: '8px', flexWrap: 'wrap' }}>
          <button
            type="button"
            onClick={this.handleReset}
            style={{
              padding: '6px 12px',
              borderRadius: '6px',
              border: '1px solid currentColor',
              background: 'transparent',
              color: 'inherit',
              cursor: 'pointer',
              fontSize: '12px',
            }}
          >
            Reload panel
          </button>
          <button
            type="button"
            onClick={() => void this.handleCopy()}
            style={{
              padding: '6px 12px',
              borderRadius: '6px',
              border: '1px solid rgba(128, 128, 128, 0.45)',
              background: 'transparent',
              color: 'inherit',
              cursor: 'pointer',
              fontSize: '12px',
            }}
          >
            {copied ? 'Copied' : 'Copy error'}
          </button>
        </div>
      </div>
    )
  }
}
