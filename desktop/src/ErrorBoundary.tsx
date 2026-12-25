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
          borderRadius: '12px',
          border: '1px solid color-mix(in srgb, var(--error, #c94a38) 38%, var(--line, transparent))',
          background: 'var(--surface-dialog, rgba(180, 50, 35, 0.08))',
          boxShadow: 'var(--shadow-dialog, none)',
          color: 'var(--text, inherit)',
          fontSize: '13px',
          lineHeight: 1.48,
        }}
      >
        <strong style={{ fontSize: isRoot ? '15px' : '13px', color: 'var(--text-strong, inherit)' }}>
          {this.props.label} encountered an error
        </strong>
        <code
          style={{
            display: 'block',
            padding: '9px 11px',
            borderRadius: '8px',
            border: '1px solid var(--line, rgba(128, 128, 128, 0.2))',
            background: 'var(--surface-soft, rgba(0, 0, 0, 0.12))',
            color: 'var(--error, inherit)',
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
              borderRadius: '8px',
              border: '1px solid var(--line-card, currentColor)',
              background: 'var(--surface, transparent)',
              color: 'var(--text-strong, inherit)',
              cursor: 'pointer',
              fontSize: '12px',
              fontWeight: 550,
            }}
          >
            Reload panel
          </button>
          <button
            type="button"
            onClick={() => void this.handleCopy()}
            style={{
              padding: '6px 12px',
              borderRadius: '8px',
              border: '1px solid var(--line-card, rgba(128, 128, 128, 0.45))',
              background: 'transparent',
              color: 'var(--text-control, inherit)',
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
