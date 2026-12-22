import { useCallback, useEffect, useRef, useState, type ReactNode } from 'react'

function clamp(value: number, min: number, max: number) {
  if (max < min) return min
  return Math.min(max, Math.max(min, value))
}

function readStoredSize(key: string | undefined, fallback: number, min: number, max: number) {
  if (!key) return clamp(fallback, min, max)
  try {
    const raw = window.localStorage.getItem(key)
    if (raw === null) return clamp(fallback, min, max)
    const parsed = Number(raw)
    if (!Number.isFinite(parsed)) return clamp(fallback, min, max)
    return clamp(parsed, min, max)
  } catch {
    return clamp(fallback, min, max)
  }
}

export function usePersistedSize(
  key: string | undefined,
  defaultSize: number,
  min: number,
  max: number,
): [number, (next: number) => void, () => void] {
  const [size, setSizeState] = useState<number>(() => readStoredSize(key, defaultSize, min, max))

  useEffect(() => {
    setSizeState((prev) => clamp(prev, min, max))
  }, [min, max])

  const setSize = useCallback(
    (next: number) => {
      const clamped = clamp(Math.round(next), min, max)
      setSizeState(clamped)
      if (!key) return
      try {
        window.localStorage.setItem(key, String(clamped))
      } catch {
        // Ignore storage quota or private-mode errors
      }
    },
    [key, min, max],
  )

  const reset = useCallback(() => {
    setSize(defaultSize)
  }, [defaultSize, setSize])

  return [size, setSize, reset]
}

export type SplitPaneProps = {
  direction: 'horizontal' | 'vertical'
  primary: ReactNode
  secondary: ReactNode
  defaultSize?: number
  size?: number
  onSizeChange?: (size: number) => void
  min?: number
  max?: number
  storageKey?: string
  collapsed?: boolean
  collapseSide?: 'primary' | 'secondary'
  sizeSide?: 'primary' | 'secondary'
  className?: string
  handleLabel?: string
  step?: number
  largeStep?: number
}

export default function SplitPane({
  direction,
  primary,
  secondary,
  defaultSize = 280,
  size: controlledSize,
  onSizeChange,
  min = 140,
  max = 900,
  storageKey,
  collapsed = false,
  collapseSide = 'primary',
  sizeSide = 'primary',
  className,
  handleLabel,
  step = 16,
  largeStep = 48,
}: SplitPaneProps) {
  const [localSize, setLocalSize, resetLocal] = usePersistedSize(storageKey, defaultSize, min, max)
  const [dragging, setDragging] = useState(false)
  const dragRef = useRef<{ startPos: number; startSize: number; pointerId: number } | null>(null)

  const isHorizontal = direction === 'horizontal'
  const currentSize = clamp(controlledSize ?? localSize, min, max)

  const commitSize = useCallback(
    (next: number) => {
      const clamped = clamp(Math.round(next), min, max)
      if (controlledSize === undefined) setLocalSize(clamped)
      onSizeChange?.(clamped)
    },
    [controlledSize, min, max, onSizeChange, setLocalSize],
  )

  function handlePointerDown(e: React.PointerEvent<HTMLDivElement>) {
    if (e.button !== 0) return
    e.preventDefault()
    e.currentTarget.setPointerCapture(e.pointerId)
    dragRef.current = {
      startPos: isHorizontal ? e.clientX : e.clientY,
      startSize: currentSize,
      pointerId: e.pointerId,
    }
    setDragging(true)
  }

  function handlePointerMove(e: React.PointerEvent<HTMLDivElement>) {
    const drag = dragRef.current
    if (!drag || e.pointerId !== drag.pointerId) return
    const pos = isHorizontal ? e.clientX : e.clientY
    const delta = pos - drag.startPos
    const signedDelta = sizeSide === 'secondary' ? -delta : delta
    commitSize(drag.startSize + signedDelta)
  }

  function finishDrag(e: React.PointerEvent<HTMLDivElement>) {
    const drag = dragRef.current
    if (!drag || e.pointerId !== drag.pointerId) return
    if (e.currentTarget.hasPointerCapture(e.pointerId)) {
      e.currentTarget.releasePointerCapture(e.pointerId)
    }
    dragRef.current = null
    setDragging(false)
  }

  function handleDoubleClick() {
    if (controlledSize === undefined) resetLocal()
    onSizeChange?.(clamp(defaultSize, min, max))
  }

  function handleKeyDown(e: React.KeyboardEvent<HTMLDivElement>) {
    const deltaSize = e.shiftKey ? largeStep : step
    const sign = sizeSide === 'secondary' ? -1 : 1
    if (isHorizontal) {
      if (e.key === 'ArrowLeft') {
        e.preventDefault()
        commitSize(currentSize - deltaSize * sign)
      } else if (e.key === 'ArrowRight') {
        e.preventDefault()
        commitSize(currentSize + deltaSize * sign)
      }
    } else {
      if (e.key === 'ArrowUp') {
        e.preventDefault()
        commitSize(currentSize - deltaSize * sign)
      } else if (e.key === 'ArrowDown') {
        e.preventDefault()
        commitSize(currentSize + deltaSize * sign)
      }
    }
    if (e.key === 'Home') {
      e.preventDefault()
      commitSize(min)
    } else if (e.key === 'End') {
      e.preventDefault()
      commitSize(max)
    } else if (e.key === 'Enter') {
      e.preventDefault()
      handleDoubleClick()
    }
  }

  const hidePrimary = collapsed && collapseSide === 'primary'
  const hideSecondary = collapsed && collapseSide === 'secondary'

  const dimensionKey = isHorizontal ? 'width' : 'height'
  const primaryStyle =
    !hidePrimary && sizeSide === 'primary' && !hideSecondary
      ? { flex: `0 0 ${currentSize}px`, [dimensionKey]: currentSize }
      : undefined
  const secondaryStyle =
    !hideSecondary && sizeSide === 'secondary' && !hidePrimary
      ? { flex: `0 0 ${currentSize}px`, [dimensionKey]: currentSize }
      : undefined

  return (
    <div
      className={
        'splitPane ' +
        direction +
        (dragging ? ' dragging' : '') +
        (className ? ' ' + className : '')
      }
      data-dragging={dragging ? 'true' : undefined}
    >
      {!hidePrimary && (
        <div
          className={'splitPaneSlot' + (sizeSide === 'primary' && !hideSecondary ? ' fixed' : ' flex')}
          style={primaryStyle}
        >
          {primary}
        </div>
      )}

      {!collapsed && (
        <div
          className={'splitHandle ' + direction}
          role="separator"
          tabIndex={0}
          aria-orientation={isHorizontal ? 'vertical' : 'horizontal'}
          aria-label={handleLabel || (isHorizontal ? 'Resize horizontal panes' : 'Resize vertical panes')}
          aria-valuemin={min}
          aria-valuemax={max}
          aria-valuenow={currentSize}
          title="Drag to resize · Double-click to reset"
          onPointerDown={handlePointerDown}
          onPointerMove={handlePointerMove}
          onPointerUp={finishDrag}
          onPointerCancel={finishDrag}
          onDoubleClick={handleDoubleClick}
          onKeyDown={handleKeyDown}
        >
          <span className="splitHandleLine" />
        </div>
      )}

      {!hideSecondary && (
        <div
          className={'splitPaneSlot' + (sizeSide === 'secondary' && !hidePrimary ? ' fixed' : ' flex')}
          style={secondaryStyle}
        >
          {secondary}
        </div>
      )}
    </div>
  )
}
