import { useCallback, useEffect, useRef, useState, type ReactNode } from 'react'
import { animateSpring, project, rubberband, VelocityTracker, type SpringHandle } from './spring'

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
  exitingSecondary?: boolean
  retainSecondary?: boolean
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
  exitingSecondary = false,
  retainSecondary = false,
  sizeSide = 'primary',
  className,
  handleLabel,
  step = 16,
  largeStep = 48,
}: SplitPaneProps) {
  const [localSize, setLocalSize] = usePersistedSize(storageKey, defaultSize, min, max)
  const [dragging, setDragging] = useState(false)
  const dragRef = useRef<{ startPos: number; startSize: number; pointerId: number } | null>(null)
  const handleLineRef = useRef<HTMLSpanElement | null>(null)
  const velocityRef = useRef(new VelocityTracker())
  const sizeSpringRef = useRef<SpringHandle | null>(null)
  const overshootSpringRef = useRef<SpringHandle | null>(null)
  const overshootRef = useRef(0)

  const isHorizontal = direction === 'horizontal'
  const currentSize = clamp(controlledSize ?? localSize, min, max)

  const setHandleOvershoot = useCallback(
    (offset: number) => {
      overshootRef.current = offset
      const line = handleLineRef.current
      if (!line) return
      line.style.transform =
        offset === 0
          ? ''
          : isHorizontal
            ? `translateX(${offset.toFixed(2)}px)`
            : `translateY(${offset.toFixed(2)}px)`
    },
    [isHorizontal],
  )

  const cancelSprings = useCallback(() => {
    sizeSpringRef.current?.cancel()
    sizeSpringRef.current = null
    overshootSpringRef.current?.cancel()
    overshootSpringRef.current = null
  }, [])

  useEffect(() => cancelSprings, [cancelSprings])

  const commitSize = useCallback(
    (next: number) => {
      const clamped = clamp(Math.round(next), min, max)
      if (controlledSize === undefined) setLocalSize(clamped)
      onSizeChange?.(clamped)
    },
    [controlledSize, min, max, onSizeChange, setLocalSize],
  )

  const springToSize = useCallback(
    (target: number, velocity = 0) => {
      cancelSprings()
      const clampedTarget = clamp(Math.round(target), min, max)
      if (Math.abs(clampedTarget - currentSize) < 1) {
        commitSize(clampedTarget)
        return
      }
      sizeSpringRef.current = animateSpring(
        currentSize,
        clampedTarget,
        (value) => commitSize(value),
        { damping: 1.0, response: 0.28, velocity },
        () => {
          sizeSpringRef.current = null
        },
      )
    },
    [cancelSprings, commitSize, currentSize, min, max],
  )

  function handlePointerDown(e: React.PointerEvent<HTMLDivElement>) {
    if (e.button !== 0) return
    e.preventDefault()
    // Interruptibility: cancel any running spring immediately on grab.
    cancelSprings()
    setHandleOvershoot(0)
    e.currentTarget.setPointerCapture(e.pointerId)
    const pos = isHorizontal ? e.clientX : e.clientY
    velocityRef.current.reset()
    velocityRef.current.push(pos, e.timeStamp || performance.now())
    dragRef.current = {
      startPos: pos,
      startSize: currentSize,
      pointerId: e.pointerId,
    }
    setDragging(true)
  }

  function handlePointerMove(e: React.PointerEvent<HTMLDivElement>) {
    const drag = dragRef.current
    if (!drag || e.pointerId !== drag.pointerId) return
    const pos = isHorizontal ? e.clientX : e.clientY
    velocityRef.current.push(pos, e.timeStamp || performance.now())
    const delta = pos - drag.startPos
    const signedDelta = sizeSide === 'secondary' ? -delta : delta
    const rawSize = drag.startSize + signedDelta

    if (rawSize < min) {
      commitSize(min)
      const visual = rubberband(rawSize - min, 96, 0.42)
      setHandleOvershoot(sizeSide === 'secondary' ? -visual : visual)
    } else if (rawSize > max) {
      commitSize(max)
      const visual = rubberband(rawSize - max, 96, 0.42)
      setHandleOvershoot(sizeSide === 'secondary' ? -visual : visual)
    } else {
      if (overshootRef.current !== 0) setHandleOvershoot(0)
      commitSize(rawSize)
    }
  }

  function finishDrag(e: React.PointerEvent<HTMLDivElement>) {
    const drag = dragRef.current
    if (!drag || e.pointerId !== drag.pointerId) return
    if (e.currentTarget.hasPointerCapture(e.pointerId)) {
      e.currentTarget.releasePointerCapture(e.pointerId)
    }
    const rawVelocity = velocityRef.current.getVelocity()
    const signedVelocity = sizeSide === 'secondary' ? -rawVelocity : rawVelocity
    dragRef.current = null
    setDragging(false)

    // Spring the rubber-banded handle indicator back to neutral.
    if (overshootRef.current !== 0) {
      overshootSpringRef.current = animateSpring(
        overshootRef.current,
        0,
        (value) => setHandleOvershoot(value),
        { damping: 0.85, response: 0.24, epsilon: 0.15 },
        () => {
          overshootSpringRef.current = null
          setHandleOvershoot(0)
        },
      )
      return
    }

    // Subtle velocity handoff on deliberate quick flicks, tightly bounded for precision.
    if (Math.abs(signedVelocity) > 260) {
      const projectedDelta = clamp(project(signedVelocity, 0.96), -120, 120)
      const target = clamp(currentSize + projectedDelta, min, max)
      if (Math.abs(target - currentSize) >= 4) {
        sizeSpringRef.current = animateSpring(
          currentSize,
          target,
          (value) => commitSize(value),
          { damping: 1.0, response: 0.26, velocity: signedVelocity },
          () => {
            sizeSpringRef.current = null
          },
        )
      }
    }
  }

  function handleDoubleClick() {
    springToSize(defaultSize)
  }

  function handleKeyDown(e: React.KeyboardEvent<HTMLDivElement>) {
    const deltaSize = e.shiftKey ? largeStep : step
    const sign = sizeSide === 'secondary' ? -1 : 1
    if (isHorizontal) {
      if (e.key === 'ArrowLeft') {
        e.preventDefault()
        cancelSprings()
        commitSize(currentSize - deltaSize * sign)
      } else if (e.key === 'ArrowRight') {
        e.preventDefault()
        cancelSprings()
        commitSize(currentSize + deltaSize * sign)
      }
    } else {
      if (e.key === 'ArrowUp') {
        e.preventDefault()
        cancelSprings()
        commitSize(currentSize - deltaSize * sign)
      } else if (e.key === 'ArrowDown') {
        e.preventDefault()
        cancelSprings()
        commitSize(currentSize + deltaSize * sign)
      }
    }
    if (e.key === 'Home') {
      e.preventDefault()
      springToSize(min)
    } else if (e.key === 'End') {
      e.preventDefault()
      springToSize(max)
    } else if (e.key === 'Enter') {
      e.preventDefault()
      springToSize(defaultSize)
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
    (!hideSecondary || exitingSecondary) && sizeSide === 'secondary' && !hidePrimary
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
          <span className="splitHandleLine" ref={handleLineRef} />
        </div>
      )}

      {(!hideSecondary || exitingSecondary || retainSecondary) && (
        <div
          className={'splitPaneSlot' + (sizeSide === 'secondary' && !hidePrimary ? ' fixed' : ' flex') +
            (exitingSecondary ? ' exiting' : '')}
          style={secondaryStyle}
          hidden={hideSecondary && !exitingSecondary}
          inert={exitingSecondary || undefined}
        >
          {secondary}
        </div>
      )}
    </div>
  )
}
