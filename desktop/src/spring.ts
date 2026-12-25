/**
 * Lightweight, zero-dependency spring & gesture physics helpers
 * grounded in Apple's Designing Fluid Interfaces (WWDC 2018).
 *
 * Uses dampingRatio (1.0 = critically damped, <1.0 = bounce) and
 * response (seconds, not fixed duration) instead of raw mass/stiffness/damping.
 */

export type SpringOptions = {
  /** 1.0 = critically damped (no overshoot), ~0.8 = slight bounce on momentum release. */
  damping?: number
  /** Perceived settle speed in seconds. Lower = snappier. */
  response?: number
  /** Initial velocity in units/second (for seamless gesture velocity handoff). */
  velocity?: number
  /** Stop threshold for value delta. */
  epsilon?: number
}

export type SpringHandle = {
  cancel: () => void
}

/**
 * Apple's exponential-decay momentum projection.
 * decelerationRate: 0.998 for scroll-like feel, 0.99 for snappier snap.
 */
export function project(initialVelocity: number, decelerationRate = 0.998): number {
  return ((initialVelocity / 1000) * decelerationRate) / (1 - decelerationRate)
}

/**
 * Progressive resistance past a boundary instead of a hard stop.
 */
export function rubberband(overshoot: number, dimension: number, constant = 0.55): number {
  if (dimension <= 0) return 0
  return (overshoot * dimension * constant) / (dimension + constant * Math.abs(overshoot))
}

/**
 * Check OS reduced-motion preference safely (SSR/test tolerant).
 */
export function prefersReducedMotion(): boolean {
  if (typeof window === 'undefined' || typeof window.matchMedia !== 'function') return false
  return window.matchMedia('(prefers-reduced-motion: reduce)').matches
}

/**
 * Animate a scalar value from `from` to `to` using an analytical-step spring.
 * Stops automatically when settled (0% idle CPU). Respects reduced motion.
 */
export function animateSpring(
  from: number,
  to: number,
  onUpdate: (value: number) => void,
  options: SpringOptions = {},
  onComplete?: () => void,
): SpringHandle {
  const { damping = 1.0, response = 0.32, velocity = 0, epsilon = 0.35 } = options

  if (prefersReducedMotion() || Math.abs(to - from) < epsilon) {
    onUpdate(to)
    onComplete?.()
    return { cancel: () => {} }
  }

  const omega = (2 * Math.PI) / Math.max(0.05, response)
  const stiffness = omega * omega
  const c = 2 * damping * omega

  let pos = from
  let vel = velocity
  let lastTime = performance.now()
  let rafId = 0
  let cancelled = false

  const tick = (now: number) => {
    if (cancelled) return
    // Clamp dt to avoid jumps after tab switch or heavy frame.
    const dt = Math.min(0.05, Math.max(0.001, (now - lastTime) / 1000))
    lastTime = now

    // Semi-implicit Euler sub-stepped for numerical stability at any refresh rate.
    const steps = dt > 0.016 ? 2 : 1
    const h = dt / steps
    for (let i = 0; i < steps; i++) {
      const displacement = pos - to
      const accel = -stiffness * displacement - c * vel
      vel += accel * h
      pos += vel * h
    }

    if (Math.abs(pos - to) < epsilon && Math.abs(vel) < 2) {
      onUpdate(to)
      onComplete?.()
      return
    }

    onUpdate(pos)
    rafId = requestAnimationFrame(tick)
  }

  rafId = requestAnimationFrame(tick)

  return {
    cancel: () => {
      cancelled = true
      if (rafId) cancelAnimationFrame(rafId)
    },
  }
}

/**
 * Tiny ring-buffer velocity tracker for pointer gestures (last ~100ms).
 */
export class VelocityTracker {
  private samples: Array<{ pos: number; time: number }> = []

  reset() {
    this.samples.length = 0
  }

  push(pos: number, time = performance.now()) {
    this.samples.push({ pos, time })
    const cutoff = time - 100
    while (this.samples.length > 2 && this.samples[0].time < cutoff) {
      this.samples.shift()
    }
  }

  /** Returns velocity in units/second. */
  getVelocity(): number {
    if (this.samples.length < 2) return 0
    const first = this.samples[0]
    const last = this.samples[this.samples.length - 1]
    const dt = (last.time - first.time) / 1000
    if (dt <= 0.002) return 0
    return (last.pos - first.pos) / dt
  }
}
