import { useLayoutEffect, useRef, useState, type ReactNode } from 'react'
import { ArrowDown } from 'lucide-react'

const FOLLOW_DISTANCE = 32

export default function ConversationScroll({
  chatId, followRequest, children,
}: { chatId: string; followRequest: number; children: ReactNode }) {
  const feedRef = useRef<HTMLDivElement>(null)
  const contentRef = useRef<HTMLDivElement>(null)
  const following = useRef(true)
  const jumping = useRef(false)
  const [showJump, setShowJump] = useState(false)

  useLayoutEffect(() => {
    const feed = feedRef.current!
    const content = contentRef.current!
    following.current = true
    jumping.current = false
    setShowJump(false)
    feed.scrollTo({ top: feed.scrollHeight, behavior: 'instant' })
    let lastScrollTop = feed.scrollTop

    function followEnd() {
      feed.scrollTop = feed.scrollHeight
      lastScrollTop = feed.scrollTop
    }

    function syncPosition(force = false) {
      if (jumping.current) return
      const top = feed.scrollTop
      const movedUp = top < lastScrollTop - 1
      lastScrollTop = top
      // Content can grow between a programmatic scroll and its queued scroll event.
      if (following.current && !force && !movedUp) return
      const atLatest = feed.scrollHeight - feed.clientHeight - top <= FOLLOW_DISTANCE
      if (atLatest === following.current) return
      following.current = atLatest
      setShowJump(!atLatest)
    }

    function onScroll() {
      syncPosition()
    }

    function finishJump() {
      if (!jumping.current) return
      jumping.current = false
      // Streamed content may have grown beyond the smooth scroll's original target.
      followEnd()
    }

    function interruptJump() {
      if (!jumping.current) return
      jumping.current = false
      feed.scrollTo({ top: feed.scrollTop, behavior: 'instant' })
      syncPosition(true)
    }

    function interruptOnScrollKey(event: KeyboardEvent) {
      if (['ArrowUp', 'ArrowDown', 'PageUp', 'PageDown', 'Home', 'End', ' '].includes(event.key)) {
        interruptJump()
      }
    }

    // ResizeObserver runs after layout. There is no scroll measurement in the token handler.
    const observer = new ResizeObserver(() => {
      syncPosition()
      if (following.current && !jumping.current) followEnd()
    })
    observer.observe(content)
    observer.observe(feed)
    feed.addEventListener('scroll', onScroll, { passive: true })
    feed.addEventListener('scrollend', finishJump)
    feed.addEventListener('wheel', interruptJump, { passive: true })
    feed.addEventListener('touchstart', interruptJump, { passive: true })
    feed.addEventListener('pointerdown', interruptJump)
    feed.addEventListener('keydown', interruptOnScrollKey)
    return () => {
      observer.disconnect()
      feed.removeEventListener('scroll', onScroll)
      feed.removeEventListener('scrollend', finishJump)
      feed.removeEventListener('wheel', interruptJump)
      feed.removeEventListener('touchstart', interruptJump)
      feed.removeEventListener('pointerdown', interruptJump)
      feed.removeEventListener('keydown', interruptOnScrollKey)
    }
  }, [chatId, followRequest])

  function jumpToLatest() {
    const feed = feedRef.current!
    following.current = true
    setShowJump(false)
    feed.focus({ preventScroll: true })
    const smooth = !window.matchMedia('(prefers-reduced-motion: reduce)').matches &&
      'onscrollend' in feed && feed.scrollHeight - feed.clientHeight - feed.scrollTop > 1
    jumping.current = smooth
    feed.scrollTo({ top: feed.scrollHeight, behavior: smooth ? 'smooth' : 'instant' })
  }

  return (
    <div className="feedViewport">
      <div className="feed" ref={feedRef} role="region" aria-label="Conversation" tabIndex={0}>
        <div className="column" ref={contentRef}>{children}</div>
      </div>
      {showJump && (
        <button type="button" className="jumpToLatest" title="Jump to latest" aria-label="Jump to latest" onClick={jumpToLatest}>
          <ArrowDown size={16} aria-hidden="true" />
        </button>
      )}
    </div>
  )
}
