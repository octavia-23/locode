import { useId, useLayoutEffect, useRef, useState, type ReactNode } from 'react'
import { Check } from 'lucide-react'

export type ComposerChoice = {
  label: string
  detail?: string
  checked?: boolean
  run: () => void
}

export default function ComposerPicker({
  label, title, className, disabled, choices, children,
}: {
  label: string
  title?: string
  className?: string
  disabled?: boolean
  choices: ComposerChoice[]
  children: ReactNode
}) {
  const id = useId()
  const [open, setOpen] = useState(false)
  const visible = open && !disabled
  const trigger = useRef<HTMLButtonElement>(null)
  const anchor = useRef<HTMLDivElement>(null)
  const menu = useRef<HTMLDivElement>(null)
  const initialFocus = useRef(0)

  useLayoutEffect(() => {
    if (!visible) {
      if (open) setOpen(false)
      return
    }
    const surface = menu.current!
    function align() {
      const pane = surface.closest('.chatPane')?.getBoundingClientRect()
      if (!pane || !anchor.current) return
      const left = anchor.current.getBoundingClientRect().left
      const maxLeft = Math.max(pane.left + 8, pane.right - surface.offsetWidth - 8)
      surface.style.left = Math.min(Math.max(left, pane.left + 8), maxLeft) - left + 'px'
    }
    function dismissOutside(event: PointerEvent) {
      if (!anchor.current?.contains(event.target as Node)) setOpen(false)
    }
    align()
    const selected = surface.querySelectorAll('button')[initialFocus.current]
    if (selected) {
      surface.scrollTop = Math.max(0, selected.offsetTop + selected.offsetHeight - surface.clientHeight)
      selected.focus({ preventScroll: true })
    }
    window.addEventListener('resize', align)
    document.addEventListener('pointerdown', dismissOutside, true)
    return () => {
      window.removeEventListener('resize', align)
      document.removeEventListener('pointerdown', dismissOutside, true)
    }
  }, [open, visible])

  function show(preferLast = false) {
    const selected = choices.findIndex((choice) => choice.checked)
    initialFocus.current = selected >= 0 ? selected : preferLast ? choices.length - 1 : 0
    setOpen(true)
  }

  function dismiss() {
    setOpen(false)
    trigger.current?.focus({ preventScroll: true })
  }

  return (
    <div
      className={['composerPicker', className].filter(Boolean).join(' ')}
      ref={anchor}
      onBlur={(event) => {
        if (!event.currentTarget.contains(event.relatedTarget)) setOpen(false)
      }}
    >
      <button
        ref={trigger}
        type="button"
        className="composerPickerTrigger"
        aria-label={label}
        aria-haspopup="menu"
        aria-expanded={visible}
        aria-controls={visible ? id : undefined}
        title={title ?? label}
        disabled={disabled}
        onClick={() => visible ? dismiss() : show()}
        onKeyDown={(event) => {
          if (event.key !== 'ArrowDown' && event.key !== 'ArrowUp') return
          event.preventDefault()
          show(event.key === 'ArrowUp')
        }}
      >
        {children}
      </button>
      {visible && (
        <div
          className="composerPickerMenu anchoredPopover"
          role="menu"
          aria-label={label}
          id={id}
          ref={menu}
          onKeyDown={(event) => {
            if (event.key === 'Escape') {
              event.preventDefault()
              event.stopPropagation()
              dismiss()
              return
            }
            if (!['ArrowUp', 'ArrowDown', 'Home', 'End'].includes(event.key)) return
            event.preventDefault()
            const items = Array.from(event.currentTarget.querySelectorAll('button'))
            const current = items.indexOf(document.activeElement as HTMLButtonElement)
            const next = event.key === 'Home' ? 0 : event.key === 'End' ? items.length - 1 :
              (current + (event.key === 'ArrowUp' ? -1 : 1) + items.length) % items.length
            items[next]?.focus()
          }}
        >
          {choices.map((choice) => (
            <button
              key={choice.label}
              type="button"
              role={choice.checked === undefined ? 'menuitem' : 'menuitemradio'}
              aria-checked={choice.checked}
              tabIndex={-1}
              onClick={() => {
                dismiss()
                choice.run()
              }}
            >
              <span>
                {choice.label}
                {choice.detail && <small>{choice.detail}</small>}
              </span>
              {choice.checked && <Check size={14} aria-hidden="true" />}
            </button>
          ))}
        </div>
      )}
    </div>
  )
}
