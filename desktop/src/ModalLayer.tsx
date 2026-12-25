import { useLayoutEffect, useRef, type ReactNode } from 'react'

export default function ModalLayer({
  label,
  className = '',
  onDismiss,
  children,
}: {
  label: string
  className?: string
  onDismiss: () => void
  children: ReactNode
}) {
  const ref = useRef<HTMLDialogElement>(null)

  useLayoutEffect(() => {
    const dialog = ref.current
    if (!dialog) return
    dialog.showModal()
    return () => dialog.close()
  }, [])

  useLayoutEffect(() => {
    ref.current?.querySelector<HTMLElement>('[data-dialog-focus]')?.focus({ preventScroll: true })
  }, [label])

  return (
    <dialog
      ref={ref}
      className={className ? 'modalLayer ' + className : 'modalLayer'}
      aria-label={label}
      onCancel={(event) => {
        event.preventDefault()
        onDismiss()
      }}
      onMouseDown={(event) => {
        if (event.target === event.currentTarget) onDismiss()
      }}
    >
      {children}
    </dialog>
  )
}
