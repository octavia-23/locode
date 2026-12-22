import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import Markdown from 'react-markdown'
import { Compartment, EditorState } from '@codemirror/state'
import {
  EditorView,
  keymap,
  lineNumbers,
  highlightActiveLine,
  highlightActiveLineGutter,
  drawSelection,
} from '@codemirror/view'
import {
  LanguageDescription,
  syntaxHighlighting,
  HighlightStyle,
  foldGutter,
  codeFolding,
  foldKeymap,
  bracketMatching,
  indentOnInput,
} from '@codemirror/language'
import { languages } from '@codemirror/language-data'
import { defaultKeymap, history, historyKeymap } from '@codemirror/commands'
import {
  search,
  openSearchPanel,
  searchKeymap,
  gotoLine,
  highlightSelectionMatches,
} from '@codemirror/search'
import { tags } from '@lezer/highlight'
import {
  AlertTriangle,
  Check,
  Code2,
  Copy,
  Eye,
  LocateFixed,
  MessageSquarePlus,
  Paperclip,
  RotateCw,
  Save,
  Search,
  WrapText,
  X,
  ZoomIn,
  ZoomOut,
} from 'lucide-react'
import { request } from './bridge'

const DEFAULT_LARGE_FILE_BYTES = 250_000
const MARKDOWN_EXT = /\.(md|mdx|markdown)$/i
const IMAGE_EXT = /\.(png|jpe?g|gif|webp|bmp|ico|svg)$/i
const SVG_EXT = /\.svg$/i

function palette(dark: boolean) {
  return syntaxHighlighting(
    HighlightStyle.define([
      {
        tag: [tags.keyword, tags.modifier, tags.operatorKeyword],
        color: dark ? '#efa47d' : '#ae4724',
      },
      {
        tag: [tags.string, tags.special(tags.string), tags.attributeValue],
        color: dark ? '#a0cba8' : '#2c7453',
      },
      {
        tag: [tags.function(tags.variableName), tags.function(tags.propertyName), tags.heading],
        color: dark ? '#eac179' : '#95591d',
      },
      {
        tag: [tags.number, tags.bool, tags.constant(tags.name), tags.literal],
        color: dark ? '#d8aeff' : '#8246a5',
      },
      {
        tag: [tags.typeName, tags.tagName, tags.className, tags.propertyName],
        color: dark ? '#8bbfe9' : '#316d99',
      },
      { tag: tags.comment, color: dark ? '#a69a8d' : '#807b75', fontStyle: 'italic' },
    ]),
  )
}

export type EditorTab = {
  path: string
  dirty?: boolean
  pinned?: boolean
}

export type CodeImageData = {
  url: string
  mime?: string
  width?: number
  height?: number
  size?: number
}

export type CodeSaveMeta = { mtimeMs?: number; hash?: string }

export type CodeProps = {
  cwd: string
  path: string
  dark: boolean
  revision: number
  attach: (path: string) => void
  onSave?: (
    path: string,
    content: string,
    meta?: CodeSaveMeta,
  ) => Promise<CodeSaveMeta | void>
  onDirtyChange?: (path: string, dirty: boolean) => void
  tabs?: EditorTab[]
  activeTab?: string
  onSelectTab?: (path: string) => void
  onCloseTab?: (path: string) => void
  onAskSelection?: (path: string, selection: string, startLine: number, endLine: number) => void
  imageData?: CodeImageData
  largeFileThresholdBytes?: number
}

type Doc = {
  text: string
  size: number
  sensitive: boolean
  mtimeMs?: number
  hash?: string
  dataUrl?: string
  mime?: string
  width?: number
  height?: number
}

type SelectionInfo = {
  text: string
  startLine: number
  endLine: number
  lineCount: number
  length: number
}

function basename(filePath: string) {
  return filePath.split(/[\\/]/).pop() || filePath
}

function formatBytes(bytes: number) {
  if (bytes < 1024) return bytes + ' B'
  if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(1) + ' KB'
  return (bytes / (1024 * 1024)).toFixed(2) + ' MB'
}

function mimeFromPath(filePath: string) {
  const ext = filePath.split('.').pop()?.toLowerCase()
  if (ext === 'svg') return 'image/svg+xml'
  if (ext === 'jpg' || ext === 'jpeg') return 'image/jpeg'
  if (ext === 'png' || ext === 'gif' || ext === 'webp' || ext === 'bmp') return `image/${ext}`
  if (ext === 'ico') return 'image/x-icon'
  return 'image/*'
}

export default function Code({
  cwd,
  path,
  dark,
  revision,
  attach,
  onSave,
  onDirtyChange,
  tabs,
  activeTab,
  onSelectTab,
  onCloseTab,
  onAskSelection,
  imageData,
  largeFileThresholdBytes = DEFAULT_LARGE_FILE_BYTES,
}: CodeProps) {
  const root = useRef<HTMLDivElement>(null)
  const editor = useRef<EditorView | undefined>(undefined)

  const compartments = useRef<{
    wrap: Compartment
    theme: Compartment
    editable: Compartment
    fold: Compartment
    lang: Compartment
  }>({
    wrap: new Compartment(),
    theme: new Compartment(),
    editable: new Compartment(),
    fold: new Compartment(),
    lang: new Compartment(),
  })

  const [doc, setDoc] = useState<Doc>()
  const [docVersion, setDocVersion] = useState(0)
  const [error, setError] = useState('')
  const [wrap, setWrap] = useState(false)
  const [copied, setCopied] = useState(false)
  const [pos, setPos] = useState('1:1')
  const [selection, setSelection] = useState<SelectionInfo | null>(null)
  const [dirty, setDirty] = useState(false)
  const [saving, setSaving] = useState(false)
  const [savedNotice, setSavedNotice] = useState(false)
  const [externalChange, setExternalChange] = useState(false)
  const [previewMode, setPreviewMode] = useState(false)
  const [allowLargeEdit, setAllowLargeEdit] = useState(false)
  const [zoomActual, setZoomActual] = useState(false)
  const [reloadTick, setReloadTick] = useState(0)

  const contentRef = useRef('')
  const baselineRef = useRef('')
  const docRef = useRef<Doc | undefined>(undefined)
  const dirtyRef = useRef(false)
  const savingRef = useRef(false)
  const onSaveRef = useRef(onSave)
  const onDirtyChangeRef = useRef(onDirtyChange)
  const pathRef = useRef(path)
  const canEditRef = useRef(false)
  const loadedKeyRef = useRef('')
  const lastReloadTickRef = useRef(0)
  const loadedLangKeyRef = useRef('')
  const savedTimerRef = useRef<number | undefined>(undefined)

  onSaveRef.current = onSave
  onDirtyChangeRef.current = onDirtyChange
  pathRef.current = path
  docRef.current = doc
  dirtyRef.current = dirty

  const isMarkdown = MARKDOWN_EXT.test(path)
  const isImageExt = IMAGE_EXT.test(path)
  const isSvg = SVG_EXT.test(path)
  const lang = useMemo(
    () => LanguageDescription.matchFilename(languages, basename(path)),
    [path],
  )

  const resolvedImageUrl = useMemo(() => {
    if (imageData?.url) return imageData.url
    if (doc?.dataUrl) return doc.dataUrl
    if (isSvg && doc?.text) {
      return `data:image/svg+xml;charset=utf-8,${encodeURIComponent(doc.text)}`
    }
    return ''
  }, [imageData?.url, doc?.dataUrl, doc?.text, isSvg])

  const isBinaryImage = Boolean(resolvedImageUrl) && !isSvg
  const showImageView = Boolean(resolvedImageUrl) && (isBinaryImage || previewMode)
  const showMarkdownPreview = isMarkdown && previewMode && Boolean(doc)
  const showEditor = !showImageView && !showMarkdownPreview

  const isLargeFile = Boolean(
    doc && (doc.size > largeFileThresholdBytes || doc.text.length > largeFileThresholdBytes),
  )
  const canEdit = Boolean(
    onSave && doc && !doc.sensitive && (!isLargeFile || allowLargeEdit) && !isBinaryImage,
  )
  canEditRef.current = canEdit

  const updateDirty = useCallback((next: boolean, targetPath = pathRef.current) => {
    if (dirtyRef.current === next) return
    dirtyRef.current = next
    setDirty(next)
    onDirtyChangeRef.current?.(targetPath, next)
  }, [])

  const performSave = useCallback(async () => {
    const saveFn = onSaveRef.current
    const currentDoc = docRef.current
    if (!saveFn || !currentDoc || savingRef.current || !canEditRef.current) return
    if (currentDoc.sensitive) return
    const nextText = editor.current ? editor.current.state.doc.toString() : contentRef.current
    savingRef.current = true
    setSaving(true)
    setError('')
    try {
      const savedMeta = await saveFn(pathRef.current, nextText, {
        mtimeMs: currentDoc.mtimeMs,
        hash: currentDoc.hash,
      })
      baselineRef.current = nextText
      contentRef.current = nextText
      const nextSize = new Blob([nextText]).size
      const mergedMeta =
        savedMeta && typeof savedMeta === 'object'
          ? {
              ...(savedMeta.mtimeMs !== undefined ? { mtimeMs: savedMeta.mtimeMs } : {}),
              ...(savedMeta.hash !== undefined ? { hash: savedMeta.hash } : {}),
            }
          : {}
      setDoc((prev) => {
        if (!prev) return prev
        const updated = { ...prev, text: nextText, size: nextSize, ...mergedMeta }
        docRef.current = updated
        return updated
      })
      setExternalChange(false)
      updateDirty(false)
      setSavedNotice(true)
      if (savedTimerRef.current) window.clearTimeout(savedTimerRef.current)
      savedTimerRef.current = window.setTimeout(() => setSavedNotice(false), 1800)
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e))
    } finally {
      savingRef.current = false
      setSaving(false)
    }
  }, [updateDirty])

  const performSaveRef = useRef(performSave)
  performSaveRef.current = performSave

  useEffect(() => {
    return () => {
      if (savedTimerRef.current) window.clearTimeout(savedTimerRef.current)
    }
  }, [])

  // Reset per-file UI state when switching files
  useEffect(() => {
    setPreviewMode(false)
    setAllowLargeEdit(false)
    setZoomActual(false)
    setExternalChange(false)
    setSavedNotice(false)
    setSelection(null)
    setPos('1:1')
    setError('')
    updateDirty(false, path)
  }, [path, updateDirty])

  // Load file contents (unless binary image already provided via prop)
  useEffect(() => {
    if (imageData?.url && !isSvg) {
      setDoc(undefined)
      setError('')
      return
    }
    const key = `${cwd}::${path}`
    const isReload = reloadTick !== lastReloadTickRef.current
    lastReloadTickRef.current = reloadTick
    const isExternalRefresh = loadedKeyRef.current === key && !isReload
    if (isExternalRefresh && dirtyRef.current) {
      setExternalChange(true)
      return
    }
    let live = true
    setError('')
    if (!isExternalRefresh) setDoc(undefined)
    request<Doc>({ op: 'read', cwd, path })
      .then((d) => {
        if (!live) return
        loadedKeyRef.current = key
        loadedLangKeyRef.current = ''
        baselineRef.current = d.text
        contentRef.current = d.text
        setExternalChange(false)
        updateDirty(false, path)
        setDoc(d)
        setDocVersion((v) => v + 1)
      })
      .catch((e) => {
        if (!live) return
        setError(e instanceof Error ? e.message : String(e))
      })
    return () => {
      live = false
    }
  }, [cwd, path, revision, reloadTick, imageData?.url, isSvg, updateDirty])

  // Mount CodeMirror once per disk load / file / preview switch; reconfigure via compartments
  // (Saving updates doc metadata without bumping docVersion, preserving cursor/scroll/history.)
  const hasDoc = Boolean(doc)
  useEffect(() => {
    const currentDoc = docRef.current
    if (!hasDoc || !currentDoc || !showEditor || !root.current) return
    const comp = compartments.current
    const initialText = dirtyRef.current ? contentRef.current : currentDoc.text
    loadedLangKeyRef.current = ''

    const view = new EditorView({
      parent: root.current,
      doc: initialText,
      extensions: [
        EditorView.contentAttributes.of({ tabindex: '0', 'aria-label': path }),
        lineNumbers(),
        highlightActiveLine(),
        highlightActiveLineGutter(),
        drawSelection(),
        bracketMatching(),
        highlightSelectionMatches(),
        history(),
        indentOnInput(),
        search({ top: true }),
        comp.fold.of(isLargeFile ? [] : [codeFolding(), foldGutter()]),
        comp.editable.of([
          EditorState.readOnly.of(!canEdit),
          EditorView.editable.of(canEdit),
        ]),
        comp.theme.of([EditorView.theme({}, { dark }), palette(dark)]),
        comp.wrap.of(wrap ? EditorView.lineWrapping : []),
        comp.lang.of([]),
        keymap.of([
          {
            key: 'Mod-s',
            preventDefault: true,
            run: () => {
              if (canEditRef.current) {
                void performSaveRef.current()
                return true
              }
              return false
            },
          },
          {
            key: 'Mod-g',
            preventDefault: true,
            run: (v) => gotoLine(v),
          },
          ...foldKeymap,
          ...searchKeymap,
          ...historyKeymap,
          ...defaultKeymap,
        ]),
        EditorView.updateListener.of((update) => {
          if (update.docChanged) {
            const nextText = update.state.doc.toString()
            contentRef.current = nextText
            updateDirty(nextText !== baselineRef.current)
          }
          if (update.selectionSet || update.docChanged) {
            const main = update.state.selection.main
            const headLine = update.state.doc.lineAt(main.head)
            setPos(headLine.number + ':' + (main.head - headLine.from + 1))
            if (main.empty) {
              setSelection(null)
            } else {
              const startLine = update.state.doc.lineAt(main.from).number
              const endLine = update.state.doc.lineAt(main.to).number
              const text = update.state.doc.sliceString(main.from, main.to)
              setSelection({
                text,
                startLine,
                endLine,
                lineCount: endLine - startLine + 1,
                length: main.to - main.from,
              })
            }
          }
        }),
      ],
    })
    editor.current = view

    return () => {
      editor.current = undefined
      loadedLangKeyRef.current = ''
      view.destroy()
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [hasDoc, docVersion, path, showEditor])

  // Reconfigure dynamic extensions without resetting cursor/scroll/history
  useEffect(() => {
    const view = editor.current
    if (!view) return
    view.dispatch({
      effects: compartments.current.wrap.reconfigure(wrap ? EditorView.lineWrapping : []),
    })
  }, [wrap])

  useEffect(() => {
    const view = editor.current
    if (!view) return
    view.dispatch({
      effects: compartments.current.theme.reconfigure([
        EditorView.theme({}, { dark }),
        palette(dark),
      ]),
    })
  }, [dark])

  useEffect(() => {
    const view = editor.current
    if (!view) return
    view.dispatch({
      effects: compartments.current.editable.reconfigure([
        EditorState.readOnly.of(!canEdit),
        EditorView.editable.of(canEdit),
      ]),
    })
  }, [canEdit])

  useEffect(() => {
    const view = editor.current
    if (!view) return
    const enableFold = !isLargeFile || allowLargeEdit
    view.dispatch({
      effects: compartments.current.fold.reconfigure(enableFold ? [codeFolding(), foldGutter()] : []),
    })
    if (lang && enableFold) {
      const langKey = `${path}::${docVersion}::${lang.name}`
      if (loadedLangKeyRef.current === langKey) return
      let live = true
      void lang
        .load()
        .then((mode) => {
          if (live && editor.current === view) {
            loadedLangKeyRef.current = langKey
            view.dispatch({ effects: compartments.current.lang.reconfigure(mode) })
          }
        })
        .catch(() => {})
      return () => {
        live = false
      }
    }
    return undefined
  }, [isLargeFile, allowLargeEdit, lang, hasDoc, docVersion, path, showEditor])

  // Allow Ctrl+S even if focus is in the markdown preview / toolbar within reader
  function onReaderKeyDown(e: React.KeyboardEvent<HTMLDivElement>) {
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 's') {
      if (canEdit) {
        e.preventDefault()
        void performSave()
      }
    }
  }

  async function copy() {
    const text = editor.current ? editor.current.state.doc.toString() : doc?.text
    if (text === undefined) return
    try {
      await navigator.clipboard.writeText(text)
      setCopied(true)
      window.setTimeout(() => setCopied(false), 1500)
    } catch {
      setError('Clipboard unavailable. Select text and press Ctrl+C.')
    }
  }

  function reloadFromDisk() {
    setExternalChange(false)
    updateDirty(false)
    setReloadTick((t) => t + 1)
  }

  const currentTabPath = activeTab || path
  const imgMeta = imageData || doc
  const fileSize = imgMeta?.size

  return (
    <div className="reader" onKeyDown={onReaderKeyDown}>
      {tabs && tabs.length > 0 && (
        <div className="editorTabs" role="tablist" aria-label="Open files">
          {tabs.map((tab) => {
            const isActive = tab.path === currentTabPath
            const isDirty = Boolean(tab.dirty || (isActive && dirty))
            return (
              <div
                key={tab.path}
                className={'editorTab' + (isActive ? ' active' : '') + (tab.pinned ? ' pinned' : '')}
                role="tab"
                aria-selected={isActive}
                title={tab.path}
                onMouseDown={(e) => {
                  if (e.button === 1 && onCloseTab) {
                    e.preventDefault()
                    onCloseTab(tab.path)
                  }
                }}
              >
                <button
                  type="button"
                  className="editorTabLabel"
                  onClick={() => onSelectTab?.(tab.path)}
                >
                  {isDirty && <span className="unsavedDot" aria-label="Unsaved changes" />}
                  <span>{basename(tab.path)}</span>
                </button>
                {onCloseTab && (
                  <button
                    type="button"
                    className="editorTabClose"
                    title={`Close ${basename(tab.path)}`}
                    aria-label={`Close ${basename(tab.path)}`}
                    onClick={(e) => {
                      e.stopPropagation()
                      onCloseTab(tab.path)
                    }}
                  >
                    <X />
                  </button>
                )}
              </div>
            )
          })}
        </div>
      )}

      <div className="readerBar">
        <span title={path}>
          {dirty && <span className="unsavedDot" aria-label="Unsaved changes" />}
          {path}
        </span>

        {onAskSelection && selection && showEditor && (
          <button
            type="button"
            className="askBtn"
            title="Ask agent about selected lines"
            onClick={() =>
              onAskSelection(path, selection.text, selection.startLine, selection.endLine)
            }
          >
            <MessageSquarePlus />
            <span>Ask agent</span>
          </button>
        )}

        {(isMarkdown || (isSvg && resolvedImageUrl)) && doc && (
          <button
            type="button"
            title={previewMode ? 'View source' : 'Preview'}
            aria-pressed={previewMode}
            onClick={() => setPreviewMode((p) => !p)}
          >
            {previewMode ? <Code2 /> : <Eye />}
          </button>
        )}

        {showImageView && (
          <button
            type="button"
            title={zoomActual ? 'Fit image' : 'Actual size'}
            aria-pressed={zoomActual}
            onClick={() => setZoomActual((z) => !z)}
          >
            {zoomActual ? <ZoomOut /> : <ZoomIn />}
          </button>
        )}

        {showEditor && (
          <>
            {onSave && (
              <button
                type="button"
                className={'saveBtn' + (dirty ? ' dirty' : '')}
                title={
                  doc?.sensitive
                    ? 'Sensitive file is read-only'
                    : isLargeFile && !allowLargeEdit
                      ? 'Large file is read-only'
                      : 'Save file (Ctrl+S)'
                }
                disabled={!canEdit || !dirty || saving}
                onClick={() => void performSave()}
              >
                <Save />
                {saving ? <span>Saving…</span> : dirty ? <span>Save</span> : null}
              </button>
            )}
            <button
              type="button"
              title="Find and replace (Ctrl+F)"
              disabled={!doc}
              onClick={() => editor.current && openSearchPanel(editor.current)}
            >
              <Search />
            </button>
            <button
              type="button"
              title="Go to line (Ctrl+G)"
              disabled={!doc}
              onClick={() => editor.current && gotoLine(editor.current)}
            >
              <LocateFixed />
            </button>
            <button
              type="button"
              title="Wrap lines"
              aria-pressed={wrap}
              onClick={() => setWrap(!wrap)}
            >
              <WrapText />
            </button>
          </>
        )}

        {doc && (
          <button type="button" title="Copy code" onClick={() => void copy()}>
            {copied ? <Check /> : <Copy />}
          </button>
        )}
        <button
          type="button"
          title={doc?.sensitive ? 'Sensitive file' : 'Attach to chat'}
          disabled={(!doc && !isBinaryImage) || Boolean(doc?.sensitive)}
          onClick={() => attach(path)}
        >
          <Paperclip />
        </button>
      </div>

      {externalChange && (
        <div className="codeNotice" role="status">
          <AlertTriangle />
          <span>This file changed on disk while you have unsaved edits.</span>
          <button type="button" onClick={reloadFromDisk}>
            <RotateCw />
            Reload
          </button>
        </div>
      )}

      {isLargeFile && showEditor && (
        <div className="codeNotice" role="status">
          <AlertTriangle />
          <span>
            Large file ({doc ? formatBytes(doc.size) : ''}) ·{' '}
            {allowLargeEdit
              ? 'Editing enabled.'
              : 'Code folding and editing paused for performance.'}
          </span>
          {onSave && !doc?.sensitive && !allowLargeEdit && (
            <button type="button" onClick={() => setAllowLargeEdit(true)}>
              Edit anyway
            </button>
          )}
        </div>
      )}

      {error && (
        <p className="dockNote" role="alert">
          {error}
        </p>
      )}

      {showImageView ? (
        <div className="imgPreview">
          <div className={'imgStage' + (zoomActual ? ' actual' : '')}>
            <div className="imgFrame">
              <img src={resolvedImageUrl} alt={basename(path)} />
            </div>
          </div>
          <div className="imgMeta">
            <span>{imgMeta?.mime || mimeFromPath(path)}</span>
            {imgMeta?.width && imgMeta?.height && (
              <span>
                {imgMeta.width} × {imgMeta.height}
              </span>
            )}
            {fileSize !== undefined && <span>{formatBytes(fileSize)}</span>}
          </div>
        </div>
      ) : showMarkdownPreview && doc ? (
        <div className="mdPreview">
          <Markdown
            components={{
              a: ({ children, href }) => (
                <a
                  title={href}
                  href={href?.startsWith('#') ? href : undefined}
                  onClick={(e) => {
                    if (!href?.startsWith('#')) e.preventDefault()
                  }}
                >
                  {children}
                </a>
              ),
              img: ({ alt }) => (alt ? <span className="imgTag">{alt}</span> : null),
            }}
          >
            {contentRef.current || doc.text}
          </Markdown>
        </div>
      ) : isImageExt && !resolvedImageUrl && error ? (
        <div className="dockNote">Image preview is unavailable for this file.</div>
      ) : (
        <div ref={root} className="codeMount" />
      )}

      <div className="codeFoot">
        <span>
          {showImageView
            ? imgMeta?.mime || mimeFromPath(path)
            : showMarkdownPreview
              ? 'Markdown preview'
              : lang?.name || 'Plain text'}
        </span>
        {fileSize !== undefined && <span>{formatBytes(fileSize)}</span>}
        <span className={dirty ? 'dirtyLabel' : ''}>
          {saving
            ? 'Saving…'
            : savedNotice
              ? 'Saved'
              : dirty
                ? 'Unsaved'
                : canEdit
                  ? 'Editable'
                  : 'Read only'}
        </span>
        {selection && showEditor && (
          <span>
            Sel {selection.lineCount > 1 ? `${selection.lineCount}L · ` : ''}
            {selection.length}ch
          </span>
        )}
        {showEditor && <span>Ln {pos}</span>}
      </div>
    </div>
  )
}
