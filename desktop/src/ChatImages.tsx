import { useEffect, useState, type ReactNode } from 'react'
import Markdown, { defaultUrlTransform } from 'react-markdown'
import { imageMimeFromPath } from './app/image-formats'
import mark from '../mark.svg'
import { workspaceApi } from './bridge'

const embeddedImage = /^data:image\/(?:png|jpeg|webp|gif|bmp|x-icon|avif|svg\+xml);base64,[a-z0-9+/]+={0,2}$/i
const maxInlineImageLength = 2_000_000

function isEmbeddedImage(url: string) {
  return url.length <= maxInlineImageLength && embeddedImage.test(url)
}

function workspaceImagePath(url: string): string | undefined {
  try {
    const path = decodeURIComponent(url)
    if (!/(^[/\\]|[:\0])/.test(path) && !path.split(/[/\\]/).includes('..') && imageMimeFromPath(path)) {
      return path
    }
  } catch {
    // An invalid URL remains plain text.
  }
}

function svgImageUrl(source: string): string | undefined {
  const svg = source.trim()
  if (svg.length > maxInlineImageLength || !/^\s*(?:<\?xml[^?]*\?>\s*)?<svg[\s>]/.test(svg)) return
  if (/<!DOCTYPE/i.test(svg)) return
  const doc = new DOMParser().parseFromString(svg, 'image/svg+xml')
  const root = doc.documentElement
  if (root.localName !== 'svg' || root.namespaceURI !== 'http://www.w3.org/2000/svg') return
  if (doc.getElementsByTagName('parsererror').length) return
  // SVG is loaded only as an image, where scripts and external resources are disabled.
  return 'data:image/svg+xml,' + encodeURIComponent(svg)
}

function ChatImage({ src, alt }: { src: string; alt: string }) {
  return <img className="chatImage" src={src} alt={alt} loading="lazy" decoding="async" />
}

export function WorkspaceChatImage({
  cwd,
  path,
  alt,
  fallback = null,
}: {
  cwd: string
  path: string
  alt: string
  fallback?: ReactNode
}) {
  const [image, setImage] = useState<{ cwd: string; path: string; url: string }>()

  useEffect(() => {
    let current = true
    void workspaceApi.imagePreview(cwd, path)
      .then((preview) => {
        if (current && !preview.sensitive) setImage({ cwd, path, url: preview.url })
      })
      .catch(() => {})
    return () => {
      current = false
    }
  }, [cwd, path])

  return image?.cwd === cwd && image.path === path
    ? <ChatImage src={image.url} alt={alt} />
    : fallback
}

function SvgPreview({ url, source }: { url: string; source: string }) {
  return (
    <div className="chatSvgPreview">
      <ChatImage src={url} alt="Generated SVG" />
      <details>
        <summary>SVG source</summary>
        <pre><code>{source}</code></pre>
      </details>
    </div>
  )
}

export function AssistantContent({ text, cwd }: { text: string; cwd: string }) {
  const svgUrl = svgImageUrl(text)
  if (svgUrl) return <SvgPreview url={svgUrl} source={text} />

  return (
    <Markdown
      urlTransform={(url, key) => key === 'src' && isEmbeddedImage(url) ? url : defaultUrlTransform(url)}
      components={{
        pre: ({ node, children }) => {
          const code = node?.children[0]
          const value = code?.type === 'element' && code.tagName === 'code' ? code.children[0] : undefined
          const url = value?.type === 'text' ? svgImageUrl(value.value) : undefined
          return url && value?.type === 'text'
            ? <SvgPreview url={url} source={value.value} />
            : <pre>{children}</pre>
        },
        img: ({ alt, src }) => {
          const label = alt || 'Image'
          if (src && isEmbeddedImage(src)) return <ChatImage src={src} alt={label} />
          const path = src ? workspaceImagePath(src) : undefined
          return path && cwd
            ? <WorkspaceChatImage cwd={cwd} path={path} alt={label} fallback={<span>{label}</span>} />
            : <span>{label}</span>
        },
        a: ({ href, children }) => {
          const path = href ? workspaceImagePath(href) : undefined
          const label = <span>{children}</span>
          return path && cwd
            ? <WorkspaceChatImage cwd={cwd} path={path} alt={path} fallback={label} />
            : label
        },
      }}
    >
      {text}
    </Markdown>
  )
}

export function AssistantFrame({ children, streaming = false }: { children: ReactNode; streaming?: boolean }) {
  return (
    <div className={streaming ? 'assistant streaming' : 'assistant'}>
      <img src={mark} alt="" />
      <div>{children}</div>
    </div>
  )
}
