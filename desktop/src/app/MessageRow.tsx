import { memo } from 'react'
import { Brain, Check, FileCode2 } from 'lucide-react'
import { imageMimeFromPath } from '../../image-formats'
import { AssistantContent, AssistantFrame, WorkspaceChatImage } from '../ChatImages'
import { Patch } from '../Patch'
import type { Message } from './types'

// Completed messages keep their identity while the live response receives chunks.
export const MessageRow = memo(function MessageRow({ message: m, cwd }: { message: Message; cwd: string }) {
  if (m.type === 'patch' && m.patch)
    return (
      <>
        {cwd && m.status === 'success' && !m.undone && m.name && imageMimeFromPath(m.name) && (
          <WorkspaceChatImage key={m.snapshotId || m.name} cwd={cwd} path={m.name} alt={m.name} />
        )}
        <Patch patch={m.patch} name={m.name} status={m.undone ? 'undone' : m.status} />
      </>
    )
  if (m.type === 'user')
    return (
      <div className="user">
        {m.images && m.images.length > 0 && (
          <div className="userImages">
            {m.images.map((img, i) =>
              img.url ? (
                <img key={`${img.name || 'img'}-${i}`} src={img.url} alt={img.name || 'Attached image'} />
              ) : (
                <span className="imgTag" key={`${img.name || 'img'}-${i}`}>
                  {img.name || 'image'}
                </span>
              ),
            )}
          </div>
        )}
        {m.text}
      </div>
    )
  if (m.type === 'assistant')
    return (
      <AssistantFrame>
        <AssistantContent text={m.text} cwd={cwd} />
      </AssistantFrame>
    )
  if (m.type === 'reasoning')
    return (
      <details className="thinking">
        <summary>
          <Brain />
          {m.name || 'Thought'}
        </summary>
        <pre>{m.text}</pre>
      </details>
    )
  if (m.type === 'tool' || m.type === 'diff')
    return (
      <details className={m.failed ? 'error' : ''}>
        <summary>
          <FileCode2 />
          {m.name}
        </summary>
        {m.type === 'diff' && <strong>Before</strong>}
        <pre>{m.text}</pre>
        {m.after !== undefined && (
          <>
            <strong>After</strong>
            <pre>{m.after}</pre>
          </>
        )}
      </details>
    )
  return (
    <p className={m.type}>
      {m.type === 'success' && <Check />}
      {m.text}
    </p>
  )
})
