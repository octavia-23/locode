import { mkdir, mkdtemp, writeFile } from 'node:fs/promises'
import { join } from 'node:path'

const samples = {
  cart: {
    name: 'Pocket Cart',
    file: 'cart.js',
    source: 'export function total(price, quantity) { return price + quantity; }\n',
    target: 'price + quantity',
    replacement: 'price * quantity',
    task: 'Fix total in cart.js so three items at $12 cost $36. Multiply price by quantity.',
  },
  theme: {
    name: 'Daybreak',
    file: 'theme.css',
    source: `:root {
  --paper: #fff9ef;
  --accent: #64748b;
}
body { background: var(--paper); font: 20px system-ui; padding: 10vw; }
button { background: var(--accent); color: white; padding: 1em 2em; border: 0; }
`,
    extra:
      '<!doctype html><meta charset="utf-8"><link rel="stylesheet" href="theme.css"><h1>Daybreak</h1><p>One quiet moment before the day begins.</p><button>Start a timer</button>',
    task: 'Change the accent color in theme.css from slate to burnt orange (#c2410c).',
    target: '#64748b',
    replacement: '#c2410c',
  },
  labels: {
    name: 'Trail Notes',
    file: 'labels.py',
    source: `def display_name(name):
    """Remove extra spaces around a trail name."""
    return name
`,
    task: 'Fix display_name in labels.py to strip leading and trailing whitespace using name.strip().',
    target: 'return name',
    replacement: 'return name.strip()',
  },
}

export async function createDemo(data: string, id: string) {
  if (!Object.hasOwn(samples, id)) throw Error('Unknown sample project.')
  const sample = samples[id as keyof typeof samples]
  const root = join(data, 'Demos')
  await mkdir(root, { recursive: true })
  const cwd = await mkdtemp(join(root, sample.name + '-'))
  await writeFile(join(cwd, sample.file), sample.source, { flag: 'wx' })
  if ('extra' in sample) await writeFile(join(cwd, 'index.html'), sample.extra, { flag: 'wx' })
  return {
    cwd,
    file: sample.file,
    title: sample.name,
    summary: sample.task,
    prompt:
      sample.task +
      ' Use view_file then edit_file. Replace only "' +
      sample.target +
      '" with "' +
      sample.replacement +
      '". Do not run commands.',
  }
}

export function checkDemo(file: string, content: string) {
  const sample = Object.values(samples).find((item) => item.file === file)
  return (
    !!sample &&
    content.replaceAll('\r\n', '\n').trimEnd() ===
      sample.source.replace(sample.target, sample.replacement).trimEnd()
  )
}
