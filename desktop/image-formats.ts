const imageMimes: Record<string, string> = {
  '.png': 'image/png',
  '.jpg': 'image/jpeg',
  '.jpeg': 'image/jpeg',
  '.webp': 'image/webp',
  '.gif': 'image/gif',
  '.bmp': 'image/bmp',
  '.ico': 'image/x-icon',
  '.avif': 'image/avif',
  '.svg': 'image/svg+xml',
}

export function imageMimeFromPath(path: string): string | undefined {
  const extension = /\.[a-z]+$/i.exec(path)?.[0].toLowerCase()
  return extension ? imageMimes[extension] : undefined
}
