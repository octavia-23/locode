import { readFileSync } from 'node:fs';

declare const __LOCODE_VERSION__: string | undefined;

function readPackageVersion(): string {
  const pkgUrl = new URL('../package.json', import.meta.url);
  const pkg = JSON.parse(readFileSync(pkgUrl, 'utf8')) as { version?: unknown };
  if (typeof pkg.version !== 'string' || pkg.version.trim().length === 0) {
    throw new Error(`Invalid or missing version in ${pkgUrl.pathname}`);
  }
  return pkg.version.trim();
}

export const LOCODE_VERSION: string =
  typeof __LOCODE_VERSION__ === 'string' && __LOCODE_VERSION__.length > 0
    ? __LOCODE_VERSION__
    : readPackageVersion();
