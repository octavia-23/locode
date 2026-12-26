import { readFileSync } from 'node:fs';
import { defineConfig } from 'tsup';

const pkg = JSON.parse(
  readFileSync(new URL('./package.json', import.meta.url), 'utf8')
) as { version: string };

export default defineConfig({
  entry: ['src/cli.ts', 'src/index.ts'],
  format: ['esm'],
  clean: true,
  dts: false,
  external: ['esbuild'],
  define: {
    __LOCODE_VERSION__: JSON.stringify(pkg.version)
  },
  banner: {
    js: '#!/usr/bin/env node'
  }
});
