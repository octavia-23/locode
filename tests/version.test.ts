import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { LOCODE_VERSION } from '../src/version.js';

const rootDir = new URL('../', import.meta.url);

function readJsonVersion(relPath: string): string {
  const data = JSON.parse(readFileSync(new URL(relPath, rootDir), 'utf8')) as { version?: unknown };
  assert.equal(typeof data.version, 'string', `${relPath} must define a string version`);
  return (data.version as string).trim();
}

test('LOCODE_VERSION matches package.json, tauri.conf.json, and Cargo.toml', () => {
  const pkgVersion = readJsonVersion('package.json');
  const tauriVersion = readJsonVersion('desktop/src-tauri/tauri.conf.json');
  const cargoToml = readFileSync(new URL('desktop/src-tauri/Cargo.toml', rootDir), 'utf8');
  const cargoMatch = cargoToml.match(/^version\s*=\s*"([^"]+)"/m);
  assert.ok(cargoMatch, 'desktop/src-tauri/Cargo.toml must define a package version');

  assert.equal(LOCODE_VERSION, pkgVersion);
  assert.equal(tauriVersion, pkgVersion);
  assert.equal(cargoMatch[1], pkgVersion);
});

test('CLI and renderer source files do not hardcode semver release versions', () => {
  const cliSource = readFileSync(new URL('src/cli.ts', rootDir), 'utf8');
  const rendererSource = readFileSync(new URL('src/ui/renderer.ts', rootDir), 'utf8');

  assert.doesNotMatch(cliSource, /\.version\(\s*['"`]\d+\.\d+\.\d+[^'"`]*['"`]\s*\)/);
  assert.match(cliSource, /\.version\(\s*LOCODE_VERSION\s*\)/);
  assert.doesNotMatch(rendererSource, /['"`]v\d+\.\d+\.\d+[^'"`]*['"`]/);
  assert.match(rendererSource, /LOCODE_VERSION/);
});
