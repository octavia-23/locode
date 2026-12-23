import { readFile, readdir, stat } from 'node:fs/promises';
import { homedir } from 'node:os';
import { join } from 'node:path';

export interface DiscoveredSkill {
  name: string;
  description: string;
  path: string;
  source: 'project' | 'global';
}

export interface DiscoverSkillsOptions {
  homeDir?: string;
  extraDirs?: string[];
  maxSkills?: number;
}

function parseFrontmatter(raw: string): { name?: string; description?: string; body: string } {
  const normalized = raw.replace(/\r\n/g, '\n');
  if (!normalized.startsWith('---\n')) {
    return { body: normalized.trim() };
  }
  const endIdx = normalized.indexOf('\n---\n', 4);
  if (endIdx === -1) {
    return { body: normalized.trim() };
  }
  const header = normalized.slice(4, endIdx);
  const body = normalized.slice(endIdx + 5).trim();
  let name: string | undefined;
  let description: string | undefined;
  for (const line of header.split('\n')) {
    const m = /^(name|description)\s*:\s*(.+)$/.exec(line.trim());
    if (!m) continue;
    const value = m[2].trim().replace(/^(['"])(.*)\1$/, '$2').trim();
    if (m[1] === 'name' && value) name = value;
    if (m[1] === 'description' && value) description = value;
  }
  return { name, description, body };
}

/**
 * Discovers SKILL.md entries using progressive disclosure:
 * only lightweight name + description metadata is returned (full bodies are loaded on demand).
 */
export async function discoverSkills(
  cwd: string,
  options?: DiscoverSkillsOptions
): Promise<DiscoveredSkill[]> {
  const home = options?.homeDir ?? homedir();
  const maxSkills = Math.max(1, options?.maxSkills ?? 32);
  const roots: Array<{ dir: string; source: 'project' | 'global' }> = [
    { dir: join(cwd, '.locode', 'skills'), source: 'project' },
    { dir: join(cwd, '.agents', 'skills'), source: 'project' },
    ...(options?.extraDirs ?? []).map((dir) => ({ dir, source: 'global' as const })),
    { dir: join(home, '.agents', 'skills'), source: 'global' },
    { dir: join(home, '.gemini', 'config', 'skills'), source: 'global' },
  ];

  const seen = new Set<string>();
  const skills: DiscoveredSkill[] = [];

  for (const root of roots) {
    if (skills.length >= maxSkills) break;
    const entries = await readdir(root.dir, { withFileTypes: true }).catch(() => null);
    if (!entries) continue;

    for (const entry of entries) {
      if (skills.length >= maxSkills) break;
      if (!entry.isDirectory() && !entry.isSymbolicLink()) continue;
      const skillPath = join(root.dir, entry.name, 'SKILL.md');
      const info = await stat(skillPath).catch(() => null);
      if (!info?.isFile()) continue;

      const raw = await readFile(skillPath, 'utf8').catch(() => '');
      if (!raw) continue;
      const parsed = parseFrontmatter(raw);
      const name = parsed.name || entry.name;
      if (seen.has(name)) continue;

      seen.add(name);
      skills.push({
        name,
        description: (parsed.description || '').slice(0, 220),
        path: skillPath,
        source: root.source,
      });
    }
  }

  return skills.sort((a, b) => a.name.localeCompare(b.name));
}

/**
 * Formats a compact progressive-disclosure index (~20-40 tokens per skill).
 */
export function formatSkillsIndex(skills: DiscoveredSkill[]): string {
  if (skills.length === 0) return '';
  const lines = skills.map((s) =>
    s.description ? `- ${s.name}: ${s.description}` : `- ${s.name}`
  );
  return `\n## Available Skills (load SKILL.md on demand)\n${lines.join('\n')}\n`;
}

/**
 * Loads the full markdown body of a single skill on demand.
 */
export async function loadSkillBody(skill: DiscoveredSkill): Promise<string> {
  const raw = await readFile(skill.path, 'utf8');
  return parseFrontmatter(raw).body;
}
