import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdir, mkdtemp, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { discoverSkills, formatSkillsIndex, loadSkillBody } from '../src/agent/skills.js';

test('discoverSkills finds SKILL.md with project precedence and loads body on demand', async (t) => {
  const root = await mkdtemp(join(tmpdir(), 'locode-skills-'));
  t.after(() => rm(root, { recursive: true, force: true }));

  const cwd = join(root, 'proj');
  const home = join(root, 'home');
  const projSkillDir = join(cwd, '.agents', 'skills', 'reverse-engineer-anything');
  const globalDupDir = join(home, '.agents', 'skills', 'reverse-engineer-anything');
  const globalOtherDir = join(home, '.gemini', 'config', 'skills', 'unslop');

  await mkdir(projSkillDir, { recursive: true });
  await mkdir(globalDupDir, { recursive: true });
  await mkdir(globalOtherDir, { recursive: true });

  await writeFile(
    join(projSkillDir, 'SKILL.md'),
    '---\nname: reverse-engineer-anything\ndescription: "Project REA override"\n---\n\n# Project REA\nUse REA CLI.',
  );
  await writeFile(
    join(globalDupDir, 'SKILL.md'),
    '---\nname: reverse-engineer-anything\ndescription: Global REA\n---\n\n# Global REA',
  );
  await writeFile(
    join(globalOtherDir, 'SKILL.md'),
    '---\nname: unslop\ndescription: Remove filler prose\n---\n\n# Unslop\nBe direct.',
  );

  const skills = await discoverSkills(cwd, { homeDir: home });
  assert.equal(skills.length, 2);
  assert.deepEqual(skills.map((s) => s.name), ['reverse-engineer-anything', 'unslop']);

  const rea = skills[0];
  assert.equal(rea.source, 'project');
  assert.equal(rea.description, 'Project REA override');
  assert.equal(await loadSkillBody(rea), '# Project REA\nUse REA CLI.');

  const index = formatSkillsIndex(skills);
  assert.ok(index.includes('- reverse-engineer-anything: Project REA override'));
  assert.ok(index.includes('- unslop: Remove filler prose'));
  assert.equal(index.includes('# Project REA'), false);
});
