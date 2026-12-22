import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { createDemo, checkDemo } from '../desktop/demos.js';
import { changes, previewFiles } from '../desktop/changes.js';
import { requestTools } from '../src/agent/small-model.js';
import { allTools, toolRegistry } from '../src/tools/index.js';
import { PermissionEngine } from '../src/engine/permission-engine.js';

test('demos create independent files and check the entire edit', async t => {
  const root = await mkdtemp(join(tmpdir(), 'locode-samples-'));
  t.after(() => rm(root,{recursive:true,force:true}));
  await assert.rejects(createDemo(root, '../escape'));
  for (const id of ['cart','theme','labels']) {
    const demo = await createDemo(root,id);
    const copy = await createDemo(root,id);
    assert.notEqual(demo.cwd,copy.cwd);
    const text = await readFile(join(demo.cwd,demo.file),'utf8');
    assert.equal(checkDemo(demo.file,text),false);
    const [, target, replacement] = /Replace only "(.+)" with "(.+)"/.exec(demo.prompt)!;
    assert.ok(checkDemo(demo.file,text.replace(target,replacement)));
    assert.equal(checkDemo(demo.file,text.replace(target,replacement)+'stray'),false);
    const [change] = await previewFiles(demo.cwd,'edit_file',{path:demo.file,target_content:target,replacement_content:replacement});
    assert.equal(change.patch.added,1);
    assert.equal(change.patch.removed,1);
    assert.equal(await readFile(join(demo.cwd,demo.file),'utf8'),text);
  }
});

test('changes preserve distant hunks, deletions and new files without reading outside the project',async t=>{
  const dir=await mkdtemp(join(tmpdir(),'locode-changes-'));
  t.after(()=>rm(dir,{recursive:true,force:true}));
  const body=Array.from({length:10000},(_,i)=>'line '+i+'\n').join('');
  const patch=changes(body,body.replace('line 1\n','').replace('line 9998','late'))!;
  assert.equal(patch.added,1);
  assert.equal(patch.removed,2);
  assert.ok(patch.rows.some(row=>row.next===9998&&row.text==='late'));
  const [file]=await previewFiles(dir,'write_file',{path:'new.js',content:'hello\n'});
  assert.equal(file.patch.added,1);
  await writeFile(join(dir,'existing.txt'),'first\nsecond\n');
  const [edit]=await previewFiles(dir,'edit_file',{path:'existing.txt',target_content:'second\n',replacement_content:''});
  assert.ok(edit.patch.removed);
  await assert.rejects(previewFiles(dir,'write_file',{path:'../outside',content:'bad'}));
});

test('fast mode preserves argument constraints, guided demos reject unrelated operations',()=>{
  const ctx={cwd:process.cwd(),autoApprove:false,model:'lfm',ollamaHost:'',provider:'llamacpp' as const,fastLocal:true,demoFile:'cart.js'};
  const tools=requestTools(ctx,allTools,true,'fix');
  assert.deepEqual(tools.map(t=>t.name),['view_file','edit_file']);
  assert.deepEqual(tools[1].parameters.required,toolRegistry.get('edit_file')!.parameters.required);
  const perms=new PermissionEngine();
  assert.ok(!perms.evaluate(tools[0],{path:'other.js'},ctx).allowed);
  assert.ok(!perms.evaluate(toolRegistry.get('run_command')!,{command:'echo test'},ctx).allowed);
  assert.ok(perms.evaluate(tools[1],{path:'cart.js'},ctx).requiresPrompt);
});
