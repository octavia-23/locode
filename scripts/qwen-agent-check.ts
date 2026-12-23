// Run Locode's real agent loop against a loopback-only llama.cpp endpoint.
// The comparison harness supplies an isolated workspace with a known math.js fixture.
import { AgentLoop } from '../src/agent/loop.js'
import { getSharedLlamaRuntime } from '../src/providers/factory.js'
import { LlamaCppTurboQuantProvider } from '../src/providers/llama-cpp.js'
import { TerminalRenderer } from '../src/ui/renderer.js'
import { readFile } from 'node:fs/promises'
import { resolve } from 'node:path'
import { tmpdir } from 'node:os'

async function main() {
  const cwd = process.env.BENCH_CWD
  const endpoint = new URL(process.env.LOCODE_BENCH_URL ?? 'http://127.0.0.1:18741/v1')
  if (endpoint.hostname !== '127.0.0.1' || !endpoint.port || endpoint.protocol !== 'http:')
    throw new Error('A local llama.cpp endpoint is required.')
  if (!cwd || !resolve(cwd).startsWith(resolve(tmpdir(), 'locode-compare-')) ||
      !(await readFile(resolve(cwd, 'math.js'),'utf8')).includes('return a - b;'))
    throw new Error('Expected an isolated benchmark fixture.')
  const runtime = getSharedLlamaRuntime()
  runtime.setConfig({managed:false,host:endpoint.hostname,port:Number(endpoint.port),modelAlias:'qwen-local',contextSize:8192})
  const provider = new LlamaCppTurboQuantProvider(runtime, 'qwen-local', 8192)
  const agent = new AgentLoop({
    cwd,fastLocal:true,provider:'llamacpp',model:'qwen-local',ollamaHost:'',numCtx:8192,
    autoApprove:false,fileCheckpointsOnly:true,thinkingLevel:'off',maxOutputTokens:384,
    signal:AbortSignal.timeout(530000),
    confirmTool:async(name,args)=>['edit_file','write_file','view_file'].includes(name) &&
      typeof args.path==='string' && resolve(cwd,args.path)===resolve(cwd,'math.js'),
  },new TerminalRenderer(),provider)
  try {
    await agent.init()
    await agent.run('Fix add in math.js so it adds instead of subtracting. Change only the operator.')
  } finally {
    await agent.close()
  }
}
main().catch(err=>{console.error(err);process.exitCode=1})
