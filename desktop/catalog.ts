import { createHash } from 'node:crypto'
import { createReadStream, createWriteStream } from 'node:fs'
import { mkdir, readdir, rename, rm, stat, statfs } from 'node:fs/promises'
import { basename, dirname, join } from 'node:path'
import { pipeline } from 'node:stream/promises'
import { setTimeout as delay } from 'node:timers/promises'
import { validateGGUFHeader, type GGUFArchitectureInfo } from './gguf.js'

export type ModelFile = {
  file: string
  size: number
  digest: string
}

export type ModelQuant = {
  id: string
  label: string
  size: number
  parts: ModelFile[]
}

export type CatalogModel = {
  id: string
  name: string
  publisher: string
  repo: string
  revision: string
  tag?: string
  file: string
  size: number
  digest: string
  defaultQuant: string
  quants: ModelQuant[]
}

export type QuantFit = 'gpu' | 'tight' | 'ram' | 'heavy'

function singleQuant(id: string, label: string, file: string, size: number, digest: string): ModelQuant {
  return { id, label, size, parts: [{ file, size, digest }] }
}

export const catalog: CatalogModel[] = [
  {
    id: 'lfm',
    name: 'LFM3 1.7B',
    publisher: 'Liquid AI',
    repo: 'LiquidAI/LFM3-1.7B-GGUF',
    revision: 'cd0c74c575b5c416f3011b5b4c298077f26ca8c2',
    file: 'LFM3-1.7B-Q4_K_M.gguf',
    size: 1099627808,
    digest: '3793e1e6e2266919d6e015287221b41100175a98eddaba92e111aed3b05c93c4',
    defaultQuant: 'Q4_K_M',
    quants: [
      singleQuant('Q4_K_M', 'Q4_K_M', 'LFM3-1.7B-Q4_K_M.gguf', 1099627808, '3793e1e6e2266919d6e015287221b41100175a98eddaba92e111aed3b05c93c4'),
      singleQuant('Q5_K_M', 'Q5_K_M', 'LFM3-1.7B-Q5_K_M.gguf', 1258663200, '41e51fb0be5f472d323055f2734d986d5a2429570973508fa6322f3f07f6d7f3'),
      singleQuant('Q6_K', 'Q6_K', 'LFM3-1.7B-Q6_K.gguf', 1427638304, '54e1bd947c77167823d45bf495f1c3e2d226ca7fb242f83cfa141ee3a6ab55c6'),
      singleQuant('Q8_0', 'Q8_0', 'LFM3-1.7B-Q8_0.gguf', 1846238496, '8f6b24182258205e9e01e21f1f24a1f208c1e8115578825d202ce39976af20b6'),
    ],
  },
  {
    id: 'spark',
    name: 'Spark X2.6 4B',
    publisher: 'XHToken',
    repo: 'XHToken/Spark-X2.6-4B-GGUF',
    revision: '0e4e6b12549606d1612300293597d7ed7bb285c4',
    file: 'Spark-X2.6-4B-Q4_K_M.gguf',
    size: 3543441312,
    digest: '91cb2811aebb47ac916aa619d27d4cdd7f4143106b7917accb8ead4cd7f5cbd9',
    defaultQuant: 'Q4_K_M',
    quants: [
      singleQuant('Q4_K_M', 'Q4_K_M', 'Spark-X2.6-4B-Q4_K_M.gguf', 3543441312, '91cb2811aebb47ac916aa619d27d4cdd7f4143106b7917accb8ead4cd7f5cbd9'),
      singleQuant('Q8_0', 'Q8_0', 'Spark-X2.6-4B-Q8_0.gguf', 4375021824, '145c2aa606820663f26ad530b8fc141ed885e2e9ca29f9be7c3bfe8931d58b81'),
    ],
  },
  {
    id: 'qwen35-4b',
    name: 'Qwen3.5 4B',
    publisher: 'Qwen · unsloth',
    repo: 'unsloth/Qwen3.5-4B-GGUF',
    revision: 'e87f176479d0855a907a41277aca2f8ee7a09523',
    file: 'Qwen3.5-4B-Q4_K_M.gguf',
    size: 2740937888,
    digest: '00fe7986ff5f6b463e62455821146049db6f9313603938a70800d1fb69ef11a4',
    defaultQuant: 'Q4_K_M',
    quants: [
      singleQuant('Q4_K_M', 'Q4_K_M', 'Qwen3.5-4B-Q4_K_M.gguf', 2740937888, '00fe7986ff5f6b463e62455821146049db6f9313603938a70800d1fb69ef11a4'),
    ],
  },
  {
    id: 'gemma4-e4b',
    name: 'Gemma 4 E4B',
    publisher: 'Google · unsloth',
    repo: 'unsloth/gemma-4-E4B-it-GGUF',
    revision: 'bfc15c382204943c3a8fff0c750b94ae2364d7a3',
    file: 'gemma-4-E4B-it-Q4_K_M.gguf',
    size: 4977171584,
    digest: '85a896a047553e842f25297ee5b031d64ff30147d9c4af17b1e4b394cd1fab87',
    defaultQuant: 'Q4_K_M',
    quants: [
      singleQuant('Q4_K_M', 'Q4_K_M', 'gemma-4-E4B-it-Q4_K_M.gguf', 4977171584, '85a896a047553e842f25297ee5b031d64ff30147d9c4af17b1e4b394cd1fab87'),
    ],
  },
  {
    id: 'qwen35-9b',
    name: 'Qwen3.5 9B',
    publisher: 'Qwen · unsloth',
    repo: 'unsloth/Qwen3.5-9B-GGUF',
    revision: '3885219b6810b007914f3a7950a8d1b469d598a5',
    file: 'Qwen3.5-9B-Q4_K_M.gguf',
    size: 5680522464,
    digest: '03b74727a860a56338e042c4420bb3f04b2fec5734175f4cb9fa853daf52b7e8',
    defaultQuant: 'Q4_K_M',
    quants: [
      singleQuant('Q4_K_M', 'Q4_K_M', 'Qwen3.5-9B-Q4_K_M.gguf', 5680522464, '03b74727a860a56338e042c4420bb3f04b2fec5734175f4cb9fa853daf52b7e8'),
    ],
  },
  {
    id: 'gemma4-12b',
    name: 'Gemma 4 12B',
    publisher: 'Google · bartowski',
    repo: 'bartowski/gemma-4-12B-it-GGUF',
    revision: '2ae7d41be21ca62de00a2d320ee9cec50daa3aa6',
    file: 'gemma-4-12B-it-Q4_K_M.gguf',
    size: 7662533088,
    digest: '3962624dcd25b947d889dc9ae1bf275b61db6cd4dbe694057f34fffef1671509',
    defaultQuant: 'Q4_K_M',
    quants: [
      singleQuant('Q4_K_M', 'Q4_K_M', 'gemma-4-12B-it-Q4_K_M.gguf', 7662533088, '3962624dcd25b947d889dc9ae1bf275b61db6cd4dbe694057f34fffef1671509'),
    ],
  },
  {
    id: 'ministral-14b',
    name: 'Ministral 3 14B',
    publisher: 'Mistral · bartowski',
    repo: 'bartowski/mistralai_Ministral-3-14B-Instruct-2512-GGUF',
    revision: '9289ba93995b2a15fd72b1a9fe4f85697199ed1f',
    file: 'mistralai_Ministral-3-14B-Instruct-2512-Q4_K_M.gguf',
    size: 8239068576,
    digest: 'a95aea79c3043039306f9c3957aa091baf24d428507eb7596c59ddc54ff75b80',
    defaultQuant: 'Q4_K_M',
    quants: [
      singleQuant('Q4_K_M', 'Q4_K_M', 'mistralai_Ministral-3-14B-Instruct-2512-Q4_K_M.gguf', 8239068576, 'a95aea79c3043039306f9c3957aa091baf24d428507eb7596c59ddc54ff75b80'),
    ],
  },
  {
    id: 'qwen3-coder-30b',
    name: 'Qwen3-Coder 30B-A3B',
    publisher: 'Qwen · unsloth',
    repo: 'unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF',
    revision: 'b17cb02dd882d5b6ab62fc777ad2995f19668350',
    file: 'Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf',
    size: 18556689568,
    digest: 'fadc3e5f8d42bf7e894a785b05082e47daee4df26680389817e2093056f088ad',
    defaultQuant: 'Q4_K_M',
    quants: [
      singleQuant('Q4_K_M', 'Q4_K_M', 'Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf', 18556689568, 'fadc3e5f8d42bf7e894a785b05082e47daee4df26680389817e2093056f088ad'),
    ],
  },
  {
    id: 'inkling-2-mini',
    name: 'Inkling 2 Mini',
    publisher: 'Unsloth',
    repo: 'unsloth/Inkling-2-Mini-GGUF',
    revision: '8078d149286eec7193795413b9e0643da6d11fa1',
    file: 'Inkling-2-Mini-UD-Q4_K_M.gguf',
    size: 16610544608,
    digest: '78fcedcf93c5d1bfe83e225513b71392bb52259be0eaa5f8899c856a2e5834ae',
    defaultQuant: 'UD-Q4_K_M',
    quants: [
      singleQuant('UD-IQ1_S', 'IQ1_S', 'Inkling-2-Mini-UD-IQ1_S.gguf', 7764293056, '17a7ff34acb0e1fe878309962458e0633172c7f93ffe3b1c4f5f6b317dc317db'),
      singleQuant('UD-IQ2_XXS', 'IQ2_XXS', 'Inkling-2-Mini-UD-IQ2_XXS.gguf', 8486237632, '2f953a44281cf861b19ccfdb2ce65f7648e1e92bda4af3729893604fd907c544'),
      singleQuant('UD-Q2_K_XL', 'Q2_K_XL', 'Inkling-2-Mini-UD-Q2_K_XL.gguf', 9138716608, 'b42841608ea380ddde5a3f1125081357128a3c71b80d006246de4e31292fc6c1'),
      singleQuant('UD-IQ3_XXS', 'IQ3_XXS', 'Inkling-2-Mini-UD-IQ3_XXS.gguf', 11663310784, 'fd9ccedae17c1bb89744612fbb46730b5275f2a342133d0419776bd1ae311657'),
      singleQuant('UD-Q3_K_XL', 'Q3_K_XL', 'Inkling-2-Mini-UD-Q3_K_XL.gguf', 13631779296, 'e2d03e8c92ac21cff0e3309b95f40dfd27d1825184f0d2bc09db249797273639'),
      singleQuant('UD-IQ4_XS', 'IQ4_XS', 'Inkling-2-Mini-UD-IQ4_XS.gguf', 15733756512, '374970bf6f151fc50da49419751c3e77b82e373a3b9445ded617bd386cd12163'),
      singleQuant('UD-Q4_K_M', 'Q4_K_M', 'Inkling-2-Mini-UD-Q4_K_M.gguf', 16610544608, '78fcedcf93c5d1bfe83e225513b71392bb52259be0eaa5f8899c856a2e5834ae'),
      singleQuant('UD-Q8_K_XL', 'Q8_K_XL', 'Inkling-2-Mini-UD-Q8_K_XL.gguf', 22867452896, '2da51788d43a17e1f033bec420fa83ba9cb87ac1f0130dc9135a4d2ed2678b68'),
    ],
  },
  {
    id: 'muse-glimmer-30b',
    name: 'Muse Glimmer 1.5 30B',
    publisher: 'AtomicChat',
    repo: 'AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF',
    revision: 'e7a89419e5ef0e888720dd2eca9c7e76fdbfb9a2',
    tag: 'Uncensored',
    file: 'Muse-Glimmer-1.5-30B-Uncensored-Q4_K_M.gguf',
    size: 16935316192,
    digest: '8550cacbb313e343263de526873a3b2300da712b92e7600be4e3b1301c7381a3',
    defaultQuant: 'Q4_K_M',
    quants: [
      singleQuant('AD-IQ2_V2', 'IQ2_V2', 'Muse-Glimmer-1.5-30B-Uncensored-AD-IQ2_V2.gguf', 7205246144, 'bce1fdcf253b047d99479e6faf8b8d237fc6f003f8414916206ac711e981799b'),
      singleQuant('IQ2_XXS', 'IQ2_XXS', 'Muse-Glimmer-1.5-30B-Uncensored-IQ2_XXS.gguf', 7955190976, 'e276c981177ad76c800ffddeb91430a5aee8c89acc20f1d4f6dbbc203316d9d6'),
      singleQuant('IQ3_XXS', 'IQ3_XXS', 'Muse-Glimmer-1.5-30B-Uncensored-IQ3_XXS.gguf', 11142406592, 'ea4ebcef8c4090f1680733495f98aff51dd2eb3728f2d6b9b34c7a1b1d3e81d9'),
      singleQuant('Q3_K_M', 'Q3_K_M', 'Muse-Glimmer-1.5-30B-Uncensored-Q3_K_M.gguf', 13680542176, 'f0683380ee9dc1b22fcf3d70b9a684ca9561c5fb3e3440a64996e3e09ac20ef3'),
      singleQuant('IQ4_XS', 'IQ4_XS', 'Muse-Glimmer-1.5-30B-Uncensored-IQ4_XS.gguf', 15218454464, 'be1dfc821e7e89b16e372dff19dd22302385d3dde77ecf9c0e4290695734f9c7'),
      singleQuant('Q4_K_M', 'Q4_K_M', 'Muse-Glimmer-1.5-30B-Uncensored-Q4_K_M.gguf', 16935316192, '8550cacbb313e343263de526873a3b2300da712b92e7600be4e3b1301c7381a3'),
      singleQuant('Q6_K', 'Q6_K', 'Muse-Glimmer-1.5-30B-Uncensored-Q6_K.gguf', 22867239904, '090ef24490baf0a13ce916e9e9f0144fe0bd451981b9f0e3cb3a27e76b498ef4'),
      singleQuant('Q8_0', 'Q8_0', 'Muse-Glimmer-1.5-30B-Uncensored-Q8_0.gguf', 29612982752, '804a11de4dda3d941ff43a3e3fb279288d0d5cf27a92a1e0624ec807b3dd20d7'),
    ],
  },
  {
    id: 'qwen4-35b-a3b',
    name: 'Qwen4 35B A3B',
    publisher: 'Qwen · Unsloth',
    repo: 'unsloth/Qwen4-35B-A3B-GGUF',
    revision: '3260a77d6f04ad2a5b227b1915b6a1d148140fad',
    tag: 'MoE · 3B active',
    file: 'Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf',
    size: 35184587040,
    digest: 'd37d19099ff3c2eebc58c0bea9e0919fb4a1a4697d61e6081660762489b5f433',
    defaultQuant: 'UD-Q4_K_M',
    quants: [
      {
        id: 'UD-IQ1_S',
        label: 'IQ1_S',
        size: 21272334624,
        parts: [
          { file: 'UD-IQ1_S/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf', size: 9752076384, digest: '4356054864a5999aabbf931e13198f0c05bc3e9a65f95ab625caa412a2ce25ee' },
          { file: 'UD-IQ1_S/Qwen4-35B-A3B-UD-IQ1_S-00002-of-00002.gguf', size: 11520258240, digest: '419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4' },
        ],
      },
      {
        id: 'UD-IQ2_XXS',
        label: 'IQ2_XXS',
        size: 23396782368,
        parts: [
          { file: 'UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf', size: 11876524128, digest: 'a3279790ac5ed52479275f9d7877f473f98261620541184d51a46d4414e2cc3b' },
          { file: 'UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf', size: 11520258240, digest: '419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4' },
        ],
      },
      {
        id: 'UD-Q2_K_XL',
        label: 'Q2_K_XL',
        size: 27681796384,
        parts: [
          { file: 'UD-Q2_K_XL/Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf', size: 16161538144, digest: 'f24fad17c2c44302e95b501338790ab60b71da283e91460c4222a420cf01d406' },
          { file: 'UD-Q2_K_XL/Qwen4-35B-A3B-UD-Q2_K_XL-00002-of-00002.gguf', size: 11520258240, digest: '419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4' },
        ],
      },
      {
        id: 'UD-Q3_K_XL',
        label: 'Q3_K_XL',
        size: 30881001760,
        parts: [
          { file: 'UD-Q3_K_XL/Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf', size: 19360743520, digest: '8f74f0d5a9dda914c5dc2046249002d529cdbb84155559514921779d68b61810' },
          { file: 'UD-Q3_K_XL/Qwen4-35B-A3B-UD-Q3_K_XL-00002-of-00002.gguf', size: 11520258240, digest: '419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4' },
        ],
      },
      {
        id: 'UD-IQ4_XS',
        label: 'IQ4_XS',
        size: 32036540704,
        parts: [
          { file: 'UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf', size: 20516282464, digest: '9ac1d6d207656af457571f7acd06896f0af1a71c40cd14ea1c99d2c1d2bd1832' },
          { file: 'UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf', size: 11520258240, digest: '419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4' },
        ],
      },
      {
        id: 'UD-Q4_K_M',
        label: 'Q4_K_M',
        size: 35184587040,
        parts: [
          { file: 'UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf', size: 23664328800, digest: 'd37d19099ff3c2eebc58c0bea9e0919fb4a1a4697d61e6081660762489b5f433' },
          { file: 'UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf', size: 11520258240, digest: '419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4' },
        ],
      },
      {
        id: 'UD-Q6_K',
        label: 'Q6_K',
        size: 50947469600,
        parts: [
          { file: 'UD-Q6_K/Qwen4-35B-A3B-UD-Q6_K-00001-of-00002.gguf', size: 29186981984, digest: '7a514ffeccea084e8e3713aac9b63f0df1d14c39b2aa806b845ae2645d4d550a' },
          { file: 'UD-Q6_K/Qwen4-35B-A3B-UD-Q6_K-00002-of-00002.gguf', size: 21760487616, digest: '537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e' },
        ],
      },
      {
        id: 'Q8_0',
        label: 'Q8_0',
        size: 59993231392,
        parts: [
          { file: 'Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf', size: 38232743776, digest: '6c05843b3969dfe5cddd363859390cbd3c945442feee71928c03a15ac539ba04' },
          { file: 'Q8_0/Qwen4-35B-A3B-Q8_0-00002-of-00002.gguf', size: 21760487616, digest: '537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e' },
        ],
      },
    ],
  },
]

export function resolveQuant(model: CatalogModel, quantId?: string): ModelQuant {
  return (
    (quantId ? model.quants.find((q) => q.id === quantId) : undefined) ||
    model.quants.find((q) => q.id === model.defaultQuant) ||
    model.quants[0]
  )
}

export function quantFit(bytes: number, ramMb: number, vramMb: number): QuantFit {
  const sizeMb = bytes / 1048576
  if (vramMb > 0 && sizeMb <= vramMb * 0.8) return 'gpu'
  if (vramMb > 0 && sizeMb <= vramMb * 0.95) return 'tight'
  if (ramMb > 0 && sizeMb <= ramMb * 0.72) return 'ram'
  return 'heavy'
}

export function recommendQuant(model: CatalogModel, ramMb: number, vramMb: number): string {
  const defaultQ = resolveQuant(model, model.defaultQuant)
  const defaultFit = quantFit(defaultQ.size, ramMb, vramMb)
  if (defaultFit === 'gpu') return defaultQ.id
  const sortedAsc = [...model.quants].sort((a, b) => a.size - b.size)
  const fittingGpu = sortedAsc.filter((q) => quantFit(q.size, ramMb, vramMb) === 'gpu')
  if (fittingGpu.length > 0) return fittingGpu[fittingGpu.length - 1].id
  if (defaultFit === 'tight' || defaultFit === 'ram') return defaultQ.id
  const fittingRam = sortedAsc.filter((q) => {
    const f = quantFit(q.size, ramMb, vramMb)
    return f === 'tight' || f === 'ram'
  })
  if (fittingRam.length > 0) return fittingRam[fittingRam.length - 1].id
  return sortedAsc[0].id
}

export function findCatalogEntryByPath(
  dir: string,
  filePath: string,
): { model: CatalogModel; quant: ModelQuant } | undefined {
  for (const model of catalog) {
    for (const quant of model.quants) {
      if (join(dir, basename(quant.parts[0].file)) === filePath) {
        return { model, quant }
      }
    }
  }
  return undefined
}

export const CONTEXT_PRESETS = [4096, 8192, 16384, 32768, 65536, 131072] as const
export const MIN_CONTEXT = 2048
export const MAX_CONTEXT = 262144

export type OptimizationMode = 'performance' | 'balanced' | 'low-memory' | 'battery-saver'
export type FlashAttnMode = 'auto' | 'on' | 'off'

export type OptimizationPreset = {
  id: OptimizationMode
  label: string
  description: string
  batchSize: number
  ubatchSize: number
  flashAttn: FlashAttnMode
  maxAutoContext: number
  cpuContextCap: number
  ramHeadroomRatio: number
  minRamHeadroomMb: number
  vramHeadroomMb: number
  maxThreadsRatio: number
  maxThreadsCap?: number
  preferQuantizedKv: boolean
  defaultKv?: KvType
  gpuOffloadBias: number // fraction of free VRAM budget usable before spilling layers to CPU
}

export const OPTIMIZATION_PRESETS: Record<OptimizationMode, OptimizationPreset> = {
  performance: {
    id: 'performance',
    label: 'Performance',
    description: 'Maximizes token speed with full GPU offload, larger batches, and tight OS headroom.',
    batchSize: 2048,
    ubatchSize: 512,
    flashAttn: 'on',
    maxAutoContext: 65536,
    cpuContextCap: 8192,
    ramHeadroomRatio: 0.12,
    minRamHeadroomMb: 1536,
    vramHeadroomMb: 512,
    maxThreadsRatio: 0.75,
    preferQuantizedKv: false,
    gpuOffloadBias: 0.94,
  },
  balanced: {
    id: 'balanced',
    label: 'Balanced',
    description: 'Reliable speed and memory headroom for everyday coding.',
    batchSize: 1024,
    ubatchSize: 256,
    flashAttn: 'auto',
    maxAutoContext: 32768,
    cpuContextCap: 8192,
    ramHeadroomRatio: 0.15,
    minRamHeadroomMb: 2048,
    vramHeadroomMb: 768,
    maxThreadsRatio: 0.65,
    preferQuantizedKv: false,
    gpuOffloadBias: 0.88,
  },
  'low-memory': {
    id: 'low-memory',
    label: 'Low Memory',
    description: 'Minimizes VRAM and RAM usage with quantized KV cache and smaller batch buffers.',
    batchSize: 512,
    ubatchSize: 128,
    flashAttn: 'on',
    maxAutoContext: 8192,
    cpuContextCap: 4096,
    ramHeadroomRatio: 0.22,
    minRamHeadroomMb: 3072,
    vramHeadroomMb: 1024,
    maxThreadsRatio: 0.5,
    preferQuantizedKv: true,
    defaultKv: 'q4_0',
    gpuOffloadBias: 0.8,
  },
  'battery-saver': {
    id: 'battery-saver',
    label: 'Battery Saver',
    description: 'Reduces power draw, heat, and fan noise with gentler thread and batch limits.',
    batchSize: 512,
    ubatchSize: 128,
    flashAttn: 'on',
    maxAutoContext: 8192,
    cpuContextCap: 4096,
    ramHeadroomRatio: 0.2,
    minRamHeadroomMb: 2560,
    vramHeadroomMb: 1024,
    maxThreadsRatio: 0.4,
    maxThreadsCap: 4,
    preferQuantizedKv: true,
    defaultKv: 'q8_0',
    gpuOffloadBias: 0.82,
  },
}

export const OPTIMIZATION_MODES = Object.values(OPTIMIZATION_PRESETS)

export function resolveOptimizationPreset(mode?: unknown): OptimizationPreset {
  if (typeof mode === 'string' && Object.prototype.hasOwnProperty.call(OPTIMIZATION_PRESETS, mode)) {
    return OPTIMIZATION_PRESETS[mode as OptimizationMode]
  }
  return OPTIMIZATION_PRESETS.balanced
}

export function resolveOptimalThreads(
  logicalCores: number,
  mode: OptimizationMode = 'balanced',
  explicitThreads?: number,
): number {
  if (typeof explicitThreads === 'number' && Number.isInteger(explicitThreads) && explicitThreads > 0) {
    return explicitThreads
  }
  const cores = Math.max(1, Math.floor(logicalCores || 4))
  const preset = resolveOptimizationPreset(mode)
  const scaled = Math.max(1, Math.round(cores * preset.maxThreadsRatio))
  const capped = preset.maxThreadsCap ? Math.min(scaled, preset.maxThreadsCap) : scaled
  return Math.max(1, Math.min(cores, capped))
}

export type EngineConfig = {
  serverPath?: string
  device?: string
  nGpuLayers?: number
  threads?: number
  cacheTypeK?: string
  cacheTypeV?: string
  reasoningBudget?: number
  extraArgs?: string
  optimizationMode?: OptimizationMode
  batchSize?: number
  ubatchSize?: number
  flashAttn?: FlashAttnMode
}

const VALID_KV_TYPES = ['f16', 'q8_0', 'q4_0', 'q5_1', 'q5_0', 'bf16'] as const
export type KvType = (typeof VALID_KV_TYPES)[number]
const QUANTIZED_KV_TYPES = new Set<KvType>(['q8_0', 'q4_0', 'q5_1', 'q5_0'])

export function isQuantizedKvType(kv?: string): boolean {
  return Boolean(kv && QUANTIZED_KV_TYPES.has(kv as KvType))
}

export function kvBytesPerElement(kv?: string): number {
  switch (kv) {
    case 'q8_0':
      return 34 / 32 // 1.0625 bytes/elem
    case 'q5_1':
      return 24 / 32 // 0.75 bytes/elem
    case 'q5_0':
      return 22 / 32 // 0.6875 bytes/elem
    case 'q4_0':
      return 18 / 32 // 0.5625 bytes/elem
    case 'f32':
      return 4
    case 'bf16':
    case 'f16':
    default:
      return 2
  }
}

export function resolveFlashAttnCompatibility(params: {
  backend: string
  cacheTypeK?: string
  cacheTypeV?: string
  requested?: FlashAttnMode
  arch?: string
}): { enabled: boolean; forcedForQuantizedKv: boolean; reason: string } {
  const cpu = params.backend === 'cpu'
  const quantKv = isQuantizedKvType(params.cacheTypeK) || isQuantizedKvType(params.cacheTypeV)
  const req = params.requested ?? 'auto'
  if (quantKv) {
    return {
      enabled: true,
      forcedForQuantizedKv: req === 'off',
      reason:
        req === 'off'
          ? 'Flash attention forced on because quantized KV cache requires it.'
          : 'Enabled for quantized KV cache.',
    }
  }
  if (req === 'on') {
    return { enabled: true, forcedForQuantizedKv: false, reason: 'Enabled by preset/user.' }
  }
  if (req === 'off') {
    return { enabled: false, forcedForQuantizedKv: false, reason: 'Disabled by user.' }
  }
  if (cpu) {
    return {
      enabled: false,
      forcedForQuantizedKv: false,
      reason: 'Auto-disabled on CPU with unquantized f16 KV cache for broader compatibility.',
    }
  }
  return { enabled: true, forcedForQuantizedKv: false, reason: 'Enabled on GPU for lower memory and faster prefill.' }
}

const BLOCKED_VALUE_FLAGS = new Set([
  '--host',
  '--port',
  '--api-key',
  '--api-key-file',
  '--ssl-key-file',
  '--ssl-cert-file',
  '--cors-allow-origins',
  '--webui-config',
  '--webui-config-file',
  '--log-file',
  '--path',
  '--model',
  '-m',
  '--alias',
  '-a',
  '--mmproj',
  '--model-url',
  '--hf-repo',
  '--hf-file',
])

const BLOCKED_BOOL_FLAGS = new Set([
  '--webui',
  '--no-offline',
  '--webui-mcp-proxy',
])

function flagNameOf(token: string): string {
  const eq = token.indexOf('=')
  return (eq >= 0 ? token.slice(0, eq) : token).toLowerCase()
}

export function stripBlockedExtraArgs(args: string[]): { allowed: string[]; blocked: string[] } {
  const allowed: string[] = []
  const blocked: string[] = []
  for (let i = 0; i < args.length; i++) {
    const token = args[i]
    const flag = flagNameOf(token)
    const hasInlineValue = token.includes('=')
    if (BLOCKED_VALUE_FLAGS.has(flag)) {
      blocked.push(flag)
      if (!hasInlineValue && i + 1 < args.length && !args[i + 1].startsWith('-')) {
        i++
      }
      continue
    }
    if (BLOCKED_BOOL_FLAGS.has(flag)) {
      blocked.push(flag)
      continue
    }
    allowed.push(token)
  }
  return { allowed, blocked }
}

export function findBlockedExtraArgs(rawOrArgs?: string | string[]): string[] {
  const args = typeof rawOrArgs === 'string' ? parseExtraArgs(rawOrArgs) : (rawOrArgs ?? [])
  return stripBlockedExtraArgs(args).blocked
}

export function parseExtraArgs(raw?: string): string[] {
  if (!raw || !raw.trim()) return []
  const args: string[] = []
  const re = /"([^"]*)"|'([^']*)'|(\S+)/g
  let m: RegExpExecArray | null
  while ((m = re.exec(raw)) !== null) {
    const token = m[1] ?? m[2] ?? m[3]
    if (token) args.push(token)
  }
  return args
}

export function normalizeEngineConfig(raw?: EngineConfig): {
  serverPath?: string
  device?: string
  nGpuLayers?: number
  threads?: number
  cacheTypeK?: KvType
  cacheTypeV?: KvType
  reasoningBudget: number
  extraArgs: string[]
  blockedExtraArgs: string[]
  optimizationMode?: OptimizationMode
  batchSize?: number
  ubatchSize?: number
  flashAttn?: FlashAttnMode
  key: string
} {
  const serverPath = raw?.serverPath?.trim() || undefined
  const device = raw?.device?.trim() || undefined
  const nGpuLayers =
    typeof raw?.nGpuLayers === 'number' && Number.isInteger(raw.nGpuLayers) && raw.nGpuLayers >= 0
      ? raw.nGpuLayers
      : undefined
  const threads =
    typeof raw?.threads === 'number' && Number.isInteger(raw.threads) && raw.threads > 0
      ? raw.threads
      : undefined
  const cacheTypeK = VALID_KV_TYPES.find((type) => type === raw?.cacheTypeK)
  const cacheTypeV = VALID_KV_TYPES.find((type) => type === raw?.cacheTypeV)
  const reasoningBudget =
    typeof raw?.reasoningBudget === 'number' &&
    Number.isInteger(raw.reasoningBudget) &&
    raw.reasoningBudget >= -1
      ? raw.reasoningBudget
      : 4096
  const optimizationMode =
    raw?.optimizationMode &&
    Object.prototype.hasOwnProperty.call(OPTIMIZATION_PRESETS, raw.optimizationMode)
      ? raw.optimizationMode
      : undefined
  const batchSize =
    typeof raw?.batchSize === 'number' &&
    Number.isInteger(raw.batchSize) &&
    raw.batchSize >= 32 &&
    raw.batchSize <= 16384
      ? raw.batchSize
      : undefined
  const ubatchSize =
    typeof raw?.ubatchSize === 'number' &&
    Number.isInteger(raw.ubatchSize) &&
    raw.ubatchSize >= 16 &&
    raw.ubatchSize <= (batchSize ?? 16384)
      ? raw.ubatchSize
      : undefined
  const flashAttn: FlashAttnMode | undefined =
    raw?.flashAttn === 'auto' || raw?.flashAttn === 'on' || raw?.flashAttn === 'off'
      ? raw.flashAttn
      : undefined
  const { allowed: extraArgs, blocked: blockedExtraArgs } = stripBlockedExtraArgs(parseExtraArgs(raw?.extraArgs))
  const key = JSON.stringify({
    serverPath,
    device,
    nGpuLayers,
    threads,
    cacheTypeK,
    cacheTypeV,
    reasoningBudget,
    extraArgs,
    ...(optimizationMode ? { optimizationMode } : {}),
    ...(batchSize !== undefined ? { batchSize } : {}),
    ...(ubatchSize !== undefined ? { ubatchSize } : {}),
    ...(flashAttn ? { flashAttn } : {}),
  })
  return {
    serverPath,
    device,
    nGpuLayers,
    threads,
    cacheTypeK,
    cacheTypeV,
    reasoningBudget,
    extraArgs,
    blockedExtraArgs,
    optimizationMode,
    batchSize,
    ubatchSize,
    flashAttn,
    key,
  }
}

export type ThinkingLevel = 'off' | 'minimal' | 'low' | 'medium' | 'high' | 'xhigh' | 'max' | 'on'
export const THINKING_PRESETS: ReadonlyArray<{
  id: ThinkingLevel
  label: string
  short: string
  detail: string
  reasoning: 'on' | 'off' | 'auto'
  budget: number
  maxOutputTokens: number
}> = [
  { id: 'off', label: 'Off', short: 'Off', detail: 'No internal reasoning', reasoning: 'off', budget: 0, maxOutputTokens: 4096 },
  { id: 'on', label: 'On', short: 'On', detail: 'Model reasoning enabled', reasoning: 'auto', budget: 4096, maxOutputTokens: 8192 },
  { id: 'minimal', label: 'Minimal', short: 'Min', detail: 'Light reasoning', reasoning: 'auto', budget: 256, maxOutputTokens: 4096 },
  { id: 'low', label: 'Low', short: 'Low', detail: 'Brief reasoning', reasoning: 'auto', budget: 512, maxOutputTokens: 4096 },
  { id: 'medium', label: 'Medium', short: 'Med', detail: 'Balanced reasoning', reasoning: 'auto', budget: 1024, maxOutputTokens: 4096 },
  { id: 'high', label: 'High', short: 'High', detail: 'Deeper reasoning', reasoning: 'auto', budget: 4096, maxOutputTokens: 8192 },
  { id: 'xhigh', label: 'Extra High', short: 'XHigh', detail: 'Extended reasoning', reasoning: 'auto', budget: 8192, maxOutputTokens: 12288 },
  { id: 'max', label: 'Max', short: 'Max', detail: 'Highest reasoning', reasoning: 'on', budget: -1, maxOutputTokens: 16384 },
]

export function resolveThinking(level: unknown) {
  return THINKING_PRESETS.find((p) => p.id === level) || THINKING_PRESETS[4]
}

export function resolveContext(requested: unknown, recommended: number): number {
  if (requested === undefined || requested === null) return recommended
  if (
    typeof requested !== 'number' ||
    !Number.isInteger(requested) ||
    requested < MIN_CONTEXT ||
    requested > MAX_CONTEXT
  ) {
    throw Error('Context size must be an integer between 2048 and 262144 tokens.')
  }
  return requested
}

// Memory in MiB. Integrated GPUs share the system RAM budget.
export function recommend(ram: number, available: number, freeDedicated: number) {
  const fitsSpark = (freeDedicated >= 4608 && ram >= 8000) || (ram >= 12000 && available >= 6500)
  return {
    recommended: fitsSpark ? 'spark' : 'lfm',
    context: fitsSpark && freeDedicated >= 4608 ? 16384 : 8192,
  }
}

// Automatically quantize KV cache on constrained dedicated GPUs (<= 8 GiB free)
// at long contexts (>= 16K) to prevent VRAM exhaustion; leave spacious GPUs and
// small contexts on llama.cpp's default f16.
export function recommendedKvCache(freeDedicatedMb: number, contextSize: number): 'q8_0' | undefined {
  if (
    !Number.isFinite(freeDedicatedMb) ||
    !Number.isFinite(contextSize) ||
    freeDedicatedMb <= 0 ||
    freeDedicatedMb > 8192 ||
    contextSize < 16384
  ) {
    return undefined
  }
  return 'q8_0'
}

export type KvAttempt = {
  cacheTypeK?: KvType
  cacheTypeV?: KvType
  auto: boolean
}

// Builds an ordered KV-cache attempt plan that preserves the user's chosen context size.
// Explicit KV settings or extra CLI flags are always respected verbatim (no silent downgrade).
// In Auto mode on GPU:
//   - Constrained GPUs (<= 8 GiB free) at >= 16K: q8_0 -> q4_0 -> f16
//   - Spacious GPUs (> 8 GiB free) at >= 64K:    f16 -> q8_0 -> q4_0
//   - Small contexts (< 16K) or CPU:             default f16 only
export type MemoryRisk = 'comfortable' | 'tight' | 'high' | 'oom'
export type OffloadStrategy = 'full-gpu' | 'moe-hybrid' | 'partial-gpu' | 'cpu-only'

export type MemoryEstimateInput = {
  modelSizeBytes: number
  contextSize: number
  cacheTypeK?: KvType
  cacheTypeV?: KvType
  batchSize?: number
  ubatchSize?: number
  flashAttn?: boolean
  mmprojSizeBytes?: number
  nGpuLayers?: number // 0 = CPU only, >= totalLayers or undefined = full GPU offload
  cpuMoeLayers?: number // Number of MoE layers whose routed experts stay in CPU RAM (--n-cpu-moe)
  arch?: Partial<GGUFArchitectureInfo>
  hardware: {
    totalRamMb: number
    availableRamMb: number
    totalVramMb?: number
    freeVramMb?: number
    isUnifiedMemory?: boolean
  }
  optimizationMode?: OptimizationMode
}

export type MemoryEstimate = {
  weightsMb: number
  mmprojMb: number
  kvCacheMb: number
  computeBufferMb: number
  gpuWeightsMb: number
  cpuWeightsMb: number
  gpuRequiredMb: number
  cpuRequiredMb: number
  totalRequiredMb: number
  vramHeadroomMb: number
  ramHeadroomMb: number
  usableVramMb: number
  usableRamMb: number
  effectiveLayers: number
  totalLayers: number
  recommendedGpuLayers: number
  isMoe: boolean
  estimatedAttentionMb: number
  estimatedExpertMb: number
  recommendedCpuMoeLayers: number
  strategy: OffloadStrategy
  explanation: string
  fitsGpu: boolean
  fitsRam: boolean
  risk: MemoryRisk
  usedExactMetadata: boolean
  warnings: string[]
}

export type WeightSplit = {
  isMoe: boolean
  estimatedAttentionMb: number
  estimatedExpertMb: number
  expertRatio: number
}

export function estimateWeightSplit(
  weightsMb: number,
  arch?: Partial<GGUFArchitectureInfo>,
): WeightSplit {
  const safeWeights = Math.max(0, weightsMb)
  const expertCount = arch?.expertCount ?? 0
  const isMoe = Boolean(arch?.isMoe || expertCount > 1)
  if (!isMoe || safeWeights <= 0) {
    return {
      isMoe: false,
      estimatedAttentionMb: Math.round(safeWeights * 10) / 10,
      estimatedExpertMb: 0,
      expertRatio: 0,
    }
  }

  let expertRatio: number
  const emb = arch?.embeddingLength
  const expertFfn = arch?.expertFeedForwardLength ?? arch?.feedForwardLength
  if (emb && emb > 0 && expertFfn && expertFfn > 0 && expertCount > 1) {
    const nHead = arch?.attentionHeadCount ?? 32
    const nHeadKv = arch?.attentionHeadCountKv ?? nHead
    const defaultHeadDim = Math.max(16, Math.round(emb / nHead))
    const keyDim = arch?.keyLength ?? defaultHeadDim
    const valDim = arch?.valueLength ?? keyDim
    const totalBlocks = Math.max(1, arch?.blockCount ?? 32)
    const leadingDense = Math.min(totalBlocks - 1, Math.max(0, arch?.leadingDenseBlockCount ?? 0))
    const moeBlocks = Math.max(1, totalBlocks - leadingDense)

    const attnParamsPerLayer =
      emb * (nHead * keyDim + nHeadKv * keyDim + nHeadKv * valDim + nHead * keyDim) +
      2 * emb +
      emb * expertCount
    const sharedCount = arch?.expertSharedCount ?? 0
    const sharedFfn = arch?.expertSharedFeedForwardLength ?? expertFfn
    const sharedParamsPerLayer = sharedCount > 0 ? sharedCount * 3 * emb * sharedFfn : 0
    const denseFfnParamsPerLayer =
      leadingDense > 0 && arch?.feedForwardLength ? 3 * emb * arch.feedForwardLength : 0
    const routedParamsPerLayer = expertCount * 3 * emb * expertFfn

    // Account for embeddings + output projection roughly comparable to ~4 attention blocks.
    const embedAndHeadParams = emb * Math.max(32000, emb * 16) * 2
    const totalAttentionParams =
      totalBlocks * (attnParamsPerLayer + sharedParamsPerLayer) +
      leadingDense * denseFfnParamsPerLayer +
      embedAndHeadParams
    const totalRoutedParams = moeBlocks * routedParamsPerLayer
    const rawRatio = totalRoutedParams / Math.max(1, totalAttentionParams + totalRoutedParams)
    expertRatio = Math.max(0.65, Math.min(0.94, rawRatio))
  } else {
    // Empirical fallback from open-weight MoE families when expert_feed_forward_length is absent:
    // 8x7B (~8 experts) ~ 78% routed FFN; 30B-A3B / 128-expert ~ 84%; 256+ expert ~ 88%.
    if (expertCount >= 128) expertRatio = 0.85
    else if (expertCount >= 64) expertRatio = 0.83
    else if (expertCount >= 16) expertRatio = 0.8
    else expertRatio = 0.76
  }

  const estimatedExpertMb = Math.round(safeWeights * expertRatio * 10) / 10
  const estimatedAttentionMb = Math.round((safeWeights - estimatedExpertMb) * 10) / 10
  return {
    isMoe: true,
    estimatedAttentionMb,
    estimatedExpertMb,
    expertRatio: Math.round(expertRatio * 1000) / 1000,
  }
}

function estimateFallbackLayersAndKv(weightsMb: number, contextSize: number, kBytes: number, vBytes: number) {
  // Parameter-size heuristic when GGUF header metadata is unavailable (~0.62 MiB/M-params at ~Q4_K_M).
  const approxBillions = Math.max(0.5, weightsMb / 620)
  const totalLayers =
    approxBillions <= 2.5
      ? 24
      : approxBillions <= 5.5
        ? 32
        : approxBillions <= 10
          ? 36
          : approxBillions <= 16
            ? 40
            : approxBillions <= 36
              ? 48
              : 64
  // Approximate hidden dim & GQA KV width per layer (most modern 1.7B-35B coding models use GQA 4-8 KV heads * 128 dim).
  const kvWidth = approxBillions <= 2.5 ? 512 : approxBillions <= 10 ? 1024 : 1024
  const kvCacheMb = (contextSize * totalLayers * kvWidth * (kBytes + vBytes)) / 1048576
  const embeddingLength = Math.round(Math.min(8192, Math.max(1536, 1536 + approxBillions * 180)))
  return { totalLayers, kvCacheMb, embeddingLength }
}

export function estimateLoadMemory(input: MemoryEstimateInput): MemoryEstimate {
  const preset = resolveOptimizationPreset(input.optimizationMode)
  const weightsMb = Math.max(0, Math.round((input.modelSizeBytes / 1048576) * 10) / 10)
  const mmprojMb = input.mmprojSizeBytes && input.mmprojSizeBytes > 0
    ? Math.round((input.mmprojSizeBytes / 1048576 + 192) * 10) / 10
    : 0
  const contextSize = Math.max(512, Math.floor(input.contextSize || 4096))
  const batchSize = Math.max(32, Math.floor(input.batchSize ?? preset.batchSize))
  const ubatchSize = Math.max(16, Math.min(batchSize, Math.floor(input.ubatchSize ?? preset.ubatchSize)))
  const flashAttn = input.flashAttn ?? (preset.flashAttn !== 'off')
  const kBytes = kvBytesPerElement(input.cacheTypeK)
  const vBytes = kvBytesPerElement(input.cacheTypeV)

  const arch = input.arch
  const hasExactKv = Boolean(
    arch?.blockCount &&
      arch.blockCount > 0 &&
      (arch.attentionHeadCountKv || arch.attentionHeadCount) &&
      (arch.keyLength || arch.valueLength || (arch.embeddingLength && arch.attentionHeadCount)),
  )

  let totalLayers: number
  let kvCacheMb: number
  let embeddingLength: number
  if (hasExactKv && arch?.blockCount) {
    totalLayers = arch.blockCount
    embeddingLength = arch.embeddingLength ?? 4096
    const nHead = arch.attentionHeadCount ?? 32
    const nHeadKv = arch.attentionHeadCountKv ?? nHead
    const defaultHeadDim = arch.embeddingLength ? Math.max(16, Math.round(arch.embeddingLength / nHead)) : 128
    const keyDim = arch.keyLength ?? defaultHeadDim
    const valDim = arch.valueLength ?? keyDim
    kvCacheMb = (contextSize * totalLayers * nHeadKv * (keyDim * kBytes + valDim * vBytes)) / 1048576
  } else {
    const fallback = estimateFallbackLayersAndKv(weightsMb, contextSize, kBytes, vBytes)
    totalLayers = arch?.blockCount && arch.blockCount > 0 ? arch.blockCount : fallback.totalLayers
    kvCacheMb = fallback.kvCacheMb
    embeddingLength = arch?.embeddingLength ?? fallback.embeddingLength
  }
  kvCacheMb = Math.max(1, Math.round(kvCacheMb * 10) / 10)

  // Compute buffer scales with batch/ubatch and model width; flash attention removes quadratic scratch memory.
  const baseCompute = (ubatchSize * embeddingLength * 4 * 4) / 1048576 + (batchSize * embeddingLength * 2) / 1048576
  const attnScratch = flashAttn
    ? (ubatchSize * 128) / 1024
    : (ubatchSize * Math.min(contextSize, 32768) * 2) / 1048576 * 12
  const computeBufferMb = Math.max(64, Math.round((baseCompute + attnScratch + 128) * 10) / 10)

  // OS & desktop headroom reservations keep the system responsive under load.
  const totalRamMb = Math.max(0, input.hardware.totalRamMb)
  const availableRamMb = Math.max(0, input.hardware.availableRamMb)
  const totalVramMb = Math.max(0, input.hardware.totalVramMb ?? 0)
  const freeVramMb = Math.max(0, input.hardware.freeVramMb ?? totalVramMb)
  const isDedicatedGpu = !input.hardware.isUnifiedMemory && totalVramMb > 0

  const ramHeadroomMb = totalRamMb > 0
    ? Math.round(Math.min(totalRamMb * 0.4, Math.max(preset.minRamHeadroomMb, totalRamMb * preset.ramHeadroomRatio)))
    : 0
  const vramHeadroomMb = isDedicatedGpu
    ? Math.round(Math.min(Math.max(256, totalVramMb * 0.25), preset.vramHeadroomMb))
    : 0

  const usableRamMb = Math.max(0, Math.min(availableRamMb, totalRamMb - ramHeadroomMb))
  const usableVramMb = isDedicatedGpu ? Math.max(0, freeVramMb - vramHeadroomMb) : 0

  const requestedLayers = input.nGpuLayers === undefined ? totalLayers : Math.max(0, input.nGpuLayers)
  const effectiveLayers = Math.min(totalLayers, requestedLayers)
  const gpuRatio = totalLayers > 0 ? effectiveLayers / totalLayers : 0
  const weightSplit = estimateWeightSplit(weightsMb, arch)
  const { isMoe, estimatedAttentionMb, estimatedExpertMb } = weightSplit

  const explicitCpuMoe =
    isMoe && isDedicatedGpu && effectiveLayers > 0 && input.cpuMoeLayers !== undefined
      ? Math.max(0, Math.min(effectiveLayers, Math.floor(input.cpuMoeLayers)))
      : 0

  let gpuWeightsMb: number
  let cpuWeightsMb: number
  if (!isDedicatedGpu || effectiveLayers === 0) {
    gpuWeightsMb = 0
    cpuWeightsMb = weightsMb
  } else if (explicitCpuMoe > 0) {
    // --n-cpu-moe keeps attention, norms, embeddings, routers, and shared FFN on GPU
    // while spilling `explicitCpuMoe` layers of routed experts to CPU RAM.
    const expertPerLayer = totalLayers > 0 ? estimatedExpertMb / totalLayers : 0
    const cpuExpertMb = expertPerLayer * explicitCpuMoe
    const scaledAttn = estimatedAttentionMb * gpuRatio
    const scaledExpertGpu = Math.max(0, estimatedExpertMb * gpuRatio - cpuExpertMb)
    gpuWeightsMb = Math.round((scaledAttn + scaledExpertGpu) * 10) / 10
    cpuWeightsMb = Math.round((weightsMb - gpuWeightsMb) * 10) / 10
  } else {
    gpuWeightsMb = Math.round(weightsMb * gpuRatio * 10) / 10
    cpuWeightsMb = Math.round((weightsMb - gpuWeightsMb) * 10) / 10
  }
  const gpuKvMb = isDedicatedGpu && effectiveLayers > 0 ? kvCacheMb * gpuRatio : 0
  const cpuKvMb = kvCacheMb - gpuKvMb
  const gpuMmprojMb = isDedicatedGpu && effectiveLayers > 0 ? mmprojMb : 0
  const cpuMmprojMb = mmprojMb - gpuMmprojMb

  const gpuRequiredMb =
    isDedicatedGpu && effectiveLayers > 0
      ? Math.round((gpuWeightsMb + gpuKvMb + gpuMmprojMb + computeBufferMb) * 10) / 10
      : 0
  const cpuRequiredMb = Math.round((cpuWeightsMb + cpuKvMb + cpuMmprojMb + (gpuRequiredMb === 0 ? computeBufferMb : 192)) * 10) / 10
  const totalRequiredMb = Math.round((weightsMb + mmprojMb + kvCacheMb + computeBufferMb) * 10) / 10

  // Compute safe partial GPU layer recommendation (-ngl) for dense models or non-MoE fallback.
  let recommendedGpuLayers = 0
  if (isDedicatedGpu && totalLayers > 0) {
    const budget = usableVramMb * preset.gpuOffloadBias
    const fixedGpuOverhead = computeBufferMb + mmprojMb
    const perLayerMb = (weightsMb + kvCacheMb) / totalLayers
    if (budget > fixedGpuOverhead && perLayerMb > 0) {
      recommendedGpuLayers = Math.max(
        0,
        Math.min(totalLayers, Math.floor((budget - fixedGpuOverhead) / perLayerMb)),
      )
    }
  }

  // Full GPU requirement (used to check whether hybrid MoE spill is needed).
  const fullGpuRequiredMb = isDedicatedGpu
    ? Math.round((weightsMb + kvCacheMb + mmprojMb + computeBufferMb) * 10) / 10
    : 0
  const fullFitsVram = !isDedicatedGpu || fullGpuRequiredMb <= usableVramMb

  // Solve minimum --n-cpu-moe layers needed to keep attention + KV + compute in GPU VRAM.
  let recommendedCpuMoeLayers = 0
  let moeHybridViable = false
  let moeHybridGpuMb = 0
  let moeHybridCpuMb = 0
  if (isMoe && isDedicatedGpu && !fullFitsVram && totalLayers > 0) {
    const fixedKeepOnGpu = estimatedAttentionMb + kvCacheMb + mmprojMb + computeBufferMb
    const targetBudget = usableVramMb * preset.gpuOffloadBias
    const fallbackBudget = usableVramMb
    const expertPerLayer = estimatedExpertMb / totalLayers
    const pickLayers = (budget: number): number | undefined => {
      if (fixedKeepOnGpu > budget) return undefined
      const maxGpuExpertMb = Math.max(0, budget - fixedKeepOnGpu)
      const maxGpuExpertLayers = expertPerLayer > 0 ? Math.floor(maxGpuExpertMb / expertPerLayer) : totalLayers
      return Math.max(1, Math.min(totalLayers, totalLayers - maxGpuExpertLayers))
    }
    const chosen = pickLayers(targetBudget) ?? pickLayers(fallbackBudget)
    if (chosen !== undefined) {
      const cpuExpertMb = expertPerLayer * chosen
      const gpuExpertMb = Math.max(0, estimatedExpertMb - cpuExpertMb)
      moeHybridGpuMb = Math.round((estimatedAttentionMb + gpuExpertMb + kvCacheMb + mmprojMb + computeBufferMb) * 10) / 10
      moeHybridCpuMb = Math.round((cpuExpertMb + 192) * 10) / 10
      if (moeHybridGpuMb <= usableVramMb && moeHybridCpuMb <= usableRamMb) {
        recommendedCpuMoeLayers = chosen
        moeHybridViable = true
      } else if (moeHybridGpuMb <= freeVramMb && moeHybridCpuMb <= availableRamMb) {
        recommendedCpuMoeLayers = chosen
        moeHybridViable = true
      }
    }
  }

  const fitsGpu = !isDedicatedGpu || effectiveLayers === 0 || gpuRequiredMb <= usableVramMb
  const fitsRam = cpuRequiredMb <= usableRamMb

  let strategy: OffloadStrategy
  if (!isDedicatedGpu || effectiveLayers === 0) {
    strategy = 'cpu-only'
  } else if (explicitCpuMoe > 0) {
    strategy = 'moe-hybrid'
  } else if (fullFitsVram && effectiveLayers >= totalLayers) {
    strategy = 'full-gpu'
  } else if (isMoe && moeHybridViable) {
    strategy = 'moe-hybrid'
  } else if (recommendedGpuLayers > 0 && effectiveLayers > 0) {
    strategy = 'partial-gpu'
  } else {
    strategy = 'cpu-only'
  }

  const warnings: string[] = []
  let risk: MemoryRisk = 'comfortable'
  let explanation = ''

  if (strategy === 'moe-hybrid' && explicitCpuMoe === 0 && moeHybridViable) {
    // Do NOT alarm users with a scary false OOM when an MoE model fits cleanly via --n-cpu-moe!
    const gpuUtil = usableVramMb > 0 ? moeHybridGpuMb / usableVramMb : 0
    const ramUtil = usableRamMb > 0 ? moeHybridCpuMb / usableRamMb : 0
    const withinHeadroom = moeHybridGpuMb <= usableVramMb && moeHybridCpuMb <= usableRamMb
    if (!withinHeadroom) {
      risk = 'high'
    } else if (Math.max(gpuUtil, ramUtil) >= 0.85) {
      risk = 'tight'
    } else {
      risk = 'comfortable'
    }
    const expertsNote = arch?.expertCount ? ` (${arch.expertCount} experts${arch.expertUsedCount ? `, ${arch.expertUsedCount} active` : ''})` : ''
    explanation = `MoE hybrid fits via --n-cpu-moe ${recommendedCpuMoeLayers}: keeps ~${Math.round(estimatedAttentionMb)} MiB attention/routers + KV cache on GPU (~${Math.round(moeHybridGpuMb)} MiB VRAM) and spills ${recommendedCpuMoeLayers}/${totalLayers} expert layers (~${Math.round(moeHybridCpuMb)} MiB RAM) to system memory${expertsNote}.`
    warnings.push(
      `MoE architecture detected${expertsNote}. Recommended: hybrid offload (--n-cpu-moe ${recommendedCpuMoeLayers}) or partial GPU offload (${recommendedGpuLayers}/${totalLayers} layers) if your runtime lacks --n-cpu-moe.`,
    )
  } else if (isDedicatedGpu && effectiveLayers > 0 && gpuRequiredMb > freeVramMb) {
    risk = 'oom'
    warnings.push(
      `Estimated GPU memory (${Math.round(gpuRequiredMb)} MiB) exceeds free VRAM (${Math.round(freeVramMb)} MiB).`,
    )
    explanation = `Full offload needs ~${Math.round(gpuRequiredMb)} MiB VRAM, exceeding ${Math.round(freeVramMb)} MiB free.`
  } else if (cpuRequiredMb > availableRamMb) {
    risk = 'oom'
    warnings.push(
      `Estimated RAM usage (${Math.round(cpuRequiredMb)} MiB) exceeds available system RAM (${Math.round(availableRamMb)} MiB).`,
    )
    explanation = `Estimated RAM usage (~${Math.round(cpuRequiredMb)} MiB) exceeds ${Math.round(availableRamMb)} MiB available.`
  } else if (!fitsGpu || !fitsRam) {
    risk = 'high'
    if (!fitsGpu) {
      warnings.push(
        `Model leaves less than ${vramHeadroomMb} MiB VRAM headroom (${Math.round(gpuRequiredMb)} MiB needed vs ${Math.round(usableVramMb)} MiB usable).`,
      )
    }
    if (!fitsRam) {
      warnings.push(
        `Model leaves less than ${ramHeadroomMb} MiB OS RAM headroom (${Math.round(cpuRequiredMb)} MiB needed vs ${Math.round(usableRamMb)} MiB usable).`,
      )
    }
    explanation = `Memory headroom is below target; partial offload or quantized KV cache is recommended.`
  } else {
    const gpuUtil = isDedicatedGpu && usableVramMb > 0 && effectiveLayers > 0 ? gpuRequiredMb / usableVramMb : 0
    const ramUtil = usableRamMb > 0 ? cpuRequiredMb / usableRamMb : 0
    const peakUtil = Math.max(gpuUtil, ramUtil)
    if (peakUtil >= 0.85) {
      risk = 'tight'
      warnings.push('Memory headroom is tight; closing heavy apps or quantizing KV cache will help stability.')
    }
    if (strategy === 'moe-hybrid' && explicitCpuMoe > 0) {
      explanation = `MoE hybrid (--n-cpu-moe ${explicitCpuMoe}): ~${Math.round(gpuRequiredMb)} MiB VRAM and ~${Math.round(cpuRequiredMb)} MiB RAM.`
    } else if (strategy === 'full-gpu') {
      explanation = `Full GPU offload fits with ~${Math.round(Math.max(0, usableVramMb - gpuRequiredMb))} MiB VRAM headroom above reserved OS buffer.`
    } else if (strategy === 'partial-gpu') {
      explanation = `Partial GPU offload (${effectiveLayers}/${totalLayers} layers): ~${Math.round(gpuRequiredMb)} MiB VRAM and ~${Math.round(cpuRequiredMb)} MiB RAM.`
    } else {
      explanation = `CPU-only mode: ~${Math.round(cpuRequiredMb)} MiB RAM needed vs ~${Math.round(usableRamMb)} MiB usable.`
    }
  }

  if (isMoe && !fitsGpu && isDedicatedGpu && !(strategy === 'moe-hybrid' && explicitCpuMoe === 0 && moeHybridViable)) {
    warnings.push(
      `MoE architecture detected (${arch?.expertCount} experts). Partial GPU offload (${recommendedGpuLayers}/${totalLayers} layers) is recommended.`,
    )
  }

  return {
    weightsMb,
    mmprojMb,
    kvCacheMb,
    computeBufferMb,
    gpuWeightsMb,
    cpuWeightsMb,
    gpuRequiredMb,
    cpuRequiredMb,
    totalRequiredMb,
    vramHeadroomMb,
    ramHeadroomMb,
    usableVramMb,
    usableRamMb,
    effectiveLayers,
    totalLayers,
    recommendedGpuLayers,
    isMoe,
    estimatedAttentionMb,
    estimatedExpertMb,
    recommendedCpuMoeLayers,
    strategy,
    explanation,
    fitsGpu,
    fitsRam,
    risk,
    usedExactMetadata: hasExactKv,
    warnings,
  }
}

export function estimateSafeGpuLayers(
  estimate: Pick<MemoryEstimate, 'recommendedGpuLayers' | 'totalLayers'>,
): number {
  return Math.max(0, Math.min(estimate.totalLayers, estimate.recommendedGpuLayers))
}

export function buildKvFallbackPlan(
  freeDedicatedMb: number,
  contextSize: number,
  explicitCacheTypeK?: KvType,
  explicitCacheTypeV?: KvType,
  hasExtraKvFlag: boolean = false,
): KvAttempt[] {
  if (hasExtraKvFlag || explicitCacheTypeK || explicitCacheTypeV) {
    return [{ cacheTypeK: explicitCacheTypeK, cacheTypeV: explicitCacheTypeV, auto: false }]
  }
  if (!Number.isFinite(freeDedicatedMb) || !Number.isFinite(contextSize) || freeDedicatedMb <= 0) {
    return [{ cacheTypeK: undefined, cacheTypeV: undefined, auto: false }]
  }
  if (freeDedicatedMb <= 8192 && contextSize >= 16384) {
    return [
      { cacheTypeK: 'q8_0', cacheTypeV: 'q8_0', auto: true },
      { cacheTypeK: 'q4_0', cacheTypeV: 'q4_0', auto: true },
      { cacheTypeK: undefined, cacheTypeV: undefined, auto: false },
    ]
  }
  if (freeDedicatedMb > 8192 && contextSize >= 65536) {
    return [
      { cacheTypeK: undefined, cacheTypeV: undefined, auto: false },
      { cacheTypeK: 'q8_0', cacheTypeV: 'q8_0', auto: true },
      { cacheTypeK: 'q4_0', cacheTypeV: 'q4_0', auto: true },
    ]
  }
  return [{ cacheTypeK: undefined, cacheTypeV: undefined, auto: false }]
}

export function isMmprojFile(path: string): boolean {
  const name = basename(path)
  return /\.gguf$/i.test(name) && /(?:^|[-_.])mmproj(?:[-_.]|$)/i.test(name)
}

function modelTokens(fileName: string): Set<string> {
  return new Set(
    fileName
      .replace(/\.gguf$/i, '')
      .toLowerCase()
      .split(/[^a-z0-9]+/)
      .filter((t) => t.length >= 2 && !/^(mmproj|gguf|q\d.*|iq\d.*|f16|f32|bf16|fp16|instruct|chat|it)$/.test(t)),
  )
}

export async function findMmprojForModel(modelPath: string): Promise<string | undefined> {
  const dir = dirname(modelPath)
  const selfName = basename(modelPath).toLowerCase()
  const entries = await readdir(dir).catch(() => [])
  const candidates: string[] = []
  for (const entry of entries) {
    if (entry.toLowerCase() === selfName) continue
    if (!isMmprojFile(entry)) continue
    const full = join(dir, entry)
    try {
      await checkGGUF(full)
      candidates.push(full)
    } catch {
      // Ignore unreadable or non-GGUF files.
    }
  }
  if (candidates.length === 0) return undefined
  if (candidates.length === 1) return candidates[0]
  const target = modelTokens(basename(modelPath))
  let best: { path: string; score: number } | undefined
  let tied = false
  for (const candidate of candidates) {
    let score = 0
    for (const token of modelTokens(basename(candidate))) {
      if (target.has(token)) score++
    }
    if (!best || score > best.score) {
      best = { path: candidate, score }
      tied = false
    } else if (score === best.score) {
      tied = true
    }
  }
  return best && best.score > 0 && !tied ? best.path : undefined
}

export async function checkGGUF(path: string) {
  await validateGGUFHeader(path)
}

export type DownloadProgress = {
  bytes: number
  total: number
  bytesPerSecond: number
  etaSeconds?: number
  partIndex: number
  partCount: number
  resumedBytes: number
  phase: 'resuming' | 'downloading' | 'verifying' | 'done'
}

export type DownloadOptions = {
  baseUrl?: string
  chunkSize?: number
  concurrency?: number
  reserveBytes?: number
  validateGguf?: boolean
  onStats?: (stats: DownloadProgress) => void
}

export async function checkDiskSpace(
  dir: string,
  requiredBytes: number,
  reserveBytes?: number,
): Promise<{ availableBytes: number; requiredBytes: number; reserveBytes: number; ok: boolean }> {
  const safeReserve =
    reserveBytes !== undefined
      ? Math.max(0, reserveBytes)
      : Math.min(256 * 1024 * 1024, Math.floor(Math.max(0, requiredBytes) * 0.02))
  const disk = await statfs(dir)
  const availableBytes = disk.bavail * disk.bsize
  return {
    availableBytes,
    requiredBytes,
    reserveBytes: safeReserve,
    ok: availableBytes >= requiredBytes + safeReserve,
  }
}

export async function verifyFileSha256(
  filePath: string,
  expectedDigest: string,
  signal?: AbortSignal,
): Promise<{ ok: boolean; actual: string }> {
  const hash = createHash('sha256')
  for await (const data of createReadStream(filePath, { signal })) {
    hash.update(data)
  }
  const actual = hash.digest('hex')
  return { ok: actual === expectedDigest.trim().toLowerCase(), actual }
}

function formatDownloadUrl(baseUrl: string | undefined, repo: string, revision: string, file: string): string {
  const encodedPath = file.split('/').map(encodeURIComponent).join('/')
  if (baseUrl) {
    const cleanBase = baseUrl.replace(/\/+$/, '')
    return `${cleanBase}/${repo}/resolve/${revision}/${encodedPath}`
  }
  return 'https://huggingface.co/' + repo + '/resolve/' + revision + '/' + encodedPath
}

async function downloadPart(
  dir: string,
  repo: string,
  revision: string,
  part: ModelFile,
  signal: AbortSignal,
  progress: (bytes: number, phase: DownloadProgress['phase'], resumedBytes: number) => void,
  options?: DownloadOptions,
) {
  const localName = basename(part.file)
  const target = join(dir, localName)
  const partial = target + '.part'
  if ((await stat(target).catch(() => null))?.size === part.size) {
    progress(part.size, 'done', part.size)
    return target
  }
  let start = (await stat(partial).catch(() => null))?.size || 0
  // Stale or oversized partial file cannot match the target artifact; restart cleanly.
  if (start > part.size) {
    await rm(partial, { force: true })
    start = 0
  }
  const url = formatDownloadUrl(options?.baseUrl, repo, revision, part.file)
  const chunkSize = options?.chunkSize ?? 8 * 1024 * 1024
  const concurrency = Math.max(1, options?.concurrency ?? 6)
  const batch = new AbortController()
  let fallbackFullStream = false

  async function chunk(offset: number): Promise<Buffer | null> {
    const end = Math.min(offset + chunkSize, part.size) - 1
    for (let attempt = 0; ; attempt++) {
      const timeout = AbortSignal.timeout(90000)
      const requestSignal = AbortSignal.any([signal, batch.signal, timeout])
      try {
        const response = await fetch(url, {
          signal: requestSignal,
          headers: { Range: 'bytes=' + offset + '-' + end },
        })
        // Mirror or proxy ignored Range and returned the full body from offset 0.
        if (response.status === 200 && start === 0 && offset === 0 && attempt === 0) {
          fallbackFullStream = true
          if (!response.body) {
            const bytes = Buffer.from(await response.arrayBuffer())
            if (bytes.length !== part.size) throw Error('Incomplete model download.')
            return bytes
          }
          const writer = createWriteStream(partial, { flags: 'w' })
          let downloaded = 0
          async function* trackBody() {
            const reader = response.body!.getReader()
            try {
              while (true) {
                const { done, value } = await reader.read()
                if (done) break
                downloaded += value.byteLength
                progress(downloaded, 'downloading', 0)
                yield Buffer.from(value)
              }
            } finally {
              reader.releaseLock()
            }
          }
          await pipeline(trackBody(), writer, { signal: requestSignal })
          return null
        }
        if (
          response.status !== 206 ||
          response.headers.get('content-range') !== 'bytes ' + offset + '-' + end + '/' + part.size
        ) {
          await response.body?.cancel()
          throw Error('Unexpected download range (HTTP ' + response.status + ').')
        }
        const bytes = Buffer.from(await response.arrayBuffer())
        if (bytes.length !== end - offset + 1) throw Error('Incomplete model download.')
        return bytes
      } catch (error) {
        if (attempt >= 3 || signal.aborted || batch.signal.aborted) throw error
        await delay(1000 * 2 ** attempt, undefined, { signal })
      }
    }
  }

  const resumedBytes = start
  if (start > 0 && start < part.size) {
    progress(start, 'resuming', resumedBytes)
  } else {
    progress(start, 'downloading', resumedBytes)
  }

  if (start < part.size) {
    try {
      const first = start === 0 ? await chunk(0) : undefined
      if (fallbackFullStream && first === null) {
        // Full 200 OK body was already streamed directly into partial.
      } else {
        async function* chunks() {
          const queue: Promise<Buffer | null>[] = []
          let offset = start
          let completed = start
          if (first) {
            yield first
            completed += first.length
            offset += first.length
            progress(completed, 'downloading', resumedBytes)
          }
          while (completed < part.size) {
            while (queue.length < concurrency && offset < part.size) {
              const pending = chunk(offset)
              pending.catch(() => {}) // Observed in order below, even when later ranges fail first.
              queue.push(pending)
              offset += chunkSize
            }
            const data = await queue.shift()!
            if (!data) break
            yield data
            completed += data.length
            progress(completed, 'downloading', resumedBytes)
          }
        }
        const writeFlags = first ? 'w' : 'a'
        await pipeline(chunks(), createWriteStream(partial, { flags: writeFlags }), { signal })
      }
    } finally {
      batch.abort()
    }
  }

  const partialSize = (await stat(partial)).size
  if (partialSize < part.size) throw Error('Download interrupted. Retry to resume.')
  if (partialSize > part.size) {
    await rm(partial, { force: true })
    throw Error('Downloaded file size mismatch. Download the file again.')
  }
  progress(part.size, 'verifying', resumedBytes)
  if (part.digest && part.digest.trim()) {
    const check = await verifyFileSha256(partial, part.digest, signal)
    if (!check.ok) {
      await rm(partial)
      throw Error('Model verification failed. Download the file again.')
    }
  }
  if (options?.validateGguf !== false) {
    if (!/\.gguf$/i.test(target)) {
      await rm(partial, { force: true })
      throw Error('Choose a GGUF file.')
    }
    await validateGGUFHeader(partial, { skipExtensionCheck: true }).catch(async (err) => {
      await rm(partial, { force: true })
      throw err
    })
  }
  signal.throwIfAborted()
  await rename(partial, target)
  progress(part.size, 'done', resumedBytes)
  return target
}

export async function download(
  dir: string,
  model: { repo: string; revision: string; file: string; size: number; digest: string },
  signal: AbortSignal,
  progress: (bytes: number, partIndex?: number, partCount?: number) => void,
  overrideParts?: ModelFile[],
  options?: DownloadOptions,
) {
  await mkdir(dir, { recursive: true })
  const parts: ModelFile[] =
    overrideParts && overrideParts.length > 0
      ? overrideParts
      : [{ file: model.file, size: model.size, digest: model.digest }]
  const totalBytes = parts.reduce((sum, p) => sum + p.size, 0)

  let remainingBytes = 0
  for (const part of parts) {
    const target = join(dir, basename(part.file))
    if ((await stat(target).catch(() => null))?.size === part.size) continue
    const partialSize = (await stat(target + '.part').catch(() => null))?.size || 0
    remainingBytes += partialSize > part.size ? part.size : Math.max(0, part.size - partialSize)
  }
  if (remainingBytes > 0) {
    const space = await checkDiskSpace(dir, remainingBytes, options?.reserveBytes)
    if (!space.ok) {
      const neededGb = ((space.requiredBytes + space.reserveBytes) / 1073741824).toFixed(1)
      const availGb = (space.availableBytes / 1073741824).toFixed(1)
      throw Error(`Free up disk space before downloading (${availGb} GB free, ${neededGb} GB needed).`)
    }
  }

  let completedBefore = 0
  let primaryPath = ''
  let lastBytes = 0
  let lastTime = Date.now()
  let smoothedBps = 0

  for (let i = 0; i < parts.length; i++) {
    const part = parts[i]
    const saved = await downloadPart(
      dir,
      model.repo,
      model.revision,
      part,
      signal,
      (partBytes, phase, resumedBytes) => {
        const cumulative = Math.min(totalBytes, completedBefore + partBytes)
        progress(cumulative, i, parts.length)
        if (options?.onStats) {
          const now = Date.now()
          const dt = (now - lastTime) / 1000
          if (dt >= 0.15 && cumulative > lastBytes && phase === 'downloading') {
            const inst = (cumulative - lastBytes) / dt
            smoothedBps = smoothedBps > 0 ? smoothedBps * 0.65 + inst * 0.35 : inst
            lastBytes = cumulative
            lastTime = now
          } else if (phase === 'resuming') {
            lastBytes = cumulative
            lastTime = now
          }
          const remaining = Math.max(0, totalBytes - cumulative)
          const etaSeconds =
            smoothedBps > 0 && remaining > 0 ? Math.ceil(remaining / smoothedBps) : undefined
          options.onStats({
            bytes: cumulative,
            total: totalBytes,
            bytesPerSecond: Math.round(smoothedBps),
            etaSeconds,
            partIndex: i,
            partCount: parts.length,
            resumedBytes,
            phase,
          })
        }
      },
      options,
    )
    if (i === 0) primaryPath = saved
    completedBefore += part.size
  }
  return primaryPath
}
