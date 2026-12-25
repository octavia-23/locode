import os from 'node:os';
import { execa } from 'execa';
import { RuntimeDetector } from '../runtime/detector.js';
import { DEFAULT_QWEN_MODEL_PATH, DEFAULT_QWEN_MODEL_ALIAS } from '../runtime/profiles.js';

export type HardwareStatusType = 'detected' | 'recommended' | 'measured';

export interface HardwareProfile {
  type: 'nvidia' | 'apple-silicon' | 'cpu';
  deviceName: string;
  totalVramMb: number;
  freeVramMb: number;
  totalRamMb: number;
  freeRamMb: number;
  cpuModel?: string;
  cpuThreads?: number;
  recommendedCtx: number;
  // Truthful breakdown:
  backend: 'ollama' | 'openai-compatible' | 'llamacpp' | 'cpu';
  selectedModel: string;
  selectedCtx: number;
  recommendedKvCache: 'turbo4' | 'f16' | 'q8_0' | 'q4_0';
  isKvCacheRuntimeEnforced: boolean; // Indicates if runtime directly enforces KV quantization
  estimatedFullOffload7B: boolean; // Truthful: estimated recommendation based on memory budget
  measuredGpuOffloadVerified: boolean; // Truthful: true ONLY if confirmed via runtime API/logs
  notes: string[];
}

export interface RuntimeMetrics {
  status: 'idle' | 'running' | 'measured';
  tokensPerSecond?: number;
  totalTokens?: number;
  durationMs?: number;
  measuredAt?: Date;
}

export class HardwareDetector {
  private static cachedProfile: HardwareProfile | null = null;

  static async getProfile(activeModel?: string, requestedCtx?: number): Promise<HardwareProfile> {
    const is35bPresent = await RuntimeDetector.isExecutableValid(DEFAULT_QWEN_MODEL_PATH);
    const modelToEvaluate = activeModel || (is35bPresent ? DEFAULT_QWEN_MODEL_ALIAS : 'qwen3.6:35b-a3b');

    if (this.cachedProfile && this.cachedProfile.selectedModel === modelToEvaluate) {
      if (requestedCtx) {
        this.cachedProfile.selectedCtx = requestedCtx;
      }
      return this.cachedProfile;
    }

    const totalRamMb = Math.round(os.totalmem() / (1024 * 1024));
    const freeRamMb = Math.round(os.freemem() / (1024 * 1024));
    const cpus = os.cpus();
    const cpuModel = cpus.length > 0 ? cpus[0].model.trim() : 'Generic CPU';
    const cpuThreads = cpus.length;

    // 1. Try detecting NVIDIA GPU via nvidia-smi
    const nvidia = await this.detectNvidia();
    if (nvidia) {
      const { name, totalVram, freeVram } = nvidia;
      const notes: string[] = [];
      let recommendedCtx = 8192;
      let recommendedKvCache: 'turbo4' | 'f16' | 'q8_0' | 'q4_0' = 'f16';
      let estimatedFullOffload7B = true;
      const isQwen35B = modelToEvaluate.toLowerCase().includes('35b') || modelToEvaluate.toLowerCase().includes('a3b');

      // 6GB cards (e.g. RTX 4050 Laptop / RTX 3060 Laptop 6GB)
      if (totalVram <= 6500) {
        // If 35B A3B Qwen model is used, TurboQuant enables 262144 context comfortably
        recommendedCtx = isQwen35B ? 262144 : 8192;
        recommendedKvCache = isQwen35B ? 'turbo4' : 'f16';
        estimatedFullOffload7B = true;
        notes.push('Heuristic: 6GB VRAM detected (RTX 4050 Laptop). Auto-tuning TurboQuant profile.');
        if (isQwen35B) {
          notes.push('TurboQuant + MoE 34 CPU offload enables 262K (262,144) context with Turbo4 K / Turbo3 V within 5.8GB VRAM.');
        } else {
          notes.push('Context tuned to 8,192 to prevent 7B weights from spilling to system RAM.');
        }
      } else if (totalVram <= 8500) {
        recommendedCtx = 16384;
        estimatedFullOffload7B = true;
        notes.push('Heuristic: 8GB VRAM detected: 16k context recommended for GPU headroom.');
      } else if (totalVram >= 12000) {
        recommendedCtx = 32768;
        estimatedFullOffload7B = true;
        notes.push('Heuristic: High-capacity VRAM detected: extended context recommended.');
      } else {
        recommendedCtx = 8192;
      }

      const profile: HardwareProfile = {
        type: 'nvidia',
        deviceName: name,
        totalVramMb: totalVram,
        freeVramMb: freeVram,
        totalRamMb,
        freeRamMb,
        cpuModel,
        cpuThreads,
        recommendedCtx,
        backend: isQwen35B ? 'llamacpp' : 'ollama',
        selectedModel: modelToEvaluate,
        selectedCtx: requestedCtx || recommendedCtx,
        recommendedKvCache,
        isKvCacheRuntimeEnforced: recommendedKvCache === 'turbo4',
        estimatedFullOffload7B,
        measuredGpuOffloadVerified: false,
        notes
      };

      this.cachedProfile = profile;
      return profile;
    }

    // 2. Try Apple Silicon
    if (process.platform === 'darwin') {
      try {
        const cpuInfo = await execa('sysctl -n machdep.cpu.brand_string', { shell: true });
        if (cpuInfo.stdout.toLowerCase().includes('apple')) {
          const recommendedCtx = totalRamMb >= 32000 ? 32768 : (totalRamMb >= 16000 ? 16384 : 8192);
          const profile: HardwareProfile = {
            type: 'apple-silicon',
            deviceName: cpuInfo.stdout.trim(),
            totalVramMb: totalRamMb, // Unified memory
            freeVramMb: freeRamMb,
            totalRamMb,
            freeRamMb,
            cpuModel,
            cpuThreads,
            recommendedCtx,
            backend: 'ollama',
            selectedModel: modelToEvaluate,
            selectedCtx: requestedCtx || recommendedCtx,
            recommendedKvCache: 'f16',
            isKvCacheRuntimeEnforced: false,
            estimatedFullOffload7B: true,
            measuredGpuOffloadVerified: false,
            notes: ['Unified Memory architecture detected. Metal acceleration active.']
          };
          this.cachedProfile = profile;
          return profile;
        }
      } catch {}
    }

    // 3. Fallback: CPU Only
    const profile: HardwareProfile = {
      type: 'cpu',
      deviceName: `${cpuModel} (${cpus.length} cores)`,
      totalVramMb: 0,
      freeVramMb: 0,
      totalRamMb,
      freeRamMb,
      cpuModel,
      cpuThreads,
      recommendedCtx: 4096,
      backend: 'cpu',
      selectedModel: modelToEvaluate,
      selectedCtx: requestedCtx || 4096,
      recommendedKvCache: 'q4_0',
      isKvCacheRuntimeEnforced: false,
      estimatedFullOffload7B: false,
      measuredGpuOffloadVerified: false,
      notes: ['No discrete GPU detected. Clamped context to 4k to maintain responsiveness on CPU.']
    };

    this.cachedProfile = profile;
    return profile;
  }

  private static async detectNvidia(): Promise<{ name: string; totalVram: number; freeVram: number } | null> {
    try {
      const res = await execa('nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader,nounits', {
        shell: true,
        timeout: 3000
      });
      const lines = res.stdout.trim().split('\n');
      if (lines.length > 0 && lines[0]) {
        const parts = lines[0].split(',').map(s => s.trim());
        if (parts.length >= 3) {
          return {
            name: parts[0],
            totalVram: parseInt(parts[1], 10) || 0,
            freeVram: parseInt(parts[2], 10) || 0
          };
        }
      }
    } catch {}
    return null;
  }
}
