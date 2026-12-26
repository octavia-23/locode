import crypto from 'node:crypto';
import {
  StagnationDetector,
  StagnationDiagnosis,
  StagnationThresholds,
  DEFAULT_STAGNATION_THRESHOLDS
} from '../agent/stagnation.js';

export interface CycleInfo {
  detected: boolean;
  period: number;
  repetitions: number;
  summary: string;
}

export interface RecoveryAction {
  type: 'proceed' | 'warn' | 'block_repetition' | 'halt';
  message?: string;
  directive?: string;
  consecutiveCycles: number;
  recoveryAttempts: number;
}

export type CircuitBreakerState = 'closed' | 'open' | 'half_open' | 'locked';

export type BreakerTripReason = 'oscillation' | 'churn';

export interface FileEditBreakerRecord {
  pastHashes: string[];
  editCount: number;
  oscillationCount: number;
  staleErrorEdits: number;
  state: CircuitBreakerState;
  openedReason?: BreakerTripReason;
  lastErrorSignature?: string;
  halfOpenEditsUsed: number;
}

export interface EditGateDecision {
  allowed: boolean;
  state: CircuitBreakerState;
  reason?: BreakerTripReason;
  directive?: string;
}

export interface FileHashEvaluation {
  isOscillation: boolean;
  editCount: number;
  oscillationCount: number;
  breakerState: CircuitBreakerState;
  tripped: boolean;
  reason?: BreakerTripReason;
}

const MAX_PAST_HASHES = 8;

function normalizeBreakerPath(filePath: string): string {
  const norm = String(filePath || '').trim().replace(/\\/g, '/').replace(/^(?:\.\/)+/, '');
  return process.platform === 'win32' ? norm.toLowerCase() : norm;
}

function sha256(content: string): string {
  return crypto.createHash('sha256').update(content).digest('hex');
}

export class RecoveryController {
  private recentToolSignatures: string[] = [];
  private consecutiveCycleDetections: number = 0;
  private consecutiveToolFailures: number = 0;
  private consecutiveEmptyResponses: number = 0;
  private fileEditCounts: Map<string, number> = new Map();
  private fileContentHashes: Map<string, string[]> = new Map();
  private fileBreakers: Map<string, FileEditBreakerRecord> = new Map();
  private lastGlobalErrorSignature?: string;
  private stagnationDetector: StagnationDetector;
  private maxConsecutiveFailures: number;

  constructor(thresholdsOrDetector?: Partial<StagnationThresholds> | StagnationDetector, maxConsecutiveFailures: number = 5) {
    if (thresholdsOrDetector instanceof StagnationDetector) {
      this.stagnationDetector = thresholdsOrDetector;
    } else {
      this.stagnationDetector = new StagnationDetector({ ...DEFAULT_STAGNATION_THRESHOLDS, ...thresholdsOrDetector });
    }
    this.maxConsecutiveFailures = maxConsecutiveFailures;
  }

  getStagnationDetector(): StagnationDetector {
    return this.stagnationDetector;
  }

  /**
   * Detects periodic cycles in tool signatures:
   * Traps period 1 (identical call), period 2 (A-B-A-B ping-pong), period 3, and period 4.
   */
  static detectToolCycle(signatures: string[]): CycleInfo {
    const len = signatures.length;
    if (len < 4) return { detected: false, period: 0, repetitions: 0, summary: '' };

    for (let p = 1; p <= 4; p++) {
      const minReps = p === 1 ? 4 : (p === 2 ? 3 : 2);
      const requiredLen = p * minReps;
      if (len < requiredLen) continue;

      const pattern = signatures.slice(len - p);
      let allMatch = true;

      for (let rep = 1; rep < minReps; rep++) {
        for (let i = 0; i < p; i++) {
          if (signatures[len - (rep + 1) * p + i] !== pattern[i]) {
            allMatch = false;
            break;
          }
        }
        if (!allMatch) break;
      }

      if (allMatch) {
        const summary = pattern.map(s => s.split(':')[0]).join(' → ');
        return { detected: true, period: p, repetitions: minReps, summary };
      }
    }

    return { detected: false, period: 0, repetitions: 0, summary: '' };
  }

  /**
   * Records a tool call signature and checks if repetition or cycle policies are violated.
   */
  evaluateToolCalls(
    toolCalls: Array<{ function: { name: string; arguments?: any } }>,
    userInput: string
  ): RecoveryAction {
    const currentCallSignature = toolCalls
      .map(tc => `${tc.function.name}:${JSON.stringify(StagnationDetector.normalizeArguments(tc.function.arguments || {}))}`)
      .join(';');

    this.recentToolSignatures.push(currentCallSignature);
    if (this.recentToolSignatures.length > 16) {
      this.recentToolSignatures.shift();
    }

    const duplicateCallCount = this.recentToolSignatures.filter(sig => sig === currentCallSignature).length;
    const cycle = RecoveryController.detectToolCycle(this.recentToolSignatures);

    const stagnationDiag = this.stagnationDetector.diagnose();
    const continuingStagnation = stagnationDiag.stagnated && this.stagnationDetector.isContinuingStagnation(toolCalls);

    if (duplicateCallCount >= 4 || cycle.detected || continuingStagnation) {
      this.consecutiveCycleDetections++;
      const recoveryAttempts = this.stagnationDetector.incrementRecoveryAttempts();
      const maxRecAttempts = this.stagnationDetector.getThresholds().maxRecoveryAttempts;
      const cycleSummary = cycle.detected
        ? cycle.summary
        : (stagnationDiag.stagnated ? stagnationDiag.summary : currentCallSignature);

      if (recoveryAttempts > maxRecAttempts || this.consecutiveCycleDetections >= 3) {
        return {
          type: 'halt',
          message: `Model entered persistent stagnation (${cycleSummary}). Halting cleanly after ${recoveryAttempts} recovery attempts.`,
          directive: `[STAGNATION TERMINATION REPORT]\nReason: ${stagnationDiag.summary || `Persistent tool repetition: ${cycleSummary}`}\nEvidence:\n${stagnationDiag.evidence?.length ? stagnationDiag.evidence.map(e => `* ${e}`).join('\n') : `* Pattern repeated across ${recoveryAttempts} recovery attempts.`}`,
          consecutiveCycles: this.consecutiveCycleDetections,
          recoveryAttempts
        };
      }

      if (this.consecutiveCycleDetections === 2 || recoveryAttempts === 2) {
        const directive = stagnationDiag.stagnated
          ? this.stagnationDetector.buildRecoveryDirective(userInput, stagnationDiag)
          : `[EXECUTION BLOCKED - CYCLE DETECTED] You have repeated the pattern [${cycleSummary}] multiple times without making progress. This tool call was BLOCKED. You must stop repeating this sequence. Either take a completely different approach or conclude and provide your final response.`;

        return {
          type: 'block_repetition',
          message: `Repeated execution cycle detected (${cycleSummary}). Blocking repeated tool actions and enforcing alternative action.`,
          directive,
          consecutiveCycles: this.consecutiveCycleDetections,
          recoveryAttempts
        };
      }

      const directive = stagnationDiag.stagnated
        ? `[PROGRESS GUARD WARNING]\n${this.stagnationDetector.buildRecoveryDirective(userInput, stagnationDiag)}`
        : `[PROGRESS GUARD WARNING] This exact tool action has been called ${duplicateCallCount >= 4 ? duplicateCallCount : cycle.repetitions} times without making new progress. Do not repeat this identical call. Please inspect an alternate file, run verification via run_command, or provide your final response.`;

      return {
        type: 'warn',
        message: `Detected repetitive tool execution loop (${cycleSummary}). Intervening with recovery directive...`,
        directive,
        consecutiveCycles: this.consecutiveCycleDetections,
        recoveryAttempts
      };
    }

    this.consecutiveCycleDetections = 0;
    return {
      type: 'proceed',
      consecutiveCycles: 0,
      recoveryAttempts: this.stagnationDetector.getRecoveryAttempts()
    };
  }

  /**
   * Tracks empty model response and returns recovery action.
   */
  handleEmptyResponse(userInput: string, lastToolOutcome?: string): RecoveryAction {
    this.consecutiveEmptyResponses++;
    if (this.consecutiveEmptyResponses <= 3) {
      const directive = `[CONTINUATION INSTRUCTION]\nYour previous response contained no text or tool actions.\nCurrent Objective: ${userInput}\n${lastToolOutcome ? `Most recent tool outcome: ${lastToolOutcome.slice(0, 300)}` : ''}\nPlease proceed with the next tool call (e.g., view_file, edit_file, run_command) to complete the task, or provide your final answer if finished.`;
      return {
        type: 'warn',
        message: `Model generated an empty response without tool calls. Issuing bounded continuation directive (${this.consecutiveEmptyResponses}/3)...`,
        directive,
        consecutiveCycles: 0,
        recoveryAttempts: this.consecutiveEmptyResponses
      };
    }

    return {
      type: 'halt',
      message: 'Model returned empty responses repeatedly without progressing. Terminating turn cleanly.',
      consecutiveCycles: 0,
      recoveryAttempts: this.consecutiveEmptyResponses
    };
  }

  resetEmptyResponseCount() {
    this.consecutiveEmptyResponses = 0;
  }

  /**
   * Records a tool result and updates circuit breaker / failure counters.
   */
  recordToolResult(isError: boolean, isCommandDiagnostic: boolean = false): { tripCircuitBreaker: boolean; consecutiveFailures: number } {
    if (isError) {
      if (!isCommandDiagnostic) {
        this.consecutiveToolFailures++;
      }
    } else {
      this.consecutiveToolFailures = 0;
    }

    return {
      tripCircuitBreaker: this.consecutiveToolFailures >= this.maxConsecutiveFailures,
      consecutiveFailures: this.consecutiveToolFailures
    };
  }

  private getOrCreateBreaker(filePath: string): FileEditBreakerRecord {
    const key = normalizeBreakerPath(filePath);
    let rec = this.fileBreakers.get(key);
    if (!rec) {
      rec = {
        pastHashes: [],
        editCount: 0,
        oscillationCount: 0,
        staleErrorEdits: 0,
        state: 'closed',
        halfOpenEditsUsed: 0
      };
      this.fileBreakers.set(key, rec);
    }
    return rec;
  }

  getFileBreakerState(filePath: string): FileEditBreakerRecord | undefined {
    const rec = this.fileBreakers.get(normalizeBreakerPath(filePath));
    if (!rec) return undefined;
    return { ...rec, pastHashes: [...rec.pastHashes] };
  }

  /**
   * Returns true if `filePath` (or any tracked file when omitted) currently has an OPEN
   * edit circuit breaker awaiting an explicit file inspection to enter HALF-OPEN.
   */
  hasOpenBreaker(filePath?: string): boolean {
    if (filePath) {
      return this.fileBreakers.get(normalizeBreakerPath(filePath))?.state === 'open';
    }
    for (const rec of this.fileBreakers.values()) {
      if (rec.state === 'open') return true;
    }
    return false;
  }

  /**
   * Seeds the initial pre-edit content hash for a file so the very first A -> B -> A revert
   * is detected as oscillation instead of requiring a second revert.
   */
  seedFileHash(filePath: string, content: string): void {
    const key = normalizeBreakerPath(filePath);
    const rec = this.getOrCreateBreaker(key);
    if (rec.pastHashes.length > 0) return;
    const hash = sha256(content);
    rec.pastHashes.push(hash);
    this.fileContentHashes.set(key, [...rec.pastHashes]);
  }

  /**
   * Checks whether a mutating edit tool is permitted to write to `filePath`.
   * OPEN blocks blind edits until the model inspects state (transitioning to HALF-OPEN).
   * LOCKED permanently blocks further writes to the file for this turn.
   */
  checkEditAllowed(filePath: string): EditGateDecision {
    const rec = this.fileBreakers.get(normalizeBreakerPath(filePath));
    if (!rec || rec.state === 'closed' || rec.state === 'half_open') {
      return { allowed: true, state: rec?.state || 'closed' };
    }

    if (rec.state === 'locked') {
      const why = rec.openedReason === 'oscillation'
        ? `repeatedly reverted to earlier content (${rec.oscillationCount} oscillations)`
        : `exceeded edit churn (${rec.editCount} edits) without resolving the failure`;
      return {
        allowed: false,
        state: 'locked',
        reason: rec.openedReason,
        directive: `[EDIT CIRCUIT BREAKER LOCKED] Further edits to "${filePath}" are blocked for the rest of this turn because the file ${why}. Do not attempt another edit on this file. Re-evaluate whether another file is actually buggy, or stop and report the exact blocker and current test output clearly.`
      };
    }

    const why = rec.openedReason === 'oscillation'
      ? `reverted to an earlier state (${rec.oscillationCount} oscillation${rec.oscillationCount === 1 ? '' : 's'})`
      : `reached ${rec.editCount} edits without changing the failure signature`;
    return {
      allowed: false,
      state: 'open',
      reason: rec.openedReason,
      directive: `[EDIT CIRCUIT BREAKER OPEN] Blind edits to "${filePath}" are blocked because it ${why}. Read "${filePath}" with 'view_file' (or inspect the failing source/contract rather than toggling values) before retrying one deliberate edit.`
    };
  }

  /**
   * Records a successful read/diagnostic inspection and moves matching OPEN breakers to HALF-OPEN
   * so the model gets one deliberate retry. Never unlocks LOCKED breakers.
   */
  recordInspection(toolName: string, inspectedPath?: string): void {
    const normTool = toolName.toLowerCase().trim();
    const isFileRead = normTool === 'view_file' || normTool === 'batch_read_files' || normTool === 'grep_search' || normTool === 'search_code';
    const isCommandDiag = normTool === 'run_command';
    if (!isFileRead && !isCommandDiag) return;

    if (inspectedPath) {
      const rec = this.fileBreakers.get(normalizeBreakerPath(inspectedPath));
      if (rec && rec.state === 'open') {
        rec.state = 'half_open';
      }
      return;
    }

    // Broad diagnostic inspection (e.g. run_command or batch/search without a single path)
    // only transitions churn-opened breakers; oscillation-opened breakers require reading the file itself
    // so the model cannot loop node --test -> flip -> node --test.
    for (const rec of this.fileBreakers.values()) {
      if (rec.state === 'open' && rec.openedReason === 'churn') {
        rec.state = 'half_open';
      }
    }
  }

  /**
   * Records test/verification output so legitimate multi-step fixes whose failure signature
   * is actively changing do not falsely trip the edit-churn circuit breaker.
   */
  recordVerificationOutcome(errorSignature: string, passed: boolean, files?: Iterable<string>): void {
    const changed = this.lastGlobalErrorSignature !== undefined && errorSignature !== this.lastGlobalErrorSignature;
    if (passed) {
      this.lastGlobalErrorSignature = undefined;
    } else if (errorSignature) {
      this.lastGlobalErrorSignature = errorSignature;
    }

    const targets = files
      ? [...files].map(f => this.fileBreakers.get(normalizeBreakerPath(f))).filter((r): r is FileEditBreakerRecord => Boolean(r))
      : [...this.fileBreakers.values()];

    for (const rec of targets) {
      if (passed) {
        rec.staleErrorEdits = 0;
        if (rec.state === 'half_open') {
          rec.state = 'closed';
          rec.openedReason = undefined;
        }
      } else if (changed || (rec.lastErrorSignature && rec.lastErrorSignature !== errorSignature)) {
        rec.staleErrorEdits = 0;
        if (rec.state === 'half_open' && rec.openedReason === 'churn') {
          rec.state = 'closed';
          rec.openedReason = undefined;
        }
      }
      rec.lastErrorSignature = passed ? undefined : errorSignature;
    }
  }

  /**
   * Tracks file oscillation (reverting to a previously observed hash state) and edit churn,
   * driving the CLOSED -> OPEN -> HALF-OPEN -> LOCKED per-file edit circuit breaker.
   */
  recordFileHash(
    filePath: string,
    content: string,
    options?: { maxEditChurn?: number; isCloud?: boolean }
  ): FileHashEvaluation {
    const key = normalizeBreakerPath(filePath);
    const rec = this.getOrCreateBreaker(key);
    const hash = sha256(content);
    const maxEditChurn = options?.maxEditChurn ?? (options?.isCloud ? 20 : 6);
    const minStaleEdits = options?.isCloud ? 5 : 3;

    rec.editCount++;
    this.fileEditCounts.set(key, rec.editCount);

    const isOscillation = rec.pastHashes.includes(hash);
    let tripped = false;
    let reason: BreakerTripReason | undefined;

    if (isOscillation) {
      rec.oscillationCount++;
      rec.staleErrorEdits++;
      tripped = true;
      reason = 'oscillation';
      rec.openedReason = 'oscillation';
      if (rec.state === 'half_open' || rec.oscillationCount >= 2) {
        rec.state = 'locked';
      } else {
        rec.state = 'open';
      }
    } else {
      rec.pastHashes.push(hash);
      if (rec.pastHashes.length > MAX_PAST_HASHES) rec.pastHashes.shift();
      this.fileContentHashes.set(key, [...rec.pastHashes]);

      rec.staleErrorEdits++;
      if (rec.state === 'half_open') {
        rec.halfOpenEditsUsed++;
      }

      if (rec.editCount > maxEditChurn && rec.staleErrorEdits >= minStaleEdits) {
        tripped = true;
        reason = 'churn';
        rec.openedReason = 'churn';
        if (rec.state === 'half_open' && rec.halfOpenEditsUsed >= 1) {
          rec.state = 'locked';
        } else {
          rec.state = 'open';
        }
      }
    }

    return {
      isOscillation,
      editCount: rec.editCount,
      oscillationCount: rec.oscillationCount,
      breakerState: rec.state,
      tripped,
      reason
    };
  }

  resetRepetitionOnRealChange() {
    this.recentToolSignatures = [];
    this.consecutiveCycleDetections = 0;
    this.stagnationDetector.resetRecoveryAttempts();
  }
}
