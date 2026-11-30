/**
 * Core Type Contracts for Kevin Agent & Browser Perception.
 * Pure unit contracts with strict input/output boundaries.
 */

export interface DOMElementRect {
  x: number;
  y: number;
  width: number;
  height: number;
}

export interface DOMElementCandidate {
  id: string;
  tag?: string;
  role?: string;
  text?: string;
  placeholder?: string;
  type?: string;
  name?: string;
  disabled?: boolean;
  ariaExpanded?: boolean;
  ariaChecked?: boolean;
  checked?: boolean;
  href?: string;
  value?: string;
  ariaLabel?: string;
  title?: string;
  isIframe?: boolean;
  rect?: DOMElementRect;
}

export interface DOMSnapshot {
  url: string;
  title: string;
  elements: DOMElementCandidate[];
  bodyText?: string;
}

export type ActionType =
  | 'click'
  | 'dblclick'
  | 'hover'
  | 'type'
  | 'press_key'
  | 'scroll'
  | 'navigate'
  | 'back'
  | 'forward'
  | 'extract'
  | 'wait'
  | 'done'
  | 'webmcp';

export interface ActionPayload {
  action: ActionType;
  targetId?: string | null;
  targetText?: string | null;
  targetPlaceholder?: string | null;
  targetHref?: string | null;
  targetName?: string | null;
  targetTag?: string | null;
  text?: string | null;
  key?: string | null;
  url?: string | null;
  direction?: 'up' | 'down';
  amount?: number;
  duration?: number;
  pressEnter?: boolean;
  explanation?: string;
  targetElement?: DOMElementCandidate | null;
  risk?: RiskAssessment;
  tool?: WebMcpTool;
  goal?: string;
  error?: string;
}

export interface VerificationResult {
  satisfied: boolean;
  reason: string;
  actual?: any;
  expected?: any;
}

export interface ActionValidationResult {
  valid: boolean;
  action?: ActionPayload;
  error?: string;
}

export interface RiskAssessment {
  risk: 'low' | 'medium' | 'high';
  requiresConfirmation: boolean;
  reason: string;
}

export interface DecisionChoiceAnswer {
  type: 'choice';
  choice: string | null;
  confidence: number;
  probabilities: Record<string, number>;
}

export interface DecisionNoulAnswer {
  type: 'noul';
  noul: number;
}

export interface DecisionScoreAnswer {
  type: 'score';
  score: number;
  confidence: number;
  probabilities: number[];
}

export type TypedAnswer = DecisionChoiceAnswer | DecisionNoulAnswer | DecisionScoreAnswer;

export interface DecisionModelOutput {
  answers: Record<string, TypedAnswer>;
  action: ActionPayload;
  telemetry: {
    model: string;
    family: string;
    mode: string;
    contract: string;
    forwardCalls: number;
    schemaGuaranteed: boolean;
    provider?: string;
    adapter?: string;
    task?: string;
    device?: string;
    dtype?: string;
    weightsFused?: boolean;
    /**
     * Decision-head telemetry (Phase 1, present only when the head path
     * ran or was attempted). used: true exactly when the head forward
     * executed; alpha: the CONFIGURED blend weight (not the effective
     * weight after fallback); latencyMs: measured embed+head+fusion time
     * (stamped by the caller that ran the head path); fallbackCause: the
     * legacy whole-decision cause (candidate cause, else a structural
     * action cause); candidateFallbackCause / actionFallbackCause: the
     * per-blend causes under decoupled fusion — each blend falls back
     * independently, so one may be set while the other blend applied.
     */
    head?: {
      used: boolean;
      alpha: number;
      latencyMs?: number;
      fallbackCause?: string;
      candidateFallbackCause?: string;
      actionFallbackCause?: string;
    };
    /**
     * Fallback honesty: set when the decision fell back to pure
     * heuristics because every model path failed. Kevin has NO secondary
     * / big-LLM fallback — the fallback is keyword heuristics only
     * (measured: 0.6719 action acc / 0.4226 e2e on the v2 gate run), and
     * llmFallbackAvailable is always false until a real second model is
     * wired. Never report an "unmeasured big LLM" fallback.
     */
    fallback?: 'heuristic-only';
    llmFallbackAvailable?: boolean;
  };
}

export interface WebMcpTool {
  name: string;
  description?: string;
  parameters?: Record<string, any>;
  handler?: (args: any) => Promise<any> | any;
}

export interface ExtractionResult {
  success: boolean;
  data: Record<string, any>;
  missingFields: string[];
  confidence: number;
}

export interface SchemaFieldDef {
  key: string;
  type: string;
  description: string;
  required: boolean;
}
