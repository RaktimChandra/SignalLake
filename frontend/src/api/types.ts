/** Shapes the console reads. Mirrors what the API and the snapshot emit. */

export type Agreement = "exact" | "near" | "disagree" | "not_comparable";

export interface FeatureScore {
  feature: string;
  agreement: Agreement;
  weight: number;
  left: string;
  right: string;
  note: string;
}

export interface PairScore {
  left: string;
  right: string;
  score: number;
  vetoed: boolean;
  vetoes: string[];
  thin: boolean;
  agreeing_groups: string[];
  cluster: string;
  features: FeatureScore[];
}

export interface FieldRow {
  entity_id: string;
  field_name: string;
  value: string | null;
  source: string;
  merit: number;
  confidence: number;
  contested: boolean;
  policy: string;
  candidates_considered: number;
  contributing_sources: string[] | string;
  valid_from: string;
  valid_to: string;
  recorded_from: string;
  recorded_to: string;
}

export interface EntityRow {
  entity_id: string;
  members: string[] | string;
  member_count: number;
  cohesion: number | null;
  density: number;
  split_from: string;
  full_name: string | null;
  title: string | null;
  company: string | null;
  company_domain: string | null;
  email: string | null;
  phone: string | null;
  confidence: number;
  contested_fields: string[] | string;
  resolution_method: string;
  valid_from: string;
  valid_to: string;
  recorded_from: string;
  recorded_to: string;
  evidence: string[] | string;
}

export interface Benchmark {
  Precision: number;
  Recall: number;
  F1: number;
  "Correct merges": number;
  "False merges": number;
  "Missed merges": number;
  "Entities found": number;
  "Entities expected": number;
  "Records scored": number;
  "Records quarantined": number;
  passed: boolean;
  mistakes: Array<Record<string, string>>;
}

export interface Coverage {
  total: number;
  servable: number;
  servable_share: number;
  fresh: number;
  adequate: number;
  stale: number;
  expired: number;
}

export interface PlantedCase {
  case: string;
  plants: string;
  records: number;
  people: number;
  must_merge: string;
  passed: boolean;
}

export interface ErasureDemo {
  subject_digest?: string;
  records_removed?: number;
  raw_rows_removed?: number;
  golden_fields_rewritten?: number;
  history_rows_removed?: number;
  clusters_split?: Array<[string, number]>;
  entities_before?: number;
  entities_after?: number;
  certificate_sealed?: number | null;
  chain_intact?: boolean;
  summary?: string;
  skipped?: string;
}

export interface RunStats {
  received: number;
  captured: number;
  conformed: number;
  quarantined: number;
  entities: number;
  scored_pairs: number;
  seconds: number;
}

export interface Bands {
  order: string[];
  meaning: Record<string, string>;
  serve_line_after: string;
}

export interface Snapshot {
  built_at: string;
  benchmark: Benchmark;
  coverage: Coverage;
  entities: EntityRow[];
  fields: FieldRow[];
  pairs: PairScore[];
  review: Array<Record<string, string | number>>;
  refresh: Array<Record<string, string | number>>;
  cases: PlantedCase[];
  erasure: ErasureDemo;
  run: RunStats;
  bands: Bands;
}

export type Origin = "snapshot" | "live";

export interface Dataset extends Snapshot {
  origin: Origin;
  /** Set when a live fetch was attempted and failed, so the console can say
   *  why it is showing a snapshot instead of pretending nothing happened. */
  liveError?: string;
}
