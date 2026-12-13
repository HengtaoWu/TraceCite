export type NodeStatus = "idle" | "active" | "fallback" | "verified" | "filtered";

export type CitationIntent =
  | "METHOD_ADOPTION"
  | "METHOD_EXTENSION"
  | "POSITIVE_EVALUATION"
  | "DATA_RESOURCE_REUSE"
  | "BASELINE_COMPARISON"
  | "BACKGROUND_MENTION"
  | "FULLTEXT_UNAVAILABLE";

export interface ScholarProfile {
  id: string;
  name: string;
  zhName: string;
  affiliation: string;
  lab: string;
  orcid?: string;
  homepageUrl: string;
  focusTopics: string[];
  budget: {
    maxRepresentativePapers: number;
    maxCitingPerWork: number;
    maxModelRequests?: number;
    yearFrom: number;
    yearTo: number;
  };
}

export type ResourceType = "repository" | "model" | "dataset";
export type EcosystemScope = "all" | "representatives" | "positive" | "papers";

export interface InvestigationQuery {
  name: string;
  affiliation: string;
  author_id: string;
  homepage_url: string;
  orcid: string;
  year_from: number;
  year_to: number;
  max_representative_papers: number;
  max_citing_papers_per_work: number;
  model_budget?: number;
  followup_limit?: number;
  candidate_ids?: Record<string, string[]>;
  sources: string[];
  rep_selection_rule: string;
  cite_selection_rule: string;
  focus_topics: string[];
  title_terms: string[];
  later_years_only: boolean;
  prefer_open_access: boolean;
  watch_scholars: string[];
  ecosystem_types: ResourceType[];
  ecosystem_scope: EcosystemScope;
  ecosystem_search_limit: number;
}

export interface RepresentativePaper {
  paper_id: string;
  title: string;
  year: number;
  venue: string;
  cited_by_count: number;
  doi?: string;
  arxiv_id?: string;
  summary_zh: string;
}

export interface DecisionStepTrace {
  step: string;
  trigger: string;
  action: string;
  reason: string;
  outcome: string;
  timestamp: string;
}

export interface ScholarCredential {
  name: string;
  tier: "high";
  affiliation: string;
  role: string;
  credential: string;
  source_url: string;
  evidence: string;
}

export interface CitingAuthor {
  name: string;
  affiliation: string;
  position: string;
  is_corresponding: boolean;
  author_id: string;
}

interface PaperSource {
  pdf_source?: {
    url: string;
    version: string;
    sha256: string;
    identity: string;
    versions_without_citation: string[];
  };
  citation_anchor?: string;
  citing_authors: CitingAuthor[];
  citing_paper_id: string;
  document_sha256: string;
  analysis_method: string;
  reference_entry: string;
}

export interface EvidenceItem extends PaperSource {
  verified_scholars: ScholarCredential[];
  evidence_id: string;
  valid_citation: boolean;
  target_paper_id: string;
  target_paper_title: string;
  citing_paper_title: string;
  citing_paper_url: string;
  citing_paper_year: number;
  citing_venue: string;
  citing_team: string;
  version_read: string;
  high_impact_scholar: string;
  scholar_title: string;
  scholar_affiliation: string;
  scholar_verification_url: string;
  is_coauthor_only: boolean;
  section_location: string;
  verbatim_quote: string;
  highlight_phrase: string;
  context_before?: string;
  context_after?: string;
  citation_intent: CitationIntent;
  include_in_positive_summary: boolean;
  decision_trace: DecisionStepTrace[];
  rationale: string;
}

export interface FilteredItem extends PaperSource {
  check_status: string;
  verbatim_quote: string;
  decision_trace: DecisionStepTrace[];
  verified_scholars: ScholarCredential[];
  citing_paper_url: string;
  evidence_id: string;
  valid_citation: boolean;
  target_paper_id: string;
  target_paper_title: string;
  citing_paper_title: string;
  citing_paper_year: number;
  citing_venue: string;
  citing_team: string;
  version_read: string;
  section_location: string;
  citation_intent: CitationIntent;
  filter_reason: string;
}

export interface WorkflowStepEvent {
  stepIndex: number;
  batch?: number;
  nodeId: string;
  edgeId?: string;
  status: NodeStatus;
  paperTitle: string;
  httpCode?: number;
  durationMs: number;
  logLevel: "INFO" | "WARN" | "DECISION" | "SUCCESS";
  message: string;
  payloadSnapshot: Record<string, unknown>;
}

export interface CoverageFunnel {
  totalPublications: number;
  representativePapers: number;
  candidateCitations: number;
  candidateAttempts: number;
  internalCitationsExcluded: number;
  targetValidCitations: number;
  fulltextFetched: number;
  filteredBackgroundOrBaseline: number;
  dataReuseOnly: number;
  fulltextUnavailable: number;
  positiveImpactVerified: number;
}

export interface EcosystemRepo {
  attribution: "团队成果" | "衍生项目" | "外部采用";
  attributionQuote: string;
  attributionSource: string;
  resourceType: ResourceType;
  discovery: "paper" | "search";
  relatedPaperIds: string[];
  matchBasis: string;
  derivativesTruncated: boolean;
  derivativesChecked: boolean;
  derivatives?: string[];
  sourcePapers?: string[];
  name: string;
  platform: "github" | "huggingface";
  url: string;
  starsOrLikes: number;
  forksOrDownloads: number;
  checkedAt?: string;
  description: string;
}

export interface InvestigationBundle {
  query?: InvestigationQuery;
  originalResult?: Record<string, unknown>;
  reuse?: {
    offline: boolean;
    prepared_at: string;
    model_calls: number;
    model_routes?: Record<"audit" | "verification" | "credentials" | "report", string>;
    stage_calls?: Record<string, number>;
    reused_records: number;
    elapsed_ms: number;
  } | null;
  globalDecisions?: DecisionStepTrace[];
  reviewAnalysis?: string;
  scholar: ScholarProfile;
  representativePapers: RepresentativePaper[];
  coverage: CoverageFunnel;
  workflowEvents: WorkflowStepEvent[];
  evidenceItems: EvidenceItem[];
  filteredItems: FilteredItem[];
  ecosystemRepos: EcosystemRepo[];
  excludedProjects?: {name:string; attribution:string; match_basis:string; attribution_quote:string}[];
}
