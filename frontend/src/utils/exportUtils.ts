import type { EvidenceItem, FilteredItem, InvestigationBundle, ScholarCredential, WorkflowStepEvent } from "../types/audit";
import {ecosystemDefaults, isValidationQuery, profileFromQuery, queryFromProfile} from "../data/scholars";

export function evidenceCsv(bundle: InvestigationBundle): string {
  const headers = [
    "evidence_id",
    "target_paper_title",
    "citing_paper_title",
    "citing_paper_url",
    "version_read",
    "high_impact_scholar",
    "verified_scholars",
    "scholar_verification_url",
    "section_location",
    "verbatim_quote",
    "citation_intent",
    "include_in_positive_summary",
    "decision_trace",
    "check_status",
    "citing_paper_id", "document_sha256", "analysis_method", "citing_authors", "reference_entry",
    "citation_anchor", "pdf_identity", "versions_without_citation",
  ];

  const rows: string[][] = [];
  for (const item of bundle.evidenceItems) {
    rows.push([
      item.evidence_id,
      item.target_paper_title,
      item.citing_paper_title,
      item.citing_paper_url,
      item.version_read,
      item.high_impact_scholar,
      JSON.stringify(item.verified_scholars),
      item.scholar_verification_url,
      item.section_location,
      item.verbatim_quote,
      item.citation_intent,
      String(item.include_in_positive_summary),
      JSON.stringify(item.decision_trace),
      "VERIFIED",
      item.citing_paper_id, item.document_sha256, item.analysis_method, JSON.stringify(item.citing_authors), item.reference_entry,
      item.citation_anchor ?? "", item.pdf_source?.identity ?? "", JSON.stringify(item.pdf_source?.versions_without_citation ?? []),
    ]);
  }
  for (const f of bundle.filteredItems) {
    rows.push([
      f.evidence_id,
      f.target_paper_title,
      f.citing_paper_title,
      f.citing_paper_url,
      f.version_read,
      f.verified_scholars.map(c => c.name).join("、"),
      JSON.stringify(f.verified_scholars),
      f.verified_scholars[0]?.source_url || "",
      f.section_location,
      f.verbatim_quote,
      f.citation_intent || "",
      "false",
      JSON.stringify(f.decision_trace),
      f.check_status,
      f.citing_paper_id, f.document_sha256, f.analysis_method, JSON.stringify(f.citing_authors), f.reference_entry,
      f.citation_anchor ?? "", f.pdf_source?.identity ?? "", JSON.stringify(f.pdf_source?.versions_without_citation ?? []),
    ]);
  }

  const escapeCell = (val: string) => `"${val.replace(/"/g, '""')}"`;
  rows.sort((a, b) => a[0].localeCompare(b[0], "en", {numeric:true}));
  return "\uFEFF" + [headers.map(escapeCell).join(","), ...rows.map((r) => r.map(escapeCell).join(","))].join("\n");
}

function filePrefix(bundle: InvestigationBundle) {
  return bundle.scholar.name.toLowerCase().replace(/\s+/g, "_") + (isValidationQuery(bundle.query) ? "_独立验证集" : "");
}

export function exportEvidenceCsv(bundle: InvestigationBundle): void {
  const csvContent = evidenceCsv(bundle);
  const blob = new Blob([csvContent], { type: "text/csv;charset=utf-8;" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = `${filePrefix(bundle)}_证据表.csv`;
  link.click();
  URL.revokeObjectURL(url);
}

export function auditJson(bundle: InvestigationBundle): string {
  const data = bundle.originalResult
    ? { ...bundle.originalResult, workflow_events: bundle.workflowEvents }
    : bundle;
  return JSON.stringify(data, null, 2);
}

export function exportAuditJson(bundle: InvestigationBundle): void {
  const blob = new Blob([auditJson(bundle)], { type: "application/json;charset=utf-8;" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = `${filePrefix(bundle)}_审计日志.json`;
  link.click();
  URL.revokeObjectURL(url);
}

export function adaptBackendInvestigationJson(raw: any): InvestigationBundle {
  const evidenceItems: EvidenceItem[] = [];
  const filteredItems: FilteredItem[] = [];
  const exported = raw.scholar && Array.isArray(raw.evidenceItems) && Array.isArray(raw.filteredItems);
  const query = exported ? raw.scholar : raw.query;
  const records = exported ? [...raw.evidenceItems, ...raw.filteredItems] : raw.evidence_records || [];
  const normalized = (s: string) => s.normalize("NFKC").toLowerCase().replace(/[^\p{L}\p{N}]/gu, "");
  const excluded = [query?.name, query?.zhName, ...(raw.resolved_authors || []).map((a: {name: string}) => a.name)]
    .filter(Boolean).map(normalized);
  for (const r of records) {
    const source = {
      pdf_source: r.pdf_source,
      citation_anchor: r.context?.matched_anchor || r.citation_anchor || "",
      citing_paper_id: r.citing_paper_id || "",
      document_sha256: r.document_sha256 || "",
      analysis_method: r.analysis_method || "",
      citing_authors: Array.isArray(r.citing_authors) ? r.citing_authors : [],
      reference_entry: r.context?.reference_entry || r.reference_entry || "",
    };
    const credentials: ScholarCredential[] = (r.valid_citation && Array.isArray(r.verified_scholars) ? r.verified_scholars : [])
      .filter((c: ScholarCredential) => c.name && !excluded.includes(normalized(c.name)) && c.affiliation &&
        c.evidence && c.source_url?.startsWith("https://") &&
        c.tier === "high" && /^(?:(?:ACM|IEEE|ISCA|ACL|AAAI) Fellow|院士)$/.test(c.credential));
    if (r.include_in_positive_summary && r.valid_citation && r.verbatim_quote &&
        ["METHOD_ADOPTION","METHOD_EXTENSION","POSITIVE_EVALUATION"].includes(r.citation_intent)) {
      const paragraph = r.context?.expanded_context || r.context?.paragraph || "";
      const start = paragraph.indexOf(r.verbatim_quote);
      evidenceItems.push({
        ...source,
        evidence_id: r.evidence_id,
        valid_citation: Boolean(r.valid_citation),
        target_paper_id: r.target_paper_id || r.target_paper_title,
        target_paper_title: r.target_paper_title,
        citing_paper_title: r.citing_paper_title,
        citing_paper_url: r.citing_paper_url || "",
        citing_paper_year: r.citing_paper_year,
        citing_venue: r.citing_venue || "未知会议",
        citing_team: r.citing_team || "机构待核验",
        version_read: r.version_read || "开放获取版本",
        verified_scholars: credentials,
        high_impact_scholar: credentials.map(c => c.name).join("、"),
        scholar_title: credentials[0]?.credential || "",
        scholar_affiliation: credentials[0]?.affiliation || "",
        scholar_verification_url: credentials[0]?.source_url || "",
        is_coauthor_only: exported ? r.is_coauthor_only !== false : r.personal_evaluation !== true,
        section_location: r.section_location || "正文",
        verbatim_quote: r.verbatim_quote || "",
        highlight_phrase: r.verbatim_quote,
        context_before: start >= 0 ? paragraph.slice(0, start) : r.context_before,
        context_after: start >= 0 ? paragraph.slice(start + r.verbatim_quote.length) : r.context_after,
        citation_intent: r.citation_intent,
        include_in_positive_summary: Boolean(r.include_in_positive_summary),
        decision_trace: r.decision_trace || [],
        rationale: r.rationale || "",
      });
    } else {
      filteredItems.push({
        ...source,
        check_status: r.check_status || (r.valid_citation ? "VERIFIED" : "UNKNOWN"),
        verbatim_quote: r.verbatim_quote || "",
        decision_trace: r.decision_trace || [],
        verified_scholars: credentials,
        citing_paper_url: r.citing_paper_url || "",
        evidence_id: r.evidence_id,
        valid_citation: Boolean(r.valid_citation),
        target_paper_id: r.target_paper_id || r.target_paper_title,
        target_paper_title: r.target_paper_title,
        citing_paper_title: r.citing_paper_title,
        citing_paper_year: r.citing_paper_year,
        citing_venue: r.citing_venue || "未知会议",
        citing_team: r.citing_team || "机构待核验",
        version_read: r.version_read || "无可用全文",
        section_location: r.section_location || "未定位",
        citation_intent: r.citation_intent,
        filter_reason: r.rationale || r.filter_reason || "按规则过滤",
      });
    }
  }

  if (exported) return {
    ...raw, evidenceItems, filteredItems, query: { ...queryFromProfile(raw.scholar), ...raw.query },
    ecosystemRepos: (raw.ecosystemRepos || []).filter((repo: any) =>
      ["团队成果","衍生项目","外部采用"].includes(repo.attribution)).map((repo: any) => ({
      resourceType: repo.platform === "github" ? "repository" : "model",
      discovery: "paper", relatedPaperIds: [], matchBasis: "", derivativesTruncated: false,
      derivativesChecked: Boolean(repo.derivatives?.length), ...repo,
    })),
  };
  const traceNode = (step: string) => {
    if (step.includes("消歧") || step.includes("来源配置")) return "node-disambiguate";
    if (step.includes("SQLite")) return "node-sqlite-cache";
    if (step.includes("学者") || step.includes("开源")) return "node-prestige-eco";
    if (step.includes("全文")) return "node-mcp-search";
    if (step.includes("代表作") || step.includes("候选")) return "node-select-works";
    return "node-report";
  };
  const trace = raw.reuse?.offline ? [] : raw.global_decision_trace || [];
  const events: WorkflowStepEvent[] = raw.workflow_events ?? trace.map((t: any, idx: number) => ({
    stepIndex: idx,
    nodeId: traceNode(t.step),
    status: "verified",
    paperTitle: t.step,
    durationMs: 0,
    logLevel: "DECISION",
    message: `${t.trigger} -> ${t.outcome}`,
    payloadSnapshot: t,
  }));
  return {
    originalResult: raw,
    reuse: raw.reuse,
    query: { ...ecosystemDefaults, title_terms: [], watch_scholars: [], focus_topics: [], later_years_only: false,
      prefer_open_access: false, author_id: "", homepage_url: "", orcid: "", ...raw.query },
    globalDecisions: raw.global_decision_trace || [],
    reviewAnalysis: raw.review_analysis,
    scholar: profileFromQuery(raw.query),
    representativePapers: (raw.representative_papers || []).map((p: any) => ({
      paper_id: p.paper_id || p.title,
      title: p.title,
      year: p.year,
      venue: p.venue || "未知会议",
      cited_by_count: p.cited_by_count || 0,
      doi: p.doi,
      arxiv_id: p.arxiv_id,
      summary_zh: p.selection_reason || p.summary_zh || p.abstract?.slice(0, 140) || "",
    })),
    coverage: {
      totalPublications: raw.coverage?.total_publications || 0,
      representativePapers: raw.coverage?.representative_papers_count || 0,
      candidateCitations:
        raw.coverage?.valid_citations_completed ?? records.filter((r: {valid_citation: boolean}) => r.valid_citation).length,
      candidateAttempts: raw.coverage?.candidate_citations_attempted || 0,
      internalCitationsExcluded: raw.coverage?.internal_citations_excluded || 0,
      targetValidCitations:
        raw.coverage?.target_valid_citations ||
        (raw.query?.max_representative_papers || 0) * (raw.query?.max_citing_papers_per_work || 0),
      fulltextFetched: raw.coverage?.fulltext_fetched || 0,
      filteredBackgroundOrBaseline: (raw.coverage?.filtered_background || 0) + (raw.coverage?.filtered_baseline || 0),
      dataReuseOnly: raw.coverage?.data_reuse_only || 0,
      fulltextUnavailable: raw.coverage?.fulltext_unavailable || 0,
      positiveImpactVerified: raw.coverage?.positive_included || 0,
    },
    workflowEvents: events,
    evidenceItems,
    filteredItems,
    excludedProjects: [...(raw.ecosystem_excluded || []),
      ...(raw.ecosystem_metrics || []).filter((m:any)=>!m.attribution || m.attribution==="待核实")],
    ecosystemRepos: (raw.ecosystem_metrics || []).filter((m:any)=>
      ["团队成果","衍生项目","外部采用"].includes(m.attribution)).map((m: any) => ({
      name: m.name,
      attribution: m.attribution,
      attributionSource: m.attribution_source,
      attributionQuote: m.attribution_quote,
      resourceType: m.resource_type ?? (m.platform === "github" ? "repository" : m.url?.includes("/datasets/") ? "dataset" : "model"),
      discovery: m.discovery ?? "paper",
      relatedPaperIds: m.related_paper_ids ?? [],
      matchBasis: m.match_basis ?? "",
      derivativesTruncated: m.derivatives_truncated ?? false,
      derivativesChecked: Boolean(m.derivatives_checked || m.derivatives?.length),
      derivatives: m.derivatives,
      sourcePapers: m.source_papers,
      platform: m.platform,
      url: m.url,
      starsOrLikes: m.platform === "github" ? m.stars : m.likes,
      forksOrDownloads: m.platform === "github" ? m.forks : m.downloads,
      checkedAt: m.checked_at,
      description: m.description || "",
    })),
  };
}
