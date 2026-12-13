import { useMemo, useState } from "react";
import { isValidationQuery } from "../data/scholars";
import { CitationFunnel } from "./CitationFunnel";
import { Award, BookOpen, ExternalLink, FileWarning, GitBranch, Quote, ShieldCheck } from "lucide-react";
import type { CitationIntent, CitingAuthor, EvidenceItem, InvestigationBundle } from "../types/audit";

interface AuditReportViewProps {
  bundle: InvestigationBundle;
  scope?: boolean;
  allPapers?: InvestigationBundle["representativePapers"];
}

export const INTENT_ZH: Record<CitationIntent, string> = {
  METHOD_ADOPTION: "方法采用",
  METHOD_EXTENSION: "方法扩展",
  POSITIVE_EVALUATION: "明确正面评价",
  DATA_RESOURCE_REUSE: "数据或代码资源复用",
  BASELINE_COMPARISON: "基线对比或局限性讨论",
  BACKGROUND_MENTION: "背景提及",
  FULLTEXT_UNAVAILABLE: "无全文（用途未知）",
};

const VERSION_ZH: Record<string, string> = {
  ARXIV_PREPRINT: "arXiv 预印本",
  OA_PDF: "开放全文",
  UNAVAILABLE: "未取得全文",
};

function renderHighlightedQuote(quote: string, phrase: string) {
  if (!phrase || !quote.includes(phrase)) {
    return <span>{quote}</span>;
  }
  const idx = quote.indexOf(phrase);
  const before = quote.slice(0, idx);
  const after = quote.slice(idx + phrase.length);
  return (
    <>
      <span>{before}</span>
      <mark
        className="rounded px-1 py-0.5 font-medium"
        style={{
          backgroundColor: "var(--highlight-bg)",
          color: "var(--text-primary)",
          borderBottom: "2px solid var(--status-active)",
        }}
      >
        {phrase}
      </mark>
      <span>{after}</span>
    </>
  );
}

function AuthorList({ authors }: { authors: CitingAuthor[] }) {
  if (!authors.length) return null;
  const roles: Record<string, string> = {first: "第一作者", middle: "共同作者", last: "末位作者"};
  return (
    <details className="mt-2 text-xs leading-relaxed">
      <summary className="cursor-pointer underline">引用论文署名与机构（{authors.length} 人）</summary>
      <ol className="mt-2 max-h-60 list-decimal space-y-2 overflow-y-auto pl-5">
        {authors.map((author, index) => (
          <li key={index} className="break-words">
            <strong>{author.name}</strong>
            {roles[author.position] && " · " + roles[author.position]}
            {author.is_corresponding && " · 通讯作者"}
            {author.affiliation && <p>{author.affiliation}</p>}
            {author.author_id && <p className="font-mono-tabular">作者编号 {author.author_id}</p>}
          </li>
        ))}
      </ol>
    </details>
  );
}

export function AuditReportView({ bundle, scope = false, allPapers = bundle.representativePapers }: AuditReportViewProps) {
  const [selectedId, setSelectedId] = useState<string>(bundle.evidenceItems[0]?.evidence_id || "");
  const [showFullParagraph, setShowFullParagraph] = useState(true);
  const [filteredTab, setFilteredTab] = useState<"all" | "BACKGROUND_MENTION" | "BASELINE_COMPARISON" | "DATA_RESOURCE_REUSE" | "PENDING">("all");

  const visibleFilteredItems = useMemo(() => {
    if (filteredTab === "all") return bundle.filteredItems;
    if (filteredTab === "PENDING") {
      return bundle.filteredItems.filter(
        (f) => f.citation_intent === "FULLTEXT_UNAVAILABLE" || !INTENT_ZH[f.citation_intent]
      );
    }
    return bundle.filteredItems.filter((f) => f.citation_intent === filteredTab);
  }, [bundle.filteredItems, filteredTab]);

  const selectedEvidence: EvidenceItem | undefined = useMemo(
    () => bundle.evidenceItems.find((e) => e.evidence_id === selectedId) || bundle.evidenceItems[0],
    [bundle.evidenceItems, selectedId]
  );

  const positiveItems = useMemo(
    () => bundle.evidenceItems.filter((e) => e.include_in_positive_summary),
    [bundle.evidenceItems]
  );
  const positiveIds = new Set(positiveItems.map(e => e.evidence_id));
  const showEvidence = (id: string) => {
    setSelectedId(id);
    const card = document.getElementById("evidence-detail");
    if (card) {
      card.scrollTop = 0;
      if (window.matchMedia("(max-width: 1023px)").matches) card.scrollIntoView({block: "start"});
    }
  };

  return (
    <div className="mx-auto flex w-full min-w-0 max-w-[1600px] flex-col gap-5 pb-10">
      {(!scope || positiveItems.length > 0) && <div className="grid grid-cols-1 items-start gap-5 lg:grid-cols-[minmax(0,1.45fr)_minmax(0,1fr)]">
        <section
          className="dela-card p-6 overscroll-contain lg:sticky lg:top-20 lg:max-h-[calc(100vh-110px)] lg:overflow-y-auto"
        >
          <div className="mb-4 flex items-center justify-between border-b pb-3" style={{ borderColor: "var(--border-subtle)" }}>
            <div>
              <h2 className="text-base font-semibold">
                {bundle.scholar.zhName === bundle.scholar.name ? bundle.scholar.name : bundle.scholar.zhName + "（" + bundle.scholar.name + "）"}{" "}
                {isValidationQuery(bundle.query) ? "独立验证集" + (scope ? "筛选结果" : "核查结果") : scope ? "筛选结果" : "学术影响力终审报告"}
              </h2>
              <p className="mt-0.5 text-xs" style={{ color: "var(--text-secondary)" }}>
                {[bundle.scholar.affiliation, bundle.scholar.lab].filter(Boolean).join(" · ")} · 有效引用涉及 {new Set([...bundle.evidenceItems, ...bundle.filteredItems].filter(r => r.valid_citation).map(r => r.citing_paper_title.toLowerCase().replace(/[^\p{L}\p{N}]/gu, ""))).size} 篇独立论文
              </p>
            </div>
            <span
              className="rounded-md border px-2 py-1 font-mono-tabular text-[11px]"
              style={{ borderColor: "var(--status-emerald)", color: "var(--status-emerald)" }}
            >
              {positiveItems.length} 条正向证据
            </span>
          </div>

          {!scope && bundle.reviewAnalysis && (
            <section className="mb-5">
              <h3 className="mb-2 text-sm font-semibold">
                {positiveItems.length ? "中文终审综合分析" : "样本用途与核查范围"}
              </h3>
              <p className="whitespace-pre-wrap break-words text-sm leading-6">
                {bundle.reviewAnalysis.split(/(\[E\d+\])/g).map((part, index) => {
                  const id = part.slice(1, -1);
                  return part.startsWith("[") && positiveIds.has(id)
                    ? <button key={index} className="font-semibold underline" style={{color:"var(--status-active)"}}
                        type="button" aria-controls="evidence-detail" onClick={() => showEvidence(id)}>{part}</button>
                    : part;
                })}
              </p>
            </section>
          )}
          <div className="flex flex-col gap-5">
            {bundle.representativePapers.map(rep => {
              const relatedEvidence = bundle.evidenceItems.filter((e) => e.target_paper_id === rep.paper_id);
              if (scope && !relatedEvidence.length) return null;
              const idx = allPapers.findIndex(p => p.paper_id === rep.paper_id);
              return (
                <article
                  key={rep.paper_id}
                  className="rounded-lg border p-4"
                  style={{ backgroundColor: "var(--bg-elevated)", borderColor: "var(--border-subtle)" }}
                >
                  <div className="flex items-start justify-between gap-3">
                    <div>
                      <div className="font-mono-tabular text-[11px]" style={{ color: "var(--status-active)" }}>
                        代表作 {String(idx + 1).padStart(2,"0")} · {rep.venue} {rep.year} · 总被引 {rep.cited_by_count}
                      </div>
                      <h3 className="mt-1 text-sm font-semibold leading-snug">{rep.title}</h3>
                    </div>
                  </div>
                  <p className="mt-2 text-xs leading-relaxed" style={{ color: "var(--text-secondary)" }}>
                    {rep.summary_zh}
                  </p>
                  {!relatedEvidence.length && <p className="mt-2 text-xs">本次核查未收录该代表作的正向证据。</p>}

                  <div className="mt-3 flex flex-wrap gap-2">
                    {relatedEvidence.map((ev) => {
                      const active = selectedEvidence?.evidence_id === ev.evidence_id;
                      return (
                        <button
                          key={ev.evidence_id}
                          id={"source-" + ev.evidence_id}
                          type="button"
                          aria-pressed={active}
                          aria-controls="evidence-detail"
                          onClick={() => showEvidence(ev.evidence_id)}
                          className="inline-flex items-center gap-1.5 rounded-full border px-3 py-1 text-xs font-medium transition-colors"
                          style={{
                            backgroundColor: active ? "var(--highlight-bg)" : "var(--bg-surface)",
                            borderColor: active
                              ? "var(--status-active)"
                              : ev.include_in_positive_summary
                              ? "var(--status-emerald)"
                              : "var(--border-subtle)",
                            color: "var(--text-primary)",
                          }}
                        >
                          <span className="font-mono-tabular font-semibold">{ev.evidence_id}</span>
                          {ev.scholar_title && (
                            <span style={{ color: "var(--status-amber)" }}>{ev.scholar_title.split("·")[0].trim()}</span>
                          )}
                          <span style={{ color: "var(--text-secondary)" }}>{INTENT_ZH[ev.citation_intent]}</span>
                        </button>
                      );
                    })}
                  </div>

                  <div className="mt-3 flex flex-col gap-2">
                    {relatedEvidence.map((ev) => (
                      <button
                        key={ev.evidence_id}
                        type="button"
                        aria-controls="evidence-detail"
                        onClick={() => showEvidence(ev.evidence_id)}
                        className="cursor-pointer rounded-md border px-3 py-2 text-left text-xs leading-relaxed"
                        style={{
                          backgroundColor: "var(--bg-surface)",
                          borderColor: selectedEvidence?.evidence_id === ev.evidence_id ? "var(--status-active)" : "var(--border-subtle)",
                        }}
                      >
                        <span className="font-mono-tabular font-semibold" style={{ color: ev.include_in_positive_summary ? "var(--status-emerald)" : "var(--text-muted)" }}>
                          [{ev.evidence_id}]
                        </span>{" "}
                        <span>{ev.citing_team}（{ev.citing_venue} {ev.citing_paper_year}） </span>
                        <span style={{ color: "var(--text-secondary)" }}>{ev.rationale}</span>
                      </button>
                    ))}
                  </div>
                </article>
              );
            })}
          </div>
        </section>

        <aside
          id="evidence-detail"
          className="dela-card flex scroll-mt-16 flex-col gap-4 p-5 overscroll-contain lg:sticky lg:top-20 lg:max-h-[calc(100vh-110px)] lg:overflow-y-auto"
        >
          {selectedEvidence ? (
            <>
              <div className="flex items-start justify-between gap-2 border-b pb-3" style={{ borderColor: "var(--border-subtle)" }}>
                <div>
                  <div className="flex items-center gap-2">
                    <span className="font-mono-tabular text-sm font-semibold" style={{ color: "var(--status-active)" }}>
                      {selectedEvidence.evidence_id}
                    </span>
                    <span
                      className="rounded px-2 py-0.5 text-[11px] font-medium"
                      style={{
                        backgroundColor: "var(--bg-elevated)",
                        color: selectedEvidence.include_in_positive_summary ? "var(--status-emerald)" : "var(--status-amber)",
                      }}
                    >
                      {INTENT_ZH[selectedEvidence.citation_intent]}
                    </span>
                  </div>
                  <h3 className="mt-1 text-sm font-semibold leading-snug">{selectedEvidence.citing_paper_title}</h3>
                </div>
                {/^https?:\/\//i.test(selectedEvidence.citing_paper_url) && (
                  <a
                    href={selectedEvidence.citing_paper_url}
                    target="_blank"
                    rel="noreferrer"
                    className="shrink-0 rounded-md border p-1.5"
                    style={{ borderColor: "var(--border-subtle)", color: "var(--text-secondary)" }}
                    title="打开来源文献"
                  >
                    <ExternalLink className="h-3.5 w-3.5" />
                  </a>
                )}
              </div>

              <div
                className="rounded-lg border p-3.5"
                style={{ backgroundColor: "var(--bg-elevated)", borderColor: "var(--border-subtle)" }}
              >
                <div className="mb-2 flex items-center justify-between">
                  <span className="inline-flex items-center gap-1.5 text-xs font-medium" style={{ color: "var(--text-secondary)" }}>
                    <Quote className="h-3.5 w-3.5" style={{ color: "var(--status-active)" }} />
                    <span>原文短引高亮</span>
                  </span>
                  <button
                    type="button"
                    onClick={() => setShowFullParagraph((v) => !v)}
                    className="font-mono-tabular text-[11px]"
                    style={{ color: "var(--status-active)" }}
                  >
                    {showFullParagraph ? "收起上下文" : "展开上下文"}
                  </button>
                </div>

                <div className="mb-2 font-mono-tabular text-[11px]" style={{ color: "var(--text-muted)" }}>
                  {selectedEvidence.section_location} · {selectedEvidence.version_read}
                </div>

                <div className="space-y-2 text-xs leading-relaxed">
                  {showFullParagraph && selectedEvidence.context_before && (
                    <p style={{ color: "var(--text-muted)" }}>{selectedEvidence.context_before}</p>
                  )}
                  <p style={{ color: "var(--text-primary)" }}>
                    {renderHighlightedQuote(selectedEvidence.verbatim_quote, selectedEvidence.highlight_phrase)}
                  </p>
                  {showFullParagraph && selectedEvidence.context_after && (
                    <p style={{ color: "var(--text-muted)" }}>{selectedEvidence.context_after}</p>
                  )}
                  {selectedEvidence.reference_entry && (
                    <details className="break-words">
                      <summary className="cursor-pointer">核对参考文献条目</summary>
                      {selectedEvidence.citation_anchor && <p>正文标记 {selectedEvidence.citation_anchor}</p>}
                      <p>{selectedEvidence.reference_entry}</p>
                    </details>
                  )}
                  {selectedEvidence.pdf_source && (
                    <div className="break-words text-xs">
                      <p>PDF 核验依据为{selectedEvidence.pdf_source.identity}</p>
                      {!!selectedEvidence.pdf_source.versions_without_citation.length && (
                        <p>在 {selectedEvidence.pdf_source.versions_without_citation.join("、")} 未定位到该引用，证据取自 {selectedEvidence.version_read}。</p>
                      )}
                    </div>
                  )}
                  {selectedEvidence.document_sha256 && (
                    <details className="break-all">
                      <summary className="cursor-pointer">所读 PDF 的 SHA-256</summary>
                      <code>{selectedEvidence.document_sha256}</code>
                    </details>
                  )}
                </div>
              </div>

              <div
                className="rounded-lg border p-3.5"
                style={{ backgroundColor: "var(--bg-elevated)", borderColor: "var(--border-subtle)" }}
              >
                <div className="mb-2 flex items-center gap-1.5 text-xs font-medium" style={{ color: "var(--text-secondary)" }}>
                  <Award className="h-3.5 w-3.5" style={{ color: "var(--status-amber)" }} />
                  <span>引用者声望与角色核验</span>
                </div>
                {selectedEvidence.verified_scholars.length ? (
                  selectedEvidence.verified_scholars.map(c => (
                  <div className="space-y-1.5 text-xs" key={c.name + c.source_url}>
                    <div className="font-semibold">{c.name} · {c.credential}</div>
                    <p>{[c.role, c.affiliation].filter(Boolean).join(" · ")}</p>
                    <p>{c.evidence}</p>
                    <p>{selectedEvidence.is_coauthor_only ? "已核实作者署名，个人评价未确认" : "独著论文，正文明确评价目标工作"}</p>
                      <a
                        href={c.source_url}
                        target="_blank"
                        rel="noreferrer"
                        className="inline-flex items-center gap-1 font-mono-tabular text-[11px] underline"
                        style={{ color: "var(--status-active)" }}
                      >
                        <ShieldCheck className="h-3.5 w-3.5" />
                        <span>查看头衔来源</span>
                      </a>
                  </div>))
                ) : (
                  <div className="text-xs" style={{ color: "var(--text-muted)" }}>
                    暂无可核验的作者头衔来源。
                  </div>
                )}
                <AuthorList authors={selectedEvidence.citing_authors} />
              </div>

              <div
                className="rounded-lg border p-3.5"
                style={{ backgroundColor: "var(--bg-elevated)", borderColor: "var(--border-subtle)" }}
              >
                <div className="mb-2 flex items-center gap-1.5 text-xs font-medium" style={{ color: "var(--text-secondary)" }}>
                  <GitBranch className="h-3.5 w-3.5" style={{ color: "var(--status-emerald)" }} />
                  <span>单条证据自主决策回放</span>
                </div>
                {selectedEvidence.decision_trace.length > 0 ? (
                  <div className="flex flex-col gap-2.5">
                    {selectedEvidence.decision_trace.map((dt, idx) => (
                      <div key={idx} className="border-l-2 pl-3 text-xs" style={{ borderColor: "var(--status-active)" }}>
                        <div className="flex items-center justify-between font-medium">
                          <span>{dt.step}</span>
                          <span className="font-mono-tabular text-[10px]" style={{ color: "var(--text-muted)" }}>
                            {dt.timestamp}
                          </span>
                        </div>
                        <div className="mt-0.5 text-[11px]" style={{ color: "var(--text-secondary)" }}>
                          {dt.trigger}
                        </div>
                        <div className="mt-0.5 text-[11px]">
                          {dt.action} · {dt.reason}
                        </div>
                        <div className="mt-0.5 text-[11px]" style={{ color: "var(--status-emerald)" }}>
                          {dt.outcome}
                        </div>
                      </div>
                    ))}
                  </div>
                ) : (
                  <div className="text-xs" style={{ color: "var(--text-muted)" }}>
                    该条证据没有附带决策记录。
                  </div>
                )}
              </div>
            </>
          ) : (
            <div className="flex items-center gap-2 text-xs" style={{ color: "var(--text-muted)" }}>
              <BookOpen className="h-4 w-4" />
              <span>可在过滤与未覆盖说明表展开每条记录，查看原文和判断依据。</span>
            </div>
          )}
        </aside>
      </div>}

      <section className="dela-card p-5">
        <CitationFunnel bundle={bundle} allPapers={allPapers} />
        <details className="mt-3 border-t border-[var(--border-subtle)] pt-3 text-xs"><summary className="cursor-pointer font-semibold">调研决策时间轴</summary>
          {bundle.globalDecisions?.length
            ? bundle.globalDecisions.map((t,i) => (
                <div className="mt-3 break-words border-l-2 pl-3" key={i}>
                  <p className="font-medium">{t.timestamp}　{t.step}</p>
                  <p>{t.trigger} · {t.action} · {t.reason}</p>
                  <p>{t.outcome}</p>
                </div>
              ))
            : bundle.workflowEvents.filter(e => e.logLevel === "DECISION").map((e,i) => <p className="mt-2 border-l-2 pl-3" key={i}>{String(e.payloadSnapshot?.timestamp || "")}　{e.paperTitle} · {e.message}</p>)}
        </details>
      </section>
      <section className="dela-card min-w-0 p-5" hidden={!bundle.filteredItems.length}>
        <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2">
            <FileWarning className="h-4 w-4 shrink-0" style={{ color: "var(--status-amber)" }} />
            <h3 className="text-sm font-semibold">过滤与未覆盖说明表（未计入正向影响力摘要）</h3>
            <span
              className="rounded-full px-2 py-0.5 font-mono-tabular text-[11px] font-medium"
              style={{ backgroundColor: "var(--bg-elevated)", color: "var(--text-secondary)" }}
            >
              {visibleFilteredItems.length} / {bundle.filteredItems.length} 条
            </span>
          </div>
          <div className="flex flex-wrap items-center gap-1.5">
            {(
              [
                { id: "all", label: "全部" },
                { id: "BACKGROUND_MENTION", label: "背景提及" },
                { id: "BASELINE_COMPARISON", label: "基线对比" },
                { id: "DATA_RESOURCE_REUSE", label: "资源复用" },
                { id: "PENDING", label: "无全文/待核查" },
              ] as const
            ).map((tab) => (
              <button
                key={tab.id}
                type="button"
                onClick={() => setFilteredTab(tab.id)}
                className="rounded-full px-2.5 py-1 text-[11px] font-medium transition-colors"
                style={{
                  backgroundColor: filteredTab === tab.id ? "var(--highlight-bg)" : "var(--bg-elevated)",
                  color: filteredTab === tab.id ? "var(--status-active)" : "var(--text-secondary)",
                }}
              >
                {tab.label}
              </button>
            ))}
          </div>
        </div>
        <div className="overflow-x-auto rounded-xl border" style={{ borderColor: "var(--border-subtle)" }}>
          <table className="w-full border-collapse text-left text-xs">
            <thead>
              <tr
                className="border-b"
                style={{
                  borderColor: "var(--border-subtle)",
                  backgroundColor: "var(--bg-elevated)",
                  color: "var(--text-secondary)",
                }}
              >
                <th className="whitespace-nowrap px-3.5 py-2.5 font-semibold">编号</th>
                <th className="min-w-[200px] px-3.5 py-2.5 font-semibold">引用论文与署名</th>
                <th className="whitespace-nowrap px-3.5 py-2.5 font-semibold">所读版本</th>
                <th className="whitespace-nowrap px-3.5 py-2.5 font-semibold">章节定位</th>
                <th className="whitespace-nowrap px-3.5 py-2.5 font-semibold">分类标签</th>
                <th className="min-w-[260px] px-3.5 py-2.5 font-semibold">过滤或未知说明</th>
              </tr>
            </thead>
            <tbody className="divide-y" style={{ borderColor: "var(--border-subtle)" }}>
              {visibleFilteredItems.map((f) => {
                const isPending = f.citation_intent === "FULLTEXT_UNAVAILABLE" || !INTENT_ZH[f.citation_intent];
                const intentLabel =
                  INTENT_ZH[f.citation_intent] ||
                  ({ ANCHOR_MISSING: "未定位引文", PARSE_FAILED: "解析失败", ANALYSIS_FAILED: "分析未完成" } as Record<string, string>)[f.check_status] ||
                  "待核查";
                return (
                  <tr
                    key={f.evidence_id}
                    className="align-top transition-colors hover:bg-[var(--bg-elevated)]/60"
                    style={{ borderColor: "var(--border-subtle)" }}
                  >
                    <td className="px-3.5 py-3">
                      <span
                        className="inline-block rounded-md px-2 py-0.5 font-mono-tabular text-[11px] font-semibold"
                        style={{ backgroundColor: "var(--highlight-bg)", color: "var(--status-active)" }}
                      >
                        {f.evidence_id}
                      </span>
                    </td>
                    <td className="px-3.5 py-3">
                      <div className="font-medium leading-snug" style={{ color: "var(--text-primary)" }}>
                        {/^https?:\/\//i.test(f.citing_paper_url) ? (
                          <a className="inline-flex items-baseline gap-1 hover:underline" href={f.citing_paper_url} target="_blank" rel="noreferrer">
                            <span>{f.citing_paper_title}</span>
                            <ExternalLink className="h-3 w-3 shrink-0 opacity-60" />
                          </a>
                        ) : (
                          f.citing_paper_title
                        )}
                      </div>
                      <AuthorList authors={f.citing_authors} />
                    </td>
                    <td className="whitespace-nowrap px-3.5 py-3">
                      <span
                        className="inline-block rounded-md px-2 py-0.5 text-[11px] font-medium"
                        style={{ backgroundColor: "var(--bg-elevated)", color: "var(--text-secondary)" }}
                      >
                        {VERSION_ZH[f.version_read] ?? f.version_read}
                      </span>
                    </td>
                    <td className="px-3.5 py-3 text-[11px] leading-snug" style={{ color: "var(--text-secondary)" }}>
                      {f.section_location && f.section_location !== "N/A" ? f.section_location : "—"}
                    </td>
                    <td className="whitespace-nowrap px-3.5 py-3">
                      <span
                        className="inline-block rounded-full px-2.5 py-0.5 text-[11px] font-medium"
                        style={{
                          backgroundColor: isPending ? "var(--tint-warning)" : f.citation_intent === "DATA_RESOURCE_REUSE" ? "var(--highlight-bg)" : "var(--bg-elevated)",
                          color: isPending ? "var(--status-amber)" : f.citation_intent === "DATA_RESOURCE_REUSE" ? "var(--status-active)" : "var(--text-secondary)",
                        }}
                      >
                        {intentLabel}
                      </span>
                    </td>
                    <td className="max-w-md px-3.5 py-3 [overflow-wrap:anywhere]" style={{ color: "var(--text-secondary)" }}>
                      <p className="leading-relaxed" style={{ color: "var(--text-primary)" }}>{f.filter_reason}</p>
                      {(f.verbatim_quote || f.reference_entry || f.decision_trace.length > 0) && (
                        <details
                          id={"source-" + f.evidence_id}
                          className="mt-2 rounded-lg border px-3 py-2"
                          style={{ backgroundColor: "var(--bg-elevated)", borderColor: "var(--border-subtle)" }}
                        >
                          <summary className="cursor-pointer font-medium" style={{ color: "var(--status-active)" }}>
                            查看原文短引与核查记录
                          </summary>
                          <div className="mt-2 space-y-2">
                            {f.verbatim_quote && (
                              <blockquote
                                className="rounded-r-md border-l-2 px-2.5 py-1.5 font-serif text-xs leading-relaxed"
                                style={{
                                  borderColor: "var(--status-active)",
                                  backgroundColor: "var(--bg-surface)",
                                  color: "var(--text-primary)",
                                }}
                              >
                                “{f.verbatim_quote}”
                              </blockquote>
                            )}
                            {f.pdf_source && (
                              <div className="break-words text-xs">
                                <p>PDF 核验依据为{f.pdf_source.identity}</p>
                                {f.citation_anchor && <p>正文标记 {f.citation_anchor}</p>}
                                {!!f.pdf_source.versions_without_citation.length && (
                                  <p>在 {f.pdf_source.versions_without_citation.join("、")} 未定位到该引用，证据取自 {f.version_read}。</p>
                                )}
                                <details className="break-all">
                                  <summary className="cursor-pointer">所读 PDF 的 SHA-256</summary>
                                  <code>{f.pdf_source.sha256}</code>
                                </details>
                              </div>
                            )}
                            {f.reference_entry && (
                              <p className="text-[11px] leading-relaxed" style={{ color: "var(--text-muted)" }}>
                                {f.reference_entry}
                              </p>
                            )}
                            {f.decision_trace.length > 0 && (
                              <div className="space-y-1 border-t pt-1.5" style={{ borderColor: "var(--border-subtle)" }}>
                                {f.decision_trace.map((t, i) => (
                                  <div key={i} className="flex flex-wrap items-baseline gap-x-2 text-[11px]">
                                    <span className="font-semibold" style={{ color: "var(--text-primary)" }}>{t.step}</span>
                                    <span>{t.outcome}</span>
                                  </div>
                                ))}
                              </div>
                            )}
                          </div>
                        </details>
                      )}
                      {f.verified_scholars.length > 0 && (
                        <div className="mt-2 flex flex-wrap gap-1.5">
                          {f.verified_scholars.map((c) => (
                            <details
                              key={c.name + c.source_url}
                              className="rounded-lg border px-2.5 py-1 text-[11px]"
                              style={{ backgroundColor: "var(--tint-warning)", borderColor: "var(--border-subtle)" }}
                            >
                              <summary className="cursor-pointer font-medium" style={{ color: "var(--status-amber)" }}>
                                {[c.name, c.role, c.credential].filter(Boolean).join(" · ")}
                              </summary>
                              <div className="mt-1 space-y-1" style={{ color: "var(--text-secondary)" }}>
                                <p>{c.affiliation} · {c.evidence}</p>
                                <a className="inline-flex items-center gap-1 underline" href={c.source_url} target="_blank" rel="noreferrer">
                                  查看头衔来源（仅核实署名）
                                  <ExternalLink className="h-3 w-3" />
                                </a>
                              </div>
                            </details>
                          ))}
                        </div>
                      )}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
}
