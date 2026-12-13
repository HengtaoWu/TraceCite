import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from scholar_agent.agent.agno_team import _unavailable_record
from scholar_agent.agent.decisions import classify_citation_contexts, merge_papers, target_clauses
from scholar_agent.clients.arxiv_client import ArxivClient, arxiv_identifier
from scholar_agent.clients.cache import LocalCache
from scholar_agent.clients.fulltext import FulltextSearch, metadata_key, public_pdf_url, publisher_pdf
from scholar_agent.models import AuthorInfo, CitationIntent, PaperMetadata, ParsedDocument, ParsedSection
from scholar_agent.parser.pdf_parser import find_citation_contexts
from scholar_agent.storage.sqlite_store import ScholarSQLiteStore


class CitationVersionTests(unittest.TestCase):
    def test_openreview_pdf_retains_paper_id(self):
        url = "https://openreview.net/pdf?id=S1efxTVYDr"
        self.assertEqual(public_pdf_url(url), url)
        self.assertEqual(public_pdf_url(url + "#page=2"), url)

    def test_unavailable_preprint_is_recorded_without_using_quota(self):
        target = PaperMetadata(paper_id="10.21437/Interspeech.2022-10466",
                               title="MSDWild: Multi-modal Speaker Diarization Dataset in the Wild")
        citing = PaperMetadata(paper_id="W4415311845", arxiv_id="2506.14427v2",
                               oa_pdf_url="https://arxiv.org/pdf/2506.14427v2",
                               title="M3SD: Multi-modal, Multi-scenario and Multi-language Speaker Diarization Dataset")
        Path(".cache").mkdir(exist_ok=True)
        with TemporaryDirectory(dir=".cache") as folder:
            cache = LocalCache(Path(folder))
            client = ArxivClient(cache)
            with client.client:
                search = FulltextSearch(citing, cache, client, 10, use_arxiv=False).start()
                self.assertIsNone(search.source)
                record = _unavailable_record("E01", target, search, [])
            self.assertFalse(record.valid_citation)
            self.assertFalse(record.include_in_positive_summary)
            self.assertEqual(record.citation_intent, CitationIntent.FULLTEXT_UNAVAILABLE)
            self.assertEqual(record.check_status, "UNAVAILABLE")
            self.assertEqual(record.decision_trace[:-1], search.traces)
            self.assertIn("未取得可读全文", record.rationale)
            store = ScholarSQLiteStore(Path(folder) / "evidence.db")
            store.save_evidence(target.paper_id, citing.paper_id, "rule", record)
            saved = store.query_cached_evidence(target.paper_id, [citing.paper_id], "rule")
            self.assertEqual(saved[citing.paper_id], record)

    def test_published_and_preprint_merge_in_either_order(self):
        title = "CoE-SQL: In-Context Learning for Multi-Turn Text-to-SQL with Chain-of-Editions"
        url = "https://aclanthology.org/2024.naacl-long.361.pdf"
        published = PaperMetadata(paper_id="W4401043809", title=title, doi="10.18653/v1/2024.naacl-long.361",
                                  published_pdf_urls=[url], oa_pdf_url=url)
        preprint = PaperMetadata(paper_id="2405.02712v1", title=title, arxiv_id="2405.02712v1",
                                 oa_pdf_url="https://arxiv.org/pdf/2405.02712v1")
        for pair in ([preprint, published], [published, preprint]):
            combined, = merge_papers(pair, by_title=True)
            self.assertEqual(combined.published_pdf_urls, [publisher_pdf(combined, 5)])
            self.assertEqual(combined.arxiv_id, "2405.02712v1")
            self.assertNotEqual(metadata_key(preprint), metadata_key(combined))

    def test_m3sd_revisions_have_distinct_keys(self):
        title = "M3SD: Multi-modal, Multi-scenario and Multi-language Speaker Diarization Dataset"
        versions = [PaperMetadata(paper_id="W4415311845", title=title,
                                  arxiv_id=arxiv_identifier(f"https://arxiv.org/pdf/2506.14427v{v}.pdf"))
                    for v in (1, 2)]
        self.assertEqual([v.arxiv_id for v in versions], ["2506.14427v1", "2506.14427v2"])
        self.assertNotEqual(metadata_key(versions[0]), metadata_key(versions[1]))

    def test_m3sd_pretraining_is_resource_use(self):
        target = PaperMetadata(paper_id="10.21437/Interspeech.2022-10466",
                               title="MSDWild: Multi-modal Speaker Diarization Dataset in the Wild")
        citing = PaperMetadata(paper_id="W4415311845",
                               title="M3SD: Multi-modal, Multi-scenario and Multi-language Speaker Diarization Dataset")
        pretrain = ("First of all, this paper uses AMI, MISP, MSDWild, AVA-AVD, and other audio-visual "
                    "speaker diarization datasets to pre-train the model.")
        doc = ParsedDocument(pdf_path="2506.14427v2.pdf", version_read="ARXIV_PREPRINT 2506.14427v2", sections=[
            ParsedSection(section_title="D. Pseudo-label Generation", section_category="OTHER", paragraphs=[pretrain]),
            ParsedSection(section_title="II. RELATED WORK", section_category="RELATED_WORK",
                          paragraphs=["MSDWILD [43] dataset is 80 hours of vlog videos crawled from video websites and manually annotated."]),
            ParsedSection(section_title="REFERENCES", section_category="REFERENCES",
                          paragraphs=['- [43] T. Liu, S. Fan, X. Xiang, H. Song, S. Lin, J. Sun, T. Han, S. Chen, B. Yao, S. Liu et al., "Msdwild: Multi-modal speaker diarization dataset in the wild." in INTERSPEECH, 2022, pp. 1476-1480.']),
        ])
        contexts = find_citation_contexts(doc, target)
        self.assertEqual([c.matched_anchor for c in contexts], ["MSDWild", "[43]"])
        chosen, intent, quote, _, included, _ = classify_citation_contexts(target, citing, contexts, None)
        self.assertEqual(intent, CitationIntent.DATA_RESOURCE_REUSE)
        self.assertEqual(quote, pretrain)
        self.assertIn("[43]", chosen.reference_entry)
        self.assertFalse(included)

    def test_preprint_author_year_suffix(self):
        target = PaperMetadata(paper_id="10.18653/v1/2025.findings-acl.115", year=2025,
                               title="SLAM-Omni: Timbre-Controllable Voice Interaction System with Single-Stage Training",
                               authors=[AuthorInfo(name="Wenxi Chen")])
        doc = ParsedDocument(pdf_path="W7117257722_oa.pdf", version_read="OA_PDF", sections=[
            ParsedSection(section_title="1 Introduction", section_category="INTRODUCTION", paragraphs=[
                "However, existing joint speech-text models face critical challenges: (1) the temporal resolution mismatch between speech tokens (typically 25Hz) and text tokens (approximately 3Hz) (Chen et al., 2024a) dilutes semantic information",
            ]),
            ParsedSection(section_title="3.1 Experimental Setup", section_category="EXPERIMENTS",
                          paragraphs=["we use VoiceBench (Chen et al., 2024b) and OpenAudioBench 4 ."]),
            ParsedSection(section_title="References", section_category="REFERENCES", paragraphs=[
                "- Wenxi Chen, Ziyang Ma, Ruiqi Yan, Yuzhe Liang, Xiquan Li, Ruiyang Xu, Zhikang Niu, Yanqiao Zhu, Yifan Yang, Zhanxun Liu, et al. Slam-omni: Timbre-controllable voice interaction system with singlestage training. arXiv preprint arXiv:2412.15649, 2024a.",
            ]),
        ])
        ctx, = find_citation_contexts(doc, target)
        self.assertIn("2024a", ctx.matched_anchor)

    def test_grouped_citation_is_not_independent_support(self):
        target = PaperMetadata(paper_id="2204.00768", arxiv_id="2204.00768",
                               title="VQTTS: High-Fidelity Text-to-Speech Synthesis with Self-Supervised VQ Acoustic Feature")
        doc = ParsedDocument(pdf_path="W4380714711_arxiv.pdf", version_read="ARXIV_PREPRINT", sections=[
            ParsedSection(section_title="2 Related Work", section_category="RELATED_WORK", paragraphs=[
                "Recent advancements have proven the effectiveness of large-scale self-supervised speech language models (SLMs) in enhancing text-tospeech (TTS) quality [34, 35, 36, 37] and speaker adaptation [8, 38, 29, 39].",
            ]),
            ParsedSection(section_title="References", section_category="REFERENCES", paragraphs=[
                "- [34] Chenpeng Du, Yiwei Guo, Xie Chen, and Kai Yu. VQTTS: High-Fidelity Text-to-Speech Synthesis with Self-Supervised VQ Acoustic Feature. arXiv preprint arXiv:2204.00768, 2022.",
            ]),
        ])
        ctx, = find_citation_contexts(doc, target)
        self.assertEqual(ctx.matched_anchor, "[34, 35, 36, 37]")
        self.assertEqual(target_clauses(ctx), [])
