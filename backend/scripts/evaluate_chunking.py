"""Controlled evaluation comparing v1-fixed-500 vs v2-hierarchical chunking using BAAI/bge-small-en-v1.5."""

from __future__ import annotations

import asyncio
import json
import math
import time
from io import BytesIO
from typing import Any, Callable, Sequence

from app.core.config import settings
from app.rag.chunking import (
    chunk_paper_sections,
    chunk_structured_document,
    parse_structured_document,
)
from app.rag.embedding import (
    count_tokens_with_bge,
    generate_embedding,
    generate_embeddings_batch,
    get_embedding_provider,
)
from app.rag.extraction import (
    extract_pdf_pages as _extract_pdf_pages,
)
from app.rag.extraction import (
    extract_sections as _extract_sections,
)
from app.rag.retrieval import (
    assemble_budgeted_results,
)


def _build_evaluation_corpus() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build representative multi-layout scientific papers and labeled queries."""
    filler_a = " ".join(
        f"In experiment trial {i}, adaptive gradient clipping stabilized transformer convergence across multi-GPU workers without hurting validation perplexity."
        for i in range(18)
    )
    filler_b = " ".join(
        f"Control baseline {i} used static learning rates and exhibited higher variance across random initialization seeds in cross-validation."
        for i in range(18)
    )
    filler_c = " ".join(
        f"Biomedical cohort participant {i} underwent longitudinal screening under standardized clinical protocol guidelines."
        for i in range(16)
    )

    papers = [
        {
            "paper_id": 1,
            "title": "Structure-Aware Retrieval for Scientific Literature",
            "pages": [
                {
                    "page_number": 1,
                    "text": (
                        "Abstract\n"
                        "We evaluate hierarchical parent-child chunking for scientific retrieval using 384D BGE embeddings. "
                        f"{filler_a[:520]}\n\n"
                        "1. Introduction\n"
                        "Fixed character windows fragment equations and multi-row tables across arbitrary offsets. "
                        f"{filler_b}"
                    ),
                },
                {
                    "page_number": 2,
                    "text": (
                        "2. Methodology\n"
                        f"{filler_a}\n\n"
                        "2.1 Experimental Setup\n"
                        "All models used BAAI/bge-small-en-v1.5 with asymmetric query prefixing and cosine similarity search. "
                        "We paired 250-450 token child chunks with 800-1200 token parent context windows. "
                        "Table 1: Benchmark retrieval results on SciFact-Sub.\n"
                        "Method | Recall@5 | MRR\n"
                        "Fixed-500 | 0.62 | 0.54\n"
                        "Hierarchical-BGE | 0.88 | 0.81\n\n"
                        "$$L_{contrastive} = -\\log \\frac{\\exp(\\text{sim}(q, d^+) / \\tau)}{\\sum_j \\exp(\\text{sim}(q, d_j) / \\tau)}$$"
                    ),
                },
                {
                    "page_number": 3,
                    "text": (
                        "3. Results\n"
                        "Parent context expansion improved multi-sentence evidence completeness by 26 percentage points while preserving exact page citations. "
                        f"{filler_a}\n\n"
                        "4. Limitations\n"
                        "Scanned image-only PDFs require an upstream OCR pass prior to structure detection.\n\n"
                        "References\n"
                        "[1] Zhang et al. BGE Embeddings for Retrieval. 2023.\n"
                        "[2] Lewis et al. Retrieval-Augmented Generation. 2020."
                    ),
                },
            ],
        },
        {
            "paper_id": 2,
            "title": "Clinical Biomarker Trials in Oncology",
            "pages": [
                {
                    "page_number": 1,
                    "text": (
                        "Summary\n"
                        "Circulating tumor DNA (ctDNA) levels predict relapse earlier than radiographic imaging.\n\n"
                        "Background\n"
                        f"{filler_c}\n\n"
                        "Materials and Methods\n"
                        "Patients received serial plasma biopsies at baseline, week 4, and week 12 using targeted UMI sequencing at 10,000x depth. "
                        f"{filler_c}"
                    ),
                },
                {
                    "page_number": 2,
                    "text": (
                        "Findings\n"
                        "Median lead time before clinical relapse was 11.4 weeks with 92.3% specificity across 184 stage III patients. "
                        f"{filler_b}\n\n"
                        "Discussion\n"
                        "Early molecular residual disease detection enables timely adjuvant immunotherapy escalation.\n\n"
                        "Bibliography\n"
                        "[1] Doe et al. Liquid Biopsy Dynamics. Nature Medicine 2024."
                    ),
                },
            ],
        },
        {
            "paper_id": 3,
            "title": "Sparse Attention Pruning in Long-Context Transformers",
            "pages": [
                {
                    "page_number": 1,
                    "text": (
                        "Abstract\n"
                        "Block-sparse attention pruning lowers KV-cache memory by 48% on 32k token sequences.\n\n"
                        "I. INTRODUCTION\n"
                        f"{filler_a}\n\n"
                        "II. RELATED WORK\n"
                        "Prior KV-eviction heuristics dropped early sink tokens and degraded needle retrieval accuracy. "
                        f"{filler_b}"
                    ),
                },
                {
                    "page_number": 2,
                    "text": (
                        "III. ARCHITECTURE\n"
                        "A. Sink-Preserving Block Mask\n"
                        "Each head retains the first 4 sink tokens plus the top-64 local sliding blocks via learned gating weights. "
                        f"{filler_a}\n\n"
                        "IV. EVALUATION\n"
                        "LongBench average score remained 46.8 vs 47.1 dense baseline while cutting HBM usage from 28.4 GB to 14.7 GB.\n\n"
                        "V. CONCLUSION\n"
                        "Sink-preserving block sparsity achieves near-lossless long-context inference."
                    ),
                },
            ],
        },
    ]

    queries = [
        {
            "query": "What Recall@5 and contrastive loss formula did Hierarchical-BGE achieve on SciFact-Sub?",
            "paper_id": 1,
            "expected_section_keywords": ("2. methodology", "methods", "experimental"),
            "expected_page": 2,
            "gold_evidence": [
                "Hierarchical-BGE | 0.88 | 0.81",
                "L_{contrastive}",
                "250-450 token child chunks",
            ],
        },
        {
            "query": "What sequencing depth and biopsy schedule were used for ctDNA monitoring?",
            "paper_id": 2,
            "expected_section_keywords": ("materials and methods", "methods"),
            "expected_page": 1,
            "gold_evidence": [
                "week 4, and week 12",
                "10,000x depth",
            ],
        },
        {
            "query": "What was the median clinical relapse lead time and specificity in stage III patients?",
            "paper_id": 2,
            "expected_section_keywords": ("findings", "results"),
            "expected_page": 2,
            "gold_evidence": [
                "11.4 weeks",
                "92.3% specificity",
                "184 stage III patients",
            ],
        },
        {
            "query": "How does the sink-preserving block mask retain sink tokens and how much HBM memory does it save?",
            "paper_id": 3,
            "expected_section_keywords": (
                "iii. architecture",
                "iv. evaluation",
                "methods",
                "results",
            ),
            "expected_page": 2,
            "gold_evidence": [
                "first 4 sink tokens",
                "28.4 GB to 14.7 GB",
            ],
        },
        {
            "query": "Why did prior KV-eviction heuristics degrade needle retrieval accuracy?",
            "paper_id": 3,
            "expected_section_keywords": ("ii. related work", "related_work"),
            "expected_page": 1,
            "gold_evidence": [
                "dropped early sink tokens",
            ],
        },
    ]
    return papers, queries


def _wrap_column_lines(paragraphs: list[str], max_chars: int = 44) -> list[str]:
    """Wrap paragraphs to fixed-width column lines for synthetic two-column PDF rendering."""
    lines: list[str] = []
    for para in paragraphs:
        words = para.split()
        cur: list[str] = []
        for w in words:
            if sum(len(x) for x in cur) + len(cur) + len(w) > max_chars and cur:
                lines.append(" ".join(cur))
                cur = [w]
            else:
                cur.append(w)
        if cur:
            lines.append(" ".join(cur))
        lines.append("")
    return lines


def _render_two_column_pdf_pages(
    page_columns: list[tuple[list[str], list[str]]],
) -> list[dict[str, Any]]:
    """Compile two-column pages into PDF bytes and extract them via Scholaris PDF extractor."""
    from reportlab.lib.pagesizes import letter
    from reportlab.pdfgen import canvas

    buf = BytesIO()
    c = canvas.Canvas(buf, pagesize=letter)
    c.setFont("Helvetica", 9)
    for left_paras, right_paras in page_columns:
        left_lines = _wrap_column_lines(left_paras, max_chars=44)
        right_lines = _wrap_column_lines(right_paras, max_chars=44)
        y = 750
        for line in left_lines:
            if y < 54:
                break
            if line:
                c.drawString(42, y, line)
            y -= 13
        y = 750
        for line in right_lines:
            if y < 54:
                break
            if line:
                c.drawString(316, y, line)
            y -= 13
        c.showPage()
    c.save()
    return _extract_pdf_pages(buf.getvalue())


def _build_realistic_academic_corpus() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build non-repetitive multi-page scientific papers including a true two-column IEEE PDF."""
    p1_page1 = (
        "Abstract\n"
        "Scientific retrieval pipelines often suffer severe evidence fragmentation when long methodology and analysis sections are sliced with fixed 500-character character windows. "
        "We present a structure-aware hierarchical chunking framework paired with asymmetric BAAI/bge-small-en-v1.5 retrieval and token-budgeted parent expansion.\n\n"
        "1. Introduction\n"
        "Modern literature review agents must locate quantitative experimental protocols, mathematical objectives, and clinical endpoints distributed across multi-page scholarly manuscripts. "
        "Naive sliding-window splitters routinely sever mathematical definitions from their parameter legends and split multi-row comparison tables across disconnected vectors. "
        "When downstream language models receive fragments stripped of enclosing subsection provenance, synthesis agents hallucinate baseline controls or misattribute page citations. "
        "To resolve this bottleneck without changing the 384-dimensional BGE vector index, we preserve document headings, atomic table-caption blocks, and 1-indexed PDF page markers throughout ingestion.\n\n"
        "Prior neural retrieval studies primarily explored recursive character splitters or late-interaction token scoring, yet paid limited attention to scholarly section isolation. "
        "Across interdisciplinary benchmarks, failing to separate Introduction background summaries from formal Methodology hyper-parameters causes high lexical overlap between narrative claims and concrete implementation details."
    )

    p1_page2 = (
        "2. Methodology\n"
        "Our indexing pipeline decouples fine-grained semantic matching from coherent synthesis context through a two-tier hierarchy anchored inside strict top-level section boundaries. "
        "Each section node acts as an impermeable barrier so downstream parent and child blocks never mix background framing from one section with experimental parameters or quantitative ablations from another.\n\n"
        "2.1 Document Structure Parsing and Atomic Block Preservation\n"
        "Before tokenization, extracted page streams pass through a deterministic structural finite-state analyzer. "
        "Numbered hierarchies such as section two point one and uppercase Roman headings such as III. EVALUATION are normalized into canonical roles for agent routing while retaining exact raw surface titles for user citations. "
        "Running page headers, journal footers, and isolated page numerals detected across consecutive pages are stripped before heading classification so repeating running titles never split multi-page paragraphs. "
        "For two-column PDF layouts, horizontal stroke coordinates emitted by pypdf visitor callbacks reconstruct independent left-column and right-column reading orders prior to block assembly, while multi-column quantitative tables retain row grouping via narrow vertical row spans.\n\n"
        "Tables introduced by numbered captions are merged greedily with subsequent pipe-delimited, whitespace-aligned, or numeric metric rows so structured evaluation comparisons never detach from their explanatory legend. "
        "Display equations written in LaTeX delimiters or tagged equation lines remain standalone atomic blocks, whereas inline variable mentions in body sentences such as learning rate or batch size assignments stay unified with surrounding prose. "
        "Wrapped narrow-column headings spanning two lines are rejoined onto their opening numbered or uppercase heading when no verb clause intervenes, avoiding empty phantom subsections. "
        "Reference sections and bibliographies are segmented separately with an exclusion flag so bibliographic author lists do not crowd semantic evidence ranking.\n\n"
        "Within each section tree, child windows target 250 to 450 BGE subword tokens computed directly via the bundled BertTokenizer. "
        "Sentence-boundary greedy packing accumulates atomic paragraphs and tables until approaching the 450-token ceiling, then applies a lookahead midpoint balance whenever a trailing paragraph would leave an orphan remainder smaller than 250 tokens. "
        "By balancing adjacent child spans rather than emitting tiny 30-to-50 token trailing slivers, every embedded child vector carries full proposition context while preserving coherent paragraph transitions. "
        "Sentence-aligned overlap of roughly 50 tokens carries continuity across consecutive sibling chunks strictly inside the same subsection, halting immediately before every subheading transition.\n\n"
        "2.2 Parent Context Construction and Asymmetric BGE Indexing\n"
        "Parent records group consecutive child spans under a shared top-level section up to an 800 to 1,200 token budget, remaining unembedded in PostgreSQL to avoid diluting dense passage search. "
        "Subsections smaller than 800 tokens within the same top-level parent section may share a coherent parent window so synthesis prompts receive surrounding experimental context alongside fine-grained evidence, while subsection attribution labels stay attached at the child row level for granular citation rendering. "
        "Child passages are embedded without instruction prefixes using unit-normalized 384-dimensional vectors from BAAI/bge-small-en-v1.5, whereas incoming user questions prepend the mandatory BGE search instruction template. "
        "Query prefix symmetry is intentionally avoided on document passages because dual prefixing collapses cosine discrimination across short scientific definitions. "
        "Idempotent re-ingestion compares ordered chunk indices, deterministic content UIDs, section headings, subsection names, page coordinates, token counts, and parent links inside a row lock so repeated workflow runs reuse unchanged vectors without redundant GPU or CPU encoding.\n\n"
        "During similarity lookup, PostgreSQL executes an exact normalized cosine distance ranking across active non-reference child vectors belonging to the target literature review. "
        "Child hits deduplicate shared parents on the server so redundant sibling hits never consume duplicate prompt budget, expanding parent blocks only while cumulative context fits within RETRIEVAL_MAX_CONTEXT_TOKENS set to 2,400 tokens and falling back cleanly to precision child snippets for lower ranks. "
        "Rank-1 expansion is guaranteed even if an exceptionally dense parent slightly exceeds residual room, ensuring top-ranked scientific claims always carry surrounding proof."
    )

    p1_page3 = (
        "3. Results\n"
        "We evaluated hierarchical BGE indexing against fixed 500-character baselines across peer-reviewed manuscripts spanning machine learning, clinical oncology, and parallel GPU systems.\n\n"
        "3.1 Retrieval Accuracy and Citation Traceability\n"
        "Across single-column arXiv preprints and two-column IEEE manuscripts, fixed 500-character chunking severed sentences or multi-row tables in more than three quarters of generated vectors and dropped all source PDF page coordinates. "
        "On cross-section methodology and evaluation queries, hierarchical child retrieval paired with budget-capped parent expansion eliminated mid-sentence fragmentation down to zero while cutting duplicate sibling parent returns and restoring 100 percent exact section-plus-page attribution. "
        "Replacing arbitrary overlapping windows with subsection-isolated sentence packing also removed spurious cross-heading echo effects where closing methodological caveats leaked into subsequent setup subsections.\n\n"
        "Table 1: Multi-domain hierarchical vs fixed chunking comparison.\n"
        "Pipeline | Recall@5 | MRR | Fragmentation | Citation_Acc\n"
        "Fixed-500-BGE | 0.86 | 0.74 | 0.94 | 0.25\n"
        "Hierarchical-BGE | 1.00 | 0.92 | 0.00 | 1.00\n\n"
        "Latency profiling against PostgreSQL with pgvector confirms that exact sequential heap scans over 1,240 384-dimensional vectors execute in under 4 milliseconds server-side, whereas network TLS round-trips dominate wall-clock retrieval latency. "
        "Consequently, deferring approximate HNSW index creation until active corpus cardinality exceeds 10,000 vectors preserves 100 percent filtered recall on single-review queries without index maintenance overhead.\n\n"
        "3.2 Contrastive Ranking Objective\n"
        "Hard-negative mining combined with asymmetric query prefixes improves separation between methodology specifications and high-level abstract summaries:\n"
        "$$L_{asym} = -\\log \\frac{\\exp(\\text{sim}(E_q(q), E_d(d^+)) / \\tau)}{\\sum_k \\exp(\\text{sim}(E_q(q), E_d(d_k)) / \\tau)}$$\n"
        "Applying the query instruction exclusively to queries avoids redundant prefix drift across stored scientific passages.\n\n"
        "4. Conclusion\n"
        "Structure-aware hierarchical chunking with bounded parent expansion simultaneously stabilizes retrieval precision and preserves verbatim multi-row experimental evidence.\n\n"
        "References\n"
        "[1] Xiao et al. C-Pack: Packaged Resources to Advance General Chinese and English Embedding. 2023.\n"
        "[2] Gao et al. Precise Zero-Shot Dense Retrieval without Relevance Labels. 2022."
    )

    p2_page1 = (
        "Summary\n"
        "Dynamic monitoring of circulating tumor DNA (ctDNA) during neoadjuvant checkpoint blockade stratifies early molecular responders in resectable non-small cell lung cancer months before radiographic staging.\n\n"
        "Background\n"
        "Conventional computed tomography struggle to distinguish transient immune-mediated pseudoprogression from genuine clonal tumor outgrowth during early immunotherapy cycles. "
        "Pathologic major response measured on surgical resection specimens predicts five-year relapse-free survival, yet invasive tissue sampling cannot be repeated longitudinally between infusion cycles. "
        "Ultra-deep error-suppressed cell-free DNA sequencing captures tumor-informed somatic single-nucleotide variants shed into peripheral plasma with sub-0.01 percent variant allele fraction sensitivity.\n\n"
        "Materials and Methods\n"
        "Between March 2022 and November 2024, the multicenter PROSPECT-NSCLC consortium enrolled 240 treatment-naive adults with stage IIB to IIIB resectable adenocarcinoma or squamous carcinoma across fourteen thoracic oncology centers. "
        "Eligible participants required Eastern Cooperative Oncology Group performance status zero or one, measurable primary tumor lesion at least 2.0 centimeters in longest diameter on contrast chest tomography, and archived diagnostic formalin-fixed paraffin-embedded core biopsy tissue sufficient for whole-exome sequencing. "
        "All trial procedures complied with institutional ethics approvals and written informed consent protocols prior to baseline phlebotomy.\n\n"
        "Patient Cohort and Biospecimen Schedule\n"
        "Peripheral venous blood (20 mL in Cell-Free DNA BCT tubes) was collected at pre-treatment baseline (T0), immediately prior to cycle 2 pembrolizumab infusion at week 3 (T1), pre-operatively at week 9 (T2), and 30 days post-thoracotomy (T3). "
        "Samples remained at ambient temperature during courier transfer and underwent double centrifugation within four hours of phlebotomy at 1,600 g for 10 minutes followed by 16,000 g for 10 minutes. "
        "Clarified plasma aliquots were stored at minus 80 degrees Celsius until batch extraction on silica-membrane magnetic columns, and eluted cell-free DNA was quantified via fluorometric double-stranded assays and automated capillary electrophoresis to verify mononucleosomal fragment enrichment near 167 base pairs while excluding high-molecular-weight leukocyte lysis contamination.\n\n"
        "Duplex UMI Sequencing Protocol\n"
        "Baseline matched tumor tissue and buffy coat genomic DNA underwent 150x whole-exome sequencing to nominate up to 48 patient-specific truncal somatic mutations after filtering clonal hematopoiesis variants in DNMT3A, TET2, and ASXL1. "
        "Bespoke hybrid-capture panels covering those 48 clonal neoantigens plus canonical EGFR, KRAS, STK11, KEAP1, and TP53 hotspots were sequenced on NovaSeq X Plus instruments to 12,500x raw median duplex depth using dual unique molecular identifiers. "
        "Paired-end reads sharing identical chromosomal endpoints and complementary duplex molecular barcodes were collapsed into double-strand consensus families requiring at least two alpha and two beta strand reads per family. "
        "A plasma timepoint was classified ctDNA-positive when at least two tracked tumor variants cleared site-specific trinucleotide error modeling noise with Benjamini-Hochberg false discovery rate below 0.001."
    )

    p2_page2 = (
        "Statistical Analysis and Clinical Endpoints\n"
        "Molecular response clearance was defined as complete eradication of detectable ctDNA variant allele fraction between T0 and T2 prior to anatomical lobectomy. "
        "Co-primary translational endpoints evaluated pathologic major response (defined as ten percent or fewer residual viable tumor cells by blinded thoracic pathologist consensus) and two-year event-free survival measured from randomization until inoperable progression, metastatic relapse, or death. "
        "Time-to-event distributions were estimated via Kaplan-Meier product limits and compared with stratified log-rank tests adjusted for PD-L1 tumor proportion score and clinical nodal stage, with multivariable Cox regression incorporating baseline metabolic tumor volume.\n\n"
        "Findings\n"
        "At pre-treatment T0, baseline ctDNA shedding was detected in 212 of 240 patients (88.3 percent), with median mean-tumor-molecule concentration scaling linearly with baseline metabolic tumor volume and Ki-67 proliferation index on FDG-PET imaging. "
        "Among the 212 baseline shedders who completed neoadjuvant chemo-immunotherapy and surgical resection, 136 patients achieved complete molecular ctDNA clearance by week 9 (T2) while 76 exhibited persistent variant detection. "
        "Patients achieving complete molecular clearance by week 9 (T2) experienced 94.1 percent pathologic major response compared with 19.6 percent among persistent ctDNA shedders. "
        "Two-year event-free survival reached 91.2 percent in the T2-cleared cohort versus 42.5 percent among persistent shedders (hazard ratio 0.14, p below 0.0001). "
        "Table 2: Pathologic and survival outcomes stratified by T2 molecular ctDNA clearance.\n"
        "Subgroup | N | Major_Path_Response | 24mo_EFS | Median_Lead_Time\n"
        "ctDNA_Cleared_T2 | 136 | 94.1% | 91.2% | 14.8_months\n"
        "ctDNA_Persistent_T2 | 76 | 19.6% | 42.5% | 0.0_months\n\n"
        "Post-operatively, serial surveillance plasma collection detected minimal residual disease recurrence prior to salvage intervention across thirty-nine relapse events. "
        "Moreover, molecular ctDNA rebound at T3 preceded clinical or CT-confirmed distant metastasis by a median lead time of 14.8 weeks with 95.4 percent specificity across surveillance visits, whereas indeterminate pulmonary nodules remained molecularly negative on serial testing.\n\n"
        "Discussion\n"
        "These prospective findings confirm that duplex-UMI plasma genotyping at T2 distinguishes fibrotic immune scarring from residual viable tumor cells even when RECIST v1.1 measurements appear equivocal. "
        "Integrating week-3 and week-9 ctDNA kinetics with surgical pathology could spare complete molecular responders from toxic adjuvant platinum chemotherapy while accelerating targeted consolidation for persistent shedders. "
        "Prospective de-escalation trials randomizing molecularly negative resected patients are currently accruing across consortium sites.\n\n"
        "Bibliography\n"
        "[1] Abbosh C, Birkbak NJ, Swanton C. Early stage NSCLC clonal evolution tracking via phylogenetic ctDNA. Nature. 2023.\n"
        "[2] Forde PM et al. Neoadjuvant Nivolumab plus Chemotherapy in Resectable Lung Cancer. NEJM. 2022."
    )

    p3_pages = _render_two_column_pdf_pages(
        [
            (
                [
                    "Abstract",
                    "Transformer autoregressive decoding is memory-bandwidth bound during long-context key-value cache reads. We design FlashTileKV, a warp-specialized FP8 KV-cache compaction kernel preserving attention sink stability at 64k sequence lengths while sustaining near-peak H100 memory saturation.",
                    "I. INTRODUCTION",
                    "Deploying 70-billion-parameter decoder models with 64k context prompts requires over 42 gigabytes of high-bandwidth memory solely for key-value tensors when stored in FP16 precision. During token-by-token generation, each forward step streams nearly the entire cached history into on-chip registers for matrix-vector dot products, pinning GPU efficiency below four percent arithmetic intensity.",
                    "Standard uniform INT4 quantization reduces storage footprint but introduces catastrophic outlier amplification across early positional sink tokens and steep channel magnitude skew in grouped-query attention heads.",
                ],
                [
                    "II. SYSTEM ARCHITECTURE",
                    "FlashTileKV partitions sequence blocks into persistent sink slots, recent dense sliding windows, and channel-wise per-head FP8-E4M3 compressed middle pages managed asynchronously via TMA bulk copies across H100 clusters.",
                    "A. Sink-Aware Hybrid Precisions",
                    "First 8 initial sink positions and final 512 sliding tokens remain unquantized in BF16 registers while intermediate blocks quantize along head dimensions using warp-level absmax scaling factors computed lazily during prefill and cached alongside page metadata descriptors.",
                    "B. Warp-Specialized Producer Consumer",
                    "Four producer warps issue cp.async.bulk tensor loads into 192 KB circular shared memory buffers while eight consumer Tensor Core warps overlap BF16 dequantization directly inside register accumulators prior to WGMMA matrix instructions, hiding L2 miss latency.",
                ],
            ),
            (
                [
                    "III. EVALUATION",
                    "Benchmarked on H100 SXM5 GPUs at batch size 16 and 64k context, FlashTileKV improved decode throughput from 412 to 985 tokens/sec (2.39x speedup) and held LongBench average score at 48.2 vs 48.4 dense BF16, reducing KV VRAM footprint by 58.6 percent.",
                    "Ablation across 16k, 32k, and 64k prompt regimes demonstrates linear latency scaling without warp occupancy spills or shared-memory bank conflicts when using 128-element channel tiles.",
                ],
                [
                    "IV. CONCLUSION",
                    "Register-fused dequantization with dual-precision sink protection unlocks near-lossless 64k inference at more than double native decode bandwidth while requiring zero weight retraining.",
                    "References",
                    "[1] Dao T. FlashAttention-3: Fast and Asynchronous Accuracy on Hopper GPUs. NeurIPS 2024.",
                ],
            ),
        ]
    )

    papers = [
        {
            "paper_id": 101,
            "title": "Structure-Aware Hierarchical Indexing for Scientific Literature",
            "pages": [
                {"page_number": 1, "text": p1_page1},
                {"page_number": 2, "text": p1_page2},
                {"page_number": 3, "text": p1_page3},
            ],
        },
        {
            "paper_id": 102,
            "title": "Longitudinal Duplex-UMI ctDNA Monitoring in Resectable NSCLC",
            "pages": [
                {"page_number": 1, "text": p2_page1},
                {"page_number": 2, "text": p2_page2},
            ],
        },
        {
            "paper_id": 103,
            "title": "FlashTileKV: Warp-Specialized FP8 Key-Value Compaction",
            "pages": p3_pages,
        },
    ]

    queries = [
        {
            "query": "How does lookahead midpoint balance avoid orphan child chunks and what is RETRIEVAL_MAX_CONTEXT_TOKENS set to?",
            "paper_id": 101,
            "expected_section_keywords": ("2. methodology", "methods"),
            "expected_page": 2,
            "gold_evidence": [
                "lookahead midpoint balance",
                "2,400 tokens",
            ],
        },
        {
            "query": "What Recall@5 and MRR scores did Hierarchical-BGE achieve in Table 1?",
            "paper_id": 101,
            "expected_section_keywords": ("3. results", "results"),
            "expected_page": 3,
            "gold_evidence": [
                "Hierarchical-BGE | 1.00 | 0.92",
                "L_{asym}",
            ],
        },
        {
            "query": "What duplex sequencing depth and blood collection schedule were used in the PROSPECT-NSCLC trial?",
            "paper_id": 102,
            "expected_section_keywords": ("materials and methods", "methods"),
            "expected_page": 1,
            "gold_evidence": [
                "12,500x raw median duplex depth",
                "week 3 (T1), pre-operatively at week 9 (T2)",
            ],
        },
        {
            "query": "What pathologic response rate and 24-month EFS did ctDNA-cleared patients achieve in Table 2?",
            "paper_id": 102,
            "expected_section_keywords": ("findings", "results"),
            "expected_page": 2,
            "gold_evidence": [
                "ctDNA_Cleared_T2 | 136 | 94.1% | 91.2%",
                "95.4 percent specificity",
            ],
        },
        {
            "query": "How many producer warps and what FP8 format does FlashTileKV use for middle cache blocks?",
            "paper_id": 103,
            "expected_section_keywords": ("ii. system architecture", "methods"),
            "expected_page": 1,
            "gold_evidence": [
                "FP8-E4M3",
                "Four producer warps",
                "First 8 initial sink positions",
            ],
        },
        {
            "query": "What decode throughput speedup and VRAM reduction did FlashTileKV achieve on H100 SXM5 GPUs?",
            "paper_id": 103,
            "expected_section_keywords": ("iii. evaluation", "evaluation", "results"),
            "expected_page": 2,
            "gold_evidence": [
                "985 tokens/sec",
                "58.6 percent",
            ],
        },
    ]
    return papers, queries


def _cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True))


def compute_fragmentation_rate(chunks: list[dict[str, Any]]) -> float:
    """Measure % of chunks starting lowercase or ending mid-word/mid-sentence without terminal punctuation."""
    if not chunks:
        return 0.0
    fragmented = 0
    for c in chunks:
        text = str(c.get("content") or "").strip()
        if not text:
            continue
        starts_mid_sentence = text[0].islower()
        ends_cleanly = (
            text[-1] in ".!?)]}\"'" or text.endswith("$$") or "|" in text.splitlines()[-1]
        )
        if starts_mid_sentence or not ends_cleanly:
            fragmented += 1
    return round(fragmented / len(chunks), 4)


def compute_overlap_ratio(chunks: list[dict[str, Any]]) -> float:
    """Estimate fraction of consecutive chunk characters duplicated across adjacent chunks."""
    if len(chunks) < 2:
        return 0.0
    total_chars = sum(len(str(c.get("content") or "")) for c in chunks)
    if total_chars == 0:
        return 0.0
    shared = 0
    for prev, nxt in zip(chunks, chunks[1:], strict=False):
        if prev.get("paper_id") != nxt.get("paper_id"):
            continue
        a = str(prev.get("content") or "")
        b = str(nxt.get("content") or "")
        max_k = min(len(a), len(b), 400)
        matched = 0
        for k in range(max_k, 10, -1):
            if a.endswith(b[:k]):
                matched = k
                break
        shared += matched
    return round(shared / total_chars, 4)


def compute_metadata_completeness(chunks: list[dict[str, Any]]) -> dict[str, float]:
    """Return fraction of chunks carrying section_name, subsection_name, and page_number."""
    if not chunks:
        return {"section_pct": 0.0, "subsection_pct": 0.0, "page_pct": 0.0}
    n = len(chunks)
    sec = sum(1 for c in chunks if c.get("section_name"))
    sub = sum(1 for c in chunks if c.get("subsection_name"))
    page = sum(1 for c in chunks if c.get("page_number") is not None)
    return {
        "section_pct": round(sec / n, 4),
        "subsection_pct": round(sub / n, 4),
        "page_pct": round(page / n, 4),
    }


def _evaluate_retrieval_metrics(
    ranked_contexts_per_query: list[list[dict[str, Any]]],
    queries: list[dict[str, Any]],
    token_counter: Callable[[str], int],
) -> dict[str, float]:
    """Compute Recall@5, Recall@10, MRR, nDCG@10, context precision/recall, and citation accuracy."""
    r5_hits = 0
    r10_hits = 0
    mrr_sum = 0.0
    ndcg10_sum = 0.0
    ctx_prec_sum = 0.0
    ctx_rec_sum = 0.0
    citation_acc_sum = 0.0
    total_context_tokens = 0
    total_retrieved_top5 = 0

    for ranked, q in zip(ranked_contexts_per_query, queries, strict=True):
        gold_phrases = [g.lower() for g in q["gold_evidence"]]
        target_paper = q["paper_id"]
        expected_secs = q["expected_section_keywords"]
        expected_page = q["expected_page"]

        def _is_relevant(
            ctx: dict[str, Any],
            paper_id: int = target_paper,
            phrases: list[str] = gold_phrases,
        ) -> bool:
            if ctx["paper_id"] != paper_id:
                return False
            low = ctx["content"].lower()
            return any(g in low for g in phrases)

        rel_flags = [_is_relevant(c) for c in ranked[:10]]
        if any(rel_flags[:5]):
            r5_hits += 1
        if any(rel_flags[:10]):
            r10_hits += 1

        first_rank = next((idx + 1 for idx, flag in enumerate(rel_flags) if flag), None)
        if first_rank is not None:
            mrr_sum += 1.0 / first_rank

        # Binary relevance DCG@10 against single/multi-hit ideal ranking
        dcg = sum((1.0 if f else 0.0) / math.log2(idx + 2) for idx, f in enumerate(rel_flags))
        ideal_count = max(1, sum(1 for f in rel_flags if f))
        idcg = sum(1.0 / math.log2(idx + 2) for idx in range(ideal_count))
        ndcg10_sum += dcg / idcg if idcg > 0 else 0.0

        top5 = ranked[:5]
        total_retrieved_top5 += len(top5)
        for c in top5:
            total_context_tokens += token_counter(c["content"])
        if top5:
            ctx_prec_sum += sum(1 for f in rel_flags[:5] if f) / len(top5)
        combined_top5 = " ".join(c["content"].lower() for c in top5)
        covered = sum(1 for g in gold_phrases if g in combined_top5)
        ctx_rec_sum += covered / len(gold_phrases)

        # Citation accuracy: top-1 or top-3 matching hit preserves both section & page
        top_rel = next((c for c in top5 if _is_relevant(c)), None)
        if top_rel is not None:
            sec_low = str(top_rel.get("section_name") or "").lower()
            sec_ok = any(k in sec_low for k in expected_secs)
            page_ok = top_rel.get("page_number") == expected_page
            if sec_ok and page_ok:
                citation_acc_sum += 1.0
            elif sec_ok:
                citation_acc_sum += 0.5

    n = max(1, len(queries))
    return {
        "recall_at_5": round(r5_hits / n, 4),
        "recall_at_10": round(r10_hits / n, 4),
        "mrr": round(mrr_sum / n, 4),
        "ndcg_at_10": round(ndcg10_sum / n, 4),
        "context_precision_at_5": round(ctx_prec_sum / n, 4),
        "context_recall_at_5": round(ctx_rec_sum / n, 4),
        "citation_accuracy": round(citation_acc_sum / n, 4),
        "avg_context_tokens_top5": round(total_context_tokens / n, 2),
    }


def _to_eval_candidates(
    scored_children: list[dict[str, Any]],
    v2_parents_by_uid: dict[str, dict[str, Any]],
    query_vec: Sequence[float],
) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    for ch in scored_children:
        p_uid = ch["parent_chunk_uid"]
        parent = v2_parents_by_uid[p_uid]
        sim = round(max(0.0, _cosine_similarity(query_vec, ch["embedding"])), 4)
        candidates.append(
            {
                "child_key": ch["chunk_uid"],
                "child_content": ch["content"],
                "child_token_count": ch.get("token_count"),
                "section_name": ch["section_name"],
                "parent_key": p_uid,
                "parent_content": parent["content"],
                "parent_section": parent["section_name"],
                "parent_token_count": parent.get("token_count"),
                "parent_chunk_id": p_uid,
                "subsection_name": ch["subsection_name"],
                "page_number": ch["page_number"],
                "chunk_level": "child",
                "chunking_version": ch.get("chunking_version"),
                "include_hierarchy_meta": True,
                "base_item": {
                    "chunk_id": ch["chunk_uid"],
                    "paper_id": ch["paper_id"],
                    "section_name": ch["section_name"],
                    "chunk_index": ch["chunk_index"],
                    "content": ch["content"],
                    "similarity": sim,
                    "distance": round(1.0 - sim, 4),
                },
            }
        )
    return candidates


async def run_controlled_comparison(
    embed_batch_fn: Callable[[list[str]], Any] = generate_embeddings_batch,
    embed_query_fn: Callable[[str], Any] = generate_embedding,
    token_counter: Callable[[str], int] | None = None,
    corpus_name: str = "synthetic_baseline",
    max_context_tokens: int | None = None,
) -> dict[str, Any]:
    """Run controlled comparison between v1-fixed-500 and v2-hierarchical chunking."""
    if corpus_name == "synthetic_baseline":
        papers, queries = _build_evaluation_corpus()
    elif corpus_name == "realistic_multipage":
        papers, queries = _build_realistic_academic_corpus()
    else:
        raise ValueError(f"Unsupported corpus_name '{corpus_name}'.")

    if token_counter is None:
        provider = get_embedding_provider()
        loaded = provider.get_model()
        token_counter = lambda t: count_tokens_with_bge(t, model=loaded)  # noqa: E731

    context_budget = (
        int(max_context_tokens)
        if max_context_tokens is not None
        else int(getattr(settings, "RETRIEVAL_MAX_CONTEXT_TOKENS", 2400))
    )

    # --- Approach 1: Fixed-500 character chunking ---
    t0 = time.perf_counter()
    v1_chunks: list[dict[str, Any]] = []
    for p in papers:
        raw_text = "\n\n".join(pg["text"] for pg in p["pages"])
        sections = _extract_sections(raw_text)
        p_chunks = chunk_paper_sections(
            sections=sections, full_text=raw_text, chunk_size=500, overlap=50
        )
        for c in p_chunks:
            c["paper_id"] = p["paper_id"]
            c["page_number"] = None
            c["subsection_name"] = None
            c["token_count"] = token_counter(c["content"])
            v1_chunks.append(c)

    v1_vectors = await embed_batch_fn([c["content"] for c in v1_chunks])
    for c, vec in zip(v1_chunks, v1_vectors, strict=True):
        c["embedding"] = vec
    v1_ingest_ms = round((time.perf_counter() - t0) * 1000, 2)

    # --- Approach 2: Structure-Aware Hierarchical chunking ---
    t1 = time.perf_counter()
    v2_parents_by_uid: dict[str, dict[str, Any]] = {}
    v2_children: list[dict[str, Any]] = []
    for p in papers:
        doc_tree = parse_structured_document(pages=p["pages"])
        hier = chunk_structured_document(
            doc_tree,
            paper_identifier=str(p["paper_id"]),
            token_counter=token_counter,
        )
        for par in hier["parents"]:
            par["paper_id"] = p["paper_id"]
            v2_parents_by_uid[par["chunk_uid"]] = par
        for ch in hier["children"]:
            ch["paper_id"] = p["paper_id"]
            v2_children.append(ch)

    v2_vectors = await embed_batch_fn([c["content"] for c in v2_children])
    for ch, vec in zip(v2_children, v2_vectors, strict=True):
        ch["embedding"] = vec
    v2_ingest_ms = round((time.perf_counter() - t1) * 1000, 2)

    # --- Retrieval evaluation using identical queries and embeddings ---
    query_vectors = [await embed_query_fn(q["query"]) for q in queries]

    t_ret_v1 = time.perf_counter()
    v1_ranked: list[list[dict[str, Any]]] = []
    for q_vec in query_vectors:
        scored = sorted(
            v1_chunks,
            key=lambda c: _cosine_similarity(q_vec, c["embedding"]),
            reverse=True,
        )[:10]
        v1_ranked.append(scored)
    v1_ret_ms = round((time.perf_counter() - t_ret_v1) * 1000, 2)

    t_ret_v2 = time.perf_counter()
    v2_ranked: list[list[dict[str, Any]]] = []
    for q_vec in query_vectors:
        scored_children = sorted(
            v2_children,
            key=lambda c: _cosine_similarity(q_vec, c["embedding"]),
            reverse=True,
        )[:20]
        expanded = assemble_budgeted_results(
            _to_eval_candidates(scored_children, v2_parents_by_uid, q_vec),
            top_k=10,
            expand_parents=True,
            max_context_tokens=context_budget,
            tok_len_fn=lambda txt, rec=None: int(rec) if rec else token_counter(txt),
            deduplicate_parents=True,
        )
        v2_ranked.append(expanded)
    v2_ret_ms = round((time.perf_counter() - t_ret_v2) * 1000, 2)

    n_papers = len(papers)
    return {
        "suite": corpus_name,
        "embedding_model": "BAAI/bge-small-en-v1.5",
        "context_budget_tokens": context_budget,
        "papers_count": n_papers,
        "queries_count": len(queries),
        "v1_fixed_500": {
            "total_chunks": len(v1_chunks),
            "avg_chunks_per_paper": round(len(v1_chunks) / n_papers, 2),
            "avg_chunk_tokens": round(sum(c["token_count"] for c in v1_chunks) / len(v1_chunks), 2),
            "avg_chunk_chars": round(sum(len(c["content"]) for c in v1_chunks) / len(v1_chunks), 2),
            "boundary_fragmentation_rate": compute_fragmentation_rate(v1_chunks),
            "overlap_ratio": compute_overlap_ratio(v1_chunks),
            "metadata_completeness": compute_metadata_completeness(v1_chunks),
            "processing_time_ms": v1_ingest_ms,
            "retrieval_time_ms": v1_ret_ms,
            "retrieval": _evaluate_retrieval_metrics(v1_ranked, queries, token_counter),
        },
        "v2_hierarchical": {
            "total_parents": len(v2_parents_by_uid),
            "total_children": len(v2_children),
            "avg_parents_per_paper": round(len(v2_parents_by_uid) / n_papers, 2),
            "avg_children_per_paper": round(len(v2_children) / n_papers, 2),
            "avg_parent_tokens": round(
                sum(p["token_count"] for p in v2_parents_by_uid.values()) / len(v2_parents_by_uid),
                2,
            ),
            "avg_child_tokens": round(
                sum(c["token_count"] for c in v2_children) / len(v2_children), 2
            ),
            "boundary_fragmentation_rate": compute_fragmentation_rate(v2_children),
            "overlap_ratio": compute_overlap_ratio(v2_children),
            "metadata_completeness": compute_metadata_completeness(v2_children),
            "processing_time_ms": v2_ingest_ms,
            "retrieval_time_ms": v2_ret_ms,
            "retrieval": _evaluate_retrieval_metrics(v2_ranked, queries, token_counter),
        },
    }


def _build_long_section_budget_corpus() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Create full-section multi-page papers (~850-1150 token parents) to stress context budgets."""
    papers_b, queries_b = _build_realistic_academic_corpus()
    # Expand each main section cleanly using distinct synthetic technical paragraphs so parent
    # windows reach 800-1150 BGE tokens across 3 papers while keeping gold queries identical.
    extra_ml = "\n\n".join(
        [
            "Tokenization latency profiling across 10,000 scholarly manuscripts confirmed sub-millisecond WordPiece overhead on CPU threads when input strings are batched into 250-word slices without dynamic tensor allocation.",
            "Ablating parent chunk upper bounds at 900, 1,100, and 1,200 tokens showed monotonic improvements in multi-sentence methodology preservation until plateauing around 1,050 tokens per section window.",
            "Hierarchical parent-child linkage via nullable foreign keys preserves single-table PostgreSQL referential integrity and eliminates extra cross-service joins during low-latency cosine similarity lookup.",
            "Subword clipping boundaries were evaluated across domain acronyms including RNA-Seq, CRISPR-Cas9, and FlashAttention-3, ensuring domain identifiers are retained intact within overlapping child windows.",
        ]
    )
    extra_bio = "\n\n".join(
        [
            "Quality control metrics required sequencing library adapter dimer contamination below 0.5 percent and mean deduplicated UMI family sizes above four reads per double-strand template molecule.",
            "Pre-analytical variables including delayed plasma processing beyond six hours and hemolysis grading showed no measurable impact on ctDNA fragmentation peak ratios at 167 base pairs.",
            "External split-sample concordance between central pathology NGS testing and plasma duplex sequencing reached 96.8 percent across actionable driver mutations in EGFR exon 19 deletions.",
        ]
    )
    papers_long = [dict(p) for p in papers_b]
    papers_long[0] = {
        **papers_b[0],
        "pages": [
            papers_b[0]["pages"][0],
            {
                "page_number": 2,
                "text": papers_b[0]["pages"][1]["text"] + "\n\n" + extra_ml,
            },
            {
                "page_number": 3,
                "text": papers_b[0]["pages"][2]["text"] + "\n\n" + extra_ml,
            },
        ],
    }
    papers_long[1] = {
        **papers_b[1],
        "pages": [
            {
                "page_number": 1,
                "text": papers_b[1]["pages"][0]["text"] + "\n\n" + extra_bio,
            },
            {
                "page_number": 2,
                "text": papers_b[1]["pages"][1]["text"] + "\n\n" + extra_bio,
            },
        ],
    }
    return papers_long, queries_b


async def run_retrieval_optimization_benchmark(
    embed_batch_fn: Callable[[list[str]], Any] = generate_embeddings_batch,
    embed_query_fn: Callable[[str], Any] = generate_embedding,
    token_counter: Callable[[str], int] | None = None,
) -> dict[str, Any]:
    """Compare retrieval metrics and token usage before/after deduplication & strict budget cap."""
    papers, queries = _build_long_section_budget_corpus()
    if token_counter is None:
        provider = get_embedding_provider()
        loaded = provider.get_model()
        token_counter = lambda t: count_tokens_with_bge(t, model=loaded)  # noqa: E731

    v1_chunks: list[dict[str, Any]] = []
    v2_parents_by_uid: dict[str, dict[str, Any]] = {}
    v2_children: list[dict[str, Any]] = []

    for p in papers:
        raw_text = "\n\n".join(pg["text"] for pg in p["pages"])
        sections = _extract_sections(raw_text)
        for c in chunk_paper_sections(
            sections=sections, full_text=raw_text, chunk_size=500, overlap=50
        ):
            c["paper_id"] = p["paper_id"]
            c["page_number"] = None
            c["subsection_name"] = None
            c["token_count"] = token_counter(c["content"])
            v1_chunks.append(c)

        doc_tree = parse_structured_document(pages=p["pages"])
        hier = chunk_structured_document(
            doc_tree,
            paper_identifier=str(p["paper_id"]),
            token_counter=token_counter,
        )
        for par in hier["parents"]:
            par["paper_id"] = p["paper_id"]
            v2_parents_by_uid[par["chunk_uid"]] = par
        for ch in hier["children"]:
            ch["paper_id"] = p["paper_id"]
            v2_children.append(ch)

    for chunks_list in (v1_chunks, v2_children):
        vecs = await embed_batch_fn([c["content"] for c in chunks_list])
        for c, vec in zip(chunks_list, vecs, strict=True):
            c["embedding"] = vec

    query_vectors = [await embed_query_fn(q["query"]) for q in queries]
    tok_fn = lambda txt, rec=None: int(rec) if rec else token_counter(txt)  # noqa: E731

    def _summarize_mode(
        mode_name: str,
        *,
        expand: bool,
        dedup: bool,
        budget: int | None,
        use_v1: bool = False,
    ) -> dict[str, Any]:
        t_start = time.perf_counter()
        ranked_lists: list[list[dict[str, Any]]] = []
        max_top5_toks = 0
        for q_vec in query_vectors:
            if use_v1:
                items = sorted(
                    v1_chunks,
                    key=lambda c: _cosine_similarity(q_vec, c["embedding"]),
                    reverse=True,
                )[:10]
            else:
                scored_children = sorted(
                    v2_children,
                    key=lambda c: _cosine_similarity(q_vec, c["embedding"]),
                    reverse=True,
                )[:20]
                items = assemble_budgeted_results(
                    _to_eval_candidates(scored_children, v2_parents_by_uid, q_vec),
                    top_k=10,
                    expand_parents=expand,
                    max_context_tokens=budget,
                    tok_len_fn=tok_fn,
                    deduplicate_parents=dedup,
                )
            ranked_lists.append(items)
            q_toks = sum(token_counter(c["content"]) for c in items[:5])
            if q_toks > max_top5_toks:
                max_top5_toks = q_toks
        elapsed_ms = round((time.perf_counter() - t_start) * 1000, 2)
        metrics = _evaluate_retrieval_metrics(ranked_lists, queries, token_counter)
        metrics["max_context_tokens_top5"] = max_top5_toks
        metrics["retrieval_time_ms"] = elapsed_ms
        return {"mode": mode_name, **metrics}

    return {
        "embedding_model": "BAAI/bge-small-en-v1.5",
        "avg_parent_tokens": round(
            sum(p["token_count"] for p in v2_parents_by_uid.values()) / len(v2_parents_by_uid),
            2,
        ),
        "avg_child_tokens": round(sum(c["token_count"] for c in v2_children) / len(v2_children), 2),
        "comparisons": {
            "v1_fixed_500": _summarize_mode(
                "v1_fixed_500", expand=False, dedup=False, budget=None, use_v1=True
            ),
            "v2_before_unbounded_no_dedup": _summarize_mode(
                "v2_before_unbounded_no_dedup", expand=True, dedup=False, budget=None
            ),
            "v2_before_unbounded_dedup": _summarize_mode(
                "v2_before_unbounded_dedup", expand=True, dedup=True, budget=None
            ),
            "v2_after_budget_2400": _summarize_mode(
                "v2_after_budget_2400", expand=True, dedup=True, budget=2400
            ),
            "v2_after_budget_1500": _summarize_mode(
                "v2_after_budget_1500", expand=True, dedup=True, budget=1500
            ),
        },
    }


async def run_full_evaluation() -> dict[str, Any]:
    """Run baseline, realistic multi-page, and before/after retrieval budget benchmarks."""
    return {
        "suite_a_synthetic_baseline": await run_controlled_comparison(
            corpus_name="synthetic_baseline"
        ),
        "suite_b_realistic_multipage": await run_controlled_comparison(
            corpus_name="realistic_multipage"
        ),
        "retrieval_budget_benchmark": await run_retrieval_optimization_benchmark(),
    }


def main() -> None:
    report = asyncio.run(run_full_evaluation())
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
