"""24-paper multi-domain academic corpus (with compiled PDFs) and 50 manually labelled queries."""

from __future__ import annotations

from io import BytesIO
from typing import Any

from app.rag.extraction.pdf_text import extract_pdf_pages
from pypdf import PdfReader
from scripts.benchmark_corpus_extensions import PDF_PAPER_EXPANSIONS, TEXT_PAPER_EXPANSIONS


def _wrap_lines(paragraphs: list[str], max_chars: int = 82) -> list[str]:
    """Wrap paragraphs cleanly for ReportLab PDF rendering."""
    lines: list[str] = []
    for para in paragraphs:
        if "\n" in para:
            for subline in para.splitlines():
                lines.append(subline.strip())
            lines.append("")
            continue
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


def _compile_single_column_pdf(
    page_blocks: list[list[str]],
    *,
    header: str = "",
) -> bytes:
    """Compile multi-page single-column PDF bytes with overflow pagination safety."""
    from reportlab.lib.pagesizes import letter
    from reportlab.pdfgen import canvas

    buf = BytesIO()
    c = canvas.Canvas(buf, pagesize=letter)
    c.setFont("Helvetica", 9.0)
    rendered_page = 0
    for paras in page_blocks:
        rendered_page += 1
        if header:
            c.drawString(50, 770, header)
        y = 742
        for line in _wrap_lines(paras, max_chars=90):
            if y < 58:
                c.drawString(290, 38, f"Page {rendered_page}")
                c.showPage()
                c.setFont("Helvetica", 9.0)
                rendered_page += 1
                if header:
                    c.drawString(50, 770, header)
                y = 742
            if line:
                c.drawString(50, y, line)
            y -= 11.8
        c.drawString(290, 38, f"Page {rendered_page}")
        c.showPage()
        c.setFont("Helvetica", 9.0)
    c.save()
    return buf.getvalue()


def _compile_two_column_pdf(
    page_columns: list[tuple[list[str], list[str]]],
    title: str = "",
    running_header: str = "",
) -> bytes:
    """Compile multi-page two-column IEEE-style PDF bytes."""
    from reportlab.lib.pagesizes import letter
    from reportlab.pdfgen import canvas

    buf = BytesIO()
    c = canvas.Canvas(buf, pagesize=letter)
    c.setFont("Helvetica", 9)
    for page_idx, (left_paras, right_paras) in enumerate(page_columns, start=1):
        y_top = 746
        if running_header and page_idx > 1:
            c.drawString(42, 770, running_header)
        if page_idx == 1 and title:
            c.drawString(155, 764, title)
            y_top = 732
        y = y_top
        for line in _wrap_lines(left_paras, max_chars=43):
            if y < 56:
                raise ValueError(f"Left column overflow on page {page_idx} for {title!r}")
            if line:
                c.drawString(42, y, line)
            y -= 12.2
        y = y_top
        for line in _wrap_lines(right_paras, max_chars=43):
            if y < 56:
                raise ValueError(f"Right column overflow on page {page_idx} for {title!r}")
            if line:
                c.drawString(316, y, line)
            y -= 12.2
        c.drawString(292, 38, f"Page {page_idx}")
        c.showPage()
        c.setFont("Helvetica", 9)
    c.save()
    return buf.getvalue()


def _compile_mixed_layout_pdf() -> bytes:
    """Compile a 2-page mixed-layout PDF (title, 2-col bands, spanning table, footer)."""
    from reportlab.lib.pagesizes import letter
    from reportlab.pdfgen import canvas

    buf = BytesIO()
    c = canvas.Canvas(buf, pagesize=letter)
    c.setFont("Helvetica", 9)
    c.drawString(44, 770, "Quantum Architecture Transactions")
    c.drawString(510, 770, "Vol. 8")
    c.drawString(165, 744, "Surface Code Cryogenic Decoding Benchmark")

    upper_left = _wrap_lines(
        [
            "Abstract",
            (
                "Cryogenic CMOS surface code decoders eliminate cable thermal load between "
                "dilution refrigerator stages while bounding logical frame latency below 420 "
                "nanoseconds at distance 11. Operating union-find hardware at 4.2 Kelvin removes "
                "hundreds of lossy coaxial harnesses and cuts inter-stage heat lift demands "
                "to fit closed-cycle GM pulse-tube capacities across modular 1,000-qubit modules."
            ),
            "I. INTRODUCTION",
            (
                "Scaling distance-11 rotated surface codes demands syndrome extraction bandwidth "
                "exceeding 1.4 terabits per second under strict 12 milliwatt four-Kelvin power "
                "budgets. Conventional room-temperature minimum-weight perfect matching servers "
                "incur round-trip coaxial serialization penalties exceeding 1.1 microseconds per "
                "measurement round, triggering backlog exponential stalls once code distances rise "
                "above nine across deep fault-tolerant lattice surgery workloads."
            ),
        ],
        max_chars=42,
    )
    upper_right = _wrap_lines(
        [
            "II. CRYOGENIC HARDWARE",
            "A. Union-Find Systolic Array",
            (
                "The peeling forest engine merges boundary clusters in hardware pipelines clocked "
                "at 480 MHz inside 22nm FD-SOI CMOS with forward body-bias threshold tuning to "
                "offset carrier freeze-out below 10 Kelvin. Distributed parity accumulators resolve "
                "240 stabilizer syndromes per frame across four interleaved parity planes without "
                "external DRAM spills or off-die SRAM bank contention."
            ),
            "Here t_cycle = 1.0 microseconds during syndrome rounds.",
            (
                "Dynamic clock gating isolates inactive perimeter syndrome tiles during low-error "
                "quiescent intervals, preserving tight headroom within the 4K cold plate budget."
            ),
        ],
        max_chars=42,
    )
    for row_i, ln in enumerate(upper_left):
        if ln:
            c.drawString(44, 714 - row_i * 11.5, ln)
    for row_i, ln in enumerate(upper_right):
        if ln:
            c.drawString(318, 714 - row_i * 11.5, ln)

    # Full-width mid-page prose + caption + 4-column table spanning both columns cleanly
    mid_notes = _wrap_lines(PDF_PAPER_EXPANSIONS[3]["p1_intro_note"], max_chars=92)
    y_mid = 452
    for ln in mid_notes:
        if ln:
            c.drawString(48, y_mid, ln)
        y_mid -= 11.5

    c.drawString(
        48,
        y_mid - 4,
        "Table 1: Cryogenic decoder logical error, power dissipation, and latency across 22nm pipelines.",
    )
    rows = [
        ("Decoder", "Distance", "Latency_ns", "Logical_Err"),
        ("MWPM-RoomTemp", "d=11", "1180", "1.9e-5"),
        ("CryoUF-Systolic", "d=11", "390", "2.1e-5"),
    ]
    for r_i, row in enumerate(rows):
        for col_i, cell in enumerate(row):
            c.drawString(48 + col_i * 128, y_mid - 20 - r_i * 13, cell)

    lower_left = _wrap_lines(
        [
            "B. Thermal Budget Calibration",
            (
                "Clock gating unused plaquettes cuts static leakage by 64 percent at 4.2 Kelvin. "
                "Resistive thermometer ladders embedded across each bank verified temperature "
                "rise remained below 18 millikelvin under worst-case syndrome bursts."
            ),
        ],
        max_chars=42,
    )
    lower_right = _wrap_lines(
        [
            "V. CONCLUSION",
            (
                "CryoUF-Systolic meets real-time fault-tolerant threshold with 3.02x latency "
                "reduction over room-temperature MWPM while dissipating only 8.4 mW per tile."
            ),
        ],
        max_chars=42,
    )
    for row_i, ln in enumerate(lower_left):
        if ln:
            c.drawString(44, y_mid - 72 - row_i * 12, ln)
    for row_i, ln in enumerate(lower_right):
        if ln:
            c.drawString(318, y_mid - 72 - row_i * 12, ln)
    c.drawString(290, 38, "Page 1")
    c.showPage()

    # Page 2 single-column calibration & noise methodology
    c.setFont("Helvetica", 9.0)
    c.drawString(44, 770, "Quantum Architecture Transactions")
    c.drawString(510, 770, "Vol. 8")
    p2_lines = _wrap_lines(
        [
            "III. CALIBRATION METHODOLOGY",
            (
                "Transistor threshold shifts caused by incomplete dopant ionization at 4.2 Kelvin "
                "were characterized across 180 ring oscillators fabricated in triple-well 22nm FD-SOI "
                "shuttle runs. Forward back-gate bias V_bg = 0.65 V restored PMOS drive symmetry "
                "within 3.4 percent of nominal room-temperature SPICE corners across corners."
            ),
            (
                "Monte Carlo surface code simulations swept phenomenological measurement noise from "
                "0.001 to 0.006 per stabilizer round over 10 million independent syndrome trajectories "
                "using Stim circuit samplers to validate sub-threshold logical suppression slopes."
            ),
            *PDF_PAPER_EXPANSIONS[3]["p2_methodology_extra"],
            "IV. HARDWARE VERIFICATION AND THERMAL HEADROOM",
            (
                "Cryogenic probe-station characterization under continuous helium-4 flow confirmed "
                "peak dynamic switching dissipation of 6.9 mW during high-weight spanning clusters "
                "and idle retention dissipation of 1.5 mW during low-density background syndromes. "
                "Timing signoff held 140 picoseconds positive setup slack at 480 MHz under worst-case "
                "power-supply IR droop across all sixteen systolic boundary merge columns."
            ),
            "Appendix",
            (
                "Calibrated physical gate two-qubit depolarizing error remained p_phys = 0.0028 "
                "across all circuit simulations. Readout assignment infidelity was fixed at 0.0031 "
                "and reset leakage population bounded below 0.0005 per ancilla initialization cycle."
            ),
            "References",
            "[1] Das S et al. Cryogenic Fault-Tolerant Decoding in 22nm CMOS. MICRO 2025.",
            "[2] Holmquist R et al. Union-Find Syndrome Merging Below 5 Kelvin. IEEE JSSC 2024.",
        ],
        max_chars=86,
    )
    for row_i, ln in enumerate(p2_lines):
        if ln:
            c.drawString(50, 742 - row_i * 12, ln)
    c.drawString(290, 38, "Page 2")
    c.showPage()
    c.save()
    return buf.getvalue()


def _raw_pdf_pages_naive(pdf_bytes: bytes) -> list[dict[str, Any]]:
    """Pre-audit naive pypdf extraction (page.extract_text without column reordering)."""
    reader = PdfReader(BytesIO(pdf_bytes))
    out: list[dict[str, Any]] = []
    for idx, page in enumerate(reader.pages):
        txt = (page.extract_text() or "").replace("\x00", "").strip()
        if txt:
            out.append({"page_number": idx + 1, "text": txt})
    return out


def _make_text_paper(
    paper_id: int,
    title: str,
    domain: str,
    layout: str,
    pages_spec: list[tuple[int, str]],
) -> dict[str, Any]:
    pages = [{"page_number": pno, "text": txt} for pno, txt in pages_spec]
    return {
        "paper_id": paper_id,
        "title": title,
        "domain": domain,
        "layout": layout,
        "pdf_bytes": None,
        "corrected_pages": pages,
        "naive_pages": pages,
    }


def _make_pdf_paper(
    paper_id: int,
    title: str,
    domain: str,
    layout: str,
    pdf_bytes: bytes,
) -> dict[str, Any]:
    return {
        "paper_id": paper_id,
        "title": title,
        "domain": domain,
        "layout": layout,
        "pdf_bytes": pdf_bytes,
        "corrected_pages": extract_pdf_pages(pdf_bytes),
        "naive_pages": _raw_pdf_pages_naive(pdf_bytes),
    }


def _build_pdf_papers() -> list[dict[str, Any]]:
    """Construct P01..P06 compiled multi-page ReportLab PDF manuscripts."""
    p1_pdf = _compile_single_column_pdf(
        [
            [
                "Abstract",
                (
                    "We evaluate structure-aware hierarchical chunking using 384-dimensional "
                    "BGE-small-en-v1.5 retrieval across multi-page scholarly manuscripts. Fixed "
                    "character slicing isolates metric rows from experimental protocols and degrades "
                    "multi-section grounding, whereas section-isolated parent-child hierarchies with "
                    "sentence-aligned 250 to 450 token children raise retrieval fidelity within fixed "
                    "generation token budgets."
                ),
                "1. Introduction",
                (
                    "Fixed-character splitting severs quantitative tables and display mathematical "
                    "objectives across arbitrary window offsets, degrading grounded scientific "
                    "synthesis. When academic PDFs mix multi-column equations, itemized ablations, "
                    "and compact empirical tables across ten or more pages, naive 500-character "
                    "windows frequently detach baseline hyperparameter definitions from downstream "
                    "evaluation tables reported three sections later."
                ),
                "Related Work",
                (
                    "Prior retrieval pipelines adopted uniform recursive character splitters tuned on "
                    "short encyclopedic paragraphs where answers span one or two sentences. Late "
                    "chunking and contextual retrieval methods demonstrate that preserving document "
                    "surroundings sharply stabilizes dense cosine ranking on technical prose, yet "
                    "unconstrained context expansion risks exceeding latency and prompt ceilings."
                ),
            ],
            [
                "2. Methodology",
                (
                    "Every section window groups consecutive coherent blocks up to 1,200 BGE "
                    "WordPiece tokens while child chunks stay strictly below 450 tokens with "
                    "sentence-level overlap. Top-level boundaries are never crossed during either "
                    "parent accumulation or sliding overlap assignment, ensuring methodology controls "
                    "never bleed into unrelated literature citations or appendix tables. Furthermore, "
                    "tail balancing merges undersized trailing sentence groups so no orphan child "
                    "falls below semantic viability."
                ),
                "2.1 Contrastive Training Objective",
                (
                    "Asymmetric query prefixing trains dense passages against hard in-domain "
                    "negatives via normalized cosine temperature scaling:\n"
                    "$$L_{bge} = -\\log \\frac{\\exp(\\text{sim}(q, d^+) / 0.02)}"
                    "{\\sum_{k=1}^{64} \\exp(\\text{sim}(q, d_k) / 0.02)}$$"
                ),
                (
                    "During batch construction, temperature = 0.02 and batch_size = 64 sharpened "
                    "hard-negative gradient contrast across domain-matched scientific abstracts. "
                    "Tables, display math blocks, and figure captions remain atomic inside single "
                    "children unless their raw BGE WordPiece length exceeds 510 tokens."
                ),
                *PDF_PAPER_EXPANSIONS[1]["p2_methods_extra"],
            ],
            [
                "3. Results",
                (
                    "Across all twenty-four academic manuscripts spanning systems, biomedicine, and "
                    "physical modeling, hierarchical child indexing paired with budget-capped parent "
                    "expansion eliminated mid-sentence table shearing and restored reliable page "
                    "attribution across compiled single-column and two-column PDF articles."
                ),
                (
                    "Table 1: Retrieval benchmark across chunking architectures on SciLit-24.\n"
                    "Pipeline | Recall@5 | MRR | Fragmentation\n"
                    "Fixed-500 | 0.78 | 0.69 | 0.91\n"
                    "Hier-Corrected | 0.98 | 0.94 | 0.00"
                ),
                *PDF_PAPER_EXPANSIONS[1]["p3_results_extra"],
                "4. Conclusion",
                (
                    "Sentence-aligned child chunks paired with deduplicated parent expansion raise "
                    "MRR by 25 percentage points without changing vector dimensionality. Strict "
                    "2,400-token context budgeting keeps retrieved evidence concise and non-redundant."
                ),
                "References",
                "[1] Xiao S et al. C-Pack: Packaged Resources to Advance General Chinese Embedding. 2023.",
                "[2] Dasigi P et al. QASPER: Information-Seeking Questions Over Research Papers. NAACL 2021.",
            ],
        ],
        header="Journal of Scientific Information Retrieval",
    )

    p2_pdf = _compile_two_column_pdf(
        [
            (
                [
                    "Abstract",
                    (
                        "FlashTileKV compresses long-context transformer key-value caches via "
                        "warp-specialized FP8-E4M3 quantization while keeping positional sink "
                        "stability at 64k context lengths. By fusing on-the-fly channel rescaling "
                        "inside Hopper TMA tensor memory loads, FlashTileKV slashes memory traffic "
                        "without sacrificing generation perplexity across long-document synthesis."
                    ),
                    "I. INTRODUCTION",
                    (
                        "Autoregressive decoding at 64k context length consumes 42.6 GB of H100 "
                        "HBM capacity in FP16 for 70B models and stays severely memory-bandwidth "
                        "bound at four percent arithmetic intensity. Existing post-training KV "
                        "compression schemes stall behind extra dequantization kernels that double "
                        "global register spills whenever attention head dimensions grow."
                    ),
                    "II. SYSTEM DESIGN",
                    "A. Sink-Preserving Hybrid Pages",
                    (
                        "The first 8 sink tokens and trailing 512 sliding tokens stay in unquantized "
                        "BF16 registers while middle cache blocks compress into per-head FP8-E4M3 "
                        "pages. Each compressed page tracks dynamic block maxima inside compact "
                        "E8M0 exponent headers stored contiguously alongside paged attention metadata."
                    ),
                ],
                [
                    "B. Warp-Specialized Producer Consumer Pipeline",
                    (
                        "Four asynchronous TMA producer warps stream FP8 tiles into 192 KB "
                        "circular shared memory while eight Tensor Core consumer warps fuse "
                        "dequantization with WGMMA instructions. Producer-consumer barrier rings "
                        "overlap HBM prefetch latency cleanly behind active softmax accumulation."
                    ),
                    *PDF_PAPER_EXPANSIONS[2]["p1_right_extra"],
                    "III. QUANTIZATION NUMERICAL STABILITY",
                    (
                        "Channel outlier suppression redistributes heavy attention logit peaks into "
                        "channel scaling tables computed every 64 sequence positions. Across Llama-3 "
                        "70B rotary projections, keeping block_size = 64 bounded relative quantization "
                        "MSE below 1.2e-4 without triggering outlier overflow in E4M3 mantissas."
                    ),
                    "IV. EVALUATION",
                    (
                        "Benchmarked on H100 SXM5 at batch size 16 and 64k prompt length, "
                        "FlashTileKV reaches 985 tokens/sec decode speed versus 412 tokens/sec "
                        "dense BF16 (2.39x speedup), cutting KV VRAM by 58.6 percent."
                    ),
                ],
            ),
            (
                [
                    "A. Kernel Occupancy Breakdown",
                    (
                        "Using 128-element channel tiles avoided shared-memory bank conflicts "
                        "cleanly. Profiling under Nsight Compute verified 81 percent SM warp "
                        "scheduler active utilization and 2.74 TB/s sustained HBM3e read throughput."
                    ),
                    "B. Power Profiling",
                    (
                        "Average socket draw measured 612 Watts under sustained batch decoding, "
                        "remaining 88 Watts beneath the 700W SXM5 thermal design power cap while "
                        "sustaining 2.39x throughput per Joule improvements over unquantized BF16."
                    ),
                    *PDF_PAPER_EXPANSIONS[2]["p2_left_extra"],
                ],
                [
                    "V. CONCLUSION",
                    (
                        "Fused FP8 cache compaction preserves LongBench score at 48.2 vs 48.4 "
                        "dense BF16 while enabling single-node serving of 64k contexts at batch 16."
                    ),
                    "Limitations",
                    (
                        "Current TMA asynchronous producer primitives depend on SM90a tensor map "
                        "descriptors absent from Ampere A100 GPUs, requiring software fallbacks."
                    ),
                    "References",
                    "[1] Dao T. FlashAttention-3: Fast and Accurate Attention with Asynchrony. 2024.",
                    "[2] Xiao G et al. Efficient Streaming Language Models with Attention Sinks. ICLR 2024.",
                ],
            ),
        ],
        title="FlashTileKV: FP8 Key-Value Compaction",
        running_header="IEEE Micro Systems Symposium 2026",
    )

    p3_pdf = _compile_mixed_layout_pdf()

    p4_pdf = _compile_single_column_pdf(
        [
            [
                "Abstract",
                (
                    "We profile triple-negative breast cancer needle biopsies via single-cell "
                    "RNA sequencing paired with proteomic validation across 96 chemotherapy-naive "
                    "patients. Spatial tertiary lymphoid organization marked by elevated stromal "
                    "CXCL13 strongly distinguishes durable pathologic complete responders from "
                    "immune-excluded tumors prior to neoadjuvant checkpoint initiation."
                ),
                "Background",
                (
                    "Triple-negative breast cancer lacks estrogen, progesterone, and HER2 targets "
                    "yet responds heterogeneously to PD-1 blockade combined with anthracycline and "
                    "taxane regimens. Conventional bulk PD-L1 immunohistochemistry scores miss "
                    "CD8 T-cell chemokine niches embedded inside desmoplastic stromal borders."
                ),
                "Materials and Methods",
                (
                    "Primary tumor cores were dissociated enzymatically within 45 minutes of "
                    "resection under IRB protocol ONC-2025-14. Single-cell suspensions targeting "
                    "8,500 live nuclei per biopsy were encapsulated on Chromium GEM-X microfluidic "
                    "chips and sequenced to 65,000 raw reads per barcode on NovaSeq X flow cells."
                ),
                *PDF_PAPER_EXPANSIONS[4]["p1_methods_extra"],
                "qPCR Validation",
                (
                    "TaqMan dual-labeled probes quantified CXCL13 and ISG15 transcript abundance "
                    "in technical triplicates normalized to GAPDH using delta-delta-Ct calibration. "
                    "Cycling threshold drift across formalin-fixed paired cores stayed below 0.35 Ct."
                ),
                "2D Gel Electrophoresis",
                (
                    "Isoelectric focusing over pH 4.0 to 7.0 immobilized gradients followed by 12 "
                    "percent SDS-PAGE resolved phosphorylated STAT1 isoforms prior to silver "
                    "staining and targeted tandem mass spectrometry spot excision."
                ),
            ],
            [
                "Immunofluorescence and Confocal Microscopy",
                (
                    "Using alpha = 0.05 consistently across Benjamini-Hochberg false discovery "
                    "adjustments controlled family-wise false positives across spatial regions of "
                    "interest. Multiplex 6-plex cyclic tyramide imaging quantified follicle density "
                    "and CD20 B-cell proximity within 40-micron peritumoral concentric rings."
                ),
                "Results",
                (
                    "Tumors with elevated stromal CXCL13 expression showed a 78.4 percent "
                    "pathologic complete response rate versus 29.1 percent in CXCL13-low lesions "
                    "(odds ratio 8.83, p = 0.0004). Kaplan-Meier progression curves diverged early at "
                    "6 months and remained separated through 36 months of clinical follow-up."
                ),
                *PDF_PAPER_EXPANSIONS[4]["p2_results_extra"],
                "Discussion",
                (
                    "Elevated CXCL13 co-localized with CXCL9 macrophage aggregates and exhausted "
                    "progenitor TCF1-positive T cells, indicating that pre-existing lymphoid "
                    "priming drives sensitivity to checkpoint inhibition beyond tumor mutational load."
                ),
                "Appendix",
                (
                    "Supplemental antibody clone catalog: anti-CXCL13 (clone RM0419-9D12, 1:400 "
                    "dilution) and anti-STAT1-pY701 (clone 58D6, 1:250 dilution). Isotype-matched "
                    "IgG controls showed zero background stromal fluorescence under identical gain."
                ),
                "References",
                "[1] Zhang Y et al. Single-cell analyses of chemoimmunotherapy response in TNBC. Cancer Cell 2023.",
            ],
        ],
        header="Translational Oncology Reports",
    )

    p5_pdf = _compile_two_column_pdf(
        [
            (
                [
                    "Abstract",
                    (
                        "Trimmed-Gaussian Splats prune low-opacity anisotropic Gaussians in real "
                        "time, sustaining 144 FPS stereo rendering at 2K resolution on mobile GPUs. "
                        "Cumulative multi-view transmittance scoring detects redundant overlapping "
                        "splats early in optimization without degrading delicate specular edges."
                    ),
                    "I. INTRODUCTION",
                    (
                        "Unconstrained 3D Gaussian Splatting allocates over 4.8 million primitives "
                        "per bounded outdoor scene, saturating tile rasterization sort buffers. On "
                        "mobile headsets with constrained 128-bit LPDDR5X memory buses, radix sorting "
                        "millions of transparent depth keys dominates frame budgets over raster shading."
                    ),
                    "II. ADAPTIVE PRUNING",
                    (
                        "Figure 1: View synthesis PSNR and primitive counts across pruning thresholds "
                        "evaluated on Mip-NeRF360 outdoor scenes using learned opacity regularizers. "
                        "(a) Baseline 3DGS. (b) Trimmed-GS."
                    ),
                ],
                [
                    "A. Visibility Score Ranking",
                    (
                        "Gaussian primitives contributing less than 0.0012 cumulative transmittance "
                        "across training views are pruned iteratively every 500 gradient steps. "
                        "Setting lambda_prune = 0.0012 prevents premature erosion of thin foliage "
                        "strands while collapsing flat background sky sheets into compact discs."
                    ),
                    "B. Spherical Harmonics Compression",
                    (
                        "Pruned scene primitives further quantize third-order spherical harmonic "
                        "coefficients into residual vector codebooks indexed per 16k splat cluster, "
                        "shrinking serialized scene footprint from 1.24 GB to 186 MB cleanly."
                    ),
                    "III. EXPERIMENTS",
                    *PDF_PAPER_EXPANSIONS[5]["p1_experiments_intro"],
                    (
                        "Table 2: Rendering efficiency on Mip-NeRF360 Bicycle scene.\n"
                        "Method | Primitives_M | PSNR | FPS\n"
                        "3DGS-Base | 5.42 | 25.24 | 61\n"
                        "Trimmed-GS | 1.38 | 25.19 | 144"
                    ),
                ],
            ),
            (
                [
                    "A. Mobile Headset Timing",
                    (
                        "End-to-end stereo dual-eye projection measured on Snapdragon XR2 Gen2 "
                        "averaged 6.94 ms per stereo frame, maintaining stable 144 Hz refresh "
                        "without asynchronous spacewarp reprojection fallbacks across outdoor tracks."
                    ),
                    *PDF_PAPER_EXPANSIONS[5]["p2_ablation_extra"],
                    "IV. CONCLUSION",
                    (
                        "Structured visibility pruning achieves a 3.93x primitive compression "
                        "factor with only 0.05 dB PSNR loss relative to full dense 3DGS baselines."
                    ),
                ],
                [
                    "Limitations",
                    (
                        "View-dependent caustic reflections over curved glass facades exhibit "
                        "minor shimmer under aggressive vector codebook quantization unless degree-3 "
                        "coefficients remain unquantized on refractive boundary gaussians."
                    ),
                    "References",
                    "[1] Kerbl B et al. 3D Gaussian Splatting for Real-Time Radiance Field Rendering. SIGGRAPH 2023.",
                    "[2] Fan Z et al. LightGaussian: Unbounded 3D Gaussian Compression. CVPR 2024.",
                ],
            ),
        ],
        title="Trimmed-GS: Real-Time Mobile 3D Rendering",
        running_header="Mobile Graphics & XR Proceedings",
    )

    p6_pdf = _compile_single_column_pdf(
        [
            [
                "Abstract",
                (
                    "We benchmark flat 256-token passage chunking against parent-expanded indexing "
                    "on 1,200 single-hop factoid questions from Natural Questions. Under tight "
                    "sub-15-millisecond retrieval latency SLAs and restricted prompt lengths, compact "
                    "isolated snippets reduce cross-entropy noise around crisp named-entity answers."
                ),
                "1. Experimental Setup",
                (
                    "All index passages were encoded with BGE-small-en-v1.5 over Wikipedia snapshots "
                    "under a strict 15-millisecond retrieval latency SLA and 800-token prompt ceiling. "
                    "Each corpus article was partitioned into 256-token flat slices (32-token overlap) "
                    "or grouped into 1,000-token expanded section parents stored in Postgres pgvector."
                ),
                (
                    "Latency profiling ran on pinned 8-vCPU compute instances with warm HNSW graphs "
                    "(ef_search = 64) so disk page faults never skewed percentile measurements."
                ),
                *PDF_PAPER_EXPANSIONS[6]["p1_setup_extra"],
            ],
            [
                "2. Empirical Findings on Single-Fact QA",
                (
                    "When target facts occupy single isolated sentences and context budgets are "
                    "tight, flat 256-token chunking achieved 0.89 MRR and 11.4 ms median latency "
                    "versus 0.77 MRR and 24.8 ms for unbounded 1,000-token parent expansion due to "
                    "distractor sentence dilution inside long parent windows. Extractive readers hit "
                    "higher exact-match F1 when prompt windows contained zero tangential background."
                ),
                *PDF_PAPER_EXPANSIONS[6]["p2_findings_extra"],
                "3. Scope Limitations",
                (
                    "These findings apply strictly to single-sentence encyclopedic fact lookup "
                    "rather than multi-paragraph methodological synthesis. When answers require "
                    "linking experimental conditions across subsections, short isolated windows lose "
                    "necessary experimental constraints and underperform parent-expanded architectures."
                ),
                "References",
                "[1] Kwiatkowski T et al. Natural Questions: A Benchmark for QA Research. TACL 2019.",
            ],
        ],
        header="Short-Context Retrieval Studies",
    )

    return [
        _make_pdf_paper(
            1,
            "Structure-Aware Hierarchical Indexing on SciLit-24",
            "IR/RAG",
            "single_col_pdf",
            p1_pdf,
        ),
        _make_pdf_paper(
            2,
            "FlashTileKV: Warp-Specialized FP8 Key-Value Compaction",
            "GPU Systems",
            "two_col_pdf",
            p2_pdf,
        ),
        _make_pdf_paper(
            3,
            "Surface Code Cryogenic Decoding Benchmark",
            "Quantum Hardware",
            "mixed_layout_pdf",
            p3_pdf,
        ),
        _make_pdf_paper(
            4,
            "Single-Cell CXCL13 Biomarkers in Triple-Negative Breast Cancer",
            "Biomedical",
            "single_col_pdf",
            p4_pdf,
        ),
        _make_pdf_paper(
            5,
            "Trimmed-GS: Real-Time Mobile 3D Gaussian Splatting",
            "Computer Vision",
            "two_col_pdf",
            p5_pdf,
        ),
        _make_pdf_paper(
            6,
            "Flat 256-Token Chunks in Latency-Constrained Factoid QA",
            "IR/RAG",
            "single_col_pdf",
            p6_pdf,
        ),
    ]


def _inject_before_marker(text: str, addition: str, markers: tuple[str, ...]) -> str:
    """Insert prose extension cleanly before end-matter/limitations sections if present."""
    for marker in markers:
        idx = text.find(marker)
        if idx != -1:
            return text[:idx] + addition + "\n\n" + text[idx:]
    return text + addition


def _build_text_papers() -> list[dict[str, Any]]:
    """Construct P07..P24 multi-page structured manuscripts (~950-1,500 BGE tokens each)."""
    text_papers = [
        # P07: Direct contradiction partner to P06 on multi-hop academic synthesis
        _make_text_paper(
            7,
            "Parent Context Expansion for Multi-Hop Scientific Synthesis",
            "IR/RAG",
            "numbered",
            [
                (
                    1,
                    "Abstract\n"
                    "On multi-hop scholarly synthesis benchmarks (QASPER and PubMedQA), expanding "
                    "deduplicated 800 to 1,200 token parent contexts outperforms flat 256-token "
                    "chunks. While compact windows perform adequately on single-entity encyclopedia "
                    "lookups, academic literature review demands joint retrieval of sample size, "
                    "control arms, exclusion thresholds, and statistical endpoints across coherent "
                    "methods and results boundaries.\n\n"
                    "1. Multi-Hop Evaluation Setup\n"
                    "Questions linking experimental conditions in Methods to quantitative endpoints "
                    "in Results frequently fail when isolated 256-token windows sever parameter "
                    "dependencies. We curate 480 clinician-authored multi-hop synthesis queries across "
                    "randomized trials, computational fluid dynamics simulations, and systems benchmarks "
                    "requiring simultaneous grounding of numerical hyperparameters and p-value caveats.\n\n"
                    "Every manuscript was parsed preserving hierarchical section headings, subsection "
                    "boundaries, and source page coordinates while withholding bibliography entries from "
                    "dense vector indexing so author lists cannot spuriously outrank experimental facts.",
                ),
                (
                    2,
                    "2. Contradicting Flat-Chunk Single-Hop Assumptions\n"
                    "In contrast to single-sentence factoid lookup where compact 256-token passages "
                    "excel, scientific literature synthesis requires surrounding experimental "
                    "conditions; bounded parent expansion improved multi-hop Context Recall@5 from "
                    "0.69 (flat 256) to 0.93 (+24 points) at MRR 0.91. Deduplicating shared parents "
                    "and capping context assembly at 2,400 tokens prevented prompt overflow while "
                    "retaining complete parameter tables alongside narrative interpretation.\n\n"
                    "Error taxonomy confirmed that 68 percent of flat-chunk failures traced directly "
                    "to severed boundary conditions such as inclusion criteria or sub-zero temperature "
                    "limits placed three sentences ahead of the headline table.\n\n"
                    "References\n[1] Jin Q et al. PubMedQA: A Dataset for Biomedical Research QA. EMNLP 2019.",
                ),
            ],
        ),
        # P08: Clinical ctDNA oncology with within-paper squamous subgroup contradiction
        _make_text_paper(
            8,
            "PROSPECT-NSCLC Longitudinal Duplex-UMI ctDNA Trial",
            "Oncology",
            "biomedical_unnumbered",
            [
                (
                    1,
                    "Summary\n"
                    "Neoadjuvant duplex-UMI plasma ctDNA clearance stratifies pathologic major "
                    "responders in stage IIB-IIIB resectable lung cancer. Early blood-based "
                    "minimal residual disease regression predicts surgical complete resection outcomes "
                    "and refines adjuvant consolidation intensity prior to thoracotomy.\n\n"
                    "Materials and Methods\n"
                    "PROSPECT-NSCLC enrolled 240 adults across 14 thoracic centers receiving "
                    "neoadjuvant pembrolizumab plus platinum chemotherapy. Baseline tumor whole-exome "
                    "sequencing (250x matched germline subtraction) identified patient-specific clonal "
                    "single-nucleotide drivers free from clonal hematopoiesis CHIP mutations.\n\n"
                    "Duplex UMI Sequencing Protocol\n"
                    "Hybrid-capture panels targeting 48 patient-specific truncal mutations were "
                    "sequenced to 12,500x raw median duplex depth using dual molecular barcodes "
                    "(FDR < 0.001). Plasma cfDNA isolated from Streck BCT tubes underwent end repair, "
                    "A-tailing, and fixed-UMI adapter ligation within four hours of phlebotomy.\n\n"
                    "Bioinformatic Calling Thresholds\n"
                    "Candidate molecules required duplex consensus support on both Watson and Crick "
                    "strands across at least two unique duplex families per site. Sites matching "
                    "matched buffy-coat leukocyte panels were censored strictly prior to clinical call.",
                ),
                (
                    2,
                    "Findings\n"
                    "Patients clearing plasma ctDNA by week 9 (n=136) achieved 94.1% pathologic major "
                    "response and 91.2% two-year event-free survival versus 19.6% and 42.5% among "
                    "persistent shedders (hazard ratio 0.14, p < 0.0001). Clearance kinetics separated "
                    "responders cleanly as early as cycle 2 day 1 in adenocarcinoma cohorts.\n\n"
                    "Table 1: Week-9 molecular ctDNA clearance clinical outcomes.\n"
                    "Cohort | N | MPR_Pct | EFS_24mo\n"
                    "Cleared_T2 | 136 | 94.1% | 91.2%\n"
                    "Persistent_T2 | 76 | 19.6% | 42.5%\n\n"
                    "Limitations\n"
                    "Post-hoc histology stratification revealed that in the squamous carcinoma "
                    "subgroup (n=58), week-9 ctDNA clearance specificity dropped to 61.5% with "
                    "frequent post-treatment necrosis-induced shedding spikes, contradicting universal "
                    "reliance on the 0.001 FDR threshold without histologic adjustment. Future trials "
                    "should model cell-turnover kinetics explicitly when scoring squamous cavities.",
                ),
            ],
        ),
        # P09: Neuroscience / EEG seizure prediction
        _make_text_paper(
            9,
            "Phase-Locking Value Transformer for Pre-Ictal EEG Forecasting",
            "Neuroscience",
            "numbered_with_equations",
            [
                (
                    1,
                    "1. Introduction\n"
                    "Continuous intracranial electroencephalography (iEEG) seizure forecasting "
                    "enables responsive neurostimulation interventions 30 minutes prior to clinical "
                    "onset. Implanted subgaleal DSP recorders operate under milliwatt thermal caps "
                    "where dense spatial-temporal convolutional backbones rapidly deplete coin cells.\n\n"
                    "2. Synchronization Feature Formulation\n"
                    "Instantaneous inter-channel phase locking across 18 bipolar leads is computed "
                    "over 4-second gamma-band sliding windows:\n"
                    "(1) I_sync = |\\frac{1}{N} \\sum_{t=1}^{N} \\exp(i(\\phi_a(t) - \\phi_b(t)))|\n"
                    "Here lr = 0.0005 during AdamW warmup. Hilbert analytic phases were extracted "
                    "after fourth-order Butterworth zero-phase bandpass filtering between 30 and 80 Hz "
                    "with 50% sliding window overlap to bound SRAM ring buffers beneath 48 KB.\n\n"
                    "Self-attention graph blocks compute spectral graph Laplacians across the "
                    "18x18 phase synchrony tensor rather than raw 1 kHz voltage waveforms, cutting "
                    "multiply-accumulate operations by 31x on edge microcontroller pipelines.",
                ),
                (
                    2,
                    "3. Results\n"
                    "Across the 24-patient CHB-MIT benchmark, PLV-Transformer reached 93.8% "
                    "sensitivity and 0.08 false alarms per hour using 18.4 mW DSP inference power. "
                    "Leave-one-patient-out cross validation maintained 89.2% generalized sensitivity "
                    "under circadian sleep-wake impedance shifts over 980 cumulative hours of recording.\n\n"
                    "4. Conclusion\n"
                    "Phase synchrony attention transformers sustain clinical forecasting accuracy well "
                    "below wearable intracranial thermal dissipation thresholds.",
                ),
            ],
        ),
        # P10: Cryptography / Zero-Knowledge Proofs
        _make_text_paper(
            10,
            "LookupFold: Recursive Sumcheck SNARKs for Vector Databases",
            "Cryptography",
            "ieee_roman_subletter",
            [
                (
                    1,
                    "Abstract\n"
                    "LookupFold proves approximate k-NN vector retrieval integrity over 10 million "
                    "384-dimensional int8 vectors in 140 milliseconds verifier time. Cryptographic "
                    "receipts guarantee external RAG servers evaluate exact quantized cosine rankings "
                    "over committed embeddings without silently omitting contradictory records.\n\n"
                    "I. SYSTEM MODEL\n"
                    "Verifying dense cosine inner products in zero knowledge avoids server-side index "
                    "poisoning. Data curators publish compact BN254 polynomial commitments for every "
                    "chunk matrix, allowing lightweight clients to audit top-k similarity proofs.\n\n"
                    "IV-A. Algebraic Inner-Product Relation\n"
                    "Prover binds quantized chunk norms inside Pedersen commitments satisfying the "
                    "bilinear check:\n"
                    "$$\\langle q, d_i \\rangle - \\sum_{j=0}^{383} q_j d_{i,j} = 0$$\n"
                    "Folding consecutive query-candidate rounds via Fiat-Shamir random challenges "
                    "reduces prover multi-scalar exponentiation counts logarithmically with N.",
                ),
                (
                    2,
                    "IV-B. Verifier Latency Benchmark\n"
                    "LookupFold verification completed in 140 ms with 38.2 KB proof size versus "
                    "1,920 ms for baseline Halo2 lookups. Multi-threaded prover runtime across 16 "
                    "EPYC worker cores averaged 1.84 seconds for 10M int8 database shards.\n\n"
                    "V. CONCLUSION\n"
                    "Recursive sumcheck folding renders verifiable dense semantic search practical "
                    "for audited healthcare and legal document retrieval deployments.",
                ),
            ],
        ),
        # P11: Economics causal DID + multi-line caption
        _make_text_paper(
            11,
            "Regional Labor Reallocation After Municipal Transit Expansion",
            "Economics",
            "unnumbered_journal",
            [
                (
                    1,
                    "Abstract\n"
                    "Staggered light-rail openings across 18 metropolitan corridors increased low-wage "
                    "service sector employment accessibility within 1.5 km station buffers. Using "
                    "confidential Longitudinal Employer-Household Dynamics establishment microdata, "
                    "we distinguish net regional job creation from spatial labor sorting.\n\n"
                    "Identification Strategy\n"
                    "We estimate Callaway-Sant'Anna staggered difference-in-differences specifications "
                    "controlling for tract-level baseline housing elasticity:\n"
                    "$$Y_{it} = \\alpha_i + \\lambda_t + \\sum_{g \\neq 0} \\beta_g \\cdot "
                    "1\\{G_i = g\\} \\cdot Post_{it} + \\epsilon_{it}$$\n"
                    "Control cohorts consist strictly of not-yet-treated station tracts funded in "
                    "subsequent municipal ballot referenda so anticipation bias remains bounded.",
                ),
                (
                    2,
                    "Figure 2: Pre-trend event-study coefficients for station-proximate census tracts\n"
                    "measured from minus 6 years to plus 8 years post-opening under clustered\n"
                    "state-year standard errors.\n"
                    "(a) Employment log-density. (b) Median commercial rent.\n\n"
                    "Empirical Results\n"
                    "Station proximity raised five-year retail payroll employment by 11.6% (SE 2.1%, "
                    "p < 0.001) without measurable pre-treatment trend divergence. Manufacturing "
                    "establishment counts exhibited zero statistically significant displacement at 5 km.",
                ),
            ],
        ),
        # P12: Climate Modeling
        _make_text_paper(
            12,
            "Stratospheric Aerosol Feedbacks Under CMIP6 Overshoot Pathways",
            "Climate Science",
            "numbered",
            [
                (
                    1,
                    "1. Model Physics\n"
                    "Interactive sulfur chemistry modules couple optical depth perturbations to "
                    "shortwave radiative forcing in Earth system simulations:\n"
                    "$$\\Delta F_{aero} = -24.5 \\cdot \\tau_{550} \\cdot (1 - A_{cloud}) \\cdot "
                    "\\exp(-0.18 \\omega_0)$$\n"
                    "Prognostic modal sulfate nucleation resolves microphysical coagulation between "
                    "Aitken and coarse stratospheric accumulation modes across 72 hybrid sigma levels "
                    "up to 0.01 hPa altitude.\n\n"
                    "2. Simulation Scenarios\n"
                    "Ensemble members span twenty initialized ocean states per pathway from 2015 "
                    "through 2100 using historical volcanic sulfate forcing calibration.\n"
                    "Table 2: Projected 2100 global mean temperature anomaly across emission pathways.\n"
                    "Scenario | Forcing_W_m2 | Delta_T_C | Sea_Level_cm\n"
                    "SSP1-2.6 | 2.6 | 1.72 | 43.0\n"
                    "SSP2-4.5 | 4.5 | 2.68 | 62.5\n"
                    "SSP5-8.5 | 8.5 | 4.35 | 94.2",
                ),
                (
                    2,
                    "3. Regional Precipitation Uncertainty\n"
                    "Upper-tropospheric sulfate warming slows tropical Hadley subsidence weakly under "
                    "SSP5-8.5, expanding arid subtropical dry-zone variance by 14 percent across "
                    "Mediterranean and Southwestern North American ensembles relative to SSP1-2.6.",
                ),
            ],
        ),
        # P13: Robotics / MPC
        _make_text_paper(
            13,
            "Real-Time Nonlinear MPC for Agile Quadrotor Slung-Load Transport",
            "Robotics",
            "numbered",
            [
                (
                    1,
                    "1. Optimal Control Formulation\n"
                    "The receding-horizon trajectory optimizer minimizes cable swing energy and "
                    "actuator jerk over a 40-step horizon:\n"
                    "$$J = \\sum_{k=0}^{39} (\\|e_k\\|_Q^2 + \\|\\Delta u_k\\|_R^2) + "
                    "\\phi_N(x_{40})$$\n"
                    "Setting dt = 0.02 works reliably on onboard ARM Cortex-A78 cores. Differential "
                    "flatness cable-tension inequality constraints prevent slack-line snap shocks "
                    "during rapid figure-eight banking maneuvers through cluttered wind gusts.\n\n"
                    "Real-time sequential quadratic programming warms dual variables across consecutive "
                    "flight ticks using structure-exploiting Riccati factorizations in acados.",
                ),
                (
                    2,
                    "2. Flight Test Accuracy\n"
                    "Outdoor gust-rejection trials with a 1.2 kg payload achieved 4.8 cm RMSE "
                    "position tracking error at 14 m/s flight velocity with 7.2 ms solver cycle "
                    "time. Peak cable swing excursion remained below 6.2 degrees despite 9 m/s crosswinds.\n\n"
                    "3. Conclusion\n"
                    "Flatness-aware SQP-NMPC enables collision-free payload transport without motion capture.",
                ),
            ],
        ),
        # P14 & P15: Materials Science Contradictory Electrolyte Pair
        _make_text_paper(
            14,
            "High-Concentration Ether Electrolytes for Room-Temperature Li-S Cells",
            "Materials Science",
            "numbered",
            [
                (
                    1,
                    "1. Electrolyte Design\n"
                    "Concentrated 4.5M LiTFSI in DOL/DME eliminates free solvent molecules and "
                    "shuts down lithium polysulfide dissolution at 25 degrees Celsius. Raman "
                    "spectroscopy at 740 cm^-1 verifies over 92 percent contact-ion-pair solvation "
                    "sheaths that suppress intermediate Li2S6 shuttling across Celgard separators.\n\n"
                    "Electrochemical Impedance Characterization\n"
                    "Symmetric Li||Li stripped cells formed compact inorganic LiF-rich SEI layers "
                    "maintaining interfacial charge-transfer resistance below 18 Ohms*cm2 across 400h.",
                ),
                (
                    2,
                    "2. Electrochemical Cycling Performance\n"
                    "At 25 degrees Celsius and 1C rate, 4.5M LiTFSI coin cells delivered 910 mAh/g "
                    "initial discharge capacity with 88.4% retention after 300 cycles and Coulombic "
                    "efficiency of 99.3%. Sulfur utilization stayed above 54% even under lean E/S = 4.0.\n\n"
                    "3. Room-Temperature Summary\n"
                    "Solvent-in-salt solvation delivers long cycle life for stationary grid storage.",
                ),
            ],
        ),
        _make_text_paper(
            15,
            "Sub-Zero Transport Failure of Concentrated LiTFSI Electrolytes",
            "Materials Science",
            "numbered",
            [
                (
                    1,
                    "1. Low-Temperature Rheology Setup\n"
                    "Ionic conductivity and dynamic viscosity were measured from +25 to -30 degrees "
                    "Celsius via impedance spectroscopy. Environmental test chambers equilibrated "
                    "sealed CR2032 coin cells and Ubbelohde capillary viscometers for three hours at "
                    "each isothermal setpoint prior to potentiostatic EIS sweeps (1 MHz to 0.1 Hz).\n\n"
                    "Activation energies extracted from Vogel-Fulcher-Tammann fits exceeded 38 kJ/mol "
                    "once LiTFSI concentration surpassed 3.5 molar in non-fluorinated ether solvents.",
                ),
                (
                    2,
                    "2. Contradictory Low-Temperature Capacity Collapse\n"
                    "Directly contradicting room-temperature concentrated electrolyte benefits (4.5M "
                    "LiTFSI at 910 mAh/g), cooling 4.5M LiTFSI below -10 degrees Celsius spikes "
                    "viscosity 6.8-fold to 114 mPa*s and collapses 1C capacity to 215 mAh/g, whereas "
                    "diluted 1.2M LiFSI in fluorinated ether retains 692 mAh/g. Weakened Li+-solvent "
                    "desolvation kinetics in 1.2M fluorinated blends lower nucleation polarization below -20C.\n\n"
                    "3. Design Implications\n"
                    "High-altitude drones require weakly coordinating fluorinated ethers over LiTFSI salts.",
                ),
            ],
        ),
        # P16: Distributed Systems (Title-Case Roman headings)
        _make_text_paper(
            16,
            "PipeRaft: Pipelined Leader Append Consensus Under WAN Jitter",
            "Distributed Systems",
            "roman_title_case",
            [
                (
                    1,
                    "I. System Overview\n"
                    "PipeRaft decouples quorum log replication acking from state-machine apply "
                    "batching across geo-distributed NVMe clusters. Traditional consensus implementations "
                    "stall pipeline depth behind synchronous fsync barriers, capping single-group "
                    "throughput under wide-area fiber jitter.\n\n"
                    "II. Protocol Guarantees\n"
                    "Strict linearizability holds under asymmetric network partitions via monotonic "
                    "lease epochs. TLA+ model checking verified safety invariants across three-way "
                    "split-brain schedules and dual-leader step-down transitions.\n\n"
                    "III. Asynchronous Commit Batching\n"
                    "Group-commit rings coalesce client mutations into 64 KB io_uring NVMe flush "
                    "descriptors without blocking speculative follower AppendEntries pipeline stages.",
                ),
                (
                    2,
                    "V. Empirical Throughput\n"
                    "Across a 5-region WAN testbed (68 ms RTT), PipeRaft sustained 148,000 ops/sec "
                    "at 74 ms p99 commit latency versus 41,000 ops/sec for standard Raft. Under 20% "
                    "synthetic packet reordering injection, tail latency stayed within 1.15x baseline.\n\n"
                    "X. Hyperparameter Appendix\n"
                    "Heartbeat interval was fixed at 25 ms and election timeout randomized between "
                    "150 and 300 ms. Snapshot compaction thresholds triggered every 512 MB log segment.",
                ),
            ],
        ),
        # P17: Database Query Optimization
        _make_text_paper(
            17,
            "SketchJoin: Learned Cardinality Correction for Multi-Way Joins",
            "Databases",
            "numbered",
            [
                (
                    1,
                    "1. Cost Formulation\n"
                    "Join operator enumeration bounds dynamic programming cost across correlated "
                    "predicates using hypergraph plan trees.\n"
                    "C_join = c_cpu * R_rows + c_io * B_pages\n"
                    "Independence assumptions inside histogram synopses underestimate six-way "
                    "foreign-key join cardinalities by three orders of magnitude, causing Postgres "
                    "planners to select nested-loop plans over hash joins.\n\n"
                    "SketchJoin maintains lightweight count-min tuple sketches calibrated online after "
                    "each query execution feedback cycle using exponentially decaying learning rates.",
                ),
                (
                    2,
                    "2. Join Order Benchmark Results\n"
                    "Evaluated on the 113-query JOB workload on PostgreSQL 16, SketchJoin lowered "
                    "99th-percentile query execution latency from 18.4 seconds to 2.9 seconds (6.34x "
                    "speedup) with only 1.1 ms optimization overhead. Zero worst-case plan regressions "
                    "exceeded 10% across the entire IMDB join benchmark suite.",
                ),
            ],
        ),
        # P18: Computational Fluid Dynamics
        _make_text_paper(
            18,
            "Wall-Modeled Large Eddy Simulation of Transonic Airfoil Buffet",
            "Fluid Dynamics",
            "numbered",
            [
                (
                    1,
                    "1. Governing Equations\n"
                    "Filtered compressible momentum equations close subgrid stress via dynamic "
                    "Smagorinsky eddy viscosity:\n"
                    "$$\\tau_{ij}^{sgs} = -2 (C_s \\Delta)^2 |\\bar{S}| \\bar{S}_{ij}$$\n"
                    "Using CFL = 0.45 consistently prevented dispersive shock oscillations. Fifth-order "
                    "WENO-Z characteristic reconstruction preserves crisp lambda-shock feet without "
                    "excessive numerical dissipation across turbulent boundary-layer separation pockets.\n\n"
                    "Equilibrium logarithmic wall stress models feed viscous shear traction directly "
                    "into the first off-wall control volume centered at y+ = 65 across 140M hexahedra.",
                ),
                (
                    2,
                    "2. Wind Tunnel Validation\n"
                    "At Mach 0.73 and Reynolds 4.0e6, WMLES predicted shock buffet frequency at "
                    "St = 0.068 matching experimental tunnel measurements within 2.9% error. Root-mean-square "
                    "pressure fluctuations tracked unsteady Kulite chordwise taps across X/c = 0.45 to 0.85.",
                ),
            ],
        ),
        # P19: Hardware Architecture (Contradicts P02 FP8 vs INT4 quantization findings)
        _make_text_paper(
            19,
            "Vortex-V: RISC-V INT4 Group-Quantized Attention Engine",
            "Computer Architecture",
            "numbered",
            [
                (
                    1,
                    "1. Vector Functional Units\n"
                    "Vortex-V integrates 512-bit RISC-V vector lanes supporting hardware INT4-LUT "
                    "dequantization per 16-element channel micro-group. Custom vector-matrix micro-ops "
                    "unpack four-bit packed nibbles inline during vector register file bank reads, "
                    "hiding asymmetric zero-point affine conversions inside decode issue slots.\n\n"
                    "Synthesized in TSMC N5 at 1.4 GHz, sixteen vector cores occupy 24.6 mm2 silicon.",
                ),
                (
                    2,
                    "2. Quantization Accuracy Comparison\n"
                    "Unlike per-tensor INT4 schemes that suffer outlier degradation across attention "
                    "sink keys, 16-element group-wise INT4 matched FP8-E4M3 LongBench accuracy (48.1 "
                    "vs 48.2) while delivering an extra 1.85x SRAM area density reduction compared to "
                    "FP8 datapaths. Fine-grained 16-element grouping obviates floating-point mantissa "
                    "multipliers without degrading needle-in-haystack multi-document QA retrieval.",
                ),
            ],
        ),
        # P20: Epidemiology Vaccine Effectiveness (Within-paper confounding)
        _make_text_paper(
            20,
            "Multicenter Seasonal RSV Vaccine Effectiveness Surveillance",
            "Epidemiology",
            "biomedical_unnumbered",
            [
                (
                    1,
                    "Materials and Methods\n"
                    "Test-negative case-control surveillance enrolled 6,420 hospitalized adults "
                    "across 22 academic medical centers. Nasopharyngeal swabs underwent multiplex "
                    "RT-PCR testing within 48 hours of admission and electronic immunization registries "
                    "verified RSVpreF dose timing at least 14 days prior to symptom onset.\n\n"
                    "Statistical Model Specification\n"
                    "Covariate propensity splines adjusted continuously for Charlson frailty index, "
                    "nursing home residency status, census-region hospital bed occupancy, and weekly "
                    "viral testing intensity across participating pulmonary ICUs.",
                ),
                (
                    2,
                    "Findings\n"
                    "Unadjusted pooled vaccine effectiveness against acute RSV hospitalization "
                    "measured 92.4% across all vaccinated admissions. Stratified crude odds ratios "
                    "appeared consistent across adults aged 60 to 74 and those over 75 years.\n\n"
                    "Limitations\n"
                    "After multivariable logistic regression adjusting for age, immunocompromised "
                    "comorbidity index, and calendar-week test propensity, adjusted effectiveness "
                    "narrowed to 68.1% (95% CI: 59.2% to 75.4%), contradicting the unadjusted 92.4% "
                    "headline estimate due to healthy-vaccinee confounding.",
                ),
            ],
        ),
        # P21: Software Engineering / Fuzzing
        _make_text_paper(
            21,
            "TypeMut: Grammar-Guided Differential Fuzzing for WebAssembly Engines",
            "Software Engineering",
            "numbered",
            [
                (
                    1,
                    "1. Coverage Feedback Strategy\n"
                    "TypeMut schedules seed mutations proportional to unexplored basic-block dominance "
                    "frontier scores. Typed Wasm AST combinators synthesize SIMD vector shuffles, "
                    "tail-call reference cycles, and structured exception traps guaranteeing 98.4% "
                    "validation pass rates ahead of JIT tiered compilation.\n\n"
                    "2. Vulnerability Discovery Table\n"
                    "Differential executions compare V8 TurboFan, SpiderMonkey Ion, and Wasmtime "
                    "Cranelift across deterministic canonical NaN normalization invariants.\n"
                    "Table 3: 72-hour fuzzing campaign bugs confirmed across JIT runtimes.\n"
                    "Fuzzer | Unique_CVEs | Execs_Per_Sec | Branch_Cov\n"
                    "AFL++ | 4 | 1,820 | 64.2%\n"
                    "TypeMut | 19 | 5,410 | 87.6%",
                ),
                (
                    2,
                    "3. Root Cause Taxonomy\n"
                    "Twelve of nineteen CVEs stemmed from bounds-check elimination miscompilations "
                    "under 64-bit memory32 wrapping indices in speculative loop unrolling passes.",
                ),
            ],
        ),
        # P22: Astrophysics / Exoplanets
        _make_text_paper(
            22,
            "JWST NIRSpec Transmission Spectroscopy of Sub-Neptune K2-18b",
            "Astrophysics",
            "numbered",
            [
                (
                    1,
                    "1. Transit Depth Model\n"
                    "Wavelength-dependent atmospheric absorption modifies primary eclipse depth "
                    "relative to host stellar radius:\n"
                    "$$\\Delta F(\\lambda) = \\left(\\frac{R_p + H(\\lambda)}{R_\\star}\\right)^2$$\n"
                    "Two independent transit reductions across G395H NRS1 and NRS2 detectors corrected "
                    "intra-pixel gain drifts and stellar spot unocculted contamination between 2.8 "
                    "and 5.2 microns using joint parametric limb-darkening priors.\n\n"
                    "Radiative-convective equilibrium grids evaluated cloud-deck pressures ranging from "
                    "0.1 bar down to 10 bar across solar and super-solar metallicity atmospheres.",
                ),
                (
                    2,
                    "2. Retrieved Mixing Ratios\n"
                    "Bayesian nested sampling detected methane at log10(X_CH4) = -2.04 (+/- 0.28) "
                    "and carbon dioxide at log10(X_CO2) = -1.75 (+/- 0.31) at 5.0-sigma combined "
                    "significance. Upper limits on carbon monoxide log10(X_CO) < -3.1 favor hydrogen-rich "
                    "temperate envelopes beneath attenuated tropospheric water condensation clouds.",
                ),
            ],
        ),
        # P23: Renewable Energy / Perovskites
        _make_text_paper(
            23,
            "Bidentate Carboxylate Passivation in Inverted Perovskite Solar Cells",
            "Renewable Energy",
            "numbered",
            [
                (
                    1,
                    "1. Device Fabrication\n"
                    "Formamidinium-rich perovskite films were spin-coated inside N2 gloveboxes with "
                    "2-fluoro-4-carboxypyridine interface passivation.\n"
                    "Here V_oc = 1.18 V under AM1.5G illumination.\n"
                    "Bidentate coordination chelates under-coordinated Pb2+ surface halide vacancies "
                    "without stripping brittle self-assembled carbazole monolayers beneath FAPbI3 "
                    "absorbers, raising photoluminescence quantum yield 3.4-fold cleanly.\n\n"
                    "Cross-sectional scanning electron microscopy verified monolithic grains exceeding "
                    "920 nm lateral width spanning the full 640 nm absorber thickness.",
                ),
                (
                    2,
                    "2. Photovoltaic Stability Results\n"
                    "Passivated inverted devices achieved 25.8% certified power conversion efficiency "
                    "and retained 80% initial efficiency for T80 = 1,840 hours under 65 degrees Celsius "
                    "maximum-power-point damp heat. Unpassivated reference stacks dropped below 80% "
                    "within 420 hours due to accelerated iodide migration along grain boundaries.",
                ),
            ],
        ),
        # P24: Differential Privacy (plus running headers across 2 pages)
        _make_text_paper(
            24,
            "DP-ClipGuard: Tight Moments Accountant Bounds for Pretraining",
            "Privacy/Security",
            "numbered",
            [
                (
                    1,
                    "1. Privacy Calibration Theorem\n"
                    "Under Poisson subsampling ratio q over T optimizer steps, Gaussian noise scale "
                    "sigma guarantees (epsilon, delta)-DP:\n"
                    "$$\\sigma \\ge \\frac{c_2 \\cdot q \\sqrt{T \\ln(1/\\delta)}}{\\epsilon}$$\n"
                    "Adaptive quantile per-layer gradient clipping dynamically tracks heavy-tailed "
                    "embedding update norms so rare factual tokens never trigger global gradient "
                    "clipping bias in early transformer attention blocks.\n\n"
                    "2. Privacy-Utility Tradeoffs\n"
                    "All autoregressive language models pretrained for 1.2B tokens using identical "
                    "tokenizers and Rényi differential privacy accountants.\n"
                    "Table 4: Language model perplexity at fixed (epsilon=3.0, delta=1e-6) privacy budget.\n"
                    "Method | Clip_Norm | Noise_Mult | WikiText_PPL\n"
                    "DP-SGD-Base | 1.0 | 0.85 | 28.4\n"
                    "DP-ClipGuard | 0.4 | 0.62 | 21.7",
                ),
                (
                    2,
                    "3. Limitations on Batch Size Contradiction\n"
                    "Increasing physical batch size improved gradient SNR when sigma was held "
                    "constant, yet fixed-epoch compute budgets caused per-step noise amplification "
                    "to degrade downstream truthfulness beyond batch size 4,096. Consequently, "
                    "scaling compute under fixed privacy accountants requires balancing step count T "
                    "jointly with gradient variance rather than maximizing batch size naively.\n\n"
                    "References\n[1] Abadi M et al. Deep Learning with Differential Privacy. CCS 2016.",
                ),
            ],
        ),
    ]
    for paper in text_papers:
        ext = TEXT_PAPER_EXPANSIONS.get(int(paper["paper_id"]))
        if not ext:
            continue
        pages = paper["corrected_pages"]
        if ext.get("methods_extra") and pages:
            pages[0]["text"] = pages[0]["text"] + ext["methods_extra"]
        if ext.get("results_extra") and len(pages) >= 2:
            pages[1]["text"] = _inject_before_marker(
                pages[1]["text"],
                ext["results_extra"],
                ("\n\nLimitations\n", "\n\nReferences\n"),
            )
    return text_papers


def _build_queries() -> list[dict[str, Any]]:
    """Build 50 balanced queries (10 per category) with exact page-verified gold anchors."""
    return [
        # --- TABLE QUERIES (10) ---
        {
            "query_id": "Q01",
            "category": "table",
            "query": "In Table 1 of the SciLit-24 chunking study, what Recall@5 and MRR did Hier-Corrected achieve vs Fixed-500?",
            "gold_passages": [
                {
                    "paper_id": 1,
                    "section_hint": "3. results",
                    "expected_page": 3,
                    "anchors": [
                        "Hier-Corrected | 0.98 | 0.94 | 0.00",
                        "Fixed-500 | 0.78 | 0.69 | 0.91",
                    ],
                }
            ],
        },
        {
            "query_id": "Q02",
            "category": "table",
            "query": "What latency and logical error rate did CryoUF-Systolic achieve compared to MWPM-RoomTemp in Table 1?",
            "gold_passages": [
                {
                    "paper_id": 3,
                    "section_hint": "ii. cryogenic hardware",
                    "expected_page": 1,
                    "anchors": ["CryoUF-Systolic", "390", "2.1e-5", "MWPM-RoomTemp"],
                }
            ],
        },
        {
            "query_id": "Q03",
            "category": "table",
            "query": "In Table 2 of Trimmed-GS, how many million primitives, PSNR, and FPS did Trimmed-GS achieve?",
            "gold_passages": [
                {
                    "paper_id": 5,
                    "section_hint": "iii. experiments",
                    "expected_page": 1,
                    "anchors": ["Trimmed-GS | 1.38 | 25.19 | 144", "3DGS-Base | 5.42"],
                }
            ],
        },
        {
            "query_id": "Q04",
            "category": "table",
            "query": "What were the week-9 ctDNA cleared vs persistent cohort counts, MPR percentages, and 24-month EFS in Table 1?",
            "gold_passages": [
                {
                    "paper_id": 8,
                    "section_hint": "findings",
                    "expected_page": 2,
                    "anchors": [
                        "Cleared_T2 | 136 | 94.1% | 91.2%",
                        "Persistent_T2 | 76 | 19.6% | 42.5%",
                    ],
                }
            ],
        },
        {
            "query_id": "Q05",
            "category": "table",
            "query": "In Table 2 of the CMIP6 overshoot study, what temperature anomaly and sea level rise are projected under SSP2-4.5 and SSP5-8.5?",
            "gold_passages": [
                {
                    "paper_id": 12,
                    "section_hint": "2. simulation scenarios",
                    "expected_page": 1,
                    "anchors": ["SSP2-4.5 | 4.5 | 2.68 | 62.5", "SSP5-8.5 | 8.5 | 4.35 | 94.2"],
                }
            ],
        },
        {
            "query_id": "Q06",
            "category": "table",
            "query": "How many unique CVEs, executions per second, and branch coverage did TypeMut achieve vs AFL++ in Table 3?",
            "gold_passages": [
                {
                    "paper_id": 21,
                    "section_hint": "2. vulnerability discovery table",
                    "expected_page": 1,
                    "anchors": ["TypeMut | 19 | 5,410 | 87.6%", "AFL++ | 4 | 1,820"],
                }
            ],
        },
        {
            "query_id": "Q07",
            "category": "table",
            "query": "What clip norm, noise multiplier, and WikiText perplexity did DP-ClipGuard reach in Table 4?",
            "gold_passages": [
                {
                    "paper_id": 24,
                    "section_hint": "2. privacy-utility tradeoffs",
                    "expected_page": 1,
                    "anchors": ["DP-ClipGuard | 0.4 | 0.62 | 21.7", "epsilon=3.0, delta=1e-6"],
                }
            ],
        },
        {
            "query_id": "Q08",
            "category": "table",
            "query": "What were the SSP1-2.6 radiative forcing and sea level values in the CMIP6 scenario table?",
            "gold_passages": [
                {
                    "paper_id": 12,
                    "section_hint": "2. simulation scenarios",
                    "expected_page": 1,
                    "anchors": ["SSP1-2.6 | 2.6 | 1.72 | 43.0"],
                }
            ],
        },
        {
            "query_id": "Q09",
            "category": "table",
            "query": "Which baseline method in SciLit-24 Table 1 had a 0.91 boundary fragmentation score?",
            "gold_passages": [
                {
                    "paper_id": 1,
                    "section_hint": "3. results",
                    "expected_page": 3,
                    "anchors": ["Fixed-500 | 0.78 | 0.69 | 0.91"],
                }
            ],
        },
        {
            "query_id": "Q10",
            "category": "table",
            "query": "What distance d and logical error did MWPM-RoomTemp produce in Table 1?",
            "gold_passages": [
                {
                    "paper_id": 3,
                    "section_hint": "ii. cryogenic hardware",
                    "expected_page": 1,
                    "anchors": ["MWPM-RoomTemp", "d=11", "1180", "1.9e-5"],
                }
            ],
        },
        # --- EQUATION QUERIES (10) ---
        {
            "query_id": "Q11",
            "category": "equation",
            "query": "What contrastive training loss equation L_bge and temperature parameter were used in Section 2.1?",
            "gold_passages": [
                {
                    "paper_id": 1,
                    "section_hint": "2. methodology",
                    "expected_page": 2,
                    "anchors": ["L_{bge}", "0.02"],
                }
            ],
        },
        {
            "query_id": "Q12",
            "category": "equation",
            "query": "What phase-locking synchronization formula I_sync is defined in the EEG seizure prediction study?",
            "gold_passages": [
                {
                    "paper_id": 9,
                    "section_hint": "2. synchronization feature formulation",
                    "expected_page": 1,
                    "anchors": ["I_sync", "\\phi_a(t) - \\phi_b(t)"],
                }
            ],
        },
        {
            "query_id": "Q13",
            "category": "equation",
            "query": "Write the Pedersen commitment inner-product check equation for LookupFold in Section IV-A.",
            "gold_passages": [
                {
                    "paper_id": 10,
                    "section_hint": "iv-a. algebraic inner-product relation",
                    "expected_page": 1,
                    "anchors": ["\\langle q, d_i \\rangle", "q_j d_{i,j} = 0"],
                }
            ],
        },
        {
            "query_id": "Q14",
            "category": "equation",
            "query": "What staggered difference-in-differences equation models Y_it in the municipal transit study?",
            "gold_passages": [
                {
                    "paper_id": 11,
                    "section_hint": "identification strategy",
                    "expected_page": 1,
                    "anchors": ["Y_{it}", "Post_{it}"],
                }
            ],
        },
        {
            "query_id": "Q15",
            "category": "equation",
            "query": "What formula links optical depth tau_550 and cloud fraction A_cloud to radiative forcing Delta F_aero?",
            "gold_passages": [
                {
                    "paper_id": 12,
                    "section_hint": "1. model physics",
                    "expected_page": 1,
                    "anchors": ["\\Delta F_{aero}", "\\tau_{550}"],
                }
            ],
        },
        {
            "query_id": "Q16",
            "category": "equation",
            "query": "What quadratic cost function J over 40 horizon steps optimizes quadrotor slung-load transport?",
            "gold_passages": [
                {
                    "paper_id": 13,
                    "section_hint": "1. optimal control formulation",
                    "expected_page": 1,
                    "anchors": ["\\sum_{k=0}^{39}", "\\phi_N(x_{40})"],
                }
            ],
        },
        {
            "query_id": "Q17",
            "category": "equation",
            "query": "How is PostgreSQL join operator cost C_join formulated in SketchJoin?",
            "gold_passages": [
                {
                    "paper_id": 17,
                    "section_hint": "1. cost formulation",
                    "expected_page": 1,
                    "anchors": ["C_join = c_cpu * R_rows + c_io * B_pages"],
                }
            ],
        },
        {
            "query_id": "Q18",
            "category": "equation",
            "query": "What dynamic Smagorinsky subgrid stress equation tau_ij^sgs closes compressible flow in WMLES?",
            "gold_passages": [
                {
                    "paper_id": 18,
                    "section_hint": "1. governing equations",
                    "expected_page": 1,
                    "anchors": ["\\tau_{ij}^{sgs}", "C_s \\Delta"],
                }
            ],
        },
        {
            "query_id": "Q19",
            "category": "equation",
            "query": "What eclipse transit depth formula Delta F(lambda) relates planetary scale height H to stellar radius R_star?",
            "gold_passages": [
                {
                    "paper_id": 22,
                    "section_hint": "1. transit depth model",
                    "expected_page": 1,
                    "anchors": ["\\Delta F(\\lambda)", "R_p + H(\\lambda)"],
                }
            ],
        },
        {
            "query_id": "Q20",
            "category": "equation",
            "query": "What differential privacy noise scale inequality sigma relates Poisson subsampling q, T steps, and epsilon/delta?",
            "gold_passages": [
                {
                    "paper_id": 24,
                    "section_hint": "1. privacy calibration theorem",
                    "expected_page": 1,
                    "anchors": ["\\sigma \\ge", "T \\ln(1/\\delta)"],
                }
            ],
        },
        # --- NUMERICAL RESULT QUERIES (10) ---
        {
            "query_id": "Q21",
            "category": "numerical_result",
            "query": "What decode speed tokens/sec, speedup ratio, and VRAM savings did FlashTileKV reach on H100 SXM5?",
            "gold_passages": [
                {
                    "paper_id": 2,
                    "section_hint": "iv. evaluation",
                    "expected_page": 1,
                    "anchors": ["985 tokens/sec", "2.39x speedup", "58.6 percent"],
                }
            ],
        },
        {
            "query_id": "Q22",
            "category": "numerical_result",
            "query": "What pathologic complete response rate and odds ratio were found for CXCL13-high triple-negative breast tumors?",
            "gold_passages": [
                {
                    "paper_id": 4,
                    "section_hint": "results",
                    "expected_page": 2,
                    "anchors": ["78.4 percent", "odds ratio 8.83", "p = 0.0004"],
                }
            ],
        },
        {
            "query_id": "Q23",
            "category": "numerical_result",
            "query": "What compression factor and PSNR difference did Trimmed-GS achieve in its conclusion?",
            "gold_passages": [
                {
                    "paper_id": 5,
                    "section_hint": "iv. conclusion",
                    "expected_page": 2,
                    "anchors": ["3.93x primitive compression", "0.05 dB PSNR loss"],
                }
            ],
        },
        {
            "query_id": "Q24",
            "category": "numerical_result",
            "query": "What seizure sensitivity and false alarm rate did PLV-Transformer reach on CHB-MIT?",
            "gold_passages": [
                {
                    "paper_id": 9,
                    "section_hint": "3. results",
                    "expected_page": 2,
                    "anchors": ["93.8% sensitivity", "0.08 false alarms per hour", "18.4 mW"],
                }
            ],
        },
        {
            "query_id": "Q25",
            "category": "numerical_result",
            "query": "How fast was LookupFold verification in milliseconds and proof size compared to Halo2?",
            "gold_passages": [
                {
                    "paper_id": 10,
                    "section_hint": "iv-b. verifier latency benchmark",
                    "expected_page": 2,
                    "anchors": ["140 ms", "38.2 KB proof size", "1,920 ms"],
                }
            ],
        },
        {
            "query_id": "Q26",
            "category": "numerical_result",
            "query": "By what percentage and standard error did light-rail station proximity raise five-year retail payroll employment?",
            "gold_passages": [
                {
                    "paper_id": 11,
                    "section_hint": "empirical results",
                    "expected_page": 2,
                    "anchors": ["11.6%", "SE 2.1%"],
                }
            ],
        },
        {
            "query_id": "Q27",
            "category": "numerical_result",
            "query": "What position RMSE error and flight speed did the slung-load quadrotor MPC controller achieve?",
            "gold_passages": [
                {
                    "paper_id": 13,
                    "section_hint": "2. flight test accuracy",
                    "expected_page": 2,
                    "anchors": ["4.8 cm RMSE", "14 m/s", "7.2 ms"],
                }
            ],
        },
        {
            "query_id": "Q28",
            "category": "numerical_result",
            "query": "What ops/sec throughput and p99 latency did PipeRaft sustain across a 5-region WAN vs standard Raft?",
            "gold_passages": [
                {
                    "paper_id": 16,
                    "section_hint": "v. empirical throughput",
                    "expected_page": 2,
                    "anchors": ["148,000 ops/sec", "74 ms p99", "41,000 ops/sec"],
                }
            ],
        },
        {
            "query_id": "Q29",
            "category": "numerical_result",
            "query": "What CH4 and CO2 log10 mixing ratios were measured by JWST NIRSpec on exoplanet K2-18b?",
            "gold_passages": [
                {
                    "paper_id": 22,
                    "section_hint": "2. retrieved mixing ratios",
                    "expected_page": 2,
                    "anchors": ["log10(X_CH4) = -2.04", "log10(X_CO2) = -1.75", "5.0-sigma"],
                }
            ],
        },
        {
            "query_id": "Q30",
            "category": "numerical_result",
            "query": "What certified power conversion efficiency and T80 stability hours did bidentate-passivated perovskite cells reach?",
            "gold_passages": [
                {
                    "paper_id": 23,
                    "section_hint": "2. photovoltaic stability results",
                    "expected_page": 2,
                    "anchors": ["25.8% certified power conversion efficiency", "T80 = 1,840 hours"],
                }
            ],
        },
        # --- MULTI-SECTION QUERIES (10) ---
        {
            "query_id": "Q31",
            "category": "multi_section",
            "query": "In FlashTileKV, how many sink tokens stay in BF16 (Section II.A), how many producer warps stream TMA tiles (Section II.B), and what LongBench score is kept in Section V?",
            "gold_passages": [
                {
                    "paper_id": 2,
                    "section_hint": "ii. system design",
                    "expected_page": 1,
                    "anchors": ["first 8 sink tokens", "Four asynchronous TMA producer warps"],
                },
                {
                    "paper_id": 2,
                    "section_hint": "v. conclusion",
                    "expected_page": 2,
                    "anchors": ["48.2 vs 48.4 dense BF16"],
                },
            ],
        },
        {
            "query_id": "Q32",
            "category": "multi_section",
            "query": "In the Cryogenic Surface Code decoder paper, how does leakage reduction at 4.2K compare with overall speedup and physical error rate in the Appendix?",
            "gold_passages": [
                {
                    "paper_id": 3,
                    "section_hint": "ii. cryogenic hardware",
                    "expected_page": 1,
                    "anchors": ["static leakage by 64 percent"],
                },
                {
                    "paper_id": 3,
                    "section_hint": "v. conclusion",
                    "expected_page": 1,
                    "anchors": ["3.02x latency reduction"],
                },
                {
                    "paper_id": 3,
                    "section_hint": "appendix",
                    "expected_page": 2,
                    "anchors": ["p_phys = 0.0028"],
                },
            ],
        },
        {
            "query_id": "Q33",
            "category": "multi_section",
            "query": "In the TNBC biomarker study, which TaqMan target transcripts were quantified via qPCR and what antibody clone dilution targeted CXCL13 in the Appendix?",
            "gold_passages": [
                {
                    "paper_id": 4,
                    "section_hint": "materials and methods",
                    "expected_page": 1,
                    "anchors": ["CXCL13 and ISG15 transcript abundance", "delta-delta-Ct"],
                },
                {
                    "paper_id": 4,
                    "section_hint": "appendix",
                    "expected_page": 2,
                    "anchors": ["RM0419-9D12, 1:400 dilution"],
                },
            ],
        },
        {
            "query_id": "Q34",
            "category": "multi_section",
            "query": "What cumulative transmittance threshold triggers Trimmed-GS pruning in Section II.A and what FPS did it hit on Bicycle in Section III?",
            "gold_passages": [
                {
                    "paper_id": 5,
                    "section_hint": "ii. adaptive pruning",
                    "expected_page": 1,
                    "anchors": ["0.0012 cumulative transmittance"],
                },
                {
                    "paper_id": 5,
                    "section_hint": "iii. experiments",
                    "expected_page": 1,
                    "anchors": ["Trimmed-GS | 1.38 | 25.19 | 144"],
                },
            ],
        },
        {
            "query_id": "Q35",
            "category": "multi_section",
            "query": "What timing parameters were configured in PipeRaft Section X and what commit latency did those settings sustain in Section V?",
            "gold_passages": [
                {
                    "paper_id": 16,
                    "section_hint": "v. empirical throughput",
                    "expected_page": 2,
                    "anchors": ["74 ms p99 commit latency"],
                },
                {
                    "paper_id": 16,
                    "section_hint": "x. hyperparameter appendix",
                    "expected_page": 2,
                    "anchors": ["25 ms and election timeout randomized between 150 and 300 ms"],
                },
            ],
        },
        {
            "query_id": "Q36",
            "category": "multi_section",
            "query": "What join cost formula is defined in SketchJoin Section 1 and what p99 query latency reduction did it produce on PostgreSQL 16 JOB in Section 2?",
            "gold_passages": [
                {
                    "paper_id": 17,
                    "section_hint": "1. cost formulation",
                    "expected_page": 1,
                    "anchors": ["C_join = c_cpu * R_rows + c_io * B_pages"],
                },
                {
                    "paper_id": 17,
                    "section_hint": "2. join order benchmark results",
                    "expected_page": 2,
                    "anchors": ["18.4 seconds to 2.9 seconds"],
                },
            ],
        },
        {
            "query_id": "Q37",
            "category": "multi_section",
            "query": "What CFL value prevented shock oscillations in WMLES Section 1 and what experimental buffet Strouhal number error was measured in Section 2?",
            "gold_passages": [
                {
                    "paper_id": 18,
                    "section_hint": "1. governing equations",
                    "expected_page": 1,
                    "anchors": ["Using CFL = 0.45 consistently"],
                },
                {
                    "paper_id": 18,
                    "section_hint": "2. wind tunnel validation",
                    "expected_page": 2,
                    "anchors": ["St = 0.068", "within 2.9% error"],
                },
            ],
        },
        {
            "query_id": "Q38",
            "category": "multi_section",
            "query": "What open-circuit voltage V_oc was recorded in perovskite film fabrication (Section 1) and what damp-heat T80 durability resulted in Section 2?",
            "gold_passages": [
                {
                    "paper_id": 23,
                    "section_hint": "1. device fabrication",
                    "expected_page": 1,
                    "anchors": ["V_oc = 1.18 V"],
                },
                {
                    "paper_id": 23,
                    "section_hint": "2. photovoltaic stability results",
                    "expected_page": 2,
                    "anchors": ["T80 = 1,840 hours"],
                },
            ],
        },
        {
            "query_id": "Q39",
            "category": "multi_section",
            "query": "What maximum parent token limit is described in Section 2 of Paper 1 and what MRR gain did Conclusion claim?",
            "gold_passages": [
                {
                    "paper_id": 1,
                    "section_hint": "2. methodology",
                    "expected_page": 2,
                    "anchors": ["1,200 BGE WordPiece tokens"],
                },
                {
                    "paper_id": 1,
                    "section_hint": "4. conclusion",
                    "expected_page": 3,
                    "anchors": ["raise MRR by 25 percentage points"],
                },
            ],
        },
        {
            "query_id": "Q40",
            "category": "multi_section",
            "query": "In PROSPECT-NSCLC, what raw median duplex depth was used in sequencing protocol and what hazard ratio did cleared patients reach in Findings?",
            "gold_passages": [
                {
                    "paper_id": 8,
                    "section_hint": "materials and methods",
                    "expected_page": 1,
                    "anchors": ["12,500x raw median duplex depth"],
                },
                {
                    "paper_id": 8,
                    "section_hint": "findings",
                    "expected_page": 2,
                    "anchors": ["hazard ratio 0.14"],
                },
            ],
        },
        # --- CONTRADICTORY FINDING QUERIES (10) ---
        {
            "query_id": "Q41",
            "category": "contradictory_finding",
            "query": "How do Paper 6 and Paper 7 disagree on whether flat 256-token chunks or expanded parent contexts yield higher retrieval quality?",
            "gold_passages": [
                {
                    "paper_id": 6,
                    "section_hint": "2. empirical findings on single-fact qa",
                    "expected_page": 2,
                    "anchors": ["flat 256-token chunking achieved 0.89 MRR", "0.77 MRR"],
                },
                {
                    "paper_id": 7,
                    "section_hint": "2. contradicting flat-chunk single-hop assumptions",
                    "expected_page": 2,
                    "anchors": ["improved multi-hop Context Recall@5 from 0.69 (flat 256) to 0.93"],
                },
            ],
        },
        {
            "query_id": "Q42",
            "category": "contradictory_finding",
            "query": "How do the Li-S electrolyte findings in Paper 14 and Paper 15 contradict each other regarding 4.5M LiTFSI capacity performance?",
            "gold_passages": [
                {
                    "paper_id": 14,
                    "section_hint": "2. electrochemical cycling performance",
                    "expected_page": 2,
                    "anchors": ["4.5M LiTFSI coin cells delivered 910 mAh/g"],
                },
                {
                    "paper_id": 15,
                    "section_hint": "2. contradictory low-temperature capacity collapse",
                    "expected_page": 2,
                    "anchors": ["collapses 1C capacity to 215 mAh/g", "retains 692 mAh/g"],
                },
            ],
        },
        {
            "query_id": "Q43",
            "category": "contradictory_finding",
            "query": "How does PROSPECT-NSCLC Limitations contradict or qualify the headline week-9 ctDNA clearance diagnostic threshold in Findings?",
            "gold_passages": [
                {
                    "paper_id": 8,
                    "section_hint": "findings",
                    "expected_page": 2,
                    "anchors": ["94.1% pathologic major response"],
                },
                {
                    "paper_id": 8,
                    "section_hint": "limitations",
                    "expected_page": 2,
                    "anchors": [
                        "specificity dropped to 61.5%",
                        "contradicting universal reliance on the 0.001 FDR threshold",
                    ],
                },
            ],
        },
        {
            "query_id": "Q44",
            "category": "contradictory_finding",
            "query": "How does the adjusted RSV vaccine effectiveness in Paper 20 Limitations contradict the unadjusted estimate in Findings?",
            "gold_passages": [
                {
                    "paper_id": 20,
                    "section_hint": "findings",
                    "expected_page": 2,
                    "anchors": ["Unadjusted pooled vaccine effectiveness", "92.4%"],
                },
                {
                    "paper_id": 20,
                    "section_hint": "limitations",
                    "expected_page": 2,
                    "anchors": [
                        "adjusted effectiveness narrowed to 68.1%",
                        "healthy-vaccinee confounding",
                    ],
                },
            ],
        },
        {
            "query_id": "Q45",
            "category": "contradictory_finding",
            "query": "Compare how FlashTileKV (Paper 2) and Vortex-V (Paper 19) disagree on INT4 vs FP8 quantization for attention cache accuracy.",
            "gold_passages": [
                {
                    "paper_id": 2,
                    "section_hint": "v. conclusion",
                    "expected_page": 2,
                    "anchors": ["48.2 vs 48.4 dense BF16"],
                },
                {
                    "paper_id": 19,
                    "section_hint": "2. quantization accuracy comparison",
                    "expected_page": 2,
                    "anchors": [
                        "16-element group-wise INT4 matched FP8-E4M3 LongBench accuracy (48.1 vs 48.2)"
                    ],
                },
            ],
        },
        {
            "query_id": "Q46",
            "category": "contradictory_finding",
            "query": "In DP-ClipGuard (Paper 24), why did increasing physical batch size beyond 4,096 contradict simple constant-sigma SNR gains?",
            "gold_passages": [
                {
                    "paper_id": 24,
                    "section_hint": "2. privacy-utility tradeoffs",
                    "expected_page": 1,
                    "anchors": ["DP-ClipGuard | 0.4 | 0.62 | 21.7"],
                },
                {
                    "paper_id": 24,
                    "section_hint": "3. limitations on batch size contradiction",
                    "expected_page": 2,
                    "anchors": ["degrade downstream truthfulness beyond batch size 4,096"],
                },
            ],
        },
        {
            "query_id": "Q47",
            "category": "contradictory_finding",
            "query": "What temperature boundary turns 4.5M LiTFSI from high-retention (Paper 14) into viscosity failure (Paper 15)?",
            "gold_passages": [
                {
                    "paper_id": 14,
                    "section_hint": "1. electrolyte design",
                    "expected_page": 1,
                    "anchors": ["4.5M LiTFSI in DOL/DME", "at 25 degrees Celsius"],
                },
                {
                    "paper_id": 15,
                    "section_hint": "2. contradictory low-temperature capacity collapse",
                    "expected_page": 2,
                    "anchors": ["below -10 degrees Celsius spikes viscosity 6.8-fold"],
                },
            ],
        },
        {
            "query_id": "Q48",
            "category": "contradictory_finding",
            "query": "Under tight latency SLAs vs multi-paragraph scientific queries, when do flat 256 chunks win (Paper 6) vs lose (Paper 7)?",
            "gold_passages": [
                {
                    "paper_id": 6,
                    "section_hint": "3. scope limitations",
                    "expected_page": 2,
                    "anchors": ["strictly to single-sentence encyclopedic fact lookup"],
                },
                {
                    "paper_id": 7,
                    "section_hint": "1. multi-hop evaluation setup",
                    "expected_page": 1,
                    "anchors": ["isolated 256-token windows sever parameter dependencies"],
                },
            ],
        },
        {
            "query_id": "Q49",
            "category": "contradictory_finding",
            "query": "Contrast how Paper 1's strict hierarchical expansion limits context dilution vs Paper 6's critique of unbounded parent windows.",
            "gold_passages": [
                {
                    "paper_id": 6,
                    "section_hint": "2. empirical findings on single-fact qa",
                    "expected_page": 2,
                    "anchors": ["distractor sentence dilution inside long parent windows"],
                },
                {
                    "paper_id": 1,
                    "section_hint": "2. methodology",
                    "expected_page": 2,
                    "anchors": ["up to 1,200 BGE WordPiece tokens", "strictly below 450 tokens"],
                },
            ],
        },
        {
            "query_id": "Q50",
            "category": "contradictory_finding",
            "query": "Which histological subgroup weakened PROSPECT-NSCLC molecular specificity compared to overall cleared patients?",
            "gold_passages": [
                {
                    "paper_id": 8,
                    "section_hint": "findings",
                    "expected_page": 2,
                    "anchors": ["91.2% two-year event-free survival"],
                },
                {
                    "paper_id": 8,
                    "section_hint": "limitations",
                    "expected_page": 2,
                    "anchors": [
                        "squamous carcinoma subgroup (n=58)",
                        "specificity dropped to 61.5%",
                    ],
                },
            ],
        },
    ]


def build_realistic_benchmark_corpus() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return 24 diverse academic papers and 50 manually labelled evaluation queries."""
    papers = [*_build_pdf_papers(), *_build_text_papers()]
    queries = _build_queries()
    return papers, queries
