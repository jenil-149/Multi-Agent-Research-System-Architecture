"""Domain-authentic multi-paragraph extensions so P01..P24 reach realistic multi-page scholarly scale."""

from __future__ import annotations

PDF_PAPER_EXPANSIONS: dict[int, dict[str, list[str]]] = {
    1: {
        "p2_methods_extra": [
            (
                "To quantify boundary stability across heterogeneous PDF generators, we "
                "partitioned document streams through coordinate-aware column reconstruction "
                "followed by deterministic WordPiece token budgeting bound directly to the "
                "BAAI/bge-small-en-v1.5 tokenizer vocabulary. Whenever an active parent window "
                "approached 1,200 tokens inside dense methodology sections, tail-aware lookahead "
                "balancing avoided creating tiny orphan parent remainders under 350 tokens while "
                "preserving strict section isolation across every major heading boundary."
            ),
            (
                "Child window partitioning enforced sentence integrity using abbreviation-aware "
                "boundary guards (preserving tokens such as Fig., et al., eq., and p < 0.001) "
                "and grouped contiguous multi-line table rows, LaTeX math displays, and explanatory "
                "captions inside atomic units. Overlap sliding back by 40 to 60 tokens occurred "
                "only between ordinary narrative prose blocks within identical subsections so "
                "adjacent parameter constraints remained co-located without duplicating equations."
            ),
            (
                "During retrieval evaluation, indexed child embeddings excluded References and "
                "bibliography blocks unless explicitly requested by provenance filters, preventing "
                "author citation lists from crowding top-k dense similarity rankings. Parent "
                "context reconstruction deduplicated shared parent identifiers in cosine-rank "
                "order and clamped combined retrieved context strictly under 2,400 tokens. When a "
                "top-ranked parent fit partially inside remaining token budget, the assembler fell "
                "back cleanly to the highest-scoring child excerpt rather than dropping coverage."
            ),
            (
                "End-to-end ingestion profiling recorded deterministic 24-character SHA-256 "
                "content UIDs per chunking version so re-ingesting updated manuscripts preserves "
                "legacy v1 records alongside v2 hierarchies while avoiding duplicate embeddings "
                "on idempotent worker retries inside transactional PostgreSQL sessions."
            ),
        ],
        "p3_results_extra": [
            (
                "Qualitative error inspection demonstrated that fixed-character splitting severed "
                "numerator-denominator math environments in 41 percent of equation-heavy sections "
                "and detached table column headers from bottom data rows on two-column pages. "
                "Conversely, structure-aware hierarchical chunking kept table schemas joined to "
                "all numeric entries and retained surrounding experimental parameter ranges needed "
                "for grounded numerical comparison across multi-section queries. Across compiled "
                "two-column IEEE layouts, x-coordinate histogram clustering restored reading order "
                "prior to block segmentation without external OCR dependencies."
            ),
        ],
    },
    2: {
        "p1_right_extra": [
            (
                "FP8 scale metadata updates execute asynchronously within circular shared-memory "
                "staging buffers partitioned into 4-warp producer groups and 8-warp WGMMA tensor "
                "consumer pipelines. Each KV page holds 16 token frames across 128 head channels "
                "aligned to 128-byte HBM3e cache sector boundaries, preventing uncoalesced burst "
                "reads across long autoregressive decode batches on NVIDIA H100 SXM5 nodes."
            ),
            (
                "Dequantization epilogues fuse per-page exponent bias compensation directly into "
                "register fragment loads prior to half-precision softmax rescaling, eliminating "
                "redundant intermediate shared-memory round trips across grouped-query attention."
            ),
        ],
        "p2_left_extra": [
            (
                "Ablating channel tile widths across 64, 128, and 256 elements revealed that 128 "
                "elements matches Hopper SM90a 128B shared memory swizzle modes while avoiding "
                "4-way bank conflicts during transposed value matrix loads. Sustained decode "
                "kernels achieved 91 percent of peak theoretical HBM3e memory bandwidth when batch "
                "sizes scaled from 8 to 32 concurrent 64k-token prompts without L2 thrashing."
            ),
            (
                "Warp stall attribution traces verified that asynchronous Barrier arrive-expect-tx "
                "synchronization hid over 94 percent of global FP8 scale table fetches behind active "
                "matrix multiply-accumulate cycles across all 132 H100 streaming multiprocessors."
            ),
        ],
    },
    3: {
        "p1_intro_note": [
            (
                "Monolithic dilution refrigerator wiring constrains classic room-temperature FPGA "
                "decoders once physical qubit arrays scale past two thousand stabilizer channels "
                "because passive copper coax heat leaks exceed 12 milliwatts at 4.2 Kelvin. "
                "Table 1 summarizes end-to-end decoding latency and logical error thresholds."
            ),
        ],
        "p2_methodology_extra": [
            (
                "Sub-threshold suppression verification swept physical code distances from d=5 through "
                "d=11 under circuit-level depolarizing noise incorporating measurement ancilla reset "
                "crosstalk. Across all tested stabilizer layouts, greedy boundary growth within the "
                "systolic union-find tree converged within 3.2 hardware clock cycles on average."
            ),
        ],
    },
    4: {
        "p1_methods_extra": [
            (
                "Single-cell gene expression libraries were aligned to GRCh38-2024-A transcripts "
                "and filtered for mitochondrial UMI fraction below 12 percent, doublet likelihood "
                "below 0.15 via Scrublet, and at least 800 detected transcripts per cell. Batch "
                "effects across enrollment centers were harmonized using scVI latent embeddings "
                "while preserving patient-level immune cell abundance estimates for permutation tests."
            ),
        ],
        "p2_results_extra": [
            (
                "Spatial proximity modeling revealed that CD8-positive exhausted progenitor T cells "
                "clustered within 22 microns of CXCL13-expressing mature dendritic foci exclusively "
                "in biopsies achieving complete pathologic clearance. Across multivariable Cox "
                "models adjusted for tumor stage and age, high stromal CXCL13 retained independent "
                "prognostic significance (hazard ratio 0.24, 95% CI 0.11 to 0.52, p = 0.0003). "
                "Bootstrap calibration across 2,000 resamples confirmed an optimism-corrected C-index "
                "of 0.84 outperforming baseline CPS PD-L1 IHC scores across both premenopausal and "
                "postmenopausal enrollment strata without treatment-arm heterogeneity."
            ),
        ],
    },
    5: {
        "p1_experiments_intro": [
            (
                "Table 2 evaluates Mip-NeRF360 Bicycle rendering frame rates, PSNR visual fidelity, "
                "and retained million primitive counts comparing baseline 3DGS-Base and Trimmed-GS."
            ),
        ],
        "p2_ablation_extra": [
            (
                "Cross-dataset validation on Tanks and Temples Truck and Train scenes confirmed "
                "that iterative transmittance thresholding reduced primitive sort keys by 74 percent "
                "without softening thin metallic cables or specular window highlights on mobile GPUs. "
                "Adaptive covariance regularization further suppressed needle-like sliver primitives "
                "near oblique grazing view frustums across unbounded outdoor urban scenes."
            ),
        ],
    },
    6: {
        "p1_setup_extra": [
            (
                "Every Wikipedia document chunking arm shared identical BGE-small-en-v1.5 document "
                "passages without query-time reranking models so pure chunk window size effects "
                "could be isolated cleanly across 1,200 open-domain single-hop factoid probes. "
                "Sentence-level exact entity span checks verified zero train-test corpus leakage "
                "against contrastive fine-tuning splits published with BGE checkpoints."
            ),
        ],
        "p2_findings_extra": [
            (
                "Latency decomposition attributed 62 percent of parent-expanded retrieval delay to "
                "larger downstream cross-attention KV prefill buffers rather than pgvector ANN "
                "lookup time when strict 800-token generation context caps were enforced. Even when "
                "deduplicating repeated parent spans, single-sentence biography trivia queries saw "
                "higher lexical dilution inside multi-paragraph career summary windows."
            ),
        ],
    },
}


TEXT_PAPER_EXPANSIONS: dict[int, dict[str, str]] = {
    7: {
        "methods_extra": (
            "\n\nCorpus Stratification and Experimental Controls\n"
            "Benchmark manuscripts spanned clinical oncology trials, distributed storage systems, "
            "computational fluid dynamics, and astrophysical Bayesian inference papers containing "
            "multiple equations and tables spanning two to six PDF pages. Every compared indexing "
            "pipeline used identical BGE-small-en-v1.5 embeddings and normalized cosine scoring so "
            "recall differences reflected solely chunk boundary integrity and parent-child "
            "hierarchy rather than retriever capacity or reranking heuristics.\n\n"
            "Token budget sweeps tested caps at 1,500, 2,400, and 3,600 tokens per query; "
            "deduplicated parent expansion at 2,400 tokens preserved complete methodological "
            "context alongside numeric result tables while trimming tail redundancy cleanly. "
            "Inter-annotator agreement across two PhD domain curators reached kappa = 0.89 on "
            "identifying exact minimal gold spans required to answer cross-section synthesis queries.\n\n"
            "Sensitivity ablations confirmed that disabling parent deduplication caused three to "
            "four neighboring children from the same 1,100-token Methods section to repeatedly "
            "inject identical paragraphs, consuming 4,100+ tokens while hiding contradicting results "
            "ranked fourth and fifth from downstream synthesis prompts."
        ),
        "results_extra": (
            "\n\nAcross 180 multi-equation questions linking assumption equations in Section 2 to "
            "validation plots in Section 4, hierarchical child indexing with parent expansion "
            "reduced unsupported numerical hallucinations by 44 percent during blind expert audit. "
            "Precision-recall curves across budget caps showed clear Pareto dominance at 2,400 "
            "tokens where full parent coherence preserved statistical caveats without eviction."
        ),
    },
    8: {
        "methods_extra": (
            "\n\nClinical Cohort and Imaging Assessment\n"
            "Eligible patients presented histologically confirmed stage IIB-IIIB non-small cell "
            "lung cancer without actionable EGFR or ALK sensitizing mutations. Serial plasma "
            "collections occurred at baseline (T0), post-cycle-2 (T1), week-9 pre-surgery (T2), "
            "and 30 days post-resection (T3), alongside contrast chest CT RECIST 1.1 audits.\n\n"
            "Pathologic regression in resected surgical beds was scored centrally by two blinded "
            "thoracic pathologists measuring residual viable tumor percentage across embedded nodes. "
            "Tumors demonstrating less than or equal to 10 percent residual viable malignant "
            "cellularity qualified as major pathologic response endpoints under IASLC guidelines.\n\n"
            "Peripheral blood leukocyte sequencing matched at 4,000x deduplicated coverage cleanly "
            "removed canonical DNMT3A, TET2, and ASXL1 clonal hematopoiesis variants prior to "
            "building tumor-informed plasma minimal residual disease probability scores."
        ),
        "results_extra": (
            "\n\nLongitudinal landmark Cox regression confirmed that patients maintaining undetectable "
            "plasma ctDNA at both T2 and T3 remained relapse-free at 30 months in 93.4 percent "
            "of adenocarcinoma cases, establishing kinetic molecular clearance as an actionable "
            "biomarker for de-escalating post-operative immunotherapy duration."
        ),
    },
    9: {
        "methods_extra": (
            "\n\nArtifact Rejection and Wearable Hardware Constraints\n"
            "Motion and electro-oculographic transients were suppressed using adaptive recursive "
            "least-squares regression anchored to triaxial accelerometer channels sampled at 200 Hz. "
            "Quantized INT8 accumulator weights fit entirely inside 192 KB embedded eSRAM without "
            "external PSRAM page wakes, holding duty-cycled radio transmission overhead below 1.2 mW.\n\n"
            "Setting dropout = 0.15 and weight_decay = 0.01 prevented patient-specific overfitting "
            "during leave-one-out seizure onset horizon calibration across nocturnal sleep stages. "
            "Cross-channel coherence normalization scaled raw phase-locking magnitudes against "
            "five-minute moving median baselines so slow cortical electrode impedance drift after "
            "implantation never triggered spurious false positive pre-ictal alerts.\n\n"
            "Model distillation compressed an eight-head float32 teacher graph transformer into a "
            "two-head fixed-point integer accelerator operating reliably under 20 milliwatts."
        ),
        "results_extra": (
            "\n\nPre-ictal probability trajectories crossed alarm thresholds a median of 28.4 "
            "minutes prior to surface electrographic seizure onset across all focal temporal "
            "epilepsy cohorts while limiting nocturnal false alerts below 0.05 events per night."
        ),
    },
    10: {
        "methods_extra": (
            "\n\nSumcheck Folding Over Quantized Embedding Shards\n"
            "Vector databases partition 10 million int8 passages into 4,096 balanced Voronoi clusters "
            "indexed by IVF centroids verified inside a single batched IPA opening proof. Client "
            "wallets store only the 32-byte SHA-256 Merkle root of committed passage hashes and "
            "query BGE embeddings, preventing equivocating cloud retrievers from swapping chunks.\n\n"
            "During interactive Fiat-Shamir folding, log2(N) sumcheck rounds compress inner-product "
            "checks into a single scalar multilinear evaluation proved cleanly over BN254 curves. "
            "Lookup tables precomputing quantized 8-bit integer square norms keep range-check gate "
            "counts constant per candidate centroid probe without bloating witness generation RAM.\n\n"
            "Recursive folding trees aggregate 64 shard proofs concurrently in logarithmic depth "
            "for seamless client-side verification inside resource-constrained browser sandboxes."
        ),
        "results_extra": (
            "\n\nEnd-to-end network latency over 1 Gbps WAN links confirmed that transmitting the "
            "38.2 KB proof alongside top-10 candidate parent passages added under 4 milliseconds "
            "serialization overhead compared to unverified plaintext vector RPC endpoints."
        ),
    },
    11: {
        "methods_extra": (
            "\n\nMetropolitan Sample Construction and Tract Matching\n"
            "Annual Census LEHD Origin-Destination Employment Statistics from 2008 through 2023 "
            "were linked to GTFS light-rail station coordinates across eighteen transit expansions. "
            "Spatial donuts spanning 1.5 km to 6.0 km around newly opened platforms were weighted "
            "via inverse probability propensity scores balancing baseline commute mode shares.\n\n"
            "Standard errors clustered at metropolitan-area by year level accounted for spatial "
            "autocorrelation along contiguous transit station corridors. Robustness checks excluded "
            "tracts overlapping concurrent Opportunity Zone tax designated tracts or major hospital "
            "campus expansions so confounding fiscal shocks did not bias point elasticities.\n\n"
            "Pre-trend Wald hypothesis tests spanning lags t-6 through t-2 failed to reject joint "
            "parallel trends across both service payroll and commercial property lease registers."
        ),
        "results_extra": (
            "\n\nHeterogeneity breakdowns showed that service wage payroll expansion concentrated "
            "heavily within 800-meter walk-shed zones around multimodal transfer hubs while leaving "
            "peripheral residential suburban tracts largely unchanged over five-year horizons."
        ),
    },
    12: {
        "methods_extra": (
            "\n\nVolcanic Injection Plume Parameterization\n"
            "SO2 emission pulses are injected at 18 to 24 km tropical stratosphere altitudes and "
            "oxidized by prognostically transported OH radicals into H2SO4 droplets tracking log-normal "
            "size distributions across four coupled microphysical bins. Aerosol-cloud interactions "
            "modify cirrus ice crystal number concentrations near the extratropical tropopause.\n\n"
            "Coupled dynamic ocean circulation submodels resolve deep Meridional Overturning "
            "Cell heat uptake delays using 1-degree horizontal ocean grids integrated over 250-year "
            "overshoot peak-and-decline solar forcing trajectories with prognostic ice sheets."
        ),
        "results_extra": (
            "\n\nMulti-century overshoot extensions demonstrate that irreversible Antarctic basal "
            "ice-shelf melt trajectories decouple once decadal global temperature exceeds 2.8 C "
            "for more than thirty consecutive summers, committing multimeter long-term sea level rise. "
            "Early methane mitigation cuts peak warming overshoot duration by nearly four decades."
        ),
    },
    13: {
        "methods_extra": (
            "\n\nVisual-Inertial State Estimation and Aerodynamic Drag Compensation\n"
            "OnboardVIO fuses stereo monochrome frames at 60 Hz with 1 kHz IMU gyroscopes through "
            "an error-state Kalman filter while suspended cable azimuth and elevation angles derive "
            "from a Hall-effect magnetic gimbal encoder mounted cleanly at the frame belly.\n\n"
            "Rotor downwash impingement on slung aerodynamic payloads is compensated online via "
            "Gaussian process residual force predictors trained over indoor fan wind-wall sweeps. "
            "Solver real-time iteration schedules execute two SQP sweeps per 20 ms tick strictly "
            "inside deterministically pinned isolcpus flight-controller threads on Linux PREEMPT_RT.\n\n"
            "Slack-cable hybrid dynamics switch smoothly between taut spherical pendulum modes and "
            "free-fall ballistic load envelopes using complementarity multipliers."
        ),
        "results_extra": (
            "\n\nStress testing under sudden 45-degree step heading commands confirmed that control "
            "barrier function constraints kept peak cable tension within 82 percent of Dyneema "
            "tether yield limits across forty consecutive autonomous agile transitions."
        ),
    },
    14: {
        "methods_extra": (
            "\n\nCathode Fabrication and Slurry Conditioning\n"
            "Ketjenblack-sulfur composites (70 wt% active sulfur melt-diffused at 155 degrees "
            "Celsius) were cast onto carbon-coated aluminum current collectors at 3.2 mg/cm2 areal "
            "sulfur loading using water-soluble carboxymethyl cellulose binders. Cells were crimped "
            "inside argon gloveboxes (H2O < 0.1 ppm, O2 < 0.1 ppm) with 25-micron Celgard 2400.\n\n"
            "Four-probe stainless steel conductivity fixtures recorded bulk ionic conductance of "
            "4.2 mS/cm at 25 degrees Celsius, remaining sufficient to avoid ohmic concentration "
            "gradients across thick porous sulfur architectures under moderate ambient cycling."
        ),
        "results_extra": (
            "\n\nPost-mortem X-ray photoelectron spectroscopy after 300 room-temperature cycles showed "
            "minimal amorphous sulfur deposition on metallic lithium foils, confirming effective "
            "inhibition of dissolved polysulfide shuttle corrosion at 25 degrees Celsius."
        ),
    },
    15: {
        "methods_extra": (
            "\n\nGalvanostatic Intermittent Titration Kinetics Below Zero Celsius\n"
            "Diffusion coefficients evaluated via GITT pulses plummeted by nearly two orders of "
            "magnitude at -20 degrees Celsius inside 4.5M LiTFSI electrolytes due to stagnant ion-pair "
            "aggregates crystallizing along porous cathode tortuosity channels. Conversely, "
            "weakly solvating 1.2M LiFSI fluorinated ethers sustained liquid ion mobility to -40C.\n\n"
            "Cryogenic nuclear magnetic resonance spin-lattice relaxation measurements further "
            "documented a 78 percent slowdown in lithium self-diffusion coefficients inside clustered "
            "DOL/DME chelates below freezing compared to monodentate ethyl methyl carbonate diluents."
        ),
        "results_extra": (
            "\n\nDifferential scanning calorimetry confirmed a sharp glass-transition solidification "
            "signature near -14 degrees Celsius exclusively inside high-salt 4.5M formulations, "
            "explaining sudden overpotential polarization walls during cold-weather pulse discharges."
        ),
    },
    16: {
        "methods_extra": (
            "\n\nSpeculative In-Flight Replication Window and Crash Recovery\n"
            "Every follower node assigns monotonically incrementing term-index barriers inside "
            "RDMA ring buffers so out-of-order WAN packet arrivals stall apply ordering without "
            "dropping subsequent pipeline batches. Leader step-down handoffs drain unresolved "
            "uncommitted tail entries cleanly using pre-vote quorum probes across availability zones.\n\n"
            "Memory pressure under 100k concurrent clients stayed below 1.4 GB per replica via "
            "zero-copy slice arena pooling. Pipelined flow control throttles in-flight append RPCs "
            "dynamically based on exponential moving averages of follower disk fsync latency histograms."
        ),
        "results_extra": (
            "\n\nFailure injection drills killing minority data centers confirmed smooth sub-250 ms "
            "lease re-election recovery without violating read-your-own-writes session guarantees "
            "across YCSB-A heavy-update transactional database workloads."
        ),
    },
    17: {
        "methods_extra": (
            "\n\nPostgreSQL Custom Scan Hook and Sketch Memory Bounds\n"
            "Implemented as a shared_preload_libraries C extension inside PostgreSQL 16, SketchJoin "
            "intercepts join_search_hook calls to query compact 64 KB SIMD HyperLogLog-sketch "
            "regulators before GEQO or standard DP enumerates subplans. Feedback sketch updates "
            "run asynchronously in a background worker holding zero lock contention on planner paths.\n\n"
            "Setting learning_rate = 0.05 stabilized online cardinality step corrections cleanly. "
            "When observed tuple counts diverge more than 4x from independence estimates, dynamic "
            "penalty smoothing guards against oscillation between nested loops and parallel hash joins."
        ),
        "results_extra": (
            "\n\nEnd-to-end Join Order Benchmark runtime summed over all 113 multi-table predicates "
            "shrank from 214 seconds (default PostgreSQL 16 cost model) down to 39 seconds with zero "
            "catastrophic nested-loop memory spills across skewed foreign-key columns."
        ),
    },
    18: {
        "methods_extra": (
            "\n\nComputational Grid Topology and Subgrid Resolution\n"
            "Overset curvilinear C-O meshes surrounding the supercritical OAT15A airfoil resolved "
            "viscous sublayers through an algebraic inner log-law wall model matched seamlessly at "
            "the fifth off-wall finite-volume cell centroid. Explicit fourth-order Runge-Kutta "
            "dual-time stepping advanced compressible Navier-Stokes fluxes at non-dimensional delta_t = 0.002.\n\n"
            "Spanwise periodic boundary conditions spanning 0.35 chord lengths prevented artificial "
            "large-scale roller coherence while maintaining computational throughput on 512 GPU ranks."
        ),
        "results_extra": (
            "\n\nPhase-averaged Mach contours captured periodic trailing-edge pressure wave upstream "
            "propagation along the upper suction crest, confirming accurate turbulence-shock phase "
            "lag prediction required for active buffet load alleviation control laws."
        ),
    },
    19: {
        "methods_extra": (
            "\n\nRISC-V Vector ISA Extension and LUT Dequantizer Pipeline\n"
            "Sixteen parallel dot-product units decode 4-bit packed weights via dual-ported lookup "
            "tables indexed by 16-element shared FP16 micro-scales directly inside the L0 instruction "
            "execute stage. Area efficiency gains derive primarily from replacing bulky 8x8 FP8 "
            "exponent-alignment shifters with shift-add integer accumulator trees.\n\n"
            "Register file ports deliver 256 bits per cycle at 0.72V nominal core voltage. "
            "Out-of-order vector chaining overlaps INT4 dequantization with downstream systolic "
            "accumulation cleanly, achieving zero bubble stall cycles across decode sequences."
        ),
        "results_extra": (
            "\n\nThermal simulations in Hotspot validated 3.1x energy-per-token efficiency gains over "
            "enterprise FP8 tensor cores on edge robotics inference benchmarks while matching "
            "long-context retrieval metrics across multi-document RAG workloads."
        ),
    },
    20: {
        "methods_extra": (
            "\n\nCase-Control Matching and Confounder Directed Acyclic Graphs\n"
            "Eligible symptomatic hospitalized adults presented acute respiratory illness within "
            "10 days of emergency admission. Controls tested RT-PCR negative for RSV, influenza, "
            "and SARS-CoV-2 simultaneously to prevent healthcare-seeking collider stratification bias.\n\n"
            "Sensitivity analyses restricted to PCR specimens collected before hospital hour 24 "
            "yielded concordant adjusted vaccine effectiveness estimates. Multiple imputation via "
            "chained equations over twenty imputed datasets addressed missing smoking and BMI covariates.\n\n"
            "Clinic-level inverse propensity weighting further neutralized regional immunization drive "
            "timing imbalances across academic referral hubs between November and March."
        ),
        "results_extra": (
            "\n\nSubgroup weighting confirmed that older frail adults with congestive heart failure "
            "exhibited selective early vaccination uptake, inflating crude unadjusted protective odds "
            "until hospital frailty propensity adjustment restored unbiased effect bounds."
        ),
    },
    21: {
        "methods_extra": (
            "\n\nWebAssembly Typed AST Mutation Operators\n"
            "TypeMut preserves stack polymorphic operand typing across every structural block, "
            "br_table branch, and GC struct heap allocation mutation so 98.4 percent of synthesized "
            "modules pass reference validation cleanly instead of aborting early in Wasm parsers.\n\n"
            "Persistent shared-memory LLVM SanitizerCoverage bitmaps synchronize branch edge feedback "
            "across 64 parallel container sandboxes every 250 milliseconds. Differential oracles capture "
            "both linear memory SHA-256 digests and exact trapped exception variant discriminants."
        ),
        "results_extra": (
            "\n\nAll nineteen newly disclosed zero-day engine bugs received upstream maintainer "
            "patches, including four critical sandbox escape memory corruptions triggered by signed "
            "int32 sign-extension register allocation mismatches in multi-tier JIT compilers."
        ),
    },
    22: {
        "methods_extra": (
            "\n\nSpectroscopic Pipeline Calibration and Stellar Spot Correction\n"
            "Stage-1 NIRSpec BOTS time-series groups underwent custom 1/f correlated read-noise "
            "subtraction prior to optimal spectral box extraction across trace widths of 7 pixels. "
            "MultiNest Bayesian sampling explored 18 free atmospheric chemistry and M-dwarf stellar "
            "heterogeneity parameters using 4,000 live nested sample points.\n\n"
            "Photometric transit light-curve residuals reached 28 ppm per spectral channel bin. "
            "Cross-validation with Eureka! and firefly independent reduction pipelines agreed within "
            "0.4 sigma across every methane and carbon dioxide absorption feature."
        ),
        "results_extra": (
            "\n\nIndependent retrieval forward models assuming either temperate Hycean ocean boundary "
            "conditions or supercritical H2-dominated envelopes reproduced the 3.4 micron methane and "
            "4.3 micron CO2 spectral band amplitudes consistently at 5-sigma detection significance."
        ),
    },
    23: {
        "methods_extra": (
            "\n\nX-Ray Diffraction and Space-Charge-Limited Current Characterization\n"
            "Grazing-incidence wide-angle X-ray scattering indicated strong preferential [100] "
            "cubic alpha-FAPbI3 orientation with reduced delta-phase non-photoactive impurities. "
            "Trap-filled limit voltages dropped from 0.42 V in bare controls to 0.14 V under "
            "bidentate carboxylate passivation, slashing non-radiative recombination losses.\n\n"
            "Encapsulated module validation conformed strictly to IEC 61215 thermal cycling. "
            "Time-correlated single-photon counting yielded lengthened carrier lifetimes from "
            "210 nanoseconds up to 1,420 nanoseconds after pyridine carboxylate surface coordination."
        ),
        "results_extra": (
            "\n\nMaximum-power-point operational tracking over 1,840 damp-heat hours demonstrated "
            "minimal halide-cation phase segregation cleanly surpassing legacy unpassivated stacks."
        ),
    },
    24: {
        "methods_extra": (
            "\n\nPer-Layer Adaptive Quantile Gradient Clipping\n"
            "DP-ClipGuard estimates running 75th-percentile layer-wise micro-batch gradient L2 "
            "norms via exponential moving privacy-accounted histograms rather than imposing a fixed "
            "global C_clip constant across heterogeneous embedding and MLP transformer weights.\n\n"
            "Micro-batch accumulation utilized FlashAttention gradient checkpointing so million-token "
            "logical step batch sizes execute on standard 8xA100 compute nodes without OOM failures. "
            "Exact discrete Gaussian and analytical Rényi moments accounting compose tightly across "
            "curriculum stage transitions without loosening formal epsilon guarantees."
        ),
        "results_extra": (
            "\n\nAblating physical batch sizes from 512 through 16,384 under fixed compute epochs "
            "established a strict non-monotonic utility curve peaking near batch size 4,096 before "
            "reduced total gradient updates starved factual representation convergence."
        ),
    },
}
