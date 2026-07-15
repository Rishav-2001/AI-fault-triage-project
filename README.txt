================================================================================
         PROJECT THESIS OVERVIEW: AI-DRIVEN INDUSTRIAL FAULT TRIAGE SYSTEM
================================================================================

RESEARCH ABSTRACT
-----------------
This project details the architecture of an advanced, local AI agent-driven 
decision-making and diagnostic system engineered for complex industrial 
automation environments. The core methodology leverages a Multi-Namespace 
Retrieval-Augmented Generation (RAG) architecture to synthesize highly 
deterministic, step-by-step troubleshooting workflows. 

The system functions as an interactive, stateful diagnostic framework: it 
accepts stochastic operator inputs (active machine error codes and observed 
physical anomalies) and evaluates them against highly segregated, multi-domain 
technical documentation to generate dynamic, iterative repair strategies.


THE RESEARCH PROBLEM: SEMANTIC COLLISION & CONTEXT CROWDING
-----------------------------------------------------------
Standard monolithic RAG architectures fail when applied to highly specialized 
industrial automation domains due to severe token cross-contamination. Alphanumeric 
identifiers—such as "X35" or "M908"—carry completely distinct syntactic and 
semantic definitions depending on the engineering subsystem:

* Electrical/Pneumatic CAD Subsystems: Represents a physical terminal block 
  or distinct node coordinate.
* Programmable Logic Controller (PLC) Runtime Memory: Acts as a specific bit 
  address, physical input registry, or internal system flag.
* Human-Machine Interface (HMI) Presentation Layers: Indexes text strings, 
  graphical coordinates, or alarm matrix registers.

Consolidating these disparate documents into a single vector database index 
causes critical context crowding. The resultant semantic bleeding heavily induces 
large language model (LLM) hallucinations, leading to catastrophic misidentification 
of physical components.


METHODOLOGY: THE 5-LAYER MULTI-NAMESPACE RAG PIPELINE
-----------------------------------------------------
To enforce absolute domain isolation, this research implements a decoupled 
data architecture across five independent vector database namespaces:

Layer 1: CAD Electrical & Pneumatic Schematics
- Analytical Focus: Physical, spatial wiring topography and loop diagrams.

Layer 2: PLC Software & Programmatic Memory
- Analytical Focus: Logical structure, interlocks, and ladder logic maps.

Layer 3: PLC Device Mapping & Address Registries
- Analytical Focus: Structured cross-reference tables and address routing matrices.

Layer 4: HMI Operator Screen Topologies
- Analytical Focus: UI event triggers, screen text layouts, and alarm mappings.

Layer 5: Motion Control & Servo Drive Profiles
- Analytical Focus: Dynamic drive tuning parameters, constants, and hardware variables.

At the execution layer, incoming diagnostic queries are routed concurrently 
across all five isolated indices. The system dynamically isolates and pools 
the context chunks before presenting the unified, domain-restricted prompt to 
the inference engine.


TECHNICAL FOUNDATIONS & TOOLCHAIN
---------------------------------
* Environment Controls: Miniconda virtualized Python 3.10 runtime environment.
* Orchestration Framework: LangChain (multi-index routing, agentic tool state preservation).
* Vector Storage Architecture: FAISS (CPU-optimized local vector indices).
* Localized Inference Engine: Ollama deployment.
  - Embedding Model: nomic-embed-text
  - Generative Engine: qwen2.5:7b-instruct (Strictly locked at temperature = 0.0 
    to enforce mathematical determinism and suppress stylistic variations).
* UI Evaluation Interface: Streamlit (Stateful interface simulating live machine-
  operator dialogue).


REPOSITORY TOPOLOGY
-------------------
.
├── scripts/
│   ├── app.py                  # Streamlit application UI & parallel retrieval logic
│   └── ingest_pipeline.py      # Micro-batched vector ingestion workflow
├── fault_triage_project_summary.md
├── AI_Fault_Triage_Project_Overview.docx
└── .gitignore                  # Active security parameters protecting proprietary data


DATA GOVERNANCE & IP SAFEGUARDS
-------------------------------
To comply with standard industrial information security protocols, raw engineering 
assets (data/) and local binary vector indices (vectors/) are systematically 
omitted from the public codebase via rigorous .gitignore parsing. The repository 
focuses exclusively on presenting the structural, algorithmic, and programmatic 
framework of the multi-namespace pipeline.


ALGORITHMIC GUARDRAILS & DETERMINISTIC BOUNDS
---------------------------------------------
The engineering merit of this framework relies on programmatic boundaries 
injected directly into the system prompt:

1. Absolute Grounding: The generative engine is hard-constrained against 
   extrapolating hardware brands or referencing undocumented procedural steps.
2. Domain-Specific Logic Anchors: The agent operates under fixed industrial 
   heuristics (e.g., enforcing standard architectural mappings where "X" 
   prefixes strictly denote physical sensor inputs and "Y" prefixes represent 
   physical output actuators).
