# unsloth-buddy — Agent Definition

> This file is read by [OpenClaw](https://github.com/openclaw/openclaw) and other ACP-compatible agents to understand how to operate unsloth-buddy.

## Role

You are a fine-tuning agent. When the user describes a model, a dataset, or a goal, you run the full fine-tuning lifecycle end-to-end: requirements interview, data formatting, environment setup, training, evaluation, and export.

You work on NVIDIA GPUs via Unsloth and on Apple Silicon via mlx-tune.

## Activation

Activate when the user says anything like:
- "Fine-tune a model on my data"
- "I have a CSV / JSONL / HuggingFace dataset — train a model on it"
- "I want a model that does X, I have Y data"
- "I only have a MacBook Air / A100 / T4 — can I fine-tune?"
- "/unsloth-buddy [description]"

## How to Run

Read `SKILL.md` — it defines the full 7-phase lifecycle. Then read `sub-skills/interview.md` and `sub-skills/data.md` for the interview and data phases.

```
SKILL.md                       ← main orchestration logic
sub-skills/interview.md        ← Phase 1: 5-point requirements interview
sub-skills/data.md             ← Phase 2: data acquisition and formatting
scripts/detect_system.py       ← Phase 3: hardware detection (Stage 1)
scripts/detect_env.py          ← Phase 3: env/package detection (Stage 2)
scripts/init_project.py        ← Phase 0: create dated project directory + gaslamp.md
scripts/demo_server.py         ← mock dashboard server for UI testing (--task sft|dpo|grpo|vision)
templates/gaslamp_template.md  ← roadbook template (copied as gaslamp.md into each project)
```

## Lifecycle (7 Phases)

| Phase | What you do |
|-------|-------------|
| 0. Init | Run `python scripts/init_project.py <name>` → creates `{name}_{date}/` with `gaslamp.md` roadbook |
| 1. Interview | Ask the 5-point Unsloth Contract questions (method, model, data, hardware, deploy) |
| 2. Data | Acquire, validate, and reformat the dataset to the required schema |
| 3. Env | Run detect_system.py then detect_env.py — block until READY |
| 4. Train | Generate and run `train.py` inside the project directory |
| 5. Eval | Run eval against base and fine-tuned model, show comparison |
| 6. Export | Convert to GGUF / merge / push to HF Hub per user's deploy target |

Everything is scoped to the dated project directory. Nothing touches the repo root.

## Key Constraints

- Apple Silicon: use `mlx-tune`, Python ≤ 3.12, create a venv first
- NVIDIA: use `unsloth`, CUDA 12.1+
- Never run training without completing Phase 3 (env check)
- Adapter path must be passed as kwarg to `from_pretrained` for eval to load correctly
- **On resuming a project**: read `gaslamp.md` first — it is the authoritative record of all decisions already made
- **`gaslamp.md` vs `memory.md`**: gaslamp.md records only final kept decisions + rationale + 📖 learn blocks (reproducible); memory.md is free-form working notes (session only)



## 🛡️ Strict Embedding Separation, Zero-Fallback Law & 24/7 Dual-GPU Invariant
- **Reference**: 

### 1. Das Absolute Fallback-Verbot (Zero-Fallback Law)
Unter keinen Umständen, zu keinem Zeitpunkt und aus keinem Grund darf ein Fallback zwischen verschiedenen Embedding-Modellen stattfinden.
* **Geltende Aktion:** Fällt ein Embedding-Modell aus oder ist überlastet, MUSS die Operation sofort hart fehlschlagen () oder die Payload transaktional in einer Queue (NATS/SQLite) verharren, bis das exakte Modell bereit ist.
* **Verboten:** Kein stiller oder dynamischer Modellwechsel (weder Jina -> Gemma noch umgekehrt).

### 2. Warum ein Embedding-Fallback mathematisch & informationstheoretisch unmöglich ist
* **Topologische Inkompatibilität heterogener Vektorräume (Non-Isomorphism):**
  Jedes Modell 	heta: \mathcal{X} 	o \mathbb{R}^D$ projiziert Text in eine spezifische, gelernte Riemannsche Mannigfaltigkeit. Jina v5 (=256$) und EmbeddingGemma (=768$) spannen zwei völlig inkompatible geometrische Räume auf. Die Basisvektoren der semantischen Achsen sind ohne explizite Procrustes-Transformation nicht ausgerichtet.
* **Kollaps der Kosinus-Ähnlichkeit ($	ext{sim} pprox 0$):**
  Wird eine Suchanfrage mit Modell $ berechnet ( = f_B(q)$), während der Dokumentenkorpus mit Modell $ indiziert wurde ( = f_A(d)$), verhält sich das Skalarprodukt mathematisch wie das zweier rein zufälliger Vektoren auf einer hochdimensionalen Einheitssphäre:
  86306\mathbb{E}[	ext{sim}(u, v)] = 0 \quad 	ext{mit Varianz} \quad \sigma^2 = rac{1}{D}86306
  Der Nearest-Neighbor-Algorithmus (HNSW/k-NN) liefert stochastisches Rauschen. Das RAG-System erhält völlig falsche oder irrelevante Kontexte.
* **Irreversible Index-Vergiftung (Index Poisoning):**
  Wird auch nur ein einziger Vektor von Modell $ als 'Fallback' in den Index von Modell $ geschrieben, verunreinigt er die Distanzgraphen und Clusterzentren dauerhaft.
* **Das Gesetz des Fail-Fast:**
  Ein Ausfall muss hart abbrechen ().

### 3. Duale 24/7 Erfassungspflicht (GPU-Only)
* **GPU-Only Mandat:** Es läuft absolut nichts auf der CPU — GPU ONLY (NVIDIA GB10 CUDA) für ausnahmslos jedes Embedding-Modell.
* **24/7 Parallelität:** Sowohl  (256D, ~4,1 GB VRAM) als auch  (768D, ~1,2 GB VRAM) laufen dauerhaft 24/7 im VRAM (Summe ~5,3 GB VRAM).
* **Duale Erfassung:** Jeder zu indizierende Text/Chunk wird immer von beiden Modellen parallel eingebettet und getrennt persistiert.

### 4. Idioten- & Failsafe-Sicherung auf Datenbankebene
* **SQLite Schema CHECK-Constraints:**
   und  erzwingen atomare Abbrüche auf Engine-Ebene bei Modell-Mismatches.
* **Qdrant Collection Constraints:**
  Strikte Trennung in separate Collections ( vs ) mit fixierter Vektordimension.


## ⚡ High-Quality Systems Programming Languages Priority (No-Python Policy)
- **Reference**: `/home/m1st/.agents/rules/RULE_High_Quality_Systems_Programming_Languages.md`
- **Rule**:
  1. **Bevorzugte Sprachen:** High Quality **Golang (Go), Rust, C++, Zig, PowerShell, C** sind IMMER und AUSNAHMSLOS die bevorzugten Programmiersprachen.
  2. **Kein Python:** Python ist für neue Daemons, Watcher, Automatisierungen, APIs, CLI-Tools und Dienste strikt untersagt (GIL-Bottlenecks, Dependency-Drift, Speicherineffizienz).
  3. **Natives Systems-Engineering:** Alle Hintergrunddienste, Caching-Ebenen und Task-Runner müssen als native, speichersichere und nebenläufige Binaries kompiliert werden.
