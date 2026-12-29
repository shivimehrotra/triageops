# TriageOps

[![CI](https://github.com/shivimehrotra/triageops/actions/workflows/ci.yml/badge.svg)](https://github.com/shivimehrotra/triageops/actions/workflows/ci.yml) | [Live page (recorded demo)](https://shivimehrotra.github.io/triageops/)

A triage system for consumer financial complaints. It pairs a fine-tuned classifier with an evaluation gate, drift monitoring, and an agent that hands the cases it is unsure about to a person.

## What it does
- Classifies real CFPB complaints into 24 `product | issue` labels using DistilBERT with a LoRA adapter, served as a 67 MB int8 ONNX model.
- Resolves confident complaints on its own, where confidence is 0.8 or higher.
- Routes the rest to an agent that looks up similar past complaints, has an LLM draft a short reviewer note, and queues the case with suggested labels.
- Keeps the LLM out of the labelling decision. I tried it as the decider and it did not beat the classifier.
- Blocks any model change that fails an automated evaluation gate.

## Results (24 served classes)
- On the held-out test set, weighted F1 is 0.776 for the baseline, 0.809 for LoRA, and 0.817 for the champion (LoRA plus class offsets), with a 95% interval of [0.814, 0.821].
- The champion beats the baseline by 0.041 (95% interval +0.038 to +0.044). Test macro-F1 is 0.533 and accuracy is 0.829.
- Every model scores lower on the test period than on validation (the baseline drops from 0.812 to 0.776), which points to drift rather than overfitting.
- End to end on the test set, 72.6% of complaints are answered with no human at 93.9% accuracy (weighted F1 0.922). That figure covers only the complaints the classifier chose to answer; across everything, the classifier alone scores 0.817.
- Three credit-reporting issues that consumers choose between on a form are collapsed into one class, "Credit reporting | Dispute, accuracy or use of report", which is 73.8% of validation complaints. Compare scores only at the same class count.

## How it is built
- **Data:** a third-party Hugging Face copy of the CFPB database (`sovai/cfpb_complaints`), 335,499 complaints after cleaning and de-duplication. The split is by date, with 234,849 for training (to 2023-02), 50,325 for validation, and 50,325 for test (to 2024-05). A test confirms no complaint lands in two splits.
- **Models (validation weighted F1 / macro-F1):** TF-IDF with logistic regression at 0.812 / 0.483; DistilBERT with LoRA on 60k rows at 0.824 / 0.461; on all rows at 0.842 / 0.529; with per-class offsets, the champion, at 0.854 / 0.546. XGBoost tuned with Optuna was trained and did not beat the baseline.
- **Tracking:** MLflow for runs and the model registry (`complaint-classifier`, alias `champion`).
- **Serving:** the LoRA adapter is merged into the base model, exported to ONNX, and quantized to int8. That is 67 MB against 268 MB for PyTorch, with a median of 91 ms for a single complaint on 2 CPU threads against 167 ms. Weighted F1 holds at 0.856 against 0.860 on 3,000 validation complaints, and 3.3% of predictions change.
- **API:** FastAPI, exposing `/predict`, `/triage` (rate-limited), `/health`, `/ready`, `/model`, and the web page.

## The agent
- A LangGraph agent whose tools (classify, search similar complaints, flag for review) are reachable only through an MCP server.
- Similar-complaint search uses all-MiniLM-L6-v2 embeddings of 50,000 training complaints held in Postgres with pgvector, compared by cosine similarity.
- A label is suggested only when at least 2 of the 5 neighbours agree on it, so planted text cannot force one.
- The LLM (`openai/gpt-oss-120b` on Groq, though any OpenAI-compatible endpoint works) writes nothing more than a note of at most 700 characters. Complaint text is treated as untrusted. If the LLM fails, the case still gets a template note and goes to the queue.
- The review queue is a SQLite table. There is no reviewer interface and there are no real reviewers.
- Langfuse tracing records one trace per run, with a span for each tool call and for the LLM call. It stays off without keys, and the page carries an opt-out checkbox.
- The first trace surfaced a cold-start problem, an 18 s first search, which I fixed by loading the models in the background at start-up.

## The LLM experiment
- I took 150 random validation complaints the classifier was unsure about (confidence below 0.8, the hardest 26%), so every number here is low by design. The LLM chose among at most five candidate labels with the true label hidden.
- 76 of the 150 calls came back usable. The other 74 failed, 61 of them to the free tier's rate limit and 13 to replies that would not parse. The LLM never declined.
- On those 76, the LLM was right 39% of the time (30) and the classifier 43% (33) on the same complaints. Where the two disagreed, the classifier was right 12 times and the LLM 9 (sign test p = 0.66).
- The LLM rated itself high-confidence on 99% of its answers, so its confidence says nothing about when to trust it.
- I did not rerun with retries, so this is smaller than planned, and the 13 unreadable replies may skew towards harder complaints.

## Evaluation gate
- A candidate replaces the champion only if, on the held-out test set (24 classes), the 95% lower bound of the paired weighted-F1 difference is at least -0.005, no class has recall below 0.10, and a 40-case golden set still passes. `--require-improvement` adds a rule that the lower bound must be above zero.
- Weak model (baseline on 5% of the data): blocked, 0.776 to 0.757, 32 of 40 golden cases kept.
- LoRA against the baseline: promoted, +0.033 (+0.030 to +0.035), all 40 golden cases kept, lowest class recall 0.129.
- Class offsets against LoRA: +0.008 (+0.006 to +0.010) but blocked on the 24 classes by one small class ("Written notification about debt", recall 0.095 against the 0.10 floor). The offsets are still what gets served, and the verdict is reported as it came out.
- Reproduce with `python -m triageops.gate_merged`; the original promotion tool is `triageops.promote`.

## Drift monitoring
- `python -m triageops.drift` compares a batch against a reference (70% of validation) with PSI, a text domain classifier (AUC), and Evidently. It needs no labels.
- A normal batch comes back OK (text AUC 0.51). The newest month of the test period is an ALERT (AUC 0.75, confidence falls from 0.864 to 0.831). Over-sampling rare products is also an ALERT (AUC 0.80, class-mix PSI 1.38).

## Hosting
- **Static copy (free, live):** https://shivimehrotra.github.io/triageops/, deployed from this repo by `.github/workflows/pages.yml`, which runs `deploy/build_static.py`. Five files; the demo replays four real recorded agent runs and says so.
- **Kubernetes (local):** `deploy/k8s/` holds manifests (health probes, resource limits, a non-root user) and a kind cluster config. On a real kind cluster it is ready in seconds, and a deleted pod was replaced and serving again after 24 s. This is a local demo, not production. See `deploy/k8s/README.md`.
- **Live container:** `deploy/build_space.py` builds a 310 MB image (API, page, int8 model, in-memory search index, no PyTorch or database). It starts in about 8 s and uses about 580 MB. Hugging Face now charges for Docker Spaces, so it is not hosted. See `deploy/README.md`.

## Tests and CI
- 116 tests locally. GitHub Actions (`.github/workflows/ci.yml`) runs on every push: install first, then the agent behaviour checks as their own step, then the full suite.
- The agent checks (`tests/test_agent_rules.py`) run the real agent against a stub tool server and a scripted LLM, so they need no model, database, or key. They confirm that confident complaints never call the LLM, unsure ones are flagged for a person, the LLM never sets the label even with a planted instruction, and a failing LLM falls back to a template note. Forcing the router to accept everything makes 10 of the 11 fail.
- On a fresh checkout, 76 tests pass and 40 skip, since they need the model, the search index, or Postgres, none of which are in git. The gate's rules run on synthetic predictions; the gate itself runs locally.

## Run it
```
uv sync
uv run pytest
docker compose up -d                                  # Postgres + pgvector
uv run python -m triageops.vector_store index      # embed 50,000 training complaints
uv run uvicorn triageops.api:app --port 8000       # open http://127.0.0.1:8000
```
- Models and data are not in git (`data/` is ignored); `export_onnx` and the training scripts rebuild them.
- Keys go in a git-ignored `.env` (see `.env.example`). With no key the agent falls back to a mock LLM.
- `python -m triageops.make_showcase` regenerates `web/showcase.json` from the result files (`--record` re-records the example runs).

## Known limits
- The held-out weighted F1 sits at 0.817, and the small classes are the weak spot (macro-F1 0.533).
- The three merged credit-reporting issues cannot be separated.
- Confidence in the 0.8 to 0.9 band is shaky, with those complaints right 85% of the time.
- Around 26% of complaints go to a person, and the pipeline does not resolve them.
- The champion misses the class-recall floor on the 24 classes by 0.005.
- The XGBoost model cannot be scored on the 24 classes, because its vectorizer was not saved.
- The demo's LLM runs on a free quota and is rate-limited.
