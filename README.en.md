# EvidenceRouter

[Русский](README.md) · **English**

When two models agree, is it worth asking a third? If the first two often make the same mistake, their agreement tells you little. EvidenceRouter learns how much a new answer could change the decision and whether that information is worth the cost.

This project replays routing decisions on [LLMRouterBench](https://huggingface.co/datasets/NPULH/LLMRouterBench) using recorded responses from 13 models across 10 datasets. You can run the experiment without API keys, access to the models, or a GPU.

## Results

Across the five main splits, EvidenceRouter averaged **73.21%** at a simulated cost of **USD 193.39** per split. These figures come from a local replay. We have not submitted them to the official leaderboard.

| Random seed | Macro-average score | Cost (USD) | Model calls |
| ---: | ---: | ---: | ---: |
| 42 | 71.57% | 193.25 | 11,225 |
| 999 | 73.10% | 193.51 | 11,685 |
| 2024 | 73.26% | 194.32 | 11,470 |
| 2025 | **75.50%** | **192.15** | 11,159 |
| 3407 | 72.61% | 193.72 | 11,723 |

Each split contains 3,738 test questions. An answer earns 0, 0.5, or 1 point. We first calculate the mean score for each dataset, then average the ten dataset scores with equal weight. The overall score is the mean across the five splits. The router made an average of 3.06 calls per question.

Only seed `2025` scored above 75%. On five additional splits of the same data, the router averaged 72.06% at a cost of USD 191.27 per split. These runs show how sensitive the result is to the choice of test questions. Questions can recur across splits.

## Reproduce the experiment

The project requires Python 3.12 or later. We tested it with Python 3.14.5. From the repository root, create a virtual environment.

```sh
python -m venv .venv
```

Activate it with `source .venv/bin/activate` on Linux or macOS, or `.\.venv\Scripts\Activate.ps1` in PowerShell. Then install the package.

```sh
python -m pip install .
```

Download the [pinned release of bench-release.tar.gz](https://huggingface.co/datasets/NPULH/LLMRouterBench/resolve/374c617392605287a451c308a6042e758a651f41/bench-release.tar.gz) to the repository root. The archive is about 1.28 GB. The program checks the following SHA-256 digest before reading the archive.

```text
b79f8cde1a6f029c2efa663a3a3b6f7748defb22341fe59f328cebef6648c8f1
```

Run the full experiment with one command.

```sh
python -m evidence_router run --archive bench-release.tar.gz --cache cache --out results
```

The program saves intermediate data in `cache`. For each question, `results/decisions.csv` lists the models in the order the router called them and identifies the model whose answer it selected. The report in `results/metrics.json` includes overall metrics and a breakdown by split and dataset.

### Run individual stages

```sh
python -m evidence_router prepare --archive bench-release.tar.gz
python -m evidence_router train
python -m evidence_router route --budget 189 --out results
python -m evidence_router evaluate --out results
```

The `route` command automatically checks the decision log and computes metrics. You can run `evaluate` separately to repeat these checks without retraining. The evaluator rejects missing decisions, repeated calls to the same model for a question, calls to unavailable models, and selections from models the router never called.

The `--budget` value is a **spending forecast** for an entire split. Evaluation uses the recorded price of every call, including calls whose answers the router discarded. The total can exceed the forecast. The simulation does not charge your account.

To try a different budget, rerun only the routing stage. To use the additional splits, retrain the scoring models first. Give each experiment its own results directory.

```sh
python -m evidence_router route --budget 103 --out results/lower-budget
python -m evidence_router train --extra
python -m evidence_router route --extra --out results/extra
python -m evidence_router evaluate --extra --out results/extra
```

## How the router decides

1. **Before the first call**, an ensemble of trees uses the prompt to predict the task type and estimate each model’s cost and expected answer quality. Training uses known task labels. At test time, the router infers the task type from the text. All datasets share the same routing parameters.
2. **After each call**, two estimators score the answer. The first predicts its advantage over strong competitors. The second learns from pairs of answers with different scores and estimates the probability of winning a comparison. The router combines their predictions with weights of 0.62 and 0.38, respectively. During training, each question receives predictions from estimators fitted on other questions.
3. **Before calling another model**, the router considers how deviations from expected scores correlate across models. One unexpectedly weak answer can change the outlook for other candidates. The router weighs the potential gain from another call against its price. If funds remain, it also looks for models whose answers could help distinguish the leading candidates.
4. **To select the final answer**, a separate model adjusts the scores using agreements and contradictions among the responses already obtained. It learns how often a given pattern of agreement accompanied correct and incorrect answers in training. The router selects one of the answers it has already paid for.

### Scope and limitations

- The archive contains 12,448 questions and 161,520 responses. To speed up the simulation, the program precomputes features for individual responses and pairs. The router can use a response’s features only after paying for that call. Both calls must be paid for before it can use pairwise features.
- The router makes forecasts for a batch of questions at a time. Evaluation uses the recorded test scores and actual costs to recompute the metrics. Checking the decision log alone cannot establish how the models were trained.
- The model order is fixed in `evidence_router/data.py`. Before the first call, the router includes the first model in the list when comparing alternatives, accounting for price and availability. Reordering the columns can change the result.

## Run the tests

The synthetic tests run without the benchmark archive.

```sh
python -m unittest discover -s tests
```

[adaptive.py](evidence_router/adaptive.py) estimates the value of the next call. [judge.py](evidence_router/judge.py) compares candidates. [router.py](evidence_router/router.py) controls access to responses and logs decisions. [evaluation.py](evidence_router/evaluation.py) recomputes metrics from the log.
