<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/readme/banner-dark.png">
  <img alt="To AI or Not to AI: a playbill with Shakespeare's portrait" src="docs/readme/banner-light.png">
</picture>

<p align="center"><i>"To AI, or not to AI: that is the question."</i><br>— Shakespeare, after falling for someone on Insta (verdict: <i>Uncertain, leaning real</i>)</p>

**One click for an honest verdict: is this image AI-made or not? No bluffing when it's unsure.**

[Try it live](https://to-ai-or-not-to-ai.onrender.com) · [Chrome extension](https://chromewebstore.google.com/detail/to-ai-or-not-to-ai/ilofiejdomcendcdpcomconmjlfdeapl) · [My decision journey](docs/ENGINEERING-DECISIONS.md)

[![CI](https://github.com/gismal/to-ai-or-not-to-ai/actions/workflows/ci.yml/badge.svg)](https://github.com/gismal/to-ai-or-not-to-ai/actions/workflows/ci.yml)
[![Chrome Web Store](https://img.shields.io/chrome-web-store/v/ilofiejdomcendcdpcomconmjlfdeapl?label=extension)](https://chromewebstore.google.com/detail/to-ai-or-not-to-ai/ilofiejdomcendcdpcomconmjlfdeapl)
[![License: MIT](https://img.shields.io/badge/license-MIT-lightgrey)](LICENSE)

<p align="center"><img src="docs/readme/demo.gif" alt="Dropping a photo, the quill writing while the model thinks, the verdict, and the heatmap slider" width="720"></p>

---

## Act I · Try it

> *"Seems, madam? Nay, it is; I know not 'seems'."* — Hamlet

We are living in a time when we can no longer trust our eyes. All of us have at some point definitely come across an image that made us question: is this real or AI? Something feels off but you can't put your finger on it?

I present to you my solo project: To AI or not to AI.

Because Shakespeare would love this age of deception.

Drop a photo on [the website](https://to-ai-or-not-to-ai.onrender.com), or right-click any image with [the Chrome extension](https://chromewebstore.google.com/detail/to-ai-or-not-to-ai/ilofiejdomcendcdpcomconmjlfdeapl). The free demo is built in, no sign-up.

These three samples are from the website. Try them yourself.

| Human Made | Uncertain | AI Generated |
| :---: | :---: | :---: |
| <img src="docs/readme/verdict-real.png" alt="A Human Made verdict" width="240"> | <img src="docs/readme/verdict-uncertain.png" alt="An Uncertain verdict" width="240"> | <img src="docs/readme/verdict-ai.png" alt="An AI Generated verdict" width="240"> |
| *"Born of mortal hands."* | *"Neither here nor there."* | *"A machine's cold forgery."* |

There are five verdicts. Two is not enough. Most detectors only return *yes* or *no*, but personally, I don't like when an AI flips a coin when it is uncertain just to sound confident.
There are three shades of **Uncertain**: leaning real, leaning AI or neutral. All three of them go to a review queue.

| Label | Meaning |
| --- | --- |
| `REAL` | Confidently human-made |
| `AI_GENERATED` | Confidently machine-made |
| `UNCERTAIN_LEANING_AI` | Probably AI, but ambiguous |
| `UNCERTAIN_LEANING_REAL` | Probably real, but ambiguous |
| `UNCERTAIN_NEUTRAL` | Genuinely no idea |

> [!WARNING]
> **What it won't pretend**
>
> - A verdict is a probability, not proof. Weigh it alongside other evidence.
> - It's built for photographs. Screenshots, drawings, memes and heavily edited images are outside what it can judge.
> - Fakes keep changing. On kinds of fakes it never saw in training (face swaps from videos, Photoshop composites), it's right only about half the time and it doesn't always know it.
>
> *"There are more things in heaven and earth, Horatio, than are dreamt of in your philosophy."* — Hamlet

---

## Act II · How it works

### Dramatis Personae

> *"All the world's a stage, and all the men and women merely players."* — As You Like It

| Character | Played by | Role in the play |
| --- | --- | --- |
| **The Doorkeepr alias. Porter** | Cloudflare | Sees every visitor first, and tells the stage who really knocked |
| **The Stage Manager** | FastAPI on Render | Runs the show: checks the key, the limits and the image, then calls the right actor |
| **The Lead** | MobileNetV3-Small, as ONNX | Delivers the verdict, in well under a second |
| **The Mousetrap** | GradCAM, in PyTorch | Shows where the model looked. Heavier, so it plays one scene at a time |
| **The Prompter** | Redis (Upstash) | Remembers lines: cached verdicts and how many requests each visitor made |
| **The Scribe** | Postgres (Neon) | Records every verdict and vote, and forgets them after 90 days |
| **The Critics** | You, with ↑ and ↓ | Give your opinion, be the critic |

### One request, from the door to the Scribe

```mermaid
flowchart LR
    V([Visitor]) --> D[The Doorkeeper aka. Porter<br/>Cloudflare]
    D --> S[The Stage Manager<br/>FastAPI]
    S -->|key · limits · image checks| C{Seen it<br/>before?}
    C -->|yes| P[(The Prompter<br/>Redis cache)]
    C -->|no| L[The Lead<br/>ONNX verdict]
    S -.->|The Mousetrap mode| M[GradCAM<br/>heatmap]
    L --> W[(The Scribe<br/>Postgres)]
    M --> W
    V -.->|↑ / ↓ vote| W
    W --> R[Drift check<br/>reports to a human]
    W --> X[Retention<br/>deletes after 90 days]

    classDef house    fill:#211a0d,stroke:#8a7255,color:#f0e4c4
    classDef actor    fill:#4a1519,stroke:#2e0d10,color:#f0e4c4
    classDef memory   fill:#f0e4c4,stroke:#8a7255,color:#241a0e
    classDef epilogue fill:#d4a017,stroke:#8a6a10,color:#241a0e

    class D,S,C house
    class L,M actor
    class P,W memory
    class V,R,X epilogue
```

*Brown: the house · Red: the actors · Parchment: the memory · Gold: the audience and the epilogue*

I kept the uncertain zone wider than the numbers recommended, on purpose. A score between 0.40 and 0.75 is *Uncertain*. The recommended cut-off would almost never say "I don't know", but it would be wrong more often (94.9% right vs 96.1%). I introduced a concept of *familiarity*. A shadow familiarity mechanism checks how familiar the incoming image looks compared to the training data. Since it is in shadow mode, it only takes notes for now. On the fakes it never saw, it flagged just 1% of the images, so it isn't ready to make decisions.

---

## Act III · Under the hood

> *"Though this be madness, yet there is method in't."* — Hamlet

### By the numbers

| | |
| --- | --- |
| **96.1%** right when it gives a definite answer, on 8,205 test images ([model card](docs/MODEL_CARD.md)) | **95.9%** of answers are definite; the rest are honestly *Uncertain* |
| **~50%** on kinds of fakes it never saw in training, and still definite 88% of the time there: its biggest known weakness ([model card](docs/MODEL_CARD.md)) | **128 px** minimum: [serving doesn't accept what training never saw](docs/ENGINEERING-DECISIONS.md) |
| **15 / 35** spoofed requests refused after the fix (before: 35 / 35 got through) · [story](docs/ENGINEERING-DECISIONS.md#the-rate-limit-anyone-could-walk-around) | **Flat memory** (440–470 MB) on a 512 MB server, after it grew ~10 MB per heatmap · [story](docs/ENGINEERING-DECISIONS.md#rss-lied-and-the-leak-that-wasnt) |
| **6 MB** model, served on a shared CPU | **$0 a month**: Render, Neon, Upstash and Cloudflare free tiers |
| **236 tests**: 216 for the server, 20 for the extension in a real browser, plus migrations checked on real Postgres in CI | **0** open security alerts (from 197) · logs deleted after **90 days** |

### Stack

| Layer | Technology |
| --- | --- |
| Model | MobileNetV3-Small, PyTorch training on Kaggle, ONNX Runtime for serving |
| Explainability | GradCAM (pytorch-grad-cam) |
| API | FastAPI, Pydantic v2, async SQLAlchemy, Alembic |
| Data | Postgres (Neon), Redis (Upstash) |
| Hosting | Render (Docker), Cloudflare in front |
| Observability | Prometheus metrics, structured JSON logs with request IDs, Grafana (local) |
| Clients | One HTML file (React, no build step) · Chrome extension (Manifest V3) |
| Quality | pytest, Hypothesis, Playwright · ruff, mypy · GitHub Actions with branch protection |

<details>
<summary><b>The data</b></summary>

About 87,000 images from eleven public datasets, both faces and general scenes. No single source decides what "real" or "AI" looks like. In this age one single source would be simply insufficient. Two face datasets are held out on purpose and never seen in training, to measure how the model would act on unknown incoming images. Images under 128 px were dropped, and near-duplicates were removed from validation and test.

The full list, with counts and what was left out and why, is in the [model card](docs/MODEL_CARD.md).
</details>

---

## Act IV · What I learned

> *"What's past is prologue."* — The Tempest

I learned so many things during this project, and I tried to write down as much of it as I could.

Each of these was a real problem I hit, in production or in review. The full stories are in [ENGINEERING-DECISIONS.md](docs/ENGINEERING-DECISIONS.md).

Please also check: [MODEL_CARD.md](docs/MODEL_CARD.md) (what the model is and where it fails) · [AI_SECURITY.md](docs/AI_SECURITY.md) (the risk register)

- **The model wore different glasses in production.** 2 of 23 verdicts flipped, and the model hadn't changed at all. → [story](docs/ENGINEERING-DECISIONS.md#the-model-wore-different-glasses-in-production)
- **The rate limit anyone could walk around.** 35 requests sent, 35 got through. The fix was trusting less. → [story](docs/ENGINEERING-DECISIONS.md#the-rate-limit-anyone-could-walk-around)
- **The nightly jobs never ran.** Every test said they worked. The deploy log said otherwise. → [story](docs/ENGINEERING-DECISIONS.md#the-nightly-jobs-never-ran)
- **One missing letter broke the cache.** And the test kept passing the whole time. → [story](docs/ENGINEERING-DECISIONS.md#the-cache-that-never-cached-my-favourite-one)
- **The CI job that found a bug before it existed.** Some things in Postgres outlive their tables. → [story](docs/ENGINEERING-DECISIONS.md#the-ci-job-that-found-a-bug-before-it-existed)
- **PNG = AI, apparently.** The model found a shortcut, and it wasn't looking at the images. → [story](docs/ENGINEERING-DECISIONS.md#png--ai-apparently)

---

## Act V · Run it yourself

### Requirements

- Docker and Docker Compose
- The model files in `models/` (included in the repo)

### Start

```bash
git clone https://github.com/gismal/to-ai-or-not-to-ai.git
cd to-ai-or-not-to-ai
cp .env.example .env        # then set API_KEY and the passwords
docker compose up --build   # or: make build
```

This starts `api`, `worker`, `redis`, `db`, `prometheus`, `grafana` and `mlflow`. Migrations run when the API starts.

- Website: <http://localhost:8000>
- API docs: <http://localhost:8000/docs>
- Grafana: <http://localhost:3001> (admin / your `GRAFANA_PASSWORD`)

### Try the API

```bash
curl -X POST http://localhost:8000/v1/inference/predict \
  -H "X-API-Key: $API_KEY" \
  -F "file=@photo.jpg"
```

```json
{
  "filename": "photo.jpg",
  "prediction": "AI_GENERATED",
  "confidence": 0.8821,
  "status": "SUCCESS",
  "processing_time_ms": 143.7,
  "cached": false
}
```

`/v1/inference/explain` returns the same plus `heatmap_base64`.

### Tests

```bash
pip install -r requirements/test.txt
make test                                   # server tests, in-memory SQLite, no services needed
pytest tests/extension --noconftest         # extension tests (needs Playwright and Chromium)
make check                                  # lint + type check + tests
```

### Deployment

Render runs the Docker image; Postgres is on Neon, Redis on Upstash, and Cloudflare sits in front. On Render's free plan only the web service runs, so the API does the nightly cleanup itself; the ARQ worker runs in docker compose. CI runs on every pull request, branches are protected, and a smoke test (`make smoke URL=…`) checks each deploy.

<details>
<summary><b>API reference</b></summary>

| Method | Path | What it does |
| --- | --- | --- |
| POST | `/v1/inference/predict` | Verdict for one image (JPEG or PNG, max 10 MB, at least 128 px, at most 4 MP). The website converts other formats in the browser first |
| POST | `/v1/inference/explain` | Verdict plus a GradCAM heatmap |
| POST | `/v1/inference/predict-batch` | Up to 10 images; each one counts against the limit |
| POST | `/v1/feedback/` | Vote for what the image really is (REAL or AI_GENERATED) |
| POST | `/v1/admin/check-drift` | Reports whether the error rate crossed the threshold (admin key) |
| GET | `/v1/admin/uncertain` | Recent uncertain verdicts, for human review (admin key) |
| POST | `/v1/admin/label` | A human label for an uncertain image (admin key) |
| GET | `/health` | Model, database and Redis, checked live |
| GET | `/metrics` | Prometheus metrics |

The public demo key (`demo-public`) can use inference and feedback: 20 images a minute per visitor, 10 of them heatmaps.
</details>

<details>
<summary><b>Training</b></summary>

Training runs on Kaggle with `notebooks/train_kaggle.ipynb`; the training code itself lives in `scripts/training/`. Two phases: the backbone frozen first, then fine-tuned at a lower learning rate. Exported to ONNX. Steps to reproduce are in [MODEL_CARD.md](docs/MODEL_CARD.md#reproducing).
</details>

<details>
<summary><b>Make commands</b></summary>

```text
make build     docker compose up --build
make up/down   start / stop in the background
make test      pytest with coverage
make check     lint + type check + tests
make migrate   alembic upgrade head
make logs      follow the api and worker logs
make smoke     post-deploy checks (URL=…)
make clean     stop and remove volumes
```

</details>

<details>
<summary><b>Project structure</b></summary>

```text
src/            the API: routes → services → repositories, plus the ML engines in src/ml/
scripts/        training package (scripts/training/) and deploy tools (scripts/ops/)
notebooks/      Kaggle notebooks: the training run and the familiarity measurement
models/         ONNX model, PyTorch checkpoint, metadata.json
tests/          unit, integration, training and extension tests
migrations/     Alembic database migrations
frontend/       the website: one HTML file, no build step
extension/      the Chrome extension (Manifest V3)
monitoring/     Prometheus and Grafana configuration
docs/           model card, risk register, engineering decisions
```

</details>

---

## Epilogue

My goal was to learn a lot, struggle a lot, and put myself in a harsh production environment, like a real business. I wanted to go beyond notebook projects.
I wanted to leave tutorial hell. I wanted to get my hands dirty.

New learnings that changed my brain chemistry:

- A passing test can hide a broken feature. Mocks and stand-ins made my tests pass while the real parts were broken. When I tested against the real thing (a real cache, a real Postgres, the real proxy layer, the real deploy log), the hidden bugs showed up.
- Trust your tools, but not blindly (test suites, Kaggle, CI, AI).
- Waiting for training runs on Kaggle gave me the patience of a Buddhist monk.
- Regular retrospectives found hidden problems nothing else would have.
- Write down the why while you still remember it. The project grew faster than my memory. I paid attention to documentation, and it still wasn't enough.

<details>
<summary><i>Future work, if I kept going (v3)</i></summary>

Native-resolution patches, processing videos, making it work better, more accurate on social media like Instagram and X, frequency features, C2PA provenance, new generators in every retraining, a human-approved retraining loop.
</details>

**A finished project, shared as it is.** The code is MIT-licensed, and issues stay open for anyone who finds something.

> *"Give me your hands, if we be friends, and Robin shall restore amends."* — A Midsummer Night's Dream

*Exeunt.*

<details>
<summary><i>For the curious</i></summary>

The website has a few things it doesn't mention. Try the Konami code. Or click the portrait three times.
</details>
