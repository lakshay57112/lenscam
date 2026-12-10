# LensCam

[![CI](https://github.com/lakshay57112/lenscam/actions/workflows/ci.yml/badge.svg)](https://github.com/lakshay57112/lenscam/actions/workflows/ci.yml)
![TensorFlow 2.22](https://img.shields.io/badge/TensorFlow-2.22-FF6F00)
![TensorFlow.js 4.22](https://img.shields.io/badge/TensorFlow.js-4.22-FF6F00)
![CrewAI 1.15](https://img.shields.io/badge/CrewAI-1.15-6366F1)
![License: MIT](https://img.shields.io/badge/license-MIT-lightgrey)

Real-time emotion and object detection from your webcam, plus a Google Lens style search:
click any detected object and three AI agents work out what it is, find facts and links, and
show visually similar images.

- **Emotion detection:** a CNN I trained on FER-2013 with TensorFlow/Keras, running live in the
  browser with TensorFlow.js.
- **Object detection:** COCO-SSD (80 everyday object classes) in TensorFlow.js, drawn as live boxes.
- **Lens search:** a CrewAI crew (Vision Analyst, Web Researcher, Lens Reporter) using Gemini and
  web search. Every link on the card has to come from a real search result.

The video never leaves your device. Only the crop you click is sent to the server.

## How it works

```mermaid
flowchart LR
    classDef browser fill:#0f2a2a,stroke:#22d3ee,color:#e6fffb
    classDef server fill:#1e1b3a,stroke:#818cf8,color:#eef
    subgraph B["Browser (TensorFlow.js)"]
        W["Webcam frame"] --> O["COCO-SSD<br/>objects"]
        W --> F["BlazeFace<br/>faces"] --> E["Emotion CNN<br/>(trained here)"]
        O --> V["Live boxes + labels"]
        E --> V
        V -- "click a box" --> C["Crop only"]
    end
    subgraph S["Server (FastAPI + CrewAI)"]
        C --> P["Check + clean image<br/>strip EXIF, resize"]
        P --> A1["Vision Analyst<br/>inspect_image (Gemini)"]
        A1 --> A2["Web Researcher<br/>web_search, image_search"]
        A2 --> A3["Lens Reporter<br/>writes the card"]
        A3 --> K["Link check<br/>drop URLs no search returned"]
    end
    K --> L["Lens card"]
    class W,O,F,E,V,C browser
    class P,A1,A2,A3,K server
```

| Part | Where it runs | What it does |
|---|---|---|
| COCO-SSD (`lite_mobilenet_v2`) | browser | finds objects in every frame |
| BlazeFace | browser | finds faces in every frame |
| Emotion CNN | browser | reads each face as one of 7 emotions; probabilities are smoothed across frames so labels don't flicker |
| Vision Analyst | server | looks at the crop with Gemini and names the object (brand or model only if readable) |
| Web Researcher | server | searches the web (DuckDuckGo via `ddgs`, no key needed) for facts, pages and similar images |
| Lens Reporter | server | writes the card from the other two agents' notes only |
| Link check | server | plain code: removes any link or image URL that no search tool returned |

## Emotion model

Trained with [`training/train_emotion.py`](training/train_emotion.py) on
[FER-2013](https://www.kaggle.com/datasets/msambare/fer2013) (28,709 training and 7,178 test faces,
48×48 grayscale, 7 emotions).

- **Architecture:** 4 convolution blocks (32 → 64 → 128 → 256 filters, two 3×3 convolutions each,
  batch norm, max-pool, dropout), global average pooling, a 128-unit dense layer, softmax. 1.2M parameters.
- **Training:** Adam, light augmentation (flip, rotation, shift, zoom, contrast), class weights for the
  rare classes, learning-rate drop on plateau, early stopping on validation accuracy.
- **Export:** the official `tensorflowjs` converter does not install with TensorFlow 2.22 / Keras 3, so
  [`training/export_tfjs.py`](training/export_tfjs.py) writes the TensorFlow.js layers format directly.
  [`training/verify_tfjs_export.mjs`](training/verify_tfjs_export.mjs) loads it in TensorFlow.js and
  checks the predictions match Keras. CI runs that check on every push.

### Results

On the FER-2013 test set (7,178 faces the model never saw during training):

| Metric | Score |
|---|---|
| Test accuracy | **60.4%** |
| Macro F1 (all 7 emotions weighted equally) | 56.9% |
| Always guessing the most common emotion | 24.7% |

For context, people agree with FER-2013's labels only about 65% of the time, because many of its
faces are ambiguous or mislabelled.

| Emotion | Recall (share of test faces caught) |
|---|---|
| angry | 53.4% |
| disgust | 54.9% |
| fear | 26.4% |
| happy | 75.4% |
| neutral | 70.4% |
| sad | 47.1% |
| surprise | 84.4% |

Surprise is the easiest emotion for the model and fear the hardest.
Trained for 30 epochs (best at epoch 30) in 91 minutes on a 2-core CPU,
1,208,743 parameters, TensorFlow 2.22.0.

Validation accuracy was still rising at epoch 30 with no sign of overfitting (see the curves), so a
longer run (`--epochs 50`) should add a few points. Fear is the hard one: it gets mixed up with sad,
surprise and neutral, the usual weak spot for models trained on FER-2013.

![Confusion matrix](training/results/confusion_matrix.png)
![Training curves](training/results/training_curves.png)

## The Lens crew

The three agents run in order (CrewAI sequential process). Each one only has the tools it needs:

| Agent | Tools | Output |
|---|---|---|
| Vision Analyst | `inspect_image` (Gemini, structured JSON) | name, category, visible text, confidence |
| Web Researcher | `web_search`, `image_search` | facts with source URLs, similar images |
| Lens Reporter | none | the Lens card as a Pydantic model |

Guardrails, all enforced in code rather than only in prompts:

- **No made-up links.** The search tools record every URL they return. After the crew finishes, any
  link or image on the card that is not in that record is removed, and the card says how many were removed.
- **No identifying people.** A click on a person or face is answered in the browser without calling
  the server. If Gemini sees a person in a crop, both search tools refuse to run.
- **Uploads are checked.** JPEG, PNG or WebP only, 4 MB max, re-encoded as a fresh JPEG so EXIF and
  GPS tags are dropped. Six searches per minute per visitor.
- **No key, no problem.** Without `GEMINI_API_KEY` the app runs in demo mode: detection works and the
  Lens answers from the on-device detector, clearly marked as demo.

## Run it locally

You need Python 3.12 and a webcam. Chrome or Edge works best.

```bash
git clone https://github.com/lakshay57112/lenscam.git
cd lenscam
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
cp .env.example .env             # add your Gemini key, or leave it empty for demo mode
uvicorn app.main:app --reload --env-file .env
```

Open http://localhost:8000, press **Start camera**, then click a box.

To test the Lens crew on a single photo from the terminal:

```bash
python scripts/try_lens.py photo.jpg cup
```

## Train the emotion model yourself

```bash
pip install -r training/requirements.txt
# download FER-2013 from Kaggle and unzip it to training/data/fer2013 (train/ and test/ inside)
cd training
python train_emotion.py --data data/fer2013
npm install && npm run verify    # TensorFlow.js must give the same predictions as Keras
```

It writes the browser model to `web/models/emotion/` and the charts and metrics to `training/results/`.
On a 2-core CPU, 30 epochs take about 90 minutes.

## Deploy (Hugging Face Spaces, free, no card)

1. On huggingface.co: **New Space** → SDK **Docker** → **Blank**, named `lenscam`.
2. In the Space's **Settings → Variables and secrets**, add the secret `GEMINI_API_KEY`.
3. Run `./scripts/push_to_hf_space.sh <your-hf-username>` and log in with a write token.

The same `Dockerfile` also runs on Render or any container host (it reads `PORT`).

## Tests

```bash
pytest -q
```

The crew tests run the real CrewAI crew with a scripted LLM ([`tests/fake_llm.py`](tests/fake_llm.py)),
so they need no API key: they check the agent order, that each agent calls its tools, that invented
links are dropped, that a person in the photo stops the searches, and the API's limits and errors.

## Project layout

```
app/                 FastAPI server
  main.py            routes, rate limit, timeouts
  lens/crew.py       the three agents, tasks and the link check
  lens/tools.py      inspect_image (Gemini), web_search and image_search (ddgs)
  lens/images.py     upload checks and EXIF stripping
web/                 the browser app (TensorFlow.js) and the exported emotion model
training/            emotion CNN training, TF.js export and the parity check
tests/               pytest suite, with a scripted LLM for the crew
scripts/             Hugging Face deploy script, command-line Lens
```

## Limits

- FER-2013 is small, low-resolution and posed; lighting, glasses and head angle all change the
  emotion read. It is a demo of the technique, not something to judge people by.
- COCO-SSD knows 80 everyday classes. For anything else, use **Lens the whole frame** or upload a photo;
  Gemini does the identifying.
- Web results come from DuckDuckGo through `ddgs`, which can be rate-limited at busy times.

## License

MIT
