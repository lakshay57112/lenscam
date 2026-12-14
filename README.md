# LensCam

[![CI](https://github.com/lakshay57112/lenscam/actions/workflows/ci.yml/badge.svg)](https://github.com/lakshay57112/lenscam/actions/workflows/ci.yml)
![TensorFlow 2.22](https://img.shields.io/badge/TensorFlow-2.22-FF6F00)
![TensorFlow.js 4.22](https://img.shields.io/badge/TensorFlow.js-4.22-FF6F00)
![CrewAI 1.15](https://img.shields.io/badge/CrewAI-1.15-6366F1)
![License: MIT](https://img.shields.io/badge/license-MIT-lightgrey)

Real-time emotion and object detection from your webcam, plus a Google Lens style search:
click any detected object and three AI agents work out what it is, find facts and links, and
show visually similar images.

- **Emotion detection:** a CNN I trained on FER+ (85% test accuracy) with TensorFlow/Keras, running live in the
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
| Emotion CNN | browser | reads each face as one of 8 emotions; probabilities are smoothed across frames so labels don't flicker |
| Vision Analyst | server | looks at the crop with Gemini and names the object (brand or model only if readable) |
| Web Researcher | server | searches the web (DuckDuckGo via `ddgs`, no key needed) for facts, pages and similar images |
| Lens Reporter | server | writes the card from the other two agents' notes only |
| Link check | server | plain code: removes any link or image URL that no search tool returned |

## Emotion model

Trained with [`training/train_emotion.py`](training/train_emotion.py) on
[FER+](https://github.com/microsoft/FERPlus): the 35,887 FER-2013 faces (48×48 grayscale) relabelled by
10 people each, with 8 emotions. After dropping faces the taggers couldn't agree on, that leaves 27,956
training and 3,153 test faces. Trained in 11 minutes on a free Colab T4 GPU with
[`training/train_ferplus_colab.ipynb`](training/train_ferplus_colab.ipynb).

- **Architecture:** 4 convolution blocks (64 → 128 → 256 → 256 filters, two 3×3 convolutions each,
  batch norm, max-pool, dropout), global average pooling, a 256-unit dense layer, softmax. 2.4M parameters.
- **Training:** soft labels from the vote spread, AdamW with warm-up and cosine decay, square-root class
  weights, augmentation (flip, rotation, shift, zoom, contrast, brightness, cutout), mixed precision.
- **Export:** the official `tensorflowjs` converter does not install with TensorFlow 2.22 / Keras 3, so
  [`training/export_tfjs.py`](training/export_tfjs.py) writes the TensorFlow.js layers format directly.
  [`training/verify_tfjs_export.mjs`](training/verify_tfjs_export.mjs) loads it in TensorFlow.js and
  checks the predictions match Keras. CI runs that check on every push.

### Results

On the FER+ test set (3,153 faces the model never saw), each face read together with its mirror image,
as the app does:

| Metric | Score |
|---|---|
| Test accuracy | **85.3%** (85.1% without mirror averaging) |
| Macro F1 (all 8 emotions weighted equally) | 72.2% |
| Always guessing the most common emotion | 34.6% |

| Emotion | Test faces | Recall | Precision |
|---|---|---|---|
| happy | 893 | 91.7% | 95.0% |
| neutral | 1,090 | 86.5% | 87.2% |
| surprise | 396 | 85.6% | 86.0% |
| angry | 273 | 85.0% | 79.2% |
| fear | 83 | 74.7% | 56.9% |
| sad | 384 | 72.7% | 72.8% |
| disgust | 18 | 55.6% | 43.5% |
| contempt | 16 | 31.2% | 71.4% |

The gap between accuracy and macro F1 comes from the rare emotions: disgust and contempt have under 20
test faces each, so their scores are both low and noisy. The mix-ups are the ones people make too:
sad read as neutral (19%), contempt as neutral (44%), disgust as angry (28%), fear as surprise (13%).
Validation accuracy peaked at 86.1% (epoch 48 of 60) and tracked training accuracy throughout, so the
model is not overfitting.

**Before, on the original FER-2013 labels:** 60.4% test accuracy and 56.9% macro F1 with a 1.2M-parameter
model (7 emotions). The two numbers aren't measured on the same labels, so they aren't a like-for-like
comparison, but FER+'s labels are much closer to what people actually see in the faces, and that is the
point of switching: people agree with FER-2013's original labels only about 65% of the time.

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

### FER+ on a free GPU (recommended)

[FER+](https://github.com/microsoft/FERPlus) is FER-2013's faces relabelled by 10 people each, with an
8th emotion, contempt. FER-2013's own labels are noisy (people agree with them only about 65% of the
time), so cleaner labels are the biggest accuracy win for this model.

Open [`training/train_ferplus_colab.ipynb`](training/train_ferplus_colab.ipynb) in Google Colab, pick a
T4 GPU and run all. It downloads the data, trains, checks the TensorFlow.js export and gives you a zip
to unzip over the repo.

What the FER+ training does:

- **Soft labels.** Each face is trained on the spread of its votes (e.g. 70% sad, 30% neutral), the
  "cross-entropy" scheme from the FER+ paper. Single votes are dropped as noise, and faces most
  taggers called "unknown" or "not a face" are left out.
- **Honest evaluation.** The test set is FER+'s PrivateTest faces with a clear majority label. It is
  lopsided (about 1,100 neutral faces, under 20 each for contempt and disgust), so macro F1 and
  per-emotion recall are reported next to accuracy.
- **Mirror averaging.** Accuracy is measured the way the app runs: each face and its mirror image,
  averaged.
- **Training recipe:** AdamW with warm-up and cosine decay, square-root class weights, flips,
  small rotations, shifts, zoom, contrast and brightness changes, and cutout. Mixed precision on GPU;
  the exported model is always float32.
- **A safety check on the data.** FER+ only ships votes, matched to `fer2013.csv` by row number. The
  loader refuses to train if the two files disagree on which rows are train, val and test.

`--arch wide` (2.4M parameters, the default) is more accurate. `--arch base` (1.2M) is the original
size and about 3x cheaper per face in the browser.

### Locally

```bash
pip install -r training/requirements.txt
cd training
# FER+: fer2013.csv from the Kaggle challenge + fer2013new.csv from github.com/microsoft/FERPlus
python train_emotion.py --fer-csv data/fer2013.csv --ferplus-csv data/fer2013new.csv
# or the original FER-2013 image folders (train/ and test/ inside), 7 emotions
python train_emotion.py --data data/fer2013 --arch base --epochs 30
npm install && npm run verify    # TensorFlow.js must give the same predictions as Keras
```

It writes the browser model to `web/models/emotion/` and the charts and metrics to `training/results/`.
The app reads the emotions from `labels.json`, so a 7-emotion or 8-emotion model both work.

## Deploy

**Static demo (free, no card):** object detection, face detection and the emotion CNN all run in the
browser, so the web app works as a static site. With no server, the Lens answers from the on-device
detector and the page shows "static demo".

```bash
pip install -U huggingface_hub
hf auth login                                   # paste a token with Write access
python scripts/deploy_hf.py <your-hf-username>  # add --dry-run to see the file list first
```

This creates a static Hugging Face Space named `lenscam` (or updates it) and uploads `web/`. It uploads
through the Hugging Face API, so the model weights go up without Git LFS, and it works the same on Windows.

**Full app with the Lens agents:** the `Dockerfile` runs the FastAPI server and web app together on any
container host (it reads `PORT`). Hugging Face Docker Spaces need a PRO plan.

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
training/            emotion CNN training (FER+ or FER-2013), Colab notebook, TF.js export, parity check
tests/               pytest suite, with a scripted LLM for the crew
scripts/             Hugging Face deploy script, command-line Lens
```

## Limits

- FER+ uses FER-2013's faces, which are small, low-resolution and posed; lighting, glasses and head angle all change the
  emotion read. It is a demo of the technique, not something to judge people by.
- COCO-SSD knows 80 everyday classes. For anything else, use **Lens the whole frame** or upload a photo;
  Gemini does the identifying.
- Web results come from DuckDuckGo through `ddgs`, which can be rate-limited at busy times.

## License

MIT
