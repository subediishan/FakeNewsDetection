# FakeScope — Hybrid Fake News Detection

FakeScope estimates how likely a news article is to be fake. It combines a fine-tuned **BERT classifier** with five **LLM-scored linguistic and credibility signals**, then fuses them in a **fuzzy inference system** that gives the verdict: `REAL`, `UNCERTAIN`, or `FAKE`.

The project has two parts:

| Folder | What it is |
|---|---|
| `FakeNewsDetection/` | FastAPI backend: BERT inference, LLM scoring, fuzzy logic |
| `fakescope-ui/` | Next.js 16 + React 19 + Tailwind 4 frontend |

---

## How it works

```
             ┌──────────────────────────┐
 article ───►│ BERT (fine-tuned)        │──► fake probability
             └──────────────────────────┘
             ┌──────────────────────────┐
 source  ───►│ LLM: source credibility  │──┐
 article ───►│ LLM: grammar quality     │  │
             │ LLM: sentiment intensity │  ├─► 5 scores in [0, 1]
             │ LLM: clickbait score     │  │
             │ LLM: subjectivity score  │──┘
             └──────────────────────────┘
                         │
                         ▼
             ┌──────────────────────────┐
             │ Fuzzy inference          │──► fuzzy score ──► REAL / UNCERTAIN / FAKE
             │ (scikit-fuzzy, 26 rules) │
             └──────────────────────────┘
```

**1. BERT classifier.** A `BertForSequenceClassification` model loaded from `models/fakemodel` (input truncated to 512 tokens) outputs the softmax probability of the *fake* class (label index 1).

**2. LLM signals.** Each signal has its own system prompt in `prompts.json`. The prompts require strict JSON output, and a tolerant parser (`clean_json`) recovers scores from malformed responses. Two backends are supported:

| Choice | Model | Endpoint |
|---|---|---|
| `gemini` | `gemini-2.5-flash-lite` | Gemini's OpenAI-compatible API |
| `ollama` | `llama3.2` | Local Ollama at `localhost:11434` |

| Signal | Meaning of a high score |
|---|---|
| Source Credibility | Trustworthy outlet or page |
| Grammar Quality | Clean, professional writing |
| Sentiment Intensity | Emotional or alarmist tone |
| Clickbait Score | Sensational or curiosity-gap framing |
| Subjectivity Score | Opinionated rather than factual |

**3. Fuzzy fusion.** Every input gets `low` / `medium` / `high` membership functions over [0, 1]. The output has `real` / `uncertain` / `fake` membership functions. The rules encode intuitions like:

- a high BERT fake probability combined with low source credibility gives **fake**
- high credibility combined with low clickbait gives **real**
- conflicting evidence (high BERT fake probability from a credible source) gives **uncertain**

The defuzzified score is then mapped to a verdict:

| Fuzzy score | Verdict |
|---|---|
| < 0.38 | REAL |
| 0.38 – 0.62 | UNCERTAIN |
| ≥ 0.62 | FAKE |

---

## Project structure

```
.
├── FakeNewsDetection/
│   ├── integrations.py        # FastAPI app (POST /analyze)
│   ├── prompts.json           # system prompts for the 5 LLM signals
│   ├── int.ipynb              # experimentation notebook
│   ├── requirement.txt
│   ├── models/fakemodel/      # BERT weights (NOT in repo, see below)
│   └── datasets/              # dataset (NOT in repo)
└── fakescope-ui/
    ├── app/page.tsx           # analysis UI (gauges, bars, verdict)
    ├── app/layout.tsx
    └── package.json
```

---

## Setup

### Prerequisites

- Python 3.10+
- Node.js 20+
- A Gemini API key, **or** [Ollama](https://ollama.com) with `llama3.2` pulled

### 1. Backend

```bash
cd FakeNewsDetection
python -m venv venv
# Windows: venv\Scripts\activate    Linux/macOS: source venv/bin/activate

pip install fastapi uvicorn torch transformers scikit-fuzzy numpy openai python-dotenv
```

Create `FakeNewsDetection/.env`:

```env
GEMINI_API_KEY=your_key_here
```

**Model weights.** The fine-tuned BERT model is not committed because of its size. Place it at `FakeNewsDetection/models/fakemodel/`. The folder must contain `config.json`, `model.safetensors`, `tokenizer.json` and `tokenizer_config.json`.

> ⚠️ If the model folder is missing, the API does **not** fail. It silently falls back to a BERT score of `0.5`, and the verdict then rests on the LLM signals alone.

For the Ollama backend instead of Gemini:

```bash
ollama pull llama3.2
ollama serve
```

Run the API **from inside `FakeNewsDetection/`**, because `prompts.json` and `models/` are loaded with relative paths:

```bash
uvicorn integrations:app --reload --port 8000
```

You can check it is running with `GET http://localhost:8000/`, which returns `{"status": "FakeScope API is running"}`.

### 2. Frontend

```bash
cd fakescope-ui
npm install
npm run dev
```

Open http://localhost:3000. The backend's CORS settings only allow this origin.

---

## API

### `POST /analyze`

Request:

```json
{
  "news": "Full article text...",
  "source": "Kantipur News",
  "model": "gemini"
}
```

`model` is `"gemini"` (default) or `"ollama"`.

Response:

```json
{
  "Source Credibility": 0.85,
  "Grammar Quality": 0.9,
  "Sentiment Intensity": 0.2,
  "Clickbait Score": 0.1,
  "Subjectivity Score": 0.15,
  "bert_fake_prob": 0.12,
  "prediction_score": 0.21,
  "overall_output": "REAL"
}
```

---

## Known limitations

- **Latency.** Every request makes 5 sequential LLM calls and reloads BERT from disk.
- **LLM scores are not deterministic.** The same article can get slightly different signal values from run to run.
- **Source credibility depends on the LLM's world knowledge.** Small or regional outlets and social media pages may be scored poorly or inconsistently.
- **No input validation.** Empty text or an empty source is passed through to the models unchecked.

## Roadmap

- [ ] Load BERT once at startup instead of on every request
- [ ] Run the 5 LLM calls concurrently
- [ ] Publish the model weights on the Hugging Face Hub
- [ ] Report evaluation metrics (accuracy and F1 for BERT alone vs. the fuzzy hybrid)

## Tech stack

PyTorch · Hugging Face Transformers · scikit-fuzzy · FastAPI · Gemini / Ollama (Llama 3.2) · Next.js · React · Tailwind CSS
