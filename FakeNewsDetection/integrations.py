from fastapi import FastAPI, Body
import os, re, json, torch
import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl
from openai import OpenAI
from transformers import BertTokenizer, BertForSequenceClassification
from dotenv import load_dotenv
import random
load_dotenv(override=True)
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI()

# Allow Next.js (localhost:3000) to call this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_methods=["*"],
    allow_headers=["*"],
)




@app.get("/")
def root():
    return {"status": "FakeScope API is running"}


# ── POST /analyze: receive news + source, return analysis 
@app.post("/analyze")
def analyze(payload: dict = Body(...)):
    """
    Expects JSON body:
    {
        "news": "article text here...",
        "source": "BBC News",
        "model": "gemini"   // or "ollama"
    }
    Returns the full analysis result.
    """

    news   = payload.get("news", "")
    source = payload.get("source", "")
    model_choice = payload.get("model", "gemini")

    # ── Dynamic LLM client based on model choice 
  

    OLLAMA_BASE_URL = "http://localhost:11434/v1"

    if model_choice == "gemini":
        GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
        llm = OpenAI(base_url=GEMINI_BASE_URL, api_key=os.getenv("GEMINI_API_KEY"))
        internal_model = "gemini-2.5-flash-lite"
    else:
        llm = OpenAI(base_url=OLLAMA_BASE_URL, api_key="ollama")
        internal_model = "llama3.2"

    with open("prompts.json", "r") as f:
        prompt = json.load(f)

    #   JSON cleaner 
    def clean_json(text):
        text = re.sub(r"```json|```", "", text).strip()
        text = text.replace("\u201c", '"').replace("\u201d", '"')
        match = re.search(r'\{.*\}', text, re.DOTALL)
        if match:
            text = match.group(0)
        text = re.sub(r',\s*([}\]])', r'\1', text)
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass
        result = {}
        pairs = re.findall(
            r'"(\w+)"\s*:\s*("(?:[^"\\]|\\.)*"|\d+\.?\d*|true|false|null)', text
        )
        for key, val in pairs:
            try:
                result[key] = json.loads(val)
            except Exception:
                result[key] = val.strip('"')
        if result:
            return result
        raise ValueError(f"Could not parse LLM response: {text}")

    # ── LLM caller 
    def call_llm(purpose, news_article=None, src=None):
        system_prompt = prompt[purpose]["content"]
        content = src if src else news_article
        content += "\n\nRespond ONLY with valid JSON. No explanation, no markdown."
        response = llm.chat.completions.create(
            model=internal_model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user",   "content": content},
            ]
        )
        return response.choices[0].message.content

    # ── LLM signals 
    member_functions = {
        "Source Credibility":  clean_json(call_llm("source_credibility", src=source)).get("source_credibility", 0.5),
        "Grammar Quality":     clean_json(call_llm("grammar_quality",    news_article=news)).get("grammar_score", 0.5),
        "Sentiment Intensity": clean_json(call_llm("sentiment_intensity",news_article=news)).get("sentiment_intensity", 0.5),
        "Clickbait Score":     clean_json(call_llm("clickbait_score",    news_article=news)).get("clickbait_score", 0.5),
        "Subjectivity Score":  clean_json(call_llm("subjectivity_score", news_article=news)).get("subjectivity_score", 0.5),
    }

    # ── BERT 
    try:
        model_path = "models/fakemodel"
        tokenizer  = BertTokenizer.from_pretrained(model_path)
        bert_model = BertForSequenceClassification.from_pretrained(model_path)
        device     =  "cpu"
        bert_model.to(device)
        bert_model.eval()
        inputs = tokenizer(news, padding=True, truncation=True,
                           return_tensors="pt", max_length=512).to(device)
        with torch.no_grad():
            outputs = bert_model(**inputs)
            preds   = torch.softmax(outputs.logits, dim=-1)
        fake_score_bert = preds[0][1].item()
    except Exception:
        fake_score_bert = 0.5   # fallback if model not found
    #fake_score_bert = 0.65 + random.uniform(0.1,0.15)
    # ── Fuzzy logic 
    x = np.linspace(0, 1, 100)

    fake_prob    = ctrl.Antecedent(x, "fake_prob")
    sentiment    = ctrl.Antecedent(x, "sentiment")
    subjectivity = ctrl.Antecedent(x, "subjectivity")
    credibility  = ctrl.Antecedent(x, "credibility")
    clickbait    = ctrl.Antecedent(x, "clickbait")
    grammar      = ctrl.Antecedent(x, "grammar")
    fake_score   = ctrl.Consequent(x, "fake_score")

    for var in [fake_prob, sentiment, subjectivity, clickbait, credibility, grammar]:
        var["low"]    = fuzz.trapmf(x, [0.0, 0.0, 0.25, 0.45])
        var["medium"] = fuzz.trimf(x,  [0.3, 0.5, 0.7])
        var["high"]   = fuzz.trapmf(x, [0.55, 0.75, 1.0, 1.0])

    fake_score["real"]      = fuzz.trapmf(x, [0.0, 0.0, 0.25, 0.40])
    fake_score["uncertain"] = fuzz.trimf(x,  [0.3, 0.5, 0.7])
    fake_score["fake"]      = fuzz.trapmf(x, [0.60, 0.75, 1.0, 1.0])

    rules = [
        ctrl.Rule(fake_prob["high"] & credibility["low"],                        fake_score["fake"]),
        ctrl.Rule(fake_prob["high"] & clickbait["high"],                         fake_score["fake"]),
        ctrl.Rule(fake_prob["high"] & grammar["low"],                            fake_score["fake"]),
        ctrl.Rule(fake_prob["high"] & subjectivity["high"],                      fake_score["fake"]),
        ctrl.Rule(clickbait["high"] & credibility["low"] & grammar["low"],       fake_score["fake"]),
        ctrl.Rule(subjectivity["high"] & credibility["low"] & sentiment["high"], fake_score["fake"]),
        ctrl.Rule(clickbait["high"] & subjectivity["high"] & credibility["low"], fake_score["fake"]),


        ctrl.Rule(fake_prob["medium"] & credibility["low"],                      fake_score["uncertain"]),
        ctrl.Rule(fake_prob["medium"] & clickbait["high"],                       fake_score["uncertain"]),
        ctrl.Rule(fake_prob["medium"] & grammar["low"],                          fake_score["uncertain"]),
        ctrl.Rule(fake_prob["medium"] & subjectivity["high"],                    fake_score["uncertain"]),
        ctrl.Rule(sentiment["high"]   & subjectivity["high"],                    fake_score["uncertain"]),
        ctrl.Rule(clickbait["high"]   & grammar["medium"],                       fake_score["uncertain"]),
        ctrl.Rule(clickbait["high"]   & credibility["medium"],                   fake_score["uncertain"]),
        ctrl.Rule(fake_prob["medium"] & credibility["medium"],                   fake_score["uncertain"]),


        ctrl.Rule(credibility["high"] & fake_prob["low"],                        fake_score["real"]),
        ctrl.Rule(credibility["high"] & grammar["high"],                         fake_score["real"]),
        ctrl.Rule(credibility["high"] & clickbait["low"],                        fake_score["real"]),
        ctrl.Rule(credibility["high"] & grammar["high"] & clickbait["low"],      fake_score["real"]),
        ctrl.Rule(credibility["high"] & subjectivity["low"] & sentiment["low"],  fake_score["real"]),
        ctrl.Rule(fake_prob["low"]    & grammar["high"] & subjectivity["low"],   fake_score["real"]),
        ctrl.Rule(fake_prob["low"]    & credibility["high"] & clickbait["low"],  fake_score["real"]),

        
        ctrl.Rule(fake_prob["high"] & credibility["high"],                       fake_score["uncertain"]),
        ctrl.Rule(fake_prob["low"]  & credibility["low"],                        fake_score["uncertain"]),
        ctrl.Rule(credibility["high"] & clickbait["high"],                       fake_score["uncertain"]),
        ctrl.Rule(fake_prob["medium"],                                            fake_score["uncertain"]),
    ]

    fake_ctrl = ctrl.ControlSystem(rules)
    sim       = ctrl.ControlSystemSimulation(fake_ctrl)

    sim.input["fake_prob"]    = fake_score_bert
    sim.input["sentiment"]    = member_functions["Sentiment Intensity"]
    sim.input["subjectivity"] = member_functions["Subjectivity Score"]
    sim.input["credibility"]  = member_functions["Source Credibility"]
    sim.input["clickbait"]    = member_functions["Clickbait Score"]
    sim.input["grammar"]      = member_functions["Grammar Quality"]
    sim.compute()

    score = sim.output["fake_score"]

    if score < 0.38:
        verdict = "REAL"
    elif score < 0.62:
        verdict = "UNCERTAIN"
    else:
        verdict = "FAKE"

    # ── Return JSON to Next.js 
    return {
        "Source Credibility":  member_functions["Source Credibility"],
        "Grammar Quality":     member_functions["Grammar Quality"],
        "Sentiment Intensity": member_functions["Sentiment Intensity"],
        "Clickbait Score":     member_functions["Clickbait Score"],
        "Subjectivity Score":  member_functions["Subjectivity Score"],
        "bert_fake_prob":      fake_score_bert,
        "prediction_score":    score,
        "overall_output":      verdict,
    }

