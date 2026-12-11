import os
import torch
from dotenv import load_dotenv
from google import genai
from openai import OpenAI
from transformers import BertTokenizer, BertForSequenceClassification
import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl

openai = OpenAI()





api_model = "gemini"
OLLAMA_BASE_URL = "http://localhost:11434/v1"
ollama = OpenAI(base_url=OLLAMA_BASE_URL, api_key='ollama')

if (api_model =="gemini"):
  GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
  google_api_key = os.getenv('GEMINI_API_KEY1')
  llm = OpenAI(base_url=GEMINI_BASE_URL, api_key=google_api_key)
  internal_model = "gemini-2.5-flash-lite"
  load_dotenv(override=True)
  print("using gemini model")
else:
  llm = OpenAI(base_url=OLLAMA_BASE_URL, api_key='ollama')
  internal_model = "llama3.2"
  print("using llama 3.2")

import json 
with open('prompts.json','r') as f:
  prompt = json.load(f)

purpose = 'grammar_quality'
system_prompt = prompt[purpose]["content"]

#--------->..

#grammar_quality ,source_credibility--> untrustable skeptical highly reliable,sentiment_intensity
def heyy_bigdaddy( purpose, news_article= None,source = None):
  system_prompt = prompt[purpose]["content"]


  response = llm.chat.completions.create(model=internal_model, messages=[{"role": "system", "content": system_prompt},{"role": "user", "content": source if source   else news_article}])

  output = response.choices[0].message.content
  return output

import re
def clean_json(text):
    text = re.sub(r"```json|```", "", text).strip()
    return json.loads(text)



model_path = "models/fakemodel"
tokenizer = BertTokenizer.from_pretrained(model_path)
model = BertForSequenceClassification.from_pretrained(model_path)













news = '''   

Kathmandu, March 31, 2026 — The Kathmandu Metropolitan City has announced the launch of a new artificial intelligence–powered air quality monitoring system designed to provide real-time pollution updates across the city.

'''
source = 'kantipur news'



# makes request and gets the member function values --------------->>
member_functions = {
    'Source Credibility':   clean_json(heyy_bigdaddy(purpose="source_credibility", source=source)).get('source_credibility'),
    'Grammar Quality':      clean_json(heyy_bigdaddy(purpose="grammar_quality", news_article=news)).get('grammar_score'),
    'Sentiment Intensity':  clean_json(heyy_bigdaddy(purpose="sentiment_intensity", news_article=news)).get('sentiment_intensity'),
    'Clickbait Score':      clean_json(heyy_bigdaddy(purpose="clickbait_score", news_article=news)).get('clickbait_score'),
    'Subjectivity Score':   clean_json(heyy_bigdaddy(purpose="subjectivity_score", news_article=news)).get('subjectivity_score'),
}

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model.to(device)
model.eval()

inputs = tokenizer(news,
    padding=True,
    truncation=True,
    return_tensors='pt',max_len = 512
).to(device)

with torch.no_grad():
    outputs = model(**inputs)
    predictions = torch.nn.functional.softmax(outputs.logits, dim=-1)

fakeScore =(predictions[0][1]).item()


    # ── Universe of discourse ────────────────────────────────────────────────────
x = np.linspace(0, 1, 100)

# ── Antecedents ──────────────────────────────────────────────────────────────
fake_prob    = ctrl.Antecedent(x, 'fake_prob')
sentiment    = ctrl.Antecedent(x, 'sentiment')
subjectivity = ctrl.Antecedent(x, 'subjectivity')
credibility  = ctrl.Antecedent(x, 'credibility')
clickbait    = ctrl.Antecedent(x, 'clickbait')
grammar      = ctrl.Antecedent(x, 'grammar')

# ── Consequent ───────────────────────────────────────────────────────────────
fake_score = ctrl.Consequent(x, 'fake_score')

# ── Membership functions ─────────────────────────────────────────────────────
# Shared shape for: fake_prob, sentiment, subjectivity, clickbait
for var in [fake_prob, sentiment, subjectivity, clickbait]:
    var['low']    = fuzz.trapmf(x, [0.0, 0.0, 0.25, 0.45])
    var['medium'] = fuzz.trimf(x,  [0.3,  0.5,  0.7])
    var['high']   = fuzz.trapmf(x, [0.55, 0.75, 1.0, 1.0])

# credibility: higher = more trustworthy
credibility['low']    = fuzz.trapmf(x, [0.0,  0.0,  0.25, 0.45])
credibility['medium'] = fuzz.trimf(x,  [0.3,  0.5,  0.7])
credibility['high']   = fuzz.trapmf(x, [0.55, 0.75, 1.0,  1.0])

# grammar: higher = better writing quality
grammar['low']    = fuzz.trapmf(x, [0.0,  0.0,  0.25, 0.45])
grammar['medium'] = fuzz.trimf(x,  [0.3,  0.5,  0.7])
grammar['high']   = fuzz.trapmf(x, [0.55, 0.75, 1.0,  1.0])

# Output membership
fake_score['real']      = fuzz.trapmf(x, [0.0,  0.0,  0.25, 0.40])
fake_score['uncertain'] = fuzz.trimf(x,  [0.3,  0.5,  0.7])
fake_score['fake']      = fuzz.trapmf(x, [0.60, 0.75, 1.0,  1.0])

# ── API output → numeric mapping ─────────────────────────────────────────────
CREDIBILITY_MAP = {
    'highly reliable':    0.95,
    'reliable':           0.75,
    'mostly reliable':    0.60,
    'mixed reliability':  0.45,
    'unreliable':         0.20,
    'highly unreliable':  0.05,
}

GRAMMAR_MAP = {
    'excellent':  0.95,
    'good':       0.75,
    'average':    0.50,
    'poor':       0.25,
    'very poor':  0.05,
}



# ── Rules ────────────────────────────────────────────────────────────────────
rules = [
    # TIER 1 — STRONG FAKE
    ctrl.Rule(fake_prob['high'] & credibility['low'],                        fake_score['fake']),
    ctrl.Rule(fake_prob['high'] & clickbait['high'],                         fake_score['fake']),
    ctrl.Rule(fake_prob['high'] & grammar['low'],                            fake_score['fake']),
    ctrl.Rule(fake_prob['high'] & subjectivity['high'],                      fake_score['fake']),
    ctrl.Rule(clickbait['high'] & credibility['low'] & grammar['low'],       fake_score['fake']),
    ctrl.Rule(subjectivity['high'] & credibility['low'] & sentiment['high'], fake_score['fake']),
    ctrl.Rule(clickbait['high'] & subjectivity['high'] & credibility['low'], fake_score['fake']),

    # TIER 2 — UNCERTAIN
    ctrl.Rule(fake_prob['medium'] & credibility['low'],                      fake_score['uncertain']),
    ctrl.Rule(fake_prob['medium'] & clickbait['high'],                       fake_score['uncertain']),
    ctrl.Rule(fake_prob['medium'] & grammar['low'],                          fake_score['uncertain']),
    ctrl.Rule(fake_prob['medium'] & subjectivity['high'],                    fake_score['uncertain']),
    ctrl.Rule(sentiment['high']   & subjectivity['high'],                    fake_score['uncertain']),
    ctrl.Rule(clickbait['high']   & grammar['medium'],                       fake_score['uncertain']),
    ctrl.Rule(clickbait['high']   & credibility['medium'],                   fake_score['uncertain']),
    ctrl.Rule(fake_prob['medium'] & credibility['medium'],                   fake_score['uncertain']),

    # TIER 3 — STRONG REAL
    ctrl.Rule(credibility['high'] & fake_prob['low'],                        fake_score['real']),
    ctrl.Rule(credibility['high'] & grammar['high'],                         fake_score['real']),
    ctrl.Rule(credibility['high'] & clickbait['low'],                        fake_score['real']),
    ctrl.Rule(credibility['high'] & grammar['high'] & clickbait['low'],      fake_score['real']),
    ctrl.Rule(credibility['high'] & subjectivity['low'] & sentiment['low'],  fake_score['real']),
    ctrl.Rule(fake_prob['low']    & grammar['high'] & subjectivity['low'],   fake_score['real']),
    ctrl.Rule(fake_prob['low']    & credibility['high'] & clickbait['low'],  fake_score['real']),

    # TIER 4 — CONFLICT RESOLUTION
    ctrl.Rule(fake_prob['high'] & credibility['high'],                       fake_score['uncertain']),
    ctrl.Rule(fake_prob['low']  & credibility['low'],                        fake_score['uncertain']),
    ctrl.Rule(credibility['high'] & clickbait['high'],                       fake_score['uncertain']),

    # TIER 5 — FALLBACK
    ctrl.Rule(fake_prob['medium'],                                            fake_score['uncertain']),
]

# ── Control system ───────────────────────────────────────────────────────────
fake_ctrl = ctrl.ControlSystem(rules)
sim       = ctrl.ControlSystemSimulation(fake_ctrl)

#--------------------------------------------------------------------------
api_output = member_functions




   # 1. FEED INPUT — assign each crisp float to the simulator
sim.input['fake_prob']    = fakeScore
sim.input['sentiment']    = api_output['Sentiment Intensity']
sim.input['subjectivity'] = api_output['Subjectivity Score']
sim.input['credibility']  = api_output['Source Credibility']
sim.input['clickbait']    = api_output['Clickbait Score']
sim.input['grammar']      = api_output['Grammar Quality']

# 2. COMPUTE — runs fuzzification → rules → defuzzification
sim.compute()

# 3. READ OUTPUT — single crisp float 0–1
score = sim.output['fake_score']


#======== Run simulations =====================================================
print(f"\n{'='*55}")
print("  FUZZY FAKE-NEWS DETECTOR — RESULTS")
print(f"{'='*55}")

sim.compute()
score = sim.output['fake_score']
if score < 0.38:
  label = "REAL      ✅"
elif score < 0.62:
   label = "UNCERTAIN ⚠️"
else: 
  label = "FAKE      ❌"
print(f"   Score  : {score:.3f}  →  {label}")


