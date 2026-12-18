# ArogyaMitra AI — Phase 19.3.6: Hybrid Groq Medical Chatbot

Apply these files over your existing Phase 19.3.5 project. Do not replace app/__init__.py,
delete existing data, retrain ML models, run database migrations or replace your .env.
Back up the current four replacement files before copying. Do not push secrets.

## Copy each file individually

| Download filename | Destination in D:\Arogyamitra | Action |
|---|---|---|
| chatbot_corpus_search.py | app/services/chatbot_corpus_search.py | New |
| groq_service.py | app/services/groq_service.py | New |
| research_chatbot_model.py | app/models/research_chatbot.py | Replace (rename) |
| chatbot_session_service.py | app/services/chatbot_session_service.py | Replace |
| research_chatbot_routes.py | app/routes/research_chatbot.py | Replace (rename) |
| research_chatbot.html | app/templates/assessment/research_chatbot.html | Replace |
| requirements-groq.txt | requirements-groq.txt | New |
| test_groq_service.py | tests/test_groq_service.py | New |
| test_hybrid_chatbot.py | tests/test_hybrid_chatbot.py | New |
| test_hybrid_chatbot_web.py | tests/test_hybrid_chatbot_web.py | New |

Keep the Phase 19.3.5 SQL tables, offline catalog, query parser, context,
answer engine, CSS and Flask application factory. No new blueprint registration
or extra service initialization needed: init_research_chatbot(app) initializes Groq
if explicitly enabled. Ensure that call appears exactly once.

## Configure your existing env1 Python environment

PowerShell:
```powershell
cd D:\Arogyamitra
.\env1\Scripts\Activate.ps1
python -m pip install -r requirements-groq.txt
python -c "import groq; print('Groq SDK:',groq.__version__)"
```

Create a key at https://console.groq.com/keys. Add these lines to your existing .env
(and use placeholders in .env.example, not the real key):

```dotenv
RESEARCH_GROQ_ENABLED=true
GROQ_API_KEY=your_actual_key_here
GROQ_MODEL=llama-3.3-70b-versatile
```

If the configured model is unavailable on your Groq account, select a currently
available JSON Object Mode model from https://console.groq.com/docs/models;
for example llama-3.1-8b-instant if offered. No model has been clinically validated.
The existing Config must load .env (e.g. load_dotenv() in app/config.py before
reading settings); Flask can read os.environ. Keep the key in your local .env.
Add .env to .gitignore; do not overwrite existing ignore patterns.

## Test

```powershell
python -m unittest discover -s tests -p test_groq_service.py -v
python -m unittest discover -s tests -p test_hybrid_chatbot.py -v
python -m unittest discover -s tests -p test_hybrid_chatbot_web.py -v
python -m unittest discover -s tests -p test_chatbot_web_core.py -v
```

The first two suites use 14 and 10 synthetic checks respectively. The third uses
3 real Flask test-client checks if Flask dependencies are installed. The tests
reuse earlier fixture files; no real Groq calls and no production DB writes.
If the old web fixture still encounters WinError 32, wrap its sqlite connect in
contextlib.closing() in tests/test_chatbot_web_core.py (sqlite's own context
manager commits/rolls back but does not close).

```powershell
python -c "from app import create_app; app=create_app(); print('Groq ready:', app.extensions['arogya_research_chatbot'].cloud is not None)"
```

This startup check validates that the client and local corpus were initialized,
not that the API key or selected model is accepted by Groq. If False, verify the
SDK, .env and existing datasets/processed/medical_knowledge/corpus_manifest.json,
and its referenced MedlinePlus JSONL file. The offline chatbot remains active.

```powershell
python run.py
```

Open http://127.0.0.1:5000/patient/medical-chatbot/, log in as a test patient,
create a simulated conversation, and enter "What is an ACL injury?".
Check both simulated education and "Use Groq AI for this question", then Send.
Try "What are its causes?" with both boxes checked on the next turn. With Groq
unchecked the existing deterministic offline service remains unchanged.
If the API returns an error, invalid response, rate limit, or the safety rules
hold the request, the app displays a fixed fallback notice and offline result.

The new lexical retrieval searches the full verified MedlinePlus corpus across
titles, aliases and text; it does not require FAISS/torch/transformers in env1.
No full vector index transfer, new datasets or database changes needed. If no
local reference is selected, the answer is labelled model-only/unverified.
Cloud response links are drawn only from local MedlinePlus metadata; this does
not establish that every statement is supported. Model-generated text is saved
to the existing owner-scoped conversation table with explicit per-turn consent;
no separate raw question is saved, but generated text may reflect the question.
A limited prior educational question is retained in memory for up to 15 minutes
and sent only for consented follow-ups. A restart resets context; deleting the
conversation does not erase provider data or independent backups. Review
https://console.groq.com/docs/your-data before use.

Academic simulated educational questions only. The lexical privacy/safety
filters, prompt and output checks are not comprehensive safety or clinical
validation. Do not use actual patient data, medical diagnosis, individual
triage or medication instructions. No changes to the 49-class predictor.

## Commit
Check git status before staging, so .env, datasets and private uploads are not
accidentally sent to GitHub.
```powershell
git add app/services/chatbot_corpus_search.py app/services/groq_service.py app/services/chatbot_session_service.py app/models/research_chatbot.py app/routes/research_chatbot.py app/templates/assessment/research_chatbot.html requirements-groq.txt tests/test_groq_service.py tests/test_hybrid_chatbot.py tests/test_hybrid_chatbot_web.py
git commit -m "feat(chatbot): integrate Groq medical education with corpus retrieval and offline fallback"
git push origin main
```
