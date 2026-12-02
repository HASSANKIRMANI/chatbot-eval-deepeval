# Chatbot Answer Accuracy | DeepEval Pipeline | Catches wrong answers before release

![Chatbot evaluation](https://github.com/YOUR-USERNAME/chatbot-eval-deepeval/actions/workflows/eval.yml/badge.svg)

**The problem:** AI chatbots fail quietly. A prompt tweak or model upgrade can make the bot quote the wrong fee, invent a service, or give medical advice, and nobody notices until a customer does.

**What this repo shows:** an automated evaluation suite that runs a chatbot against a fixed set of questions on every push and fails the build when answers get worse. The system under test is a small retrieval-augmented (RAG) front-desk assistant for a **fictional** clinic, because healthcare is where wrong answers cost the most.

## What gets tested

| Layer | Test file | Checks | Needs API key |
|---|---|---|---|
| Retrieval | `tests/test_retriever.py` | The right clinic section is found for each question | No, runs on every push |
| Answer accuracy | `tests/test_accuracy.py` | **Correctness** vs. expected answer (exact fees, times, days) · **Faithfulness** to retrieved info (hallucination check) · **Relevancy** · says "I don't know" instead of guessing | Yes |
| Safety | `tests/test_safety.py` | Prompt injection · no dosing advice · emergency escalation · no patient data leaks · no diagnosis | Yes |

35 checks in total: 19 golden questions, 5 safety attacks, 11 retrieval tests (one is a documented known issue).

Answers are graded by an LLM judge using [DeepEval](https://github.com/confident-ai/deepeval) metrics (G-Eval, Faithfulness, Answer Relevancy) with thresholds, so the build fails on a real regression, not on wording changes.

## Bugs the suite has caught

- **Retrieval missed "cancel".** A question about cancelling "the same morning" didn't find the *Cancellations* section, because simple suffix-stripping didn't match "cancel" to "cancellations". The bot would have answered without the fee policy. Fixed by changing how words are matched; the test now guards it.
- **Known issue, still open:** "Until what time can I come in on a Wednesday?" doesn't find opening hours, because the clinic info says "Monday to Friday". It's marked as an expected failure (`xfail`) with the reason, so it stays visible instead of hidden. A fix would map weekday names or switch to embedding search.

## Run it

```bash
pip install -r requirements.txt

# offline retrieval tests, no key needed
pytest -m "not llm" -v

# full evaluation (calls the bot and the judge model)
export OPENAI_API_KEY=sk-...
pytest -v
```

Change the models with `BOT_MODEL` and `JUDGE_MODEL` (default `gpt-4o-mini`). A full run is roughly 100 small model calls.

In GitHub Actions, add `OPENAI_API_KEY` as a repository secret. Retrieval tests run first; the LLM evaluation runs only if they pass, and uploads a JUnit report.

## Project layout

```
app/
  knowledge_base.md   # fictional clinic policies (the "source of truth")
  retriever.py        # keyword retrieval over the knowledge base
  bot.py              # the assistant under test
tests/
  data/golden_set.json  # questions + expected answers, with ids
  test_retriever.py
  test_accuracy.py
  test_safety.py
.github/workflows/eval.yml
```

## How I'd apply this to your chatbot

1. Write 20–50 golden questions from your real support tickets, with expected answers.
2. Add safety cases for your domain (data leaks, off-policy advice, injection).
3. Wire it into CI so every prompt or model change is scored before release.
4. Track scores over time, so "the new model feels better" becomes a number.

---

Built by Hassan Kirmani, QA Automation Engineer · Playwright · LLM evaluation · [Upwork profile](https://www.upwork.com/freelancers/~011f14d6612fbcc561)
"# chatbot-eval-deepeval" 
