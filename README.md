# Enterprise AI Recruitment & Verifiable Scoring Platform

A Streamlit ATS that ranks PDF resumes against a job description. **The AI never decides the score** - skills are matched by code, evidence quotes come straight from the PDF, and the score is a fixed formula, so results are repeatable.

## How scoring works
1. Criteria (skills, aliases, must/preferred, years, education) are extracted once from the JD and are **editable** in the app.
2. Skills are matched in code against the resume text: demonstrated (100%), listed only (60%), missing (0%).
3. Score = 70% skills (must x3, preferred x1) + 20% experience + 10% education.
4. Missing a must-have caps the score (74; 59 if more than half are missing).
5. The AI only extracts facts and writes strengths, concerns, interview questions and the email. All AI answers are cached, so the same resume + criteria always gives the same result.

## Features
Leaderboard, filters, shortlist, deep-dive with score breakdown, candidate comparison, contact extraction (regex), exports (CSV / JSON / Markdown), model selector.

## Run
```bash
pip install -r requirements.txt
cp .env.example .env      # add your GROQ_API_KEY
python -m streamlit run app.py
```
Workflow: paste JD -> **1. Analyze job description** -> review/edit criteria -> upload PDFs -> **2. Process & Rank**.

## Privacy
Everything in `data/` (parsed candidates, AI cache) contains personal information and is git-ignored.
