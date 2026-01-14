# Agentic Tutoring via Action-Conditioned LLM Generation + Reward Modeling

This repository contains a **Colab-first, end-to-end pipeline** for modeling tutoring as a
**discrete action-selection problem**, where an LLM generates responses under strict
format constraints and receives **interpretable reward signals**.

The pipeline produces:
- student-centric state representations,
- candidate tutor moves for a fixed action space,
- reward decompositions (adherence + pedagogy + style),
- and best-action labels suitable for offline RL / imitation learning.

---

# 📁 Repository Contents

- `CAI4.ipynb`  
  Google Colab notebook containing the full pipeline (Sections 1–6).

- `requirements.txt`  
  Pinned dependencies aligned to the notebook’s install logic.

---

# 🧠 Core Idea

We treat tutoring as a sequential decision process:

- **State**: student utterance + problem context + dialogue metadata  
- **Action**: one of 6 structured teaching moves (templates)  
- **Reward**: weighted mixture of action adherence, pedagogical quality, and style compliance  

The LLM is conditioned on the chosen action template to generate a constrained response,
and rewards are computed using embedding similarity + rule-based validators.

---

# 🎓 Teaching Actions (Action Space)

The pipeline uses 6 action templates:

| Action ID | Teaching Move |
|----------|---------------|
| 0 | Bullet list of key facts/definitions |
| 1 | Paraphrase main idea (2–3 sentences) |
| 2 | Next single numeric/algebraic step (one line) |
| 3 | Two alternative approaches + structural reasons |
| 4 | One PRO and one CON with brief justification |
| 5 | One generalization pattern (“If … then …”) |

---

# 🧪 Outputs

Running the notebook produces artifacts such as:

- `states_student_centric.csv` / `states_student_centric.parquet`  
  Student-centric state table created before generation.

- `dialogue_moves.csv`  
  Candidate tutor moves per state with reward breakdowns and metadata.

- `synthetic_states_margin.tsv`  
  Dense state embeddings + reward margin targets for downstream learning.

These files are used later to build per-state reward matrices and train/evaluate an action policy.

---

# ▶️ How to Run

## Option A: Google Colab (recommended)
1. Open `CAI4.ipynb` in Google Colab  
2. Use a GPU runtime if available  
3. Run top-to-bottom in order  

## Option B: Local / WSL
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
