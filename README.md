# AI Personalized Mentor

**Task ID:** AI-AG-007  
**Student Code:** DAS016420  
**Domain:** Advanced GenAI Applications – Adaptive Learning

## Project overview
AI Personalized Mentor is a Python-based adaptive learning assistant. It maintains learner profiles, recommends relevant content using TF-IDF and cosine similarity, creates learning paths, tracks completion, gives feedback, assesses topic knowledge, and exports learner reports.

## Features
- Learner profile listing, creation and updates (JSON storage)
- 12 learning resources across multiple topics and difficulty levels
- Content recommendation using scikit-learn TF-IDF and cosine similarity
- Personalized learning path with estimated study duration
- Progress tracking and tailored feedback
- Adaptive difficulty scoring based on learner level
- Python and Data Science knowledge quizzes
- Platform statistics and JSON learning report export
- No database required

## Requirements
- Python 3.9+
- pandas
- scikit-learn

## Setup
```bash
python -m venv .venv
# Windows:
.venv\\Scripts\\activate
# macOS/Linux:
source .venv/bin/activate
pip install -r requirements.txt
```

## Run
From the project folder:
```bash
python personalized_mentor.py
```
The program prints recommendations, a learning path and progress information. It also creates a report in `outputs/`.

## Use as a Python module
```python
from personalized_mentor import PersonalizedMentor

mentor = PersonalizedMentor()
print(mentor.recommend_content("L001", top_n=5))
print(mentor.generate_learning_path("L001"))
print(mentor.track_progress("L001"))
mentor.mark_completed("L001", "C004")
mentor.export_learning_report("L001")
```

## Quiz example
```python
result = mentor.assess_knowledge(
    "L001", "Python",
    {"Q1": "B", "Q2": "A", "Q3": "C"}
)
print(result)
```
Available quiz topics: `Python` and `Data Science`. Each quiz has three questions; a score of 60% or more is considered passed.

## Project structure
```text
AI_Personalized_Mentor_DAS016420/
├── personalized_mentor.py
├── requirements.txt
├── README.md
├── PROJECT_REPORT.md
├── data/
│   ├── content_library.json
│   └── learner_profiles.json
└── outputs/
    └── sample_demo_output.txt
```

## Notes
- Sample learner names and profiles are fictional demonstration data.
- Learner changes are saved to `data/learner_profiles.json`; keep a backup before resetting sample data.
- Recommendations are content-based suggestions, not a guarantee of learning outcomes.
- Optional Streamlit interface can be added as a future enhancement.

## Internship submission
- Task: AI Personalized Mentor – AI-AG-007
- Student Code: DAS016420
- Add your public GitHub repository URL and YouTube demo URL to your internship blog post.
- Include at least five screenshots from different working features in the final submission.
