# Project Report – AI Personalized Mentor

**Task ID:** AI-AG-007  
**Student Code:** DAS016420  
**Project Domain:** Advanced GenAI Applications – Adaptive Learning

## 1. Introduction
AI Personalized Mentor is an adaptive tutoring prototype designed to support learners according to their interests, current skill level, goals and progress. It uses Python for application logic, Pandas for content analytics, and scikit-learn for text-based content matching. Learner profiles and the content library are stored in JSON files, so a separate database is not required.

## 2. Objectives
- Maintain learner profiles and learning preferences.
- Recommend learning resources relevant to each learner.
- Generate an ordered learning path and estimate its duration.
- Track completed and ongoing resources.
- Provide feedback and identify topics that need more practice.
- Assess knowledge with short topic quizzes.
- Summarize platform content and export learner reports.

## 3. System implementation
The `PersonalizedMentor` class loads a content library and learner profiles from JSON. Each resource is represented by its title, topic, level, duration, type, description and tags. TF-IDF converts resource text into numerical vectors. A learner profile is converted using the same vectorizer, and cosine similarity measures the relationship between the learner and each resource.

Recommendation scores are adjusted using profile context: matching interests and weak areas receive a boost, in-progress resources receive a continuation boost, and resources that are substantially above the learner's level are down-weighted. Completed resources are excluded.

The learning-path module arranges the highest-ranked unfinished resources and calculates total study time. Progress tracking calculates completed items, ongoing items, completion percentage and study hours. Feedback is generated from progress and focus areas. Knowledge quizzes store scores in the learner profile and can add or remove a weak-area flag. All profile changes are persisted to JSON.

## 4. Tools and technologies
- **Python:** core application and class-based design.
- **Pandas:** content-level and topic-level statistics.
- **Scikit-learn:** TF-IDF vectorization and cosine similarity.
- **JSON:** persistent content and learner profile storage.
- **NLT/NLP concept:** text preprocessing and TF-IDF-based content matching. This version does not require a separate NLTK or spaCy model download.

## 5. Testing and expected results
The project includes 12 learning resources and 3 fictional sample learner profiles at different skill levels. Running `python personalized_mentor.py` demonstrates learner listing, ranked recommendations, a personalized learning path, progress details and JSON report export. The quiz API supports Python and Data Science topics. Invalid learner IDs and content IDs are checked and reported with clear errors.

## 6. Conclusion and future improvements
The prototype demonstrates the core workflow of a personalized learning mentor without requiring a database or external AI service. Future enhancements may include a Streamlit dashboard, more quiz topics, richer learning analytics, resource URLs, learner satisfaction surveys and a larger evaluation dataset to measure recommendation quality.

**How to run:** Install dependencies using `pip install -r requirements.txt`, then execute `python personalized_mentor.py`.
