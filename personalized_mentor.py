"""
AI Personalized Mentor - Task AI-AG-007
Student Code: DAS016420

A lightweight adaptive learning system using Python, Pandas and scikit-learn.
Learner data is stored in JSON; no database is required.
"""
from __future__ import annotations
import json
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Any

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs"
CONTENT_FILE = DATA_DIR / "content_library.json"
LEARNERS_FILE = DATA_DIR / "learner_profiles.json"


class PersonalizedMentor:
    """Personalized learning mentor with profile, recommendation and progress tools."""

    def __init__(self, content_file: Path = CONTENT_FILE, learners_file: Path = LEARNERS_FILE):
        self.content_file = Path(content_file)
        self.learners_file = Path(learners_file)
        self.content_library = self._load_json(self.content_file)
        self.learner_profiles = self._load_json(self.learners_file)
        self.history: List[Dict[str, Any]] = []
        self.vectorizer = TfidfVectorizer(stop_words="english", max_features=2000)
        self._fit_content_vectors()

    @staticmethod
    def _load_json(path: Path):
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)

    @staticmethod
    def _save_json(path: Path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            json.dump(value, f, indent=2, ensure_ascii=False)

    def _fit_content_vectors(self):
        texts = [
            f"{item['title']} {item['description']} {item['topic']} {' '.join(item.get('tags', []))}"
            for item in self.content_library
        ]
        self.content_vectors = self.vectorizer.fit_transform(texts)

    def list_learners(self):
        return [{"learner_id": k, "name": v["name"], "level": v["skill_level"]}
                for k, v in self.learner_profiles.items()]

    def add_learner(self, learner_id: str, profile: Dict[str, Any]):
        """Add a learner profile and persist it."""
        if learner_id in self.learner_profiles:
            raise ValueError(f"Learner {learner_id} already exists")
        required = {"name", "interests", "skill_level", "learning_style", "goals"}
        missing = required - set(profile)
        if missing:
            raise ValueError(f"Missing profile fields: {', '.join(sorted(missing))}")
        profile.setdefault("completed", [])
        profile.setdefault("in_progress", [])
        profile.setdefault("weak_areas", [])
        profile.setdefault("quiz_scores", {})
        self.learner_profiles[learner_id] = profile
        self._save_json(self.learners_file, self.learner_profiles)
        return f"Added learner {learner_id}"

    def update_profile(self, learner_id: str, **changes):
        learner = self._get_learner(learner_id)
        learner.update(changes)
        self._save_json(self.learners_file, self.learner_profiles)
        return learner

    def _get_learner(self, learner_id: str):
        if learner_id not in self.learner_profiles:
            raise KeyError(f"Learner not found: {learner_id}")
        return self.learner_profiles[learner_id]

    def recommend_content(self, learner_id: str, top_n: int = 5):
        """Rank unfinished content using TF-IDF cosine similarity and learner context."""
        learner = self._get_learner(learner_id)
        profile_text = " ".join(
            learner.get("interests", []) + learner.get("weak_areas", []) +
            learner.get("goals", []) + [learner.get("skill_level", "Beginner")]
        )
        profile_vector = self.vectorizer.transform([profile_text])
        similarities = cosine_similarity(profile_vector, self.content_vectors)[0]
        level_rank = {"Beginner": 0, "Intermediate": 1, "Advanced": 2}
        learner_rank = level_rank.get(learner.get("skill_level", "Beginner"), 0)
        results = []

        for index, item in enumerate(self.content_library):
            if item["id"] in learner.get("completed", []):
                continue
            score = float(similarities[index])
            if item["topic"].lower() in [x.lower() for x in learner.get("interests", [])]:
                score += 0.20
            if item["topic"].lower() in [x.lower() for x in learner.get("weak_areas", [])]:
                score += 0.25
            if item["id"] in learner.get("in_progress", []):
                score += 0.15

            item_rank = level_rank.get(item["level"], 0)
            if item_rank > learner_rank + 1:
                score *= 0.55
            elif item_rank == learner_rank + 1:
                score *= 0.90

            reasons = []
            if item["topic"] in learner.get("interests", []):
                reasons.append("matches your interests")
            if item["topic"] in learner.get("weak_areas", []):
                reasons.append("helps strengthen a focus area")
            if item["id"] in learner.get("in_progress", []):
                reasons.append("continue your current learning")
            if not reasons:
                reasons.append("matches your profile and current level")

            results.append({
                "content": item,
                "score": round(score, 4),
                "relevance": round(min(score, 1.0) * 100, 1),
                "reason": "; ".join(reasons)
            })

        results.sort(key=lambda row: row["score"], reverse=True)
        self.history.append({"learner_id": learner_id, "action": "recommendation",
                             "timestamp": datetime.now().isoformat()})
        return results[:max(0, top_n)]

    def generate_learning_path(self, learner_id: str, top_n: int = 8):
        learner = self._get_learner(learner_id)
        recs = self.recommend_content(learner_id, top_n=top_n)
        steps = []
        for number, rec in enumerate(recs, start=1):
            item = rec["content"]
            steps.append({
                "step": number, "content_id": item["id"], "title": item["title"],
                "level": item["level"], "duration_minutes": item["duration"],
                "reason": rec["reason"]
            })
        minutes = sum(s["duration_minutes"] for s in steps)
        return {
            "learner_id": learner_id, "learner_name": learner["name"],
            "skill_level": learner["skill_level"], "goals": learner["goals"],
            "steps": steps, "total_minutes": minutes,
            "total_hours": round(minutes / 60, 1)
        }

    def mark_in_progress(self, learner_id: str, content_id: str):
        learner = self._get_learner(learner_id)
        self._validate_content(content_id)
        if content_id not in learner["completed"] and content_id not in learner["in_progress"]:
            learner["in_progress"].append(content_id)
        self._save_json(self.learners_file, self.learner_profiles)
        return f"{content_id} marked as in progress"

    def mark_completed(self, learner_id: str, content_id: str):
        learner = self._get_learner(learner_id)
        self._validate_content(content_id)
        if content_id not in learner["completed"]:
            learner["completed"].append(content_id)
        if content_id in learner["in_progress"]:
            learner["in_progress"].remove(content_id)
        self._save_json(self.learners_file, self.learner_profiles)
        return f"{content_id} marked as completed"

    def _validate_content(self, content_id: str):
        if not any(item["id"] == content_id for item in self.content_library):
            raise KeyError(f"Content not found: {content_id}")

    def track_progress(self, learner_id: str):
        learner = self._get_learner(learner_id)
        completed = learner.get("completed", [])
        in_progress = learner.get("in_progress", [])
        by_id = {item["id"]: item for item in self.content_library}
        total = len(self.content_library)
        completed_minutes = sum(by_id[c]["duration"] for c in completed if c in by_id)
        active_minutes = sum(by_id[c]["duration"] for c in in_progress if c in by_id)
        percentage = (len(completed) / total * 100) if total else 0
        return {
            "learner_name": learner["name"], "completed_count": len(completed),
            "in_progress_count": len(in_progress), "total_content": total,
            "completion_percentage": round(percentage, 1),
            "hours_completed": round(completed_minutes / 60, 1),
            "hours_in_progress": round(active_minutes / 60, 1),
            "feedback": self.generate_feedback(learner_id)
        }

    def generate_feedback(self, learner_id: str):
        learner = self._get_learner(learner_id)
        pct = len(learner.get("completed", [])) / max(len(self.content_library), 1) * 100
        if pct == 0:
            messages = ["Start with a beginner-friendly lesson to build a strong foundation."]
        elif pct < 30:
            messages = ["Good start. Keep a steady learning routine and complete one topic at a time."]
        elif pct < 60:
            messages = ["You are making progress. Practice the topics you have recently studied."]
        elif pct < 80:
            messages = ["Great progress. Try an intermediate project to apply your knowledge."]
        else:
            messages = ["Excellent work. Review key concepts and explore an advanced topic."]
        weak = learner.get("weak_areas", [])
        if weak:
            messages.append("Suggested focus areas: " + ", ".join(weak) + ".")
        next_items = self.recommend_content(learner_id, top_n=1)
        if next_items:
            messages.append("Suggested next lesson: " + next_items[0]["content"]["title"] + ".")
        return messages

    def assess_knowledge(self, learner_id: str, topic: str, answers: Dict[str, str]):
        """Score a small topic quiz; answers map question IDs to selected option letters."""
        quizzes = {
            "Python": {
                "Q1": {"answer": "B", "explanation": "Python uses indentation to define code blocks."},
                "Q2": {"answer": "A", "explanation": "A list is a mutable collection."},
                "Q3": {"answer": "C", "explanation": "The len() function returns the number of items."}
            },
            "Data Science": {
                "Q1": {"answer": "A", "explanation": "Pandas is widely used for tabular data analysis."},
                "Q2": {"answer": "C", "explanation": "A DataFrame is a two-dimensional labeled structure."},
                "Q3": {"answer": "B", "explanation": "Missing values can be inspected with isna()."}
            }
        }
        if topic not in quizzes:
            raise ValueError("Available quiz topics: Python, Data Science")
        quiz = quizzes[topic]
        correct = sum(1 for q, item in quiz.items()
                      if answers.get(q, "").upper() == item["answer"])
        score = round(correct / len(quiz) * 100, 1)
        learner = self._get_learner(learner_id)
        learner.setdefault("quiz_scores", {})[topic] = score
        if score < 60 and topic not in learner.setdefault("weak_areas", []):
            learner["weak_areas"].append(topic)
        elif score >= 80 and topic in learner.get("weak_areas", []):
            learner["weak_areas"].remove(topic)
        self._save_json(self.learners_file, self.learner_profiles)
        return {
            "topic": topic, "correct": correct, "total": len(quiz), "score": score,
            "passed": score >= 60,
            "explanations": {q: item["explanation"] for q, item in quiz.items()}
        }

    def get_statistics(self):
        frame = pd.DataFrame(self.content_library)
        return {
            "total_content": len(self.content_library),
            "total_learners": len(self.learner_profiles),
            "total_interactions": len(self.history),
            "content_by_level": frame["level"].value_counts().to_dict(),
            "content_by_topic": frame["topic"].value_counts().to_dict()
        }

    def export_learning_report(self, learner_id: str, output_file: Path | None = None):
        learner = self._get_learner(learner_id)
        report = {
            "generated_at": datetime.now().isoformat(),
            "learner": learner,
            "progress": self.track_progress(learner_id),
            "learning_path": self.generate_learning_path(learner_id)
        }
        output_file = Path(output_file or OUTPUT_DIR / f"{learner_id}_learning_report.json")
        self._save_json(output_file, report)
        return output_file


def main():
    mentor = PersonalizedMentor()
    learner_id = "L001"
    print("\\nAI PERSONALIZED MENTOR | AI-AG-007")
    print("=" * 48)
    print("\\nLearners:", mentor.list_learners())
    print("\\nTop recommendations:")
    for number, rec in enumerate(mentor.recommend_content(learner_id, 5), 1):
        item = rec["content"]
        print(f"{number}. {item['title']} [{item['level']}] - {rec['relevance']}%")
        print("   Reason:", rec["reason"])
    path = mentor.generate_learning_path(learner_id)
    print(f"\\nLearning path: {path['learner_name']} | {path['total_hours']} hours")
    for step in path["steps"]:
        print(f"  {step['step']}. {step['title']} ({step['duration_minutes']} min)")
    print("\\nProgress:", json.dumps(mentor.track_progress(learner_id), indent=2))
    report_path = mentor.export_learning_report(learner_id)
    print("\\nReport exported to:", report_path)


if __name__ == "__main__":
    main()
