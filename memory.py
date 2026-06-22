import os
import sqlite3
import json
from datetime import datetime
from contextlib import closing

class RecruiterMemory:
    def __init__(self, db_path: str = "db/recruiter_memory.db"):
        self.db_path = db_path
        os.makedirs(os.path.dirname(db_path), exist_ok=True)
        self.init_db()

    def _get_connection(self):
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def init_db(self):
        with closing(self._get_connection()) as conn:
            with conn:
                # Table to store candidate history
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS candidates (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        name TEXT NOT NULL,
                        email TEXT,
                        phone TEXT,
                        skills TEXT,           -- JSON string of list
                        experience INTEGER,
                        ats_score REAL,
                        recommendation TEXT,
                        status TEXT,           -- 'hired', 'rejected', 'shortlisted', 'pending'
                        recruiter_notes TEXT,
                        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                    )
                """)
                
                # Table to store recruiter modifications and history
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS recruiter_logs (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        action_type TEXT NOT NULL,  -- 'reorder', 'override_decision', 'add_note'
                        details TEXT,               -- JSON details
                        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                    )
                """)

                # Table to store company preferences
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS preferences (
                        key TEXT PRIMARY KEY,
                        value TEXT
                    )
                """)
                
                # Table to track generated interview questions and their frequency
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS interview_questions (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        question TEXT UNIQUE,
                        category TEXT,          -- 'Technical', 'Coding', 'Behavioral'
                        times_generated INTEGER DEFAULT 1,
                        times_used INTEGER DEFAULT 0
                    )
                """)
                
                # Seed default preferences if not existing
                conn.execute("""
                    INSERT OR IGNORE INTO preferences (key, value)
                    VALUES ('preferred_skills', '["Python", "LangGraph", "FastAPI", "AWS", "Docker"]')
                """)

    # Candidates CRUD & Metrics
    def save_candidate(self, name: str, email: str, phone: str, skills: list, 
                       experience: int, ats_score: float, recommendation: str, 
                       status: str = 'pending', recruiter_notes: str = ''):
        skills_json = json.dumps(skills)
        with closing(self._get_connection()) as conn:
            with conn:
                cursor = conn.cursor()
                # Check if candidate exists by name/email to update or insert
                cursor.execute("SELECT id FROM candidates WHERE name = ? OR (email = ? AND email != '')", (name, email))
                row = cursor.fetchone()
                if row:
                    cursor.execute("""
                        UPDATE candidates 
                        SET email = ?, phone = ?, skills = ?, experience = ?, 
                            ats_score = ?, recommendation = ?, status = ?, recruiter_notes = ?
                        WHERE id = ?
                    """, (email, phone, skills_json, experience, ats_score, recommendation, status, recruiter_notes, row['id']))
                    candidate_id = row['id']
                else:
                    cursor.execute("""
                        INSERT INTO candidates (name, email, phone, skills, experience, ats_score, recommendation, status, recruiter_notes)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """, (name, email, phone, skills_json, experience, ats_score, recommendation, status, recruiter_notes))
                    candidate_id = cursor.lastrowid
                return candidate_id

    def get_candidate_history(self):
        with closing(self._get_connection()) as conn:
            rows = conn.execute("SELECT * FROM candidates ORDER BY created_at DESC").fetchall()
            candidates = []
            for r in rows:
                c = dict(r)
                c['skills'] = json.loads(c['skills']) if c['skills'] else []
                candidates.append(c)
            return candidates

    def get_hired_skills(self):
        """
        Calculates frequently hired skills based on candidates marked as 'hired' or 'shortlisted'.
        """
        with closing(self._get_connection()) as conn:
            rows = conn.execute("SELECT skills FROM candidates WHERE status IN ('hired', 'shortlisted')").fetchall()
            skill_counts = {}
            for row in rows:
                if row['skills']:
                    skills = json.loads(row['skills'])
                    for s in skills:
                        s_lower = s.strip().title()
                        skill_counts[s_lower] = skill_counts.get(s_lower, 0) + 1
            sorted_skills = sorted(skill_counts.items(), key=lambda x: x[1], reverse=True)
            return [skill for skill, count in sorted_skills[:10]]

    # Recruiter logs for audit & human input tracing
    def log_recruiter_action(self, action_type: str, details: dict):
        with closing(self._get_connection()) as conn:
            with conn:
                conn.execute(
                    "INSERT INTO recruiter_logs (action_type, details) VALUES (?, ?)",
                    (action_type, json.dumps(details))
                )

    def get_recruiter_logs(self):
        with closing(self._get_connection()) as conn:
            rows = conn.execute("SELECT * FROM recruiter_logs ORDER BY created_at DESC LIMIT 50").fetchall()
            return [dict(r) for r in rows]

    # Preference store
    def set_preference(self, key: str, value: str):
        with closing(self._get_connection()) as conn:
            with conn:
                conn.execute(
                    "INSERT OR REPLACE INTO preferences (key, value) VALUES (?, ?)",
                    (key, value)
                )

    def get_preference(self, key: str, default: str = None) -> str:
        with closing(self._get_connection()) as conn:
            row = conn.execute("SELECT value FROM preferences WHERE key = ?", (key,)).fetchone()
            return row['value'] if row else default

    # Question tracking
    def log_questions(self, questions: list, category: str):
        with closing(self._get_connection()) as conn:
            with conn:
                for q in questions:
                    conn.execute("""
                        INSERT INTO interview_questions (question, category, times_generated)
                        VALUES (?, ?, 1)
                        ON CONFLICT(question) DO UPDATE SET times_generated = times_generated + 1
                    """, (q, category))

    def mark_question_used(self, question: str):
        with closing(self._get_connection()) as conn:
            with conn:
                conn.execute(
                    "UPDATE interview_questions SET times_used = times_used + 1 WHERE question = ?",
                    (question,)
                )

    def get_frequent_questions(self, category: str = None, limit: int = 5):
        with closing(self._get_connection()) as conn:
            if category:
                rows = conn.execute(
                    "SELECT question, category, times_generated, times_used FROM interview_questions WHERE category = ? ORDER BY times_generated DESC, times_used DESC LIMIT ?",
                    (category, limit)
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT question, category, times_generated, times_used FROM interview_questions ORDER BY times_generated DESC, times_used DESC LIMIT ?",
                    (limit,)
                ).fetchall()
            return [dict(r) for r in rows]
