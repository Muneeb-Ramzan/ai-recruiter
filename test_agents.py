import os
import unittest
from unittest.mock import patch, MagicMock
import numpy as np

# Import our components
from vector_store import VectorStore, chunk_text, extract_text
from memory import RecruiterMemory
from pdf_generator import generate_hiring_report
from agents import create_recruitment_graph, create_evaluation_graph, RecruitmentState

class TestRecruitmentSystem(unittest.TestCase):
    
    def setUp(self):
        # Create temp files/paths for testing
        self.test_db_path = "db/test_memory.db"
        self.test_vs_path = "db/test_vector_store.json"
        
        # Cleanup past test files
        if os.path.exists(self.test_db_path):
            os.remove(self.test_db_path)
        if os.path.exists(self.test_vs_path):
            os.remove(self.test_vs_path)
            
        self.memory = RecruiterMemory(db_path=self.test_db_path)
        self.vs = VectorStore(db_path=self.test_vs_path)

    def tearDown(self):
        # Clean up files
        if os.path.exists(self.test_db_path):
            try: os.remove(self.test_db_path)
            except: pass
        if os.path.exists(self.test_vs_path):
            try: os.remove(self.test_vs_path)
            except: pass
        if os.path.exists("data/test_hiring_report.pdf"):
            try: os.remove("data/test_hiring_report.pdf")
            except: pass

    def test_text_chunking(self):
        text = "This is a long sentence that we want to test to see if chunking works correctly."
        chunks = chunk_text(text, chunk_size=20, overlap=5)
        self.assertTrue(len(chunks) > 1)
        self.assertEqual(chunks[0], text[:20])

    def test_memory_crud_and_metrics(self):
        # Test candidate saving
        name = "Jane Doe"
        email = "jane@example.com"
        skills = ["Python", "FastAPI"]
        exp = 4
        ats = 85.5
        rec = "Strong Hire"
        
        candidate_id = self.memory.save_candidate(
            name=name, email=email, phone="123", skills=skills,
            experience=exp, ats_score=ats, recommendation=rec, status='hired'
        )
        self.assertIsNotNone(candidate_id)
        
        # Test fetching history
        history = self.memory.get_candidate_history()
        self.assertEqual(len(history), 1)
        self.assertEqual(history[0]["name"], "Jane Doe")
        self.assertEqual(history[0]["skills"], ["Python", "FastAPI"])
        
        # Test hired skills aggregation
        hired_skills = self.memory.get_hired_skills()
        self.assertIn("Python", hired_skills)
        self.assertIn("Fastapi", hired_skills) # Capitalized Title case by database

        # Test log actions
        self.memory.log_recruiter_action("reorder", {"candidate": "Jane", "new_rank": 1})
        logs = self.memory.get_recruiter_logs()
        self.assertEqual(len(logs), 1)
        self.assertEqual(logs[0]["action_type"], "reorder")

    @patch('vector_store.get_embedding')
    def test_vector_store_operations(self, mock_embedding):
        # Mock embeddings (dimensions = 5)
        mock_embedding.side_effect = lambda text, api_key=None: [0.1, 0.2, 0.3, 0.4, 0.5] if "query" in text else [0.1, 0.25, 0.3, 0.4, 0.5]
        
        self.vs.add_document("This is a document about company policies.", "policy.txt")
        self.assertEqual(len(self.vs.documents), 1)
        
        results = self.vs.search("query about policies", k=1)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["source"], "policy.txt")
        self.assertTrue(results[0]["score"] > 0.9)  # High cosine similarity

    def test_pdf_report_generation(self):
        pdf_path = "data/test_hiring_report.pdf"
        job_title = "Lead AI Architect"
        rankings = [
            {"rank": 1, "name": "Ali Khan", "score": 94.5},
            {"rank": 2, "name": "Sarah Smith", "score": 88.0}
        ]
        
        candidates_data = {
            "Ali Khan": {
                "parsed_candidates": {"email": "ali@example.com", "phone": "123", "skills": ["Python", "LangGraph"], "experience": 3, "education": "BS CS"},
                "skill_scores": {"score": 95, "matched_skills": ["Python", "LangGraph"], "missing_skills": [], "extra_skills": ["Docker"]},
                "experience_scores": {"experience_score": 90, "projects_score": 95, "relevant_projects": 3},
                "ats_scores": {"ats_score": 94},
                "interview_questions": {"questions": [{"category": "Technical", "question": "Explain LangGraph architecture."}]},
                "hiring_decisions": {"recommendation": "Strong Hire", "confidence": "95%", "strengths": ["Excellent Agent design"], "weaknesses": ["None"]}
            },
            "Sarah Smith": {
                "parsed_candidates": {"email": "sarah@example.com", "phone": "456", "skills": ["Python"], "experience": 2, "education": "MS CS"},
                "skill_scores": {"score": 80, "matched_skills": ["Python"], "missing_skills": ["LangGraph"], "extra_skills": []},
                "experience_scores": {"experience_score": 85, "projects_score": 80, "relevant_projects": 1},
                "ats_scores": {"ats_score": 84},
                "interview_questions": {"questions": [{"category": "Technical", "question": "Explain LangGraph architecture."}]},
                "hiring_decisions": {"recommendation": "Hire", "confidence": "85%", "strengths": ["Solid python fundamentals"], "weaknesses": ["Lacks LangGraph experience"]}
            }
        }
        
        generate_hiring_report(
            pdf_path=pdf_path,
            job_title=job_title,
            rankings=rankings,
            candidates_data=candidates_data,
            recruiter_notes="Approved for engineering lead interview rounds."
        )
        
        self.assertTrue(os.path.exists(pdf_path))
        self.assertTrue(os.path.getsize(pdf_path) > 1000) # Ensure it has file content

    def test_graphs_creation(self):
        graph1 = create_recruitment_graph()
        graph2 = create_evaluation_graph()
        
        self.assertIsNotNone(graph1)
        self.assertIsNotNone(graph2)

if __name__ == '__main__':
    unittest.main()
