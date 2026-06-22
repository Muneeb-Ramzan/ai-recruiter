import os
import re
import json
from typing import TypedDict, List, Dict, Any
from langgraph.graph import StateGraph, START, END
from google import genai
from vector_store import VectorStore, get_gemini_client
from memory import RecruiterMemory
from pdf_generator import generate_hiring_report

# 1. State Definition
class RecruitmentState(TypedDict):
    job_title: str
    job_description: str
    required_skills: List[str]
    preferred_skills: List[str]
    min_experience: int
    ats_threshold: float
    uploaded_resumes: List[str]          # List of resume file paths
    parsed_candidates: List[Dict[str, Any]]
    skill_scores: List[Dict[str, Any]]
    experience_scores: List[Dict[str, Any]]
    ats_scores: List[Dict[str, Any]]
    rankings: List[Dict[str, Any]]
    interview_questions: List[Dict[str, Any]]
    hiring_decisions: List[Dict[str, Any]]
    report_path: str
    human_approved: bool
    final_recruiter_notes: str
    api_key: str

# Helper to call Gemini and return JSON
def call_gemini_json(client, prompt: str, system_instruction: str = None, model: str = "gemini-2.5-flash") -> Dict[str, Any]:
    try:
        config = {"response_mime_type": "application/json"}
        if system_instruction:
            config["system_instruction"] = system_instruction
            
        response = client.models.generate_content(
            model=model,
            contents=prompt,
            config=config
        )
        text = response.text.strip()
        # Clean markdown wrappers if present
        if text.startswith("```"):
            text = re.sub(r"^```(?:json)?\n", "", text)
            text = re.sub(r"\n```$", "", text)
        return json.loads(text)
    except Exception as e:
        print(f"Error calling Gemini API: {e}")
        # Try a regex-based cleanup of JSON as fallback
        try:
            match = re.search(r"\{.*\}", text, re.DOTALL)
            if match:
                return json.loads(match.group(0))
        except:
            pass
        raise e

# 2. Agent Node Implementations

def supervisor_agent(state: RecruitmentState) -> Dict[str, Any]:
    """
    Initializes/prepares state and organizes the evaluation task parameters.
    """
    print("[Supervisor Agent] Starting recruiting analysis pipeline...")
    return {
        "parsed_candidates": [],
        "skill_scores": [],
        "experience_scores": [],
        "ats_scores": [],
        "rankings": [],
        "interview_questions": [],
        "hiring_decisions": []
    }

def resume_parser_agent(state: RecruitmentState) -> Dict[str, Any]:
    """
    Reads resume PDF content and parses name, email, skills, experience, education, and projects.
    """
    print("[Resume Parser Agent] Parsing resumes...")
    client = get_gemini_client(state.get("api_key"))
    parsed_results = []
    
    from vector_store import extract_text
    
    for resume_path in state["uploaded_resumes"]:
        filename = os.path.basename(resume_path)
        print(f"  Parsing: {filename}")
        text_content = extract_text(resume_path)
        
        prompt = f"""
        Analyze the following candidate resume text and extract structural data as a JSON object.
        If the resume seems to be scanned/OCR is needed or formatting is messy, try to clean it up and extract details carefully.

        Required Output JSON Schema:
        {{
            "name": "Candidate's full name",
            "email": "Candidate's email (empty if not found)",
            "phone": "Candidate's phone number (empty if not found)",
            "skills": ["List", "of", "technical", "and", "soft", "skills"],
            "experience": 3, // Estimated total years of experience as an integer. Use 0 if none or less than 1.
            "education": "Highest degree obtained and school name",
            "certifications": ["List", "of", "certifications", "or", "empty"],
            "projects": [
                {{
                    "title": "Project name",
                    "description": "Short description of what they built"
                }}
            ]
        }}

        Candidate Resume Content:
        ---
        {text_content}
        ---
        """
        
        system_instruction = "You are a professional recruiting coordinator. You parse and extract details from resume PDF texts accurately without inventing information."
        
        try:
            parsed_data = call_gemini_json(client, prompt, system_instruction)
            # Add filename reference
            parsed_data["filename"] = filename
            parsed_results.append(parsed_data)
        except Exception as e:
            print(f"  Failed to parse {filename}: {e}")
            # Fallback mock/empty data
            parsed_results.append({
                "name": os.path.splitext(filename)[0],
                "email": "",
                "phone": "",
                "skills": [],
                "experience": 0,
                "education": "N/A",
                "certifications": [],
                "projects": [],
                "filename": filename,
                "error": str(e)
            })
            
    return {"parsed_candidates": parsed_results}

def skill_matching_agent(state: RecruitmentState) -> Dict[str, Any]:
    """
    Compares candidate skills against job description required & preferred skills.
    """
    print("[Skill Matching Agent] Scoring candidate skills...")
    client = get_gemini_client(state.get("api_key"))
    scores = []
    
    req_skills_str = ", ".join(state["required_skills"])
    pref_skills_str = ", ".join(state.get("preferred_skills", []))
    
    for candidate in state["parsed_candidates"]:
        name = candidate["name"]
        skills_str = ", ".join(candidate["skills"])
        
        prompt = f"""
        Compare the candidate's skills with the job description requirements.
        
        Job Title: {state.get('job_title', 'Software Engineer')}
        Required Skills: {req_skills_str}
        Preferred Skills: {pref_skills_str}
        
        Candidate's Skills: {skills_str}
        
        Calculate the matched skills, missing required/preferred skills, extra skills, and a matching score (0 to 100).
        For the score:
        - Prioritize Required Skills heavily (e.g. 70-80% of total score).
        - Preferred Skills give additional points.
        - Non-relevant extra skills do not increase the score, but indicate extra capability.
        
        Output JSON Schema:
        {{
            "matched_skills": ["list", "of", "matched", "skills"],
            "missing_skills": ["list", "of", "required", "or", "preferred", "skills", "missing"],
            "extra_skills": ["list", "of", "candidate", "skills", "not", "in", "job", "description"],
            "score": 85 // Integer between 0 and 100
        }}
        """
        
        try:
            res = call_gemini_json(client, prompt, "You are a senior technical screener. You evaluate skill overlap between candidates and job descriptions.")
            res["name"] = name
            scores.append(res)
        except Exception as e:
            print(f"  Failed skill matching for {name}: {e}")
            scores.append({
                "name": name,
                "matched_skills": [],
                "missing_skills": state["required_skills"],
                "extra_skills": [],
                "score": 0
            })
            
    return {"skill_scores": scores}

def experience_agent(state: RecruitmentState) -> Dict[str, Any]:
    """
    Analyzes years of experience, past projects, certifications, and awards.
    """
    print("[Experience Agent] Evaluating candidate experience...")
    client = get_gemini_client(state.get("api_key"))
    scores = []
    
    for candidate in state["parsed_candidates"]:
        name = candidate["name"]
        exp_yrs = candidate["experience"]
        projects_str = json.dumps(candidate.get("projects", []))
        certs_str = ", ".join(candidate.get("certifications", []))
        
        prompt = f"""
        Evaluate the professional experience and project work of the candidate relative to the requirements.
        
        Job Title: {state.get('job_title', 'Software Engineer')}
        Required Years of Experience: {state.get('min_experience', 2)}+ Years
        
        Candidate Experience: {exp_yrs} Years
        Candidate Projects: {projects_str}
        Candidate Certifications: {certs_str}
        
        Calculate:
        1. experience_score (0 to 100): How well does their experience profile match the target seniority? (e.g. if target is 2+ years and they have 3, score should be high. If they have 0-1 years, score should be lower).
        2. projects_score (0 to 100): Rate the complexity and relevance of their projects to this job.
        3. relevant_projects (integer): Count of projects directly relevant to the role.
        4. experience_summary (string): Short professional assessment.
        
        Output JSON Schema:
        {{
            "experience_score": 90,
            "projects_score": 85,
            "relevant_projects": 3,
            "experience_summary": "Summary text here..."
        }}
        """
        
        try:
            res = call_gemini_json(client, prompt, "You are an expert technical recruiter assessing depth of experience, project complexity, and seniority.")
            res["name"] = name
            scores.append(res)
        except Exception as e:
            print(f"  Failed experience assessment for {name}: {e}")
            scores.append({
                "name": name,
                "experience_score": 50,
                "projects_score": 50,
                "relevant_projects": 0,
                "experience_summary": "Failed to assess experience."
            })
            
    return {"experience_scores": scores}

def ats_score_agent(state: RecruitmentState) -> Dict[str, Any]:
    """
    Generates an overall ATS score based on skills match, experience match, layout quality, and keyword density.
    """
    print("[ATS Score Agent] Generating candidate ATS scores...")
    client = get_gemini_client(state.get("api_key"))
    scores = []
    
    for idx, candidate in enumerate(state["parsed_candidates"]):
        name = candidate["name"]
        skills_res = state["skill_scores"][idx]
        exp_res = state["experience_scores"][idx]
        
        # We can construct a prompt asking Gemini to evaluate ATS compliance (formatting, layout, keyword coverage)
        prompt = f"""
        Compute the ATS compliance score for the candidate based on their skills alignment and experience details.
        
        Candidate Name: {name}
        Skills Match Score: {skills_res['score']}%
        Experience Match Score: {exp_res['experience_score']}%
        
        Evaluate the keyword density and structural formatting quality. Provide:
        1. ats_score (0 to 100): A weighted combination of skills match (40%), experience (30%), keyword alignment (20%), and formatting structure (10%).
        2. keyword_density_score (0 to 100)
        3. formatting_score (0 to 100)
        4. recommendations (list of strings): Concrete tips to make their resume more ATS friendly.
        
        Output JSON Schema:
        {{
            "ats_score": 85,
            "keyword_density_score": 80,
            "formatting_score": 90,
            "recommendations": ["Add more keywords for LangGraph", "Format education section with clear dates"]
        }}
        """
        
        try:
            res = call_gemini_json(client, prompt, "You are a professional ATS scanner simulator. You calculate ATS optimization metrics.")
            res["name"] = name
            scores.append(res)
        except Exception as e:
            print(f"  Failed ATS score for {name}: {e}")
            scores.append({
                "name": name,
                "ats_score": int(0.6 * skills_res["score"] + 0.4 * exp_res["experience_score"]),
                "keyword_density_score": 70,
                "formatting_score": 80,
                "recommendations": ["Ensure resume has standard headings."]
            })
            
    return {"ats_scores": scores}

def candidate_ranking_agent(state: RecruitmentState) -> Dict[str, Any]:
    """
    Ranks candidates using the formula: 40% Skills + 30% ATS + 20% Experience + 10% Projects.
    """
    print("[Candidate Ranking Agent] Ranking candidates...")
    rankings = []
    
    # Map by name for fast retrieval
    skills_map = {s["name"]: s["score"] for s in state["skill_scores"]}
    ats_map = {a["name"]: a["ats_score"] for a in state["ats_scores"]}
    exp_map = {e["name"]: e["experience_score"] for e in state["experience_scores"]}
    proj_map = {e["name"]: e["projects_score"] for e in state["experience_scores"]}
    
    for candidate in state["parsed_candidates"]:
        name = candidate["name"]
        
        skill_s = skills_map.get(name, 50)
        ats_s = ats_map.get(name, 50)
        exp_s = exp_map.get(name, 50)
        proj_s = proj_map.get(name, 50)
        
        # Formula: 40% Skills + 30% ATS + 20% Experience + 10% Projects
        composite_score = round(
            0.40 * skill_s + 
            0.30 * ats_s + 
            0.20 * exp_s + 
            0.10 * proj_s, 
            1
        )
        
        rankings.append({
            "name": name,
            "score": composite_score
        })
        
    # Sort rankings descending by score
    rankings.sort(key=lambda x: x["score"], reverse=True)
    
    # Assign ranks
    for rank_idx, item in enumerate(rankings):
        item["rank"] = rank_idx + 1
        
    return {"rankings": rankings}

def interview_question_agent(state: RecruitmentState) -> Dict[str, Any]:
    """
    Generates interview questions (Technical, Coding, Behavioral) based on missing skills.
    Retrieves Coding Standards and Interview Guidelines from the VectorStore RAG.
    """
    print("[Interview Question Agent] Generating interview questions...")
    client = get_gemini_client(state.get("api_key"))
    
    # Load vector store for RAG
    vector_store = VectorStore()
    
    questions_results = []
    
    # Retrieve general context from RAG
    rag_context = ""
    try:
        matches = vector_store.search("interview questions coding standards guidelines", k=2, api_key=state.get("api_key"))
        if matches:
            rag_context = "\n\nCompany Context for Interviewing:\n" + "\n".join([f"- {m['text']}" for m in matches])
    except Exception as e:
        print(f"  RAG search failed in Interview Agent: {e}")
        
    # Get recruiters SQLite database memory for frequent questions
    memory = RecruiterMemory()
    frequent_questions_list = memory.get_frequent_questions(limit=5)
    frequent_questions_context = ""
    if frequent_questions_list:
        frequent_questions_context = "\n\nFrequently asked past questions:\n" + "\n".join([f"- {q['question']} ({q['category']})" for q in frequent_questions_list])
        
    ats_threshold = state.get("ats_threshold", 80.0)
    
    # Map ATS scores
    ats_map = {a["name"]: a["ats_score"] for a in state["ats_scores"]}
    skills_map = {s["name"]: s for s in state["skill_scores"]}
    
    for candidate in state["parsed_candidates"]:
        name = candidate["name"]
        ats_score = ats_map.get(name, 0)
        
        # CONDITIONAL ROUTING LOGIC: Bypass if ATS Score <= threshold
        if ats_score <= ats_threshold:
            print(f"  Bypassing questions for {name} (ATS {ats_score} <= Threshold {ats_threshold})")
            questions_results.append({
                "name": name,
                "questions": []
            })
            continue
            
        print(f"  Generating questions for: {name}")
        candidate_skills_match = skills_map.get(name, {})
        missing_skills = candidate_skills_match.get("missing_skills", [])
        
        prompt = f"""
        Generate a list of 5 targeted interview questions for the candidate to probe their areas of weakness or missing skills.
        
        Candidate Name: {name}
        Job Title: {state.get('job_title', 'Software Engineer')}
        Required Skills: {", ".join(state['required_skills'])}
        Missing Skills Identified: {", ".join(missing_skills) or "None"}
        
        Generate:
        - Technical questions (probing technical gaps/architectures).
        - Coding questions (practical Python or system architecture tasks).
        - Behavioral questions (assessing culture, problem solving).
        
        {rag_context}
        {frequent_questions_context}
        
        Output JSON Schema:
        {{
            "questions": [
                {{
                    "category": "Technical", // 'Technical', 'Coding', or 'Behavioral'
                    "question": "Question text..."
                }},
                {{
                    "category": "Coding",
                    "question": "Question text..."
                }}
            ]
        }}
        """
        
        try:
            res = call_gemini_json(client, prompt, "You are a professional technical interviewer who constructs precise, diagnostic questions.")
            questions_results.append({
                "name": name,
                "questions": res.get("questions", [])
            })
            
            # Log to SQLite memory
            flat_questions = [q["question"] for q in res.get("questions", [])]
            for q in res.get("questions", []):
                memory.log_questions([q["question"]], q["category"])
                
        except Exception as e:
            print(f"  Failed generating questions for {name}: {e}")
            questions_results.append({
                "name": name,
                "questions": [
                    {"category": "Technical", "question": f"Explain your experience with {', '.join(state['required_skills'][:2])}."},
                    {"category": "Behavioral", "question": "Describe your most challenging engineering project."}
                ]
            })
            
    return {"interview_questions": questions_results}

def hiring_decision_agent(state: RecruitmentState) -> Dict[str, Any]:
    """
    Renders hiring recommendation (Strong Hire, Hire, Hold, Reject) with confidence & explanations.
    Retrieves Hiring Policy from the VectorStore RAG.
    """
    print("[Hiring Decision Agent] Deciding candidate outcomes...")
    client = get_gemini_client(state.get("api_key"))
    
    # Load RAG
    vector_store = VectorStore()
    
    decisions = []
    
    # RAG Guidelines
    rag_policy = ""
    try:
        matches = vector_store.search("hiring policy candidate evaluation standards", k=2, api_key=state.get("api_key"))
        if matches:
            rag_policy = "\n\nCompany Hiring Policy Guidelines:\n" + "\n".join([f"- {m['text']}" for m in matches])
    except Exception as e:
        print(f"  RAG search failed in Hiring Agent: {e}")
        
    ats_threshold = state.get("ats_threshold", 80.0)
    
    # Map scores
    ats_map = {a["name"]: a["ats_score"] for a in state["ats_scores"]}
    skills_map = {s["name"]: s for s in state["skill_scores"]}
    exp_map = {e["name"]: e for e in state["experience_scores"]}
    
    for candidate in state["parsed_candidates"]:
        name = candidate["name"]
        ats_score = ats_map.get(name, 0)
        
        # CONDITIONAL ROUTING LOGIC: Reject automatically if ATS Score <= threshold
        if ats_score <= ats_threshold:
            print(f"  Auto-rejecting {name} (ATS {ats_score} <= Threshold {ats_threshold})")
            decisions.append({
                "name": name,
                "recommendation": "Reject",
                "confidence": "100%",
                "strengths": ["None (Screened out below ATS threshold)"],
                "weaknesses": ["ATS screening score did not meet the minimum requirement."]
            })
            continue
            
        print(f"  Evaluating recommendation for: {name}")
        cand_skills = skills_map.get(name, {})
        cand_exp = exp_map.get(name, {})
        
        prompt = f"""
        Provide a final hiring recommendation for the candidate based on their screening metrics.
        
        Candidate Name: {name}
        Skills Match Score: {cand_skills.get('score', 0)}%
        Experience Match Score: {cand_exp.get('experience_score', 0)}%
        ATS Score: {ats_score}%
        
        Hiring recommendation must be one of:
        - "Strong Hire" (outstanding candidates)
        - "Hire" (fully qualified)
        - "Hold" (qualified, but minor gaps or backup candidate)
        - "Reject" (not suitable)
        
        Identify:
        1. Final recommendation
        2. Confidence percentage (e.g. "90%")
        3. Strengths (list of strings)
        4. Weaknesses/Gaps (list of strings)
        
        {rag_policy}
        """
        
        try:
            res = call_gemini_json(client, prompt, "You are a director of engineering. You make objective, structured hiring decisions based on screening reports.")
            res["name"] = name
            decisions.append(res)
        except Exception as e:
            print(f"  Failed hiring decision for {name}: {e}")
            decisions.append({
                "name": name,
                "recommendation": "Hold",
                "confidence": "50%",
                "strengths": ["Strong foundational skills"],
                "weaknesses": ["Requires further technical validation"]
            })
            
    return {"hiring_decisions": decisions}

def report_generator_agent(state: RecruitmentState) -> Dict[str, Any]:
    """
    Compiles all candidate screening details and generates the final PDF report.
    Also logs all candidates to local recruiter memory database.
    """
    print("[Report Generator Agent] Compiling final report...")
    
    # Save results to Recruiter Memory (SQLite)
    memory = RecruiterMemory()
    
    # Restructure candidates data for easy lookup
    candidates_data = {}
    
    parsed_map = {c["name"]: c for c in state["parsed_candidates"]}
    skills_map = {s["name"]: s for s in state["skill_scores"]}
    exp_map = {e["name"]: e for e in state["experience_scores"]}
    ats_map = {a["name"]: a for a in state["ats_scores"]}
    questions_map = {q["name"]: q for q in state["interview_questions"]}
    decision_map = {d["name"]: d for d in state["hiring_decisions"]}
    
    for candidate in state["parsed_candidates"]:
        name = candidate["name"]
        
        candidates_data[name] = {
            "parsed_candidates": parsed_map.get(name, {}),
            "skill_scores": skills_map.get(name, {}),
            "experience_scores": exp_map.get(name, {}),
            "ats_scores": ats_map.get(name, {}),
            "interview_questions": questions_map.get(name, {}),
            "hiring_decisions": decision_map.get(name, {})
        }
        
        # Save each to SQLite
        try:
            email = candidate.get("email", "")
            phone = candidate.get("phone", "")
            skills = candidate.get("skills", [])
            experience = candidate.get("experience", 0)
            ats_val = ats_map.get(name, {}).get("ats_score", 0)
            rec_val = decision_map.get(name, {}).get("recommendation", "Reject")
            
            memory.save_candidate(
                name=name,
                email=email,
                phone=phone,
                skills=skills,
                experience=experience,
                ats_score=ats_val,
                recommendation=rec_val,
                status='shortlisted' if rec_val in ['Strong Hire', 'Hire'] else 'rejected',
                recruiter_notes=state.get("final_recruiter_notes", "")
            )
        except Exception as ex:
            print(f"  Failed to save {name} to SQLite memory: {ex}")
            
    # Generate the actual PDF report
    pdf_path = "data/final_hiring_report.pdf"
    
    # Sort rankings by rank
    rankings_sorted = sorted(state["rankings"], key=lambda x: x["rank"])
    
    try:
        generate_hiring_report(
            pdf_path=pdf_path,
            job_title=state.get("job_title", "Generative AI Engineer"),
            rankings=rankings_sorted,
            candidates_data=candidates_data,
            recruiter_notes=state.get("final_recruiter_notes", "")
        )
        print(f"  PDF Report generated successfully at: {pdf_path}")
    except Exception as e:
        print(f"  Failed generating PDF report: {e}")
        import traceback
        traceback.print_exc()
        
    return {"report_path": pdf_path}

# 3. Create the LangGraph Workflows

def create_recruitment_graph():
    """
    Creates and returns the LangGraph workflow structure.
    """
    workflow = StateGraph(RecruitmentState)
    
    # Add Nodes
    workflow.add_node("supervisor", supervisor_agent)
    workflow.add_node("parser", resume_parser_agent)
    workflow.add_node("skill_matcher", skill_matching_agent)
    workflow.add_node("experience_evaluator", experience_agent)
    workflow.add_node("ats_scorer", ats_score_agent)
    workflow.add_node("candidate_ranker", candidate_ranking_agent)
    
    # Sequential Pipeline (Screening phase)
    workflow.add_edge(START, "supervisor")
    workflow.add_edge("supervisor", "parser")
    workflow.add_edge("parser", "skill_matcher")
    workflow.add_edge("skill_matcher", "experience_evaluator")
    workflow.add_edge("experience_evaluator", "ats_scorer")
    workflow.add_edge("ats_scorer", "candidate_ranker")
    workflow.add_edge("candidate_ranker", END)
    
    return workflow.compile()

def create_evaluation_graph():
    """
    Creates and returns the secondary Graph that generates questions, decisions, and reports.
    Runs after Human-in-the-loop validation of rankings.
    """
    workflow = StateGraph(RecruitmentState)
    
    workflow.add_node("interviewer", interview_question_agent)
    workflow.add_node("decider", hiring_decision_agent)
    workflow.add_node("report_generator", report_generator_agent)
    
    workflow.add_edge(START, "interviewer")
    workflow.add_edge("interviewer", "decider")
    workflow.add_edge("decider", "report_generator")
    workflow.add_edge("report_generator", END)
    
    return workflow.compile()
