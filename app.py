import os
import streamlit as st
import pandas as pd
from dotenv import load_dotenv

# Load env variables if any
load_dotenv()

# Set Streamlit Page Config
st.set_page_config(
    page_title="AI Recruitment & Resume Screening System",
    page_icon="💼",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Premium Styling
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700;800&display=swap');
    
    /* Global Styles */
    html, body, [class*="css"] {
        font-family: 'Outfit', sans-serif;
    }
    
    /* Background and containers */
    .stApp {
        background: radial-gradient(circle at 10% 20%, rgba(15, 23, 42, 1) 0%, rgba(9, 15, 29, 1) 90%);
        color: #F8FAFC;
    }
    
    /* Custom Card Design */
    .premium-card {
        background: rgba(30, 41, 59, 0.45);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 16px;
        padding: 24px;
        backdrop-filter: blur(12px);
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.3);
        margin-bottom: 20px;
        transition: transform 0.2s ease, border-color 0.2s ease;
    }
    
    .premium-card:hover {
        transform: translateY(-2px);
        border-color: rgba(99, 102, 241, 0.4);
    }
    
    /* Metrics block styling */
    .metric-value {
        font-size: 32px;
        font-weight: 800;
        background: linear-gradient(135deg, #818CF8 0%, #38BDF8 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    
    .metric-label {
        font-size: 13px;
        text-transform: uppercase;
        letter-spacing: 1px;
        color: #94A3B8;
        margin-bottom: 4px;
    }
    
    /* Badge styling */
    .custom-badge {
        padding: 4px 10px;
        border-radius: 8px;
        font-size: 11px;
        font-weight: 600;
        display: inline-block;
        margin-right: 6px;
        margin-bottom: 6px;
    }
    .badge-success { background-color: rgba(13, 148, 136, 0.2); color: #2DD4BF; border: 1px solid rgba(13, 148, 136, 0.4); }
    .badge-danger { background-color: rgba(225, 29, 72, 0.2); color: #FDA4AF; border: 1px solid rgba(225, 29, 72, 0.4); }
    .badge-warning { background-color: rgba(217, 119, 6, 0.2); color: #FCD34D; border: 1px solid rgba(217, 119, 6, 0.4); }
    .badge-info { background-color: rgba(99, 102, 241, 0.2); color: #A5B4FC; border: 1px solid rgba(99, 102, 241, 0.4); }
    
    /* Custom Sidebar Header */
    .sidebar-header {
        font-size: 20px;
        font-weight: 700;
        background: linear-gradient(135deg, #6366F1 0%, #0D9488 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 20px;
    }
    
    /* Styled HR */
    .gradient-hr {
        height: 1px;
        background: linear-gradient(90deg, rgba(99, 102, 241, 0.1) 0%, rgba(99, 102, 241, 0.6) 50%, rgba(99, 102, 241, 0.1) 100%);
        border: none;
        margin: 24px 0;
    }
</style>
""", unsafe_allow_html=True)

# Main Title & Header Banner
st.markdown("""
<div style="display: flex; align-items: center; justify-content: space-between; margin-bottom: 20px; padding-bottom: 10px;">
    <div>
        <h1 style="margin: 0; font-size: 38px; font-weight: 800; background: linear-gradient(135deg, #F8FAFC 0%, #94A3B8 100%); -webkit-background-clip: text; -webkit-text-fill-color: transparent;">
            Multi-Agent AI Recruiting System
        </h1>
        <p style="margin: 5px 0 0 0; color: #94A3B8; font-size: 15px;">
            Orchestrated Resume Screening, ATS Scoring & Interview Prep using LangGraph
        </p>
    </div>
</div>
""", unsafe_allow_html=True)

# Check RAG indexation flag
from vector_store import VectorStore, index_rag_directory
from memory import RecruiterMemory
from agents import create_recruitment_graph, create_evaluation_graph

# Setup Database & Vector Store instances
memory_db = RecruiterMemory()
vector_store = VectorStore()

# Sidebar Panel
st.sidebar.markdown('<div class="sidebar-header">⚙️ System Configuration</div>', unsafe_allow_html=True)

# 1. API Configuration
gemini_key = st.sidebar.text_input(
    "Gemini API Key",
    type="password",
    value=os.environ.get("GEMINI_API_KEY", ""),
    help="Enter your Google Gemini API Key. Can also be set as GEMINI_API_KEY environment variable."
)

if gemini_key:
    os.environ["GEMINI_API_KEY"] = gemini_key

st.sidebar.markdown('<hr style="border-color: rgba(255,255,255,0.08); margin: 15px 0;" />', unsafe_allow_html=True)

# 2. Recruitment Parameters
job_title = st.sidebar.text_input("Target Job Title", value="Generative AI Engineer")
job_desc = st.sidebar.text_area(
    "Job Description",
    value="""We are looking for a Generative AI Engineer to build intelligent agent workflows, design production RAG pipelines, and integrate state-of-the-art LLMs. The ideal candidate will have expertise in Python, LangGraph, and LangChain, alongside experience writing FastAPI backends, containerizing with Docker, and deploying to AWS vector databases. You will own feature development and work in a remote-first collaborative setup.""",
    height=120
)

req_skills_input = st.sidebar.text_input("Required Skills (Comma separated)", value="Python, LangGraph, LangChain, RAG")
pref_skills_input = st.sidebar.text_input("Preferred Skills (Comma separated)", value="FastAPI, Docker, AWS, Vector Databases")

required_skills = [s.strip() for s in req_skills_input.split(",") if s.strip()]
preferred_skills = [s.strip() for s in pref_skills_input.split(",") if s.strip()]

min_exp = st.sidebar.slider("Minimum Experience (Years)", min_value=0, max_value=15, value=2)
ats_thresh = st.sidebar.slider("ATS Score Threshold (%)", min_value=0, max_value=100, value=80)

st.sidebar.markdown('<hr style="border-color: rgba(255,255,255,0.08); margin: 15px 0;" />', unsafe_allow_html=True)

# 3. Resume Uploader
uploaded_files = st.sidebar.file_uploader(
    "Upload Candidate Resumes (PDF)",
    type=["pdf"],
    accept_multiple_files=True,
    help="Upload up to 10 resume PDFs for screening."
)

# Button to trigger analysis
analyze_clicked = st.sidebar.button(
    "🚀 Run Recruiting Agents",
    use_container_width=True,
    help="Triggers the Supervisor, Parsing, Skill Matching, Experience Evaluation, and ATS Scoring agents."
)

# Initialize Session State
if "screening_results" not in st.session_state:
    st.session_state.screening_results = None
if "rankings_override" not in st.session_state:
    st.session_state.rankings_override = None
if "recruiter_notes" not in st.session_state:
    st.session_state.recruiter_notes = ""
if "final_results" not in st.session_state:
    st.session_state.final_results = None
if "rag_indexed" not in st.session_state:
    st.session_state.rag_indexed = False

# Auto-seed and index RAG documents on load if key is present
if not st.session_state.rag_indexed and (os.environ.get("GEMINI_API_KEY") or gemini_key):
    with st.spinner("Seeding & indexing company guidelines in RAG Vector Store..."):
        try:
            index_rag_directory(vector_store, "data/rag_docs", api_key=os.environ.get("GEMINI_API_KEY"))
            st.session_state.rag_indexed = True
            st.toast("RAG Knowledge Base indexed successfully!", icon="✅")
        except Exception as e:
            st.error(f"Failed to seed RAG: {e}")

# Layout Tabs
tabs = st.tabs(["📋 Screening Dashboard", "🔍 RAG Search", "📊 Recruiter Memory & Logs"])

# Tab 1: Screening Dashboard
with tabs[0]:
    if not (os.environ.get("GEMINI_API_KEY") or gemini_key):
        st.warning("⚠️ Please enter a Gemini API Key in the sidebar configuration to begin.")
        
        # Display elegant explanation card
        st.markdown(f"""
        <div class="premium-card">
            <h3 style="color: #6366F1; margin-top: 0;">System Overview</h3>
            <p>Welcome to the <b>Multi-Agent AI Recruitment & Resume Screening System</b>. The system deploys independent AI agents orchestrated through LangGraph to review, score, rank, and prepare candidates for hiring interviews.</p>
            <p>Here is how the pipeline operates:</p>
            <ol>
                <li><b>Supervisor Agent</b> coordinates the pipeline variables.</li>
                <li><b>Resume Parser</b> reads resume PDFs, extracting structure, experience, and contact.</li>
                <li><b>Skill Matching Agent</b> compares candidates against required and preferred criteria.</li>
                <li><b>Experience Agent</b> scores seniority level and relevant projects.</li>
                <li><b>ATS Score Agent</b> calculates standard ATS keyword compatibility out of 100%.</li>
                <li><b>Candidate Ranking Agent</b> ranks all resumes using a standard formula.</li>
                <li><b>Human-in-the-Loop</b> pauses the pipeline to allow you to review and customize candidate sorting.</li>
                <li><b>Interview Question Agent</b> generates custom targeted technical/behavioral questions.</li>
                <li><b>Hiring Decision Agent</b> gives final hire/reject recommendations.</li>
                <li><b>Report Generator Agent</b> compiles a highly stylized downloadable PDF summary.</li>
            </ol>
        </div>
        """, unsafe_allow_html=True)
        
    else:
        # Check if analyze is clicked
        if analyze_clicked:
            if not uploaded_files:
                st.error("Please upload at least one resume PDF in the sidebar.")
            else:
                # Save uploaded files locally
                os.makedirs("data/resumes", exist_ok=True)
                resume_paths = []
                for f in uploaded_files:
                    path = os.path.join("data/resumes", f.name)
                    with open(path, "wb") as pf:
                        pf.write(f.getbuffer())
                    resume_paths.append(path)
                
                with st.spinner("Processing resumes. Running parsing & screening agents..."):
                    # Setup initial state
                    initial_state = {
                        "job_title": job_title,
                        "job_description": job_desc,
                        "required_skills": required_skills,
                        "preferred_skills": preferred_skills,
                        "min_experience": min_exp,
                        "ats_threshold": float(ats_thresh),
                        "uploaded_resumes": resume_paths,
                        "parsed_candidates": [],
                        "skill_scores": [],
                        "experience_scores": [],
                        "ats_scores": [],
                        "rankings": [],
                        "interview_questions": [],
                        "hiring_decisions": [],
                        "report_path": "",
                        "human_approved": False,
                        "final_recruiter_notes": "",
                        "api_key": os.environ.get("GEMINI_API_KEY")
                    }
                    
                    # Run Graph Part 1 (Supervisor -> Parser -> Skill Matcher -> Experience -> ATS -> Ranking)
                    try:
                        graph_1 = create_recruitment_graph()
                        results_state = graph_1.invoke(initial_state)
                        
                        # Save screening results to session state
                        st.session_state.screening_results = results_state
                        st.session_state.rankings_override = [r.copy() for r in results_state["rankings"]]
                        st.session_state.final_results = None
                        st.success("Screening phase complete! Review and approve candidates below.")
                    except Exception as e:
                        st.error(f"Recruitment pipeline execution failed: {e}")
                        import traceback
                        st.text(traceback.format_exc())

        # Render Phase 1: Screening Results & Human-in-the-Loop review
        if st.session_state.screening_results:
            state = st.session_state.screening_results
            
            # Metrics Row
            total_cand = len(state["parsed_candidates"])
            ats_vals = [a["ats_score"] for a in state["ats_scores"]]
            shortlisted = sum(1 for score in ats_vals if score > ats_thresh)
            rejected = total_cand - shortlisted
            
            col1, col2, col3 = st.columns(3)
            with col1:
                st.markdown(f"""
                <div class="premium-card" style="text-align: center;">
                    <div class="metric-label">Total Applicants</div>
                    <div class="metric-value">{total_cand}</div>
                </div>
                """, unsafe_allow_html=True)
            with col2:
                st.markdown(f"""
                <div class="premium-card" style="text-align: center; border-color: rgba(45, 212, 191, 0.4);">
                    <div class="metric-label">Passes ATS Threshold</div>
                    <div class="metric-value" style="background: linear-gradient(135deg, #2DD4BF 0%, #14B8A6 100%); -webkit-background-clip: text; -webkit-text-fill-color: transparent;">{shortlisted}</div>
                </div>
                """, unsafe_allow_html=True)
            with col3:
                st.markdown(f"""
                <div class="premium-card" style="text-align: center; border-color: rgba(244, 63, 94, 0.4);">
                    <div class="metric-label">Auto-Rejected (≤{ats_thresh}%)</div>
                    <div class="metric-value" style="background: linear-gradient(135deg, #F43F5E 0%, #E11D48 100%); -webkit-background-clip: text; -webkit-text-fill-color: transparent;">{rejected}</div>
                </div>
                """, unsafe_allow_html=True)
            
            # Human in the loop Ranking Editor
            st.markdown('<div class="gradient-hr"></div>', unsafe_allow_html=True)
            st.subheader("✍️ Recruiter Human-in-the-Loop Review")
            st.info("The table below shows the AI candidate rankings. You can override and modify ranks/scores, add custom recruiter notes, and proceed to generate the interview questions.")
            
            # Create a dataframe from rankings
            rankings_df = pd.DataFrame(st.session_state.rankings_override)
            
            # Pull ATS and Experience details to enrich the editor table
            ats_map = {a["name"]: a["ats_score"] for a in state["ats_scores"]}
            exp_map = {e["name"]: e["experience_score"] for e in state["experience_scores"]}
            
            rankings_df["ATS Score (%)"] = rankings_df["name"].map(ats_map)
            rankings_df["Experience Score (%)"] = rankings_df["name"].map(exp_map)
            
            # Reorder columns
            rankings_df = rankings_df[["rank", "name", "ATS Score (%)", "Experience Score (%)", "score"]]
            rankings_df.rename(columns={"score": "AI Composite Score (%)", "rank": "Rank"}, inplace=True)
            
            # Interactive data editor
            edited_df = st.data_editor(
                rankings_df,
                num_rows="fixed",
                use_container_width=True,
                column_config={
                    "Rank": st.column_config.NumberColumn("Rank", min_value=1, step=1),
                    "name": st.column_config.TextColumn("Candidate Name", disabled=True),
                    "ATS Score (%)": st.column_config.NumberColumn("ATS Score", disabled=True),
                    "Experience Score (%)": st.column_config.NumberColumn("Experience Score", disabled=True),
                    "AI Composite Score (%)": st.column_config.NumberColumn("Composite Score (%)")
                }
            )
            
            # Text area for overall recruiter notes
            recruiter_notes = st.text_area(
                "Strategic Recruiter Notes (Included in the final PDF Report)",
                value=st.session_state.recruiter_notes,
                placeholder="Enter executive summaries, comments on candidate fit, or hiring approvals...",
                height=90
            )
            st.session_state.recruiter_notes = recruiter_notes
            
            col_b1, col_b2 = st.columns([1, 4])
            with col_b1:
                generate_clicked = st.button("✅ Approve & Process", type="primary", use_container_width=True)
            
            if generate_clicked:
                # Update ranking override list from the edited dataframe
                new_rankings = []
                for _, row in edited_df.iterrows():
                    new_rankings.append({
                        "name": row["name"],
                        "score": float(row["AI Composite Score (%)"]),
                        "rank": int(row["Rank"])
                    })
                st.session_state.rankings_override = new_rankings
                
                # Setup final state variables
                state["rankings"] = new_rankings
                state["final_recruiter_notes"] = recruiter_notes
                state["human_approved"] = True
                
                # Log modification to SQLite
                memory_db.log_recruiter_action(
                    action_type="approve_rankings",
                    details={"rankings": new_rankings, "notes": recruiter_notes}
                )
                
                with st.spinner("Generating Interview Questions, Decisions & Report PDF..."):
                    try:
                        graph_2 = create_evaluation_graph()
                        final_state = graph_2.invoke(state)
                        st.session_state.final_results = final_state
                        st.toast("Recruiting pipeline finalized! Reports generated.", icon="🎉")
                    except Exception as e:
                        st.error(f"Hiring finalization failed: {e}")
                        import traceback
                        st.text(traceback.format_exc())
                        
            # Render Phase 2: Final reports and interview questions
            if st.session_state.final_results:
                final_state = st.session_state.final_results
                
                st.markdown('<div class="gradient-hr"></div>', unsafe_allow_html=True)
                st.subheader("📋 Final Candidate Scorecards & Recommendations")
                
                # Download Report Button
                pdf_file_path = final_state["report_path"]
                if os.path.exists(pdf_file_path):
                    with open(pdf_file_path, "rb") as f:
                        st.download_button(
                            label="📥 Download PDF Hiring Report",
                            data=f,
                            file_name=f"Hiring_Report_{job_title.replace(' ', '_')}.pdf",
                            mime="application/pdf",
                            use_container_width=True
                        )
                
                # Drill-down expander per candidate
                for idx, r in enumerate(final_state["rankings"]):
                    name = r["name"]
                    score = r["score"]
                    rank_num = r["rank"]
                    
                    # Candidate detailed data
                    parsed = next((p for p in final_state["parsed_candidates"] if p["name"] == name), {})
                    skills = next((s for s in final_state["skill_scores"] if s["name"] == name), {})
                    exp = next((e for e in final_state["experience_scores"] if e["name"] == name), {})
                    ats = next((a for a in final_state["ats_scores"] if a["name"] == name), {})
                    q_res = next((q for q in final_state["interview_questions"] if q["name"] == name), {})
                    dec = next((d for d in final_state["hiring_decisions"] if d["name"] == name), {})
                    
                    rec_tag = dec.get("recommendation", "Reject")
                    
                    if rec_tag == "Strong Hire":
                        badge_style = "badge-success"
                    elif rec_tag in ["Hire", "Hold"]:
                        badge_style = "badge-warning"
                    else:
                        badge_style = "badge-danger"
                        
                    with st.expander(f"**Rank #{rank_num} | {name}** — Composite Score: **{score}%** | Recommendation: **{rec_tag}**"):
                        c_col1, c_col2 = st.columns([1, 1])
                        
                        with c_col1:
                            st.markdown(f"""
                            <div class="premium-card">
                                <h4 style="color: #6366F1; margin-top:0;">Screening Performance</h4>
                                <table style="width: 100%; border-collapse: collapse;">
                                    <tr><td style="padding: 6px 0;"><b>ATS Score:</b></td><td style="text-align: right;">{ats.get('ats_score', 0)}%</td></tr>
                                    <tr><td style="padding: 6px 0;"><b>Experience Score:</b></td><td style="text-align: right;">{exp.get('experience_score', 0)}%</td></tr>
                                    <tr><td style="padding: 6px 0;"><b>Projects Rating:</b></td><td style="text-align: right;">{exp.get('projects_score', 0)}%</td></tr>
                                    <tr><td style="padding: 6px 0;"><b>Skill Match Score:</b></td><td style="text-align: right;">{skills.get('score', 0)}%</td></tr>
                                </table>
                            </div>
                            """, unsafe_allow_html=True)
                            
                            st.markdown("##### Candidate Details")
                            st.write(f"**Email:** {parsed.get('email', 'N/A')} | **Phone:** {parsed.get('phone', 'N/A')}")
                            st.write(f"**Education:** {parsed.get('education', 'N/A')}")
                            
                            st.markdown("##### Key Strengths")
                            for s_item in dec.get("strengths", []):
                                st.write(f"✔️ {s_item}")
                                
                            st.markdown("##### Areas for Improvement")
                            for w_item in dec.get("weaknesses", []):
                                st.write(f"⚠️ {w_item}")
                                
                        with c_col2:
                            st.markdown("##### Skills Breakdown")
                            st.markdown("**Matched Skills:**")
                            for ms in skills.get("matched_skills", []):
                                st.markdown(f'<span class="custom-badge badge-success">{ms}</span>', unsafe_allow_html=True)
                            if not skills.get("matched_skills"):
                                st.write("None")
                                
                            st.markdown("**Missing Required/Preferred Skills:**")
                            for ms in skills.get("missing_skills", []):
                                st.markdown(f'<span class="custom-badge badge-danger">{ms}</span>', unsafe_allow_html=True)
                            if not skills.get("missing_skills"):
                                st.write("None")
                                
                            st.markdown("**Extra Skills:**")
                            for es in skills.get("extra_skills", []):
                                st.markdown(f'<span class="custom-badge badge-info">{es}</span>', unsafe_allow_html=True)
                            if not skills.get("extra_skills"):
                                st.write("None")
                                
                        st.markdown('<hr style="border-color: rgba(255,255,255,0.08); margin: 10px 0;" />', unsafe_allow_html=True)
                        st.markdown("##### 🎙️ Custom Targeted Interview Questions")
                        
                        questions_list = q_res.get("questions", [])
                        if not questions_list:
                            st.info("Candidate was screened out below the ATS threshold. No custom questions generated.")
                        else:
                            for q_idx, q in enumerate(questions_list):
                                cat = q.get("category", "General")
                                q_text = q.get("question", "")
                                
                                # Category badge
                                if cat == "Technical":
                                    cat_badge = "badge-info"
                                elif cat == "Coding":
                                    cat_badge = "badge-success"
                                else:
                                    cat_badge = "badge-warning"
                                    
                                st.markdown(f"""
                                <div style="display: flex; align-items: start; margin-bottom: 8px;">
                                    <span class="custom-badge {cat_badge}" style="margin-top: 3px; min-width: 80px; text-align: center;">{cat}</span>
                                    <div style="margin-left: 10px;">{q_text}</div>
                                </div>
                                """, unsafe_allow_html=True)

# Tab 2: RAG Search
with tabs[1]:
    st.subheader("🔍 Query RAG Knowledge Base")
    st.markdown("Search across company policies, handbook guidelines, and technical standards stored in the Vector database.")
    
    rag_query = st.text_input("Enter your query (e.g. 'What is the coding standard for FastAPI?' or 'What is our remote work policy?')")
    search_button = st.button("Search Knowledge Base")
    
    if search_button:
        if not (os.environ.get("GEMINI_API_KEY") or gemini_key):
            st.error("Please provide a Gemini API Key in the sidebar to search.")
        elif not rag_query:
            st.warning("Please enter a query.")
        else:
            with st.spinner("Searching vector store..."):
                try:
                    matches = vector_store.search(rag_query, k=3, api_key=os.environ.get("GEMINI_API_KEY"))
                    if not matches:
                        st.info("No matching sections found.")
                    else:
                        for idx, match in enumerate(matches):
                            st.markdown(f"""
                            <div class="premium-card">
                                <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px;">
                                    <span class="custom-badge badge-info" style="font-size: 12px;">Rank #{idx+1} Match</span>
                                    <span style="color: #64748B; font-size: 12px;"><b>Source:</b> {match['source']} | <b>Similarity:</b> {round(match['score']*100, 1)}%</span>
                                </div>
                                <p style="margin: 0; line-height: 1.6; color: #E2E8F0;">{match['text']}</p>
                            </div>
                            """, unsafe_allow_html=True)
                except Exception as e:
                    st.error(f"Search failed: {e}")

# Tab 3: Recruiter Memory & Logs
with tabs[2]:
    st.subheader("📊 Historical Recruitment Analytics")
    
    # Candidate history
    hist = memory_db.get_candidate_history()
    if not hist:
        st.info("No candidate screening history found in local SQLite database memory yet.")
    else:
        st.markdown("##### Candidate History Logs")
        hist_df = pd.DataFrame(hist)
        hist_df = hist_df[["name", "email", "experience", "ats_score", "recommendation", "status", "created_at"]]
        hist_df.rename(columns={
            "name": "Name", "email": "Email", "experience": "Years Exp", 
            "ats_score": "ATS Score (%)", "recommendation": "Recommendation", 
            "status": "Hiring Status", "created_at": "Screened On"
        }, inplace=True)
        st.dataframe(hist_df, use_container_width=True)
        
        # Aggregate statistics
        st.markdown('<div class="gradient-hr"></div>', unsafe_allow_html=True)
        col_m1, col_m2 = st.columns(2)
        
        with col_m1:
            st.markdown("##### Frequently Hired Skills")
            hired_skills = memory_db.get_hired_skills()
            if hired_skills:
                for skill in hired_skills:
                    st.markdown(f'<span class="custom-badge badge-success" style="font-size: 13px;">{skill}</span>', unsafe_allow_html=True)
            else:
                st.write("Not enough hired/shortlisted candidate data to calculate frequent skills.")
                
        with col_m2:
            st.markdown("##### Frequently Generated Interview Questions")
            freq_qs = memory_db.get_frequent_questions(limit=5)
            if freq_qs:
                for q in freq_qs:
                    st.markdown(f"• **{q['question']}** (Category: *{q['category']}*, Times Generated: {q['times_generated']})")
            else:
                st.write("No questions logged in memory yet.")
                
        # Recruiter audit log
        st.markdown('<div class="gradient-hr"></div>', unsafe_allow_html=True)
        st.markdown("##### Recruiter Activity Logs (Audit Trail)")
        logs = memory_db.get_recruiter_logs()
        for log in logs:
            st.markdown(f"🕒 **{log['created_at']}** — **Action:** `{log['action_type']}` | Details: `{log['details']}`")
