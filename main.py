import streamlit as st
import fitz  # PyMuPDF
import ollama
import json
import pandas as pd

# --- 1. UI CONFIGURATION & DESIGN SYSTEM ---
st.set_page_config(page_title="AI Resume Screener", page_icon="📄", layout="wide")

# Custom CSS for "Obsidian Slate" Theme
st.markdown("""
    <style>
    /* Main Canvas */
    .stApp {
        background-color: #0F172A;
        color: #F8FAFC;
        font-family: 'Inter', sans-serif;
    }

    /* Input Areas & Cards */
    .stTextArea textarea, .stFileUploader {
        background-color: #1E293B !important;
        color: #F8FAFC !important;
        border: 1px solid #334155 !important;
        border-radius: 12px !important;
    }

    /* Buttons */
    .stButton > button {
        background-color: #6366F1 !important;
        color: white !important;
        border-radius: 12px !important;
        padding: 0.75rem 2rem !important;
        height: 3rem !important;
        border: none !important;
        width: 100%;
        font-weight: 700 !important;
        transition: all 0.3s ease;
    }
    .stButton > button:hover {
        background-color: #4F46E5 !important;
        transform: translateY(-2px);
        box-shadow: 0 8px 24px rgba(99, 102, 241, 0.3);
    }

    /* Metrics & Cards */
    div[data-testid="stMetric"] {
        background-color: #1E293B;
        padding: 20px;
        border-radius: 16px;
        border: 1px solid #334155;
    }
    
    /* Headers */
    h1, h2, h3 {
        letter-spacing: -0.025em;
        font-weight: 700;
    }
    </style>
    """, unsafe_allow_html=True)

# --- 2. BACKEND LOGIC ---
def extract_text_from_pdf(uploaded_file):
    """Extracts text from an uploaded PDF file object."""
    doc = fitz.open(stream=uploaded_file.read(), filetype="pdf")
    text = ""
    for page in doc:
        text += page.get_text()
    return text

def screen_resume(resume_text, job_description):
    """Sends a strict, high-authority prompt to local Llama 3 via Ollama."""
    prompt = f"""
    ROLE: You are an elite Technical Recruiting Expert with 20 years of experience at top-tier firms.
    
    CRITERIA:
    1. Be highly critical. If a core skill is missing, the score must drop significantly.
    2. Distinguish between 'Exposure' (just mentioning a word) and 'Expertise' (using it in a project).
    3. If the candidate is a 'Career Pivot' with no direct experience, the recommendation must be 'Reject' unless they have equivalent projects.

    JOB DESCRIPTION:
    {job_description}

    CANDIDATE RESUME:
    {resume_text}

    OUTPUT IN VALID JSON ONLY:
    {{
        "candidate_name": "string",
        "match_score": 0-100,
        "key_strengths": ["list of 3 specific technical wins"],
        "missing_skills": ["list of critical gaps"],
        "recommendation": "Interview" or "Reject",
        "reasoning": "A blunt, 2-sentence professional assessment."
    }}
    """
    
    try:
        response = ollama.chat(model='llama3', messages=[
            {'role': 'user', 'content': prompt},
        ])
        return response['message']['content']
    except Exception as e:
        return f"Error: {str(e)}"

# --- 3. FRONTEND LAYOUT ---
st.title("📄 AI Resume Screener")
st.markdown("<p style='color: #94A3B8;'>Upload a candidate's resume to compare it against your job requirements using Llama 3.</p>", unsafe_allow_html=True)
st.write("---")

# Split screen for Input
col_left, col_right = st.columns([1, 1], gap="large")

with col_left:
    st.subheader("🎯 Job Description")
    jd_input = st.text_area(
        "Paste the requirements here", 
        height=300, 
        placeholder="e.g. We need a Python Developer with SQL experience..."
    )

with col_right:
    st.subheader("👤 Candidate Resume")
    uploaded_file = st.file_uploader("Upload PDF", type="pdf")
    
    if uploaded_file:
        st.success(f"File '{uploaded_file.name}' ready for analysis.")

# Execution Trigger
if st.button("🚀 Analyze Candidate"):
    if not jd_input or not uploaded_file:
        st.error("Please provide both a Job Description and a Resume PDF.")
    else:
        with st.spinner("Llama 3 is analyzing the profile..."):
            # 1. Extract
            resume_text = extract_text_from_pdf(uploaded_file)
            
            # 2. Analyze
            raw_result = screen_resume(resume_text, jd_input)
            
            try:
                # 3. Clean and Parse JSON
                clean_json = raw_result.replace("```json", "").replace("```", "").strip()
                data = json.loads(clean_json)
                
                st.write("---")
                st.header(f"Screening Result: {data.get('candidate_name', 'Unknown')}")
                
                # Metrics Row
                m1, m2, m3 = st.columns(3)
                m1.metric("Match Score", f"{data.get('match_score')}%")
                
                rec = data.get('recommendation', 'Reject')
                m2.metric("Recommendation", rec)
                
                m3.metric("Status", "Local Inference")

                # Detailed Breakdown
                st.subheader("Analysis Breakdown")
                b1, b2 = st.columns(2)
                
                with b1:
                    st.markdown("#### ✅ Strengths")
                    for s in data.get('key_strengths', []):
                        st.write(f"- {s}")
                
                with b2:
                    st.markdown("#### ❌ Missing Skills")
                    for m in data.get('missing_skills', []):
                        st.write(f"- {m}")

                st.info(f"**Recruiter Reasoning:** {data.get('reasoning')}")

                # --- 4. EXPORT TO CSV ---
                st.write("---")
                report_data = {
                    "Name": [data.get('candidate_name')],
                    "Score": [data.get('match_score')],
                    "Decision": [data.get('recommendation')],
                    "Reasoning": [data.get('reasoning')]
                }
                df = pd.DataFrame(report_data)
                csv = df.to_csv(index=False).encode('utf-8')

                st.download_button(
                    label="📥 Download Screening Report (CSV)",
                    data=csv,
                    file_name=f"Report_{data.get('candidate_name', 'Candidate')}.csv",
                    mime="text/csv",
                )

            except Exception as e:
                st.error("The AI returned an unreadable format. Please try again.")
                st.code(raw_result)