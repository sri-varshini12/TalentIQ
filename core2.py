import os
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field
from typing import List
from pypdf import PdfReader
from dotenv import load_dotenv

# Load API Key from .env file for security
load_dotenv()
os.environ["GOOGLE_API_KEY"] = "AIzaSyBVg7RFuZjZJ4J9ZLjKxByQ7UQSP_SxA2w"

# Initialize LLM
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash-lite", temperature=0)

# --- Data Models ---
class ResumeAnalysis(BaseModel):
    anonymized_text: str = Field(description="The resume content with name, email, phone, linkedin, gender, and college/university names completely redacted to prevent hiring bias.")
    candidate_skills: List[str] = Field(description="List of technical and soft skills.")
    resume_quality_score: int = Field(description="0-100 score on formatting and clarity.")
    years_of_experience: float = Field(description="Total years of professional experience.")

class MatchResult(BaseModel):
    match_score: int = Field(description="0-100 score indicating fit.")
    missing_skills: List[str] = Field(description="Skills required in JD but missing.")
    learning_feasibility_score: int = Field(description="0-100 score on learning gap.")
    explanation: str = Field(description="Short reasoning for the score.")

class FraudAnalysis(BaseModel):
    is_timeline_logical: bool = Field(description="True if graduation dates and work experience timelines logically align.")
    fraud_probability_score: int = Field(description="0-100 score indicating likelihood of resume padding or fake timeline. Higher is worse.")
    timeline_explanation: str = Field(description="Explanation of the chronological timeline and any detected anomalies.")

class ConsistencyAnalysis(BaseModel):
    consistency_score: int = Field(description="0-100 score on how well listed skills are supported by project or work experience contexts. Higher is better.")
    unsupported_skills: List[str] = Field(description="Skills that are listed but have zero contextual evidence in the resume.")
    consistency_explanation: str = Field(description="Explanation of skill-to-experience alignment.")

# --- Helper: PDF Extraction ---
def extract_text_from_pdf(pdf_file):
    reader = PdfReader(pdf_file)
    text = ""
    for page in reader.pages:
        text += page.extract_text()
    return text

# --- Chain 1: Analyze Resume ---
def analyze_resume(resume_text):
    parser = PydanticOutputParser(pydantic_object=ResumeAnalysis)
    prompt = PromptTemplate(
        template="""
        You are an expert HR AI focused on Diversity, Equity, and Inclusion (DEI). 
        1. Anonymize the resume completely to remove hiring bias. You MUST REMOVE and obscure: Name, Email, Phone Number, LinkedIn/GitHub URLs, Gender markers, and specific College/University names (keep the degree type, e.g., 'B.S. Computer Science' but remove 'Stanford University').
        2. Analyze quality.
        3. Extract skills and years of experience.

        Resume Text:
        {resume_text}

        {format_instructions}
        """,
        input_variables=["resume_text"],
        partial_variables={"format_instructions": parser.get_format_instructions()}
    )
    chain = prompt | llm | parser
    return chain.invoke({"resume_text": resume_text})

# --- Chain 2: Evaluate Fit (Skeptic's Razor) ---
def evaluate_fit(anonymized_resume, candidate_skills, job_description, job_category, fraud_score, consistency_score):
    rubrics = {
        "Data Science": {"elite_terms": "Python, Pandas, NumPy, Matplotlib/Seaborn, Scikit-learn, basic Machine Learning algorithms, data preprocessing, model evaluation, Jupyter Notebook projects"},
        "Web Development": {"elite_terms": "HTML, CSS, JavaScript, React or Angular basics, REST API, Flask/Django/Node basics, MySQL/MongoDB, responsive design, Git/GitHub projects"},
        "Java Developer": {"elite_terms": "Core Java, OOP concepts, Collections Framework, Exception Handling, JDBC, basic Spring Boot, MySQL, multithreading basics, mini projects"},
        "Product Management": {"elite_terms": "Requirement gathering, user stories, basic market research, wireframing, communication skills, Excel/Google Sheets, basic SQL, case studies or college projects"},
        "HR": {"elite_terms": "Recruitment process knowledge, resume screening, communication skills, MS Excel, HR policies basics, employee engagement activities, documentation"},
        "Sales": {"elite_terms": "Communication skills, lead generation, customer handling, negotiation basics, MS Excel, presentation skills, understanding sales funnel, internships or field work"},
        "General": {"elite_terms": "Problem solving, teamwork, communication skills, GitHub projects, internships, eagerness to learn, basic technical knowledge"}
    }
    selected_rubric = rubrics.get(job_category, rubrics["General"])
   
    parser = PydanticOutputParser(pydantic_object=MatchResult)
    prompt = PromptTemplate(
        template="""
        **ROLE:** Senior Staff Engineer / Bar Raiser.
        **DIRECTIVE:** Apply "Skeptic's Razor". Assume projects are tutorials unless proven otherwise.
        
        **INPUTS:**
        Job Category: {job_category}
        Elite Terms: {elite_terms}
        JD: {job_description}
        Resume: {anonymized_resume}
        Skills: {candidate_skills}
        Fraud Probability Score: {fraud_score}/100 (High = fake timeline)
        Consistency Score: {consistency_score}/100 (Low = unsupported skills)

        **RUBRIC:**
        0-50: Script Kitty (Generic/Fluff, or High Fraud/Low Consistency)
        51-75: Framework Consumer (Competent User)
        76-89: Engineer (Custom Implementations)
        90-100: Systems Builder (Core Internals/Scale)

        **TASK:**
        1. Score strictly. If Fraud > 70 or Consistency < 40, penalize the match score proportionally.
        2. Explain specifically why projects were flagged/downgraded. Mention timeline fraud or unproven skills if they contributed to a low score.
        3. Do NOT penalize candidates who are current students with internships, freelance work, or projects during their degree — this is normal and expected.

        {format_instructions}
        """,
        input_variables=["job_category", "job_description", "candidate_skills", "anonymized_resume", "elite_terms", "fraud_score", "consistency_score"],
        partial_variables={"format_instructions": parser.get_format_instructions()}
    )
    chain = prompt | llm | parser
    return chain.invoke({
        "job_category": job_category,
        "job_description": job_description,
        "candidate_skills": candidate_skills,
        "anonymized_resume": anonymized_resume,
        "elite_terms": selected_rubric["elite_terms"],
        "fraud_score": fraud_score,
        "consistency_score": consistency_score
    })

# --- Chain 3: Fraud Detection (Timeline Consistency) ---
def detect_fraud(resume_text):
    parser = PydanticOutputParser(pydantic_object=FraudAnalysis)
    prompt = PromptTemplate(
        template="""
        You are an expert HR Auditor. Analyze the resume for chronological consistency and fraud markers.

        **CRITICAL GUIDELINES:**
        - Students having internships, freelance work, part-time jobs, or projects DURING their degree is COMPLETELY NORMAL and NOT fraud. Do NOT flag this.
        - Publications, hackathon wins, and achievements during a degree program are EXPECTED for active students.
        - Having work experience that overlaps with education dates is standard for students and early-career professionals.
        - Only flag GENUINELY impossible claims, such as: claiming 5+ years of full-time post-graduation experience when graduation was recent, or claiming senior roles that require experience far beyond what the timeline allows.
        - The fraud_probability_score should be LOW (0-30) for normal student resumes with internships and projects.
        - Reserve HIGH scores (70-100) for clearly fabricated or impossible timelines.

        **STEPS:**
        1. Extract graduation years and work experience dates.
        2. Check if the "years of experience" claimed aligns with the timeline (e.g., graduating 2 years ago but claiming 5 years of post-grad experience is a red flag).
        3. Only flag timelines that are genuinely impossible or clearly fabricated.

        Resume Text:
        {resume_text}

        {format_instructions}
        """,
        input_variables=["resume_text"],
        partial_variables={"format_instructions": parser.get_format_instructions()}
    )
    chain = prompt | llm | parser
    return chain.invoke({"resume_text": resume_text})

# --- Chain 4: Skill Consistency Check ---
def check_consistency(resume_text, candidate_skills):
    parser = PydanticOutputParser(pydantic_object=ConsistencyAnalysis)
    prompt = PromptTemplate(
        template="""
        You are an expert Technical Recruiter. Perform a semantic consistency check on the candidate's skills.
        1. Read the projects and work experience descriptions.
        2. Verify if each claimed skill in the {candidate_skills} list is actually used or mentioned in a contextual setting (e.g., inside a project or job duty).
        3. Flag skills as 'unsupported' if they only appear in a comma-separated "Skills" section but have no real-world proof in the document.

        Candidate Skills: {candidate_skills}
        
        Resume Text:
        {resume_text}

        {format_instructions}
        """,
        input_variables=["resume_text", "candidate_skills"],
        partial_variables={"format_instructions": parser.get_format_instructions()}
    )
    chain = prompt | llm | parser
    return chain.invoke({"resume_text": resume_text, "candidate_skills": str(candidate_skills)})