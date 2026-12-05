import json
import os
import gradio as gr
from pypdf import PdfReader
from google import genai
from google.genai import types

MODEL_ID = "gemini-3.5-flash-lite"

COURSES = [
    {"topic": "python", "course": "Python for Everybody (Coursera)", "url": "https://www.coursera.org/specializations/python"},
    {"topic": "sql", "course": "SQL for Data Science (Coursera)", "url": "https://www.coursera.org/learn/sql-for-data-science"},
    {"topic": "docker", "course": "Docker Getting Started Guide", "url": "https://docs.docker.com/get-started/"},
    {"topic": "kubernetes", "course": "Kubernetes Basics (Official)", "url": "https://kubernetes.io/docs/tutorials/kubernetes-basics/"},
    {"topic": "git", "course": "Git & GitHub Version Control", "url": "https://git-scm.com/doc"},
    {"topic": "react", "course": "React Official Quick Start", "url": "https://react.dev/learn"},
    {"topic": "javascript", "course": "MDN JavaScript Guide", "url": "https://developer.mozilla.org/en-US/docs/Web/JavaScript/Guide"},
    {"topic": "html", "course": "MDN HTML Basics", "url": "https://developer.mozilla.org/en-US/docs/Learn/HTML"},
    {"topic": "css", "course": "MDN CSS First Steps", "url": "https://developer.mozilla.org/en-US/docs/Learn/CSS"},
    {"topic": "machine learning", "course": "Google Machine Learning Crash Course", "url": "https://developers.google.com/machine-learning/crash-course"},
    {"topic": "deep learning", "course": "Deep Learning Specialization (Coursera)", "url": "https://www.coursera.org/specializations/deep-learning"},
    {"topic": "aws", "course": "AWS Cloud Practitioner Essentials", "url": "https://explore.skillbuilder.aws/learn/course/external/view/elearning/134/aws-cloud-practitioner-essentials"},
    {"topic": "linux", "course": "Linux Command Line Basics", "url": "https://ubuntu.com/tutorials/command-line-for-beginners"},
    {"topic": "fastapi", "course": "FastAPI Official Tutorial", "url": "https://fastapi.tiangolo.com/tutorial/"},
    {"topic": "data analysis", "course": "Google Data Analytics Certificate", "url": "https://www.coursera.org/professional-certificates/google-data-analytics"},
]


def find_course(missing_skill):
    skill_clean = missing_skill.lower().strip()
    for item in COURSES:
        if item["topic"] in skill_clean or skill_clean in item["topic"]:
            return {"course": item["course"], "url": item["url"]}
    return None


def extract_resume_text(file_path):
    if not file_path:
        return ""
    if file_path.lower().endswith(".pdf"):
        reader = PdfReader(file_path)
        return "\n".join((page.extract_text() or "") for page in reader.pages).strip()
    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read().strip()


def verify_matched_skills(resume_text, candidate_matched):
    resume_lower = resume_text.lower()
    verified = []
    for skill in candidate_matched:
        s = skill.strip()
        if s and s.lower() in resume_lower and s.lower() not in {v.lower() for v in verified}:
            verified.append(s)
    return verified


def analyze_uploaded_resume(api_key_input, resume_file, jd_text):
    key = (api_key_input or os.environ.get("GEMINI_API_KEY") or "").strip()
    if not key:
        return "Please enter your Gemini API key.", "{}"
    if resume_file is None:
        return "Please upload a resume (.pdf or .txt).", "{}"
    if not jd_text or not jd_text.strip():
        return "Please paste a Job Description.", "{}"

    resume_text = extract_resume_text(resume_file)
    if not resume_text:
        return "Could not read text from the resume file.", "{}"

    prompt = (
        "Compare the RESUME and JOB DESCRIPTION below.\n"
        "Return ONLY valid JSON: {\"matched_skills\": [\"skill1\"], \"missing_skills\": [\"skill2\"]}\n"
        "Rules: Only include skills clearly in RESUME under matched_skills. Put missing JD skills under missing_skills.\n\n"
        "RESUME:\n" + resume_text + "\n\nJOB DESCRIPTION:\n" + jd_text
    )

    try:
        client = genai.Client(api_key=key)
        response = client.models.generate_content(
            model=MODEL_ID,
            contents=prompt,
            config=types.GenerateContentConfig(response_mime_type="application/json", temperature=0.0),
        )
        data = json.loads(response.text)
    except Exception as e:
        return "Error: " + str(e), "{}"

    safe_matched = verify_matched_skills(resume_text, data.get("matched_skills", []))
    matched_set = {s.lower() for s in safe_matched}
    missing_skills = [
        s.strip() for s in data.get("missing_skills", [])
        if s.strip() and s.strip().lower() not in matched_set
    ]

    recommended_courses = []
    for skill in missing_skills:
        course_info = find_course(skill)
        recommended_courses.append({
            "missing_skill": skill,
            "course": course_info["course"] if course_info else "No matching course in catalog",
            "url": course_info["url"] if course_info else "",
        })

    final_json = {
        "matched_skills": safe_matched,
        "missing_skills": missing_skills,
        "recommended_courses": recommended_courses,
    }

    summary = "### Matched Skills\n"
    summary += ("\n".join("- " + s for s in safe_matched) if safe_matched else "- None") + "\n\n"
    summary += "### Missing Skills & Courses\n"
    if recommended_courses:
        for item in recommended_courses:
            if item["url"]:
                summary += "- **" + item["missing_skill"] + "** -> [" + item["course"] + "](" + item["url"] + ")\n"
            else:
                summary += "- **" + item["missing_skill"] + "** -> " + item["course"] + "\n"
    else:
        summary += "- None\n"

    return summary, json.dumps(final_json, indent=2)


demo = gr.Interface(
    fn=analyze_uploaded_resume,
    inputs=[
        gr.Textbox(label="Gemini API Key", type="password"),
        gr.File(label="Upload Resume (.pdf or .txt)", file_types=[".pdf", ".txt"], type="filepath"),
        gr.Textbox(label="Paste Job Description (JD)", lines=8),
    ],
    outputs=[
        gr.Markdown(label="Summary"),
        gr.Code(label="JSON Output", language="json"),
    ],
    title="Resume & JD Skill Gap Analyzer",
)

demo.launch(server_name="127.0.0.1", server_port=7860, share=False)