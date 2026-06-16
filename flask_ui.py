from flask import Flask, render_template, request, flash, redirect, url_for
from core2 import extract_text_from_pdf, analyze_resume, evaluate_fit, detect_fraud, check_consistency
import os

app = Flask(__name__)
app.secret_key = 'qwerty'  

@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        job_category = request.form.get('job_category')
        job_description = request.form.get('job_description')
        
        # CHANGED: Get list of files instead of single file
        uploaded_files = request.files.getlist('resume')

        if not uploaded_files or not job_description:
            flash('Please upload resumes and provide a job description.')
            return redirect(request.url)

        results = []

        # Loop through each uploaded file
        for file in uploaded_files:
            if file.filename == '':
                continue
            
            try:
                # 1. Process PDF
                resume_text = extract_text_from_pdf(file)
                
                # 2. Run AI Chains
                analysis = analyze_resume(resume_text)
                fraud = detect_fraud(resume_text)
                consistency = check_consistency(resume_text, analysis.candidate_skills)
                
                evaluation = evaluate_fit(
                    analysis.anonymized_text, 
                    str(analysis.candidate_skills), 
                    job_description, 
                    job_category,
                    fraud.fraud_probability_score,
                    consistency.consistency_score
                )
                
                # Store result with filename
                results.append({
                    "filename": file.filename,
                    "analysis": analysis,
                    "evaluation": evaluation,
                    "fraud": fraud,
                    "consistency": consistency
                })

            except Exception as e:
                # Log error but continue processing other files
                flash(f"Error processing {file.filename}: {str(e)}")
                continue

        # Sort results by match score (Highest first)
        results.sort(key=lambda x: x['evaluation'].match_score, reverse=True)

        return render_template('result.html', results=results)

    return render_template('index.html')

if __name__ == '__main__':
    app.run(debug=True, port=5000)