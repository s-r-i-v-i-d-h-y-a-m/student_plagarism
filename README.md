 ## 1. Install dependencies
  pip install -r requirements.txt

  ## 2. Set your Groq API key (get one free at console.groq.com/keys)
  ###    Windows:
  set GROQ_API_KEY=gsk_your_key_here
  ###    Mac/Linux:
  export GROQ_API_KEY=gsk_your_key_here

  Run the pipeline
  ## Windows
  set GROQ_API_KEY=gsk_your_key_here && python test_pipeline.py ./student_pdfs --output-dir ./pipeline_out --lab-manual
  ./lab_manual.pdf

  ## Mac/Linux
  GROQ_API_KEY=gsk_your_key_here python3 test_pipeline.py ./student_pdfs --output-dir ./pipeline_out --lab-manual
  ./lab_manual.pdf

  ## Output
  - pipeline_out/lab/rubric.json — auto-generated 10-mark rubric
  - pipeline_out/<student>/ — segmented JSON per student
  - pipeline_out/review.html — open in browser to review extraction
