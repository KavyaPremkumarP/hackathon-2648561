# SmartAssist AI - Lightweight Hackathon Version

This version avoids heavy ML dependencies so it runs quickly during the hackathon.

## Run
pip install -r requirements.txt
set GROQ_API_KEY=your_api_key_here
python -m streamlit run app.py --server.fileWatcherType none

## Demo Questions
1. Explain Artificial Intelligence in simple words.
2. What are the latest AI trends today?
3. Upload sample_hr_policy.txt and ask: According to the uploaded document, how many casual leaves are allowed?
4. Follow-up: Who approves it?
