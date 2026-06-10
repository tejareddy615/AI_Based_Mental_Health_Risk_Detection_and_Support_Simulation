# AI-Based Mental Health Risk Detection and Support Simulation

An NLP application that analyzes free-form text for suicide-risk signals and generates supportive responses in real time. The project combines a TF-IDF + Logistic Regression classifier trained on the Suicide Watch dataset with a Streamlit interface and OpenAI-powered response generation. It demonstrates an end-to-end workflow from data preparation and model benchmarking to interactive deployment, while keeping the system framed as a support simulation rather than a clinical tool.

## Overview
This project explores how machine learning can be used to detect distress patterns in user-written text and trigger timely, empathetic responses inside an interactive web application.

The system is built around a supervised NLP pipeline trained on the Kaggle Suicide Watch dataset. It preprocesses raw text, converts it into TF-IDF features, benchmarks multiple classical ML models, and deploys the best-performing model, Logistic Regression, in a Streamlit app. The deployed workflow scores each submission, tracks recent posting behavior across a rolling 5-post window, and conditionally generates motivational support messages when risk signals are strong or repeated.

## Dataset
- Source: [Kaggle - Suicide Watch Dataset](https://www.kaggle.com/datasets/nikhileswarkomati/suicide-watch)
- Total posts: `232,074`
- Labels in the CSV: `suicide` and `non-suicide`

The dataset is not bundled in this repository. Download it from the Kaggle link above before running the notebook-based training workflow.

## Key Features
- Classifies user text into `suicide` vs `non-suicide` using a saved Logistic Regression model.
- Applies TF-IDF vectorization with up to 30,000 unigram and bigram features.
- Tracks a rolling history of the last 5 submitted posts in Streamlit session state.
- Computes per-post risk probability with `predict_proba`.
- Displays a recent-post analysis table with post text and predicted risk scores.
- Triggers supportive messaging immediately for very high-risk inputs or repeated risky behavior.
- Uses the OpenAI API to generate empathetic, non-diagnostic motivational responses.
- Includes notebook-based experimentation comparing Logistic Regression, Random Forest, and KNN.

## Tech Stack
- Python
- Streamlit
- scikit-learn
- pandas
- joblib
- NLTK
- OpenAI Python SDK
- python-dotenv
- Jupyter Notebook
- Kaggle Suicide Watch dataset

## Architecture / Design
The project follows a simple two-part architecture:

1. Offline model development
   - `Notebooks/Data_Preparation.ipynb` loads the Suicide Watch dataset, inspects class balance, and cleans raw text.
   - Feature extraction is performed with `TfidfVectorizer` using `max_features=30000`, `ngram_range=(1, 2)`, `min_df=2`, `max_df=0.9`, `stop_words='english'`, and `sublinear_tf=True`.
   - Multiple classical ML models are evaluated in separate notebooks, with Logistic Regression chosen as the final model and serialized with `joblib`.

2. Online inference and response generation
   - `Streamlit_api.py` loads the saved classifier and vectorizer, preprocesses user input, and computes a suicide-risk probability.
   - The app stores the last 5 submitted posts in Streamlit session state and summarizes the number of posts above a configurable threshold.
   - When the current post is highly risky, or when risky posts recur in the recent window, `api_handler.py` calls the OpenAI API to generate a supportive response.

This design separates model training from inference, keeping the deployed app lightweight while preserving a notebook-based experimentation workflow.

## Repository Structure
- `Streamlit_api.py`  
  Main Streamlit application for user input, inference, rolling-history analysis, and response display.
- `api_handler.py`  
  OpenAI integration for generating supportive motivational text.
- `logistic_model.pkl`  
  Serialized final Logistic Regression classifier.
- `tfidf_vectorizer.pkl`  
  Serialized TF-IDF vectorizer used during inference.
- `requirements.txt`  
  Python dependencies used across notebooks and the app.
- `Notebooks/Data_Preparation.ipynb`  
  Dataset loading, inspection, and preprocessing workflow.
- `Notebooks/Logistic_Regression_Model.ipynb`  
  Final model training, validation, testing, and artifact export.
- `Notebooks/Random_Forest_Model.ipynb`  
  Random Forest benchmark experiment.
- `Notebooks/KNN_Classifier_Model.ipynb`  
  KNN benchmark experiment.

## How It Works
1. The user enters text in the Streamlit interface.
2. The app normalizes the text by lowercasing, removing URLs, stripping non-letter characters, and compressing whitespace.
3. The cleaned text is transformed with the saved TF-IDF vectorizer.
4. The Logistic Regression model predicts the probability that the input belongs to the `suicide` class.
5. The app appends the post and probability score to a rolling in-memory log of the last 5 submissions.
6. It summarizes how many recent posts are above the configured risk threshold (`0.5` by default).
7. If the current post has probability `>= 0.9`, the app immediately requests a supportive response from OpenAI.
8. If the current post is above the risk threshold and more than one recent post is risky, the app also generates a supportive response.
9. The interface displays the recent post table and, when triggered, the generated support message.

## Setup and Installation
### Prerequisites
- Python 3.x
- `pip`
- An OpenAI API key for supportive response generation

### 1. Clone the repository
```bash
git clone <your-repo-url>
cd mental_health_project
```

### 2. Create and activate a virtual environment
```bash
python -m venv venv
source venv/bin/activate
```

On Windows:
```bash
venv\Scripts\activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

If `requirements.txt` is unavailable in your environment, install the main packages manually:

```bash
pip install streamlit pandas joblib openai scikit-learn nltk python-dotenv
```

### 4. Configure environment variables
Create a `.env` file in the project root:

```env
OPENAI_API_KEY=your_openai_api_key_here
```

### 5. Run the Streamlit app
```bash
streamlit run Streamlit_api.py
```

The app should start locally at:
```text
http://localhost:8501
```

## Usage
### Run the application
```bash
streamlit run Streamlit_api.py
```

### Interact with the model
- Enter a message in the text box.
- Submit the input.
- Review the predicted risk probability and recent-post analysis.
- If the risk logic is triggered, the app will display a supportive response generated through the OpenAI API.

### Reproduce the training workflow
Open the notebooks in this order:
1. `Notebooks/Data_Preparation.ipynb`
2. `Notebooks/Logistic_Regression_Model.ipynb`
3. `Notebooks/Random_Forest_Model.ipynb`
4. `Notebooks/KNN_Classifier_Model.ipynb`

These notebooks document dataset preparation, vectorization, train/validation/test splitting, model comparison, and artifact export. Download the dataset from the Kaggle URL in the Dataset section before rerunning the notebook workflow.

### Testing
No automated test suite is currently included in the repository. Reproducibility is primarily notebook-driven and can be validated by rerunning the training notebooks and launching the Streamlit app.

## Results / Outcomes
The repository includes explicit model evaluation results from the notebooks:

- Dataset size: `232,074` posts
- Class distribution: `116,037 suicide` and `116,037 non-suicide`
- Final model: Logistic Regression with balanced class weights
- Feature space: TF-IDF with `30,000` features using unigrams and bigrams

Recorded Logistic Regression performance:
- Validation accuracy: `0.94`
- Validation F1-score: `0.94` for both classes
- Test accuracy: `0.94`
- Test precision/recall/F1:
  - `non-suicide`: precision `0.93`, recall `0.95`, F1 `0.94`
  - `suicide`: precision `0.95`, recall `0.93`, F1 `0.94`

Benchmark notebook results:
- Random Forest on a 15k-sample subset: `0.89` accuracy
- KNN on a 15k-sample subset: `0.50` accuracy with very poor recall on the `suicide` class

Application behavior:
- The deployed app does not just score a single message; it also inspects the last 5 user posts to identify repeated risky patterns before deciding whether to generate a supportive intervention-style response.

## Challenges / Learnings
- Converting long, noisy social-text posts into useful features required careful cleaning and vocabulary control.
- Model selection mattered: simpler linear models on TF-IDF features outperformed KNN and were more practical than heavier alternatives for this dataset.
- Deployment required bridging two different responsibilities: deterministic risk scoring from a trained classifier and non-diagnostic, empathetic language generation from an LLM.
- The project highlights an important product constraint in mental health tooling: supportive language can be simulated, but the system should not be presented as clinical diagnosis or crisis care.

## Ethical Considerations
This project is a support simulation only. It does not diagnose mental health conditions, replace professional care, or function as a crisis-response system.

The current app keeps recent posts only in Streamlit session state for the active session. No database or long-term storage layer is implemented in this repository.
