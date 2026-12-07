# Tata Play Subscriber Retention & Support Copilot

## Overview

This project analyses Tata Play subscriber data to understand customer behaviour, predict subscriber churn, identify customer segments, and support retention and customer support teams.

The project uses Python, Pandas, NumPy, SQLite, SQL, machine learning, Large Language Models (LLMs), and Retrieval-Augmented Generation (RAG).

The main objectives are:

- Clean and analyse subscriber and recharge data.
- Predict which subscribers are likely to churn.
- Group subscribers based on their behaviour.
- Predict the next recharge amount and estimate revenue at risk.
- Classify customer support tickets.
- Extract structured information from support tickets.
- Retrieve relevant information from company policy documents.
- Generate retention recommendations for high-risk subscribers.

The project uses the supplied mock LLM service for reproducible testing.

### Technologies Used

- Python 3.12
- Pandas and NumPy
- SQLite and SQL
- Scikit-learn
- ChromaDB
- Sentence Transformers
- LangChain
- Pydantic
- Requests
- Joblib

## Reproduce

### Requirements

- Python 3.12
- pip
- Git

### 1. Clone the repository

```bash
git clone https://github.com/narendrakumar35785-prog/project.git
cd project
```

### 2. Create and activate a virtual environment

For Windows PowerShell:

```powershell
py -3.12 -m venv .venv312
.venv312\Scripts\Activate.ps1
```

### 3. Install dependencies

```powershell
pip install -r requirements.txt
```

### 4. Generate the project data

```powershell
python generate_data.py
```

### 5. Run the project scripts

Run the scripts in the following order.

**Part A – Data Cleaning and SQL**

```powershell
python src/audit_data.py
python src/clean_subscribers.py
python src/audit_recharges.py
python src/clean_recharges.py
python src/create_database.py
python src/run_sql.py
```

**Part B – Churn Prediction**

```powershell
python src/build_features.py
python src/train_churn_model.py
python src/verify_model.py
```

**Part C – Customer Segmentation and Revenue Prediction**

```powershell
python src/segment_subscribers.py
python src/correlation_analysis.py
python src/revenue_model.py
python src/retention_priority.py
```

**Part D – LLM, Ticket Processing, RAG and Copilot**

```powershell
python src/classify_tickets.py
python src/ticket_extraction.py
python src/rag_policy.py
python src/copilot.py
```

The scripts generate the cleaned data, database, trained models, evaluation files, and retention briefs in the `data` and `outputs` folders.

## Part A

### Data Cleaning and Preparation

The subscriber and recharge datasets were audited and cleaned before analysis.

**Subscriber data**

- Original dataset: 2,415 records and 17 columns.
- Identified 15 exact duplicate records.
- Removed duplicate records and duplicate subscriber IDs.
- Final cleaned dataset: 2,400 subscribers.
- Missing ages: 104.
- Missing payment modes: 114.
- Missing next-cycle recharge values: 514.
- Standardised city names into 7 categories.
- Standardised auto-renew values into Yes and No.
- Total churned subscribers: 514.
- Churn rate: 21.42%.

**Recharge data**

- Original dataset: 13,055 records.
- Identified 60 exact duplicate records.
- Identified 366 invalid recharge amounts.
- Identified 10 recharge records with subscriber IDs not present in the subscriber dataset.
- Final cleaned dataset: 12,985 records.
- Successful recharges: 11,442.
- Failed recharges: 1,422.
- Pending recharges: 121.
- Total successful recharge revenue: ₹6,457,573.

### SQLite Database

Created a SQLite database named `tataplay.db` with three tables:

- Subscribers: 2,400 records.
- Recharges: 12,985 records.
- Plans: 6 records.

### SQL Analysis

Four SQL queries were used to analyse the data:

1. Successful recharge revenue by plan.
2. Subscribers with no successful recharge.
3. Spending rankings of subscribers in Kolkata using RANK, DENSE_RANK and ROW_NUMBER.
4. Running total of successful recharges for a subscriber.

The Premium plan generated the highest successful recharge revenue of ₹1,471,199.

A total of 76 subscribers had no successful recharge.

The running total of successful recharges for subscriber TP00010 was ₹2,490.

## Part B

### Churn Prediction

Built a machine learning pipeline to predict whether a subscriber is likely to churn.

Feature engineering added the following recharge-related features:

- Successful recharge count in the last six months.
- Failed recharge count in the last six months.
- Days since the last successful recharge.

The feature dataset contained 2,400 subscribers and 20 columns.

The model used 12 numerical features and 4 categorical features.

The following models were evaluated:

- Logistic Regression.
- Decision Tree.
- Random Forest.

A preprocessing pipeline was created using median imputation and standardisation for numerical features, and most-frequent imputation and one-hot encoding for categorical features.

The data was split into training, validation and testing datasets using stratified splitting.

- Training dataset: 1,440 records.
- Validation dataset: 480 records.
- Test dataset: 480 records.

Random Forest was selected after comparing validation performance and business costs.

The selected probability threshold was 0.30.

### Final Model Results

Test dataset results:

- Accuracy: 80.00%.
- Precision: 52.50%.
- Recall: 71.80%.
- F1-score: 0.607.
- True negatives: 310.
- False positives: 67.
- False negatives: 29.
- True positives: 74.
- Business cost: ₹54,900.

The model met the project requirements of business cost below ₹74,160, recall of at least 0.55, and F1-score of at least 0.50.

The trained model was saved as `outputs/churn_model.joblib`.

Test predictions were saved as `outputs/test_scores.csv`.

The saved model was verified by comparing its probabilities and predictions with the original test results. Both probability and prediction matches were confirmed.

## Part C

### Customer Segmentation

K-Means clustering was used to group subscribers based on:

- Tenure.
- Hours watched per week.
- Monthly recharge amount.

The features were standardised before clustering.

Different cluster values from K=2 to K=8 were evaluated using inertia and silhouette scores.

K=4 was selected because it provided four useful and understandable business segments.

The final segments were:

- Low Engagement: 593 subscribers.
- Established: 543 subscribers.
- Premium: 480 subscribers.
- At-Risk: 784 subscribers.

The At-Risk segment had the highest churn rate of 32.78%.

The Premium segment had the lowest churn rate of 10.62%.

The segmentation results were saved in `outputs/segments.csv`.

### Correlation Analysis

Correlation analysis was performed on subscriber viewing behaviour.

The following strong correlations were identified:

- Total viewing hours and HD viewing hours: 0.979.
- Total viewing hours and sports viewing hours: 0.947.
- Total viewing hours and channels watched: 0.938.
- HD viewing hours and sports viewing hours: 0.927.
- HD viewing hours and channels watched: 0.921.

These results show strong relationships between different viewing activity features.

### Revenue Prediction

Linear Regression, Ridge Regression and Lasso Regression were evaluated to predict the next-cycle recharge amount.

The dataset contained 1,886 non-churned subscribers with known next-cycle recharge values.

The data was split into:

- Training: 1,508 records.
- Testing: 378 records.

Initial model results:

- Linear Regression: MAE 20.16, RMSE 24.70, R² 0.993.
- Ridge Regression: MAE 20.12, RMSE 24.66, R² 0.993.
- Lasso Regression: MAE 19.99, RMSE 24.54, R² 0.9931.

GridSearchCV was used to tune Ridge and Lasso models.

- Best Ridge alpha: 0.01.
- Best Ridge cross-validation R²: 0.9941.
- Best Lasso alpha: 0.1.
- Best Lasso cross-validation R²: 0.9941.

Lasso feature selection removed tenure, total viewing hours and channels watched from the model.

A coefficient stability experiment was also performed using five random training samples.

- Linear Regression coefficient standard deviation: 2.1747.
- Ridge Regression coefficient standard deviation: 1.0012.

Ridge showed lower coefficient variation in this experiment.

The tuned Ridge model was saved as `outputs/revenue_model.joblib`.

### Retention Priority

The churn predictions and revenue model were combined to calculate revenue at risk.

The calculation used:

`Revenue at Risk = Churn Probability × Predicted Next Recharge Amount`

The top 15 subscribers were selected for retention priority.

Results:

- Total priority subscribers: 15.
- Estimated revenue at risk: ₹8,716.53.
- Actual churners among the top 15: 15.

The results were saved in `outputs/retention_priority.csv`.

## Part D

### LLM Integration

Created `llm_client.py` to handle LLM requests.

The client supports:

- Mock LLM mode.
- Live API mode using environment variables.
- Retry handling for HTTP 429 rate limits.
- Error handling for HTTP 400, 401 and 404.
- Configurable temperature and maximum tokens.

The supplied `mock_llm.py` file was kept unmodified.

### Support Ticket Classification

Support tickets were classified using three prompt approaches:

- Weak zero-shot prompting.
- Strong zero-shot prompting.
- Few-shot prompting.

A total of 146 readable tickets were evaluated.

Results:

**Weak zero-shot**

- Valid labels: 0 out of 146.
- Accuracy: 0%.

**Strong zero-shot**

- Valid labels: 146 out of 146.
- Correct predictions: 123.
- Accuracy: 84.25%.

**Few-shot**

- Valid labels: 146 out of 146.
- Correct predictions: 142.
- Accuracy: 97.26%.

Few-shot prompting achieved the highest classification accuracy.

The classification results were saved in `outputs/ticket_classification.csv`.

### Structured Ticket Extraction

Pydantic was used to validate extracted ticket information.

The extraction process included:

- Ticket category.
- Urgency.
- Subscriber ID.
- Refund request status.
- Manual review handling.

Results:

- Total tickets: 150.
- Valid extracted records: 146.
- Manual review records: 4.

The four records requiring manual review were T0018, T0059, T0104 and T0141.

The extracted records were saved in `outputs/ticket_extractions.jsonl`.

### Retrieval-Augmented Generation

A RAG system was created using ChromaDB and the Sentence Transformers embedding model `all-MiniLM-L6-v2`.

Five policy documents were added to the knowledge base:

- Cancellation policy.
- Plan change policy.
- Recharge and refund policy.
- Technical support policy.
- Retention offers policy.

The documents were divided into overlapping text chunks and stored in ChromaDB.

Two chunk configurations were compared:

**Chunk size 200 with overlap 30**

- Total chunks: 25.
- Answerable questions: 12.
- Hit@3: 12 out of 12.
- Grounded correct answers: 8 out of 12.
- Grounded accuracy: 66.67%.

**Chunk size 400 with overlap 60**

- Total chunks: 13.
- Answerable questions: 12.
- Hit@3: 12 out of 12.
- Grounded correct answers: 12 out of 12.
- Grounded accuracy: 100%.

The 400-character chunk size with 60-character overlap performed better for grounded answers in this evaluation.

The RAG evaluation dataset contained 16 questions:

- 12 answerable questions.
- 4 unanswerable questions.

All 12 answerable questions received correct grounded answers, and the 4 unanswerable questions received the fallback response.

The evaluation results were saved in:

- `outputs/rag_eval.csv`
- `outputs/chunk_size_comparison.csv`

### Retention Support Copilot

The retention copilot combines subscriber information, churn predictions, recharge features, policy retrieval and LLM-generated summaries.

The copilot:

1. Retrieves subscriber details from SQLite.
2. Calculates churn probability.
3. Assigns a risk category.
4. Retrieves relevant retention policy information.
5. Determines the expected retention action.
6. Generates a structured retention brief.
7. Validates the generated response before saving it.

Risk categories:

- High risk: churn probability of 0.40 or above.
- Medium risk: churn probability of 0.20 or above and below 0.40.
- Low risk: churn probability below 0.20.

Retention actions include:

- Auto-renew setup call and 7-day grace extension.
- 15% loyalty discount on the next three recharges.
- Free add-on pack for two months.
- No retention offer when the subscriber does not meet the conditions.

Final copilot results:

- Total retention briefs generated: 15.
- High-risk subscribers: 14.
- Medium-risk subscribers: 1.
- Low-risk subscribers: 0.

Recommended actions:

- Auto-renew setup call and 7-day grace extension: 3.
- 15% loyalty discount: 4.
- Free add-on pack for two months: 7.
- No retention offer: 1.

All 15 generated briefs passed the validation checks for subscriber IDs, risk categories and policy sources.

The results were saved in `outputs/retention_briefs.jsonl`.

## Limitations and Next Steps

### Limitations

- The project uses synthetic subscriber and recharge data rather than real Tata Play customer records.
- The churn model is trained and evaluated on the available dataset, so its performance may differ on real customer data.
- The retention priority list is based on predicted churn probabilities and estimated recharge amounts.
- The available dataset does not contain complete historical retention offer acceptance information.
- Eligibility for offers accepted within the previous 180 days must be checked manually before applying an offer.
- The RAG system depends on the content and quality of the available policy documents.
- The mock LLM service is used for reproducible testing and does not represent the performance of a production LLM.

### Next Steps

- Test the churn model using real subscriber data.
- Improve churn prediction with additional customer behaviour features.
- Monitor model performance as new subscriber data becomes available.
- Add historical retention offer records to improve offer eligibility checks.
- Expand the policy knowledge base with additional company documents.
- Improve RAG retrieval and evaluate it with more questions.
- Integrate the copilot with a customer support application.
- Add monitoring and logging for retention recommendations.

### Output Files

The project generates the following output files:

- `outputs/churn_model.joblib`
- `outputs/test_scores.csv`
- `outputs/revenue_model.joblib`
- `outputs/segments.csv`
- `outputs/retention_priority.csv`
- `outputs/ticket_classification.csv`
- `outputs/ticket_extractions.jsonl`
- `outputs/rag_eval.csv`
- `outputs/chunk_size_comparison.csv`
- `outputs/retention_briefs.jsonl`

### Conclusion

This project brings together data cleaning, SQL analysis, machine learning, customer segmentation, LLM-based ticket processing and RAG into one subscriber retention and support workflow.

It identifies subscribers who may be at risk of churn, estimates potential revenue loss, and generates policy-based retention recommendations to support customer retention teams.