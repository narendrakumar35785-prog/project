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

```bash
pip install -r requirements.txt
```

### 4. Generate the project data

```bash
python generate_data.py
```

### 5. Run the project scripts

Run the scripts in the following order.

**Part A – Data Cleaning and SQL**

```bash
python src/audit_data.py
python src/clean_subscribers.py
python src/audit_recharges.py
python src/clean_recharges.py
python src/create_database.py
python src/run_sql.py
```

**Part B – Churn Prediction**

```bash
python src/build_features.py
python src/train_churn_model.py
python src/verify_model.py
```

**Part C – Customer Segmentation and Revenue Prediction**

```bash
python src/segment_subscribers.py
python src/correlation_analysis.py
python src/revenue_model.py
python src/retention_priority.py
```

**Part D – LLM, Ticket Processing, RAG and Copilot**

```bash
python src/classify_tickets.py
python src/ticket_extraction.py
python src/rag_policy.py
python src/copilot.py
```

The scripts generate the cleaned data, database, trained models, evaluation files, and retention briefs in the `data` and `outputs` folders.

## Part A

### Data Cleaning and Preparation

The subscriber and recharge datasets were audited and cleaned before analysis.

### Subscriber Data

Original dataset:

- 2,415 records.
- 17 columns.
- 15 exact duplicate records.
- 2,400 distinct subscriber IDs.

The audit identified:

- 99 missing age values.
- 6 ages outside the accepted range of 10–100.
- 116 missing payment mode values.
- 22 different city spellings.
- 6 different auto-renew spellings.
- 516 missing next-cycle recharge values.

Cleaning steps included:

- Removing exact duplicate records.
- Removing duplicate subscriber IDs.
- Converting impossible age values into missing values.
- Standardising city names.
- Standardising auto-renew values into Yes and No.

Final cleaned dataset:

- 2,400 subscribers.
- 104 missing age values.
- 114 missing payment mode values.
- 514 missing next-cycle recharge values.
- 514 churned subscribers.
- Churn rate: 21.42%.

### Subscriber Distribution

The cleaned subscriber dataset contained the following city distribution:

| City | Subscribers |
|---|---:|
| Mumbai | 524 |
| Delhi | 436 |
| Chennai | 391 |
| Bengaluru | 386 |
| Hyderabad | 262 |
| Pune | 245 |
| Kolkata | 156 |

Auto-renew distribution:

| Auto-renew | Subscribers |
|---|---:|
| No | 1,355 |
| Yes | 1,045 |

Missing values were not filled during the initial cleaning stage. Imputation was performed later inside the machine learning preprocessing pipeline to avoid data leakage.

### Recharge Data

Original dataset:

- 13,055 records.
- 60 exact duplicate records.
- 12,995 distinct recharge IDs.

The audit identified:

- 366 recharge amounts that were not in a valid numeric format.
- 6 different recharge status spellings.
- 10 records associated with subscriber IDs not present in the subscriber dataset.

Cleaning steps included removing duplicates, correcting recharge amounts, standardising recharge statuses, and checking subscriber ID consistency.

Final cleaned recharge dataset:

- 12,985 records.
- 364 corrected recharge amounts.
- 11,442 successful recharges.
- 1,422 failed recharges.
- 121 pending recharges.
- Total successful recharge revenue: ₹6,457,573.

### SQLite Database

Created a SQLite database named `tataplay.db` with three tables:

| Table | Records |
|---|---:|
| Subscribers | 2,400 |
| Recharges | 12,985 |
| Plans | 6 |

### SQL Analysis

Four SQL queries were used to analyse the data.

1. Successful recharge revenue by plan.
2. Subscribers with no successful recharge.
3. Spending rankings of subscribers in Kolkata using `RANK`, `DENSE_RANK`, and `ROW_NUMBER`.
4. Running total of successful recharges for a subscriber.

The Premium plan generated the highest successful recharge revenue of ₹1,471,199.

A total of 76 subscribers had no successful recharge. Among these subscribers, 68 had a tenure of zero months.

The Kolkata ranking query demonstrated the differences between the three ranking functions. `RANK` and `DENSE_RANK` assign the same rank to tied values, while `ROW_NUMBER` assigns a unique row number.

For subscriber TP00010, the running total of successful recharges was ₹2,490 across five successful transactions.

## Part B

### Churn Prediction

Built a machine learning pipeline to predict whether a subscriber is likely to churn.

### Feature Engineering

Recharge-related features were added:

- Successful recharge count in the last six months.
- Failed recharge count in the last six months.
- Days since the last successful recharge.

The feature dataset contained:

- 2,400 subscribers.
- 20 columns.
- 12 numerical features.
- 4 categorical features.

Two columns, `closure_request_logged` and `next_cycle_recharge_inr`, were excluded from churn modelling because they could reveal information about the target or future outcome.

### Data Leakage Experiment

A leakage experiment was performed to understand the effect of including information that would not be available at prediction time.

The model using leakage-related information achieved approximately:

- Accuracy: 98.3%.
- F1-score: 0.961.

After excluding leakage features, performance was approximately:

- Accuracy: 82%.
- F1-score: 0.51.

This demonstrated why features must be selected carefully when building a churn prediction model.

### Preprocessing

A preprocessing pipeline was created using:

- Median imputation for numerical features.
- Standardisation for numerical features.
- Most-frequent imputation for categorical features.
- One-hot encoding for categorical features.

The preprocessing pipeline was fitted using training data only.

The transformed feature set contained 31 features. The median age learned from the training data was 38.

### Train, Validation and Test Split

The data was split using stratified sampling.

| Dataset | Records |
|---|---:|
| Training | 1,440 |
| Validation | 480 |
| Testing | 480 |

The training dataset was used to fit models, validation data was used for model selection and threshold tuning, and the test dataset was reserved for final evaluation.

### Models Evaluated

The following models were evaluated:

- Majority-class baseline.
- Logistic Regression.
- Decision Tree.
- Random Forest.

The majority-class baseline achieved an F1-score of 0 because it predicted the majority class for all subscribers.

Logistic Regression achieved the following validation results:

| Metric | Validation Result |
|---|---:|
| Accuracy | 83.3% |
| Precision | 64.6% |
| Recall | 49.5% |
| F1-score | 0.560 |

Decision Tree and Random Forest models were also evaluated. The tree-based models achieved perfect training accuracy in some configurations, but their validation performance was lower, showing the importance of checking overfitting.

### Decision Tree Depth Experiment

Decision tree depths from 1 to 10 were compared.

Training accuracy increased as tree depth increased, from approximately 81.5% at depth 1 to 95.7% at depth 10.

Validation F1-score was highest at approximately 0.545 around depth 6, and declined to approximately 0.44 at depth 10.

This experiment showed that increasing tree depth does not always improve generalisation.

### Cross-Validation and Hyperparameter Tuning

Cross-validation was used to compare model configurations.

- 45 Random Forest parameter combinations were evaluated.
- 225 model fits were performed for the Random Forest search.

Best Logistic Regression configuration:

- C = 100.
- Cross-validation F1-score: 0.507.
- Standard deviation: 0.035.

Best Random Forest configuration:

- Maximum depth: 8.
- Maximum features: 5.
- Number of estimators: 100.
- Cross-validation F1-score: 0.434.
- Standard deviation: 0.060.

### Business Cost and Threshold Selection

The probability threshold was selected using validation data and business costs.

The assumed costs were:

- False positive: ₹300.
- False negative: ₹1,200.

At the selected thresholds:

| Model | Threshold | Validation Business Cost |
|---|---:|---:|
| Random Forest | 0.30 | ₹51,900 |
| Logistic Regression | 0.20 | ₹56,400 |

Random Forest was selected based on the validation results and business cost requirements.

### Final Model Results

The selected Random Forest model used a probability threshold of 0.30.

Test dataset results:

| Metric | Result |
|---|---:|
| Accuracy | 80.00% |
| Precision | 52.50% |
| Recall | 71.80% |
| F1-score | 0.607 |
| True negatives | 310 |
| False positives | 67 |
| False negatives | 29 |
| True positives | 74 |
| Business cost | ₹54,900 |

Business cost calculation:

`(67 × ₹300) + (29 × ₹1,200) = ₹54,900`

The model met the project requirements:

- Business cost below ₹74,160.
- Recall of at least 0.55.
- F1-score of at least 0.50.

The model's test business cost was also lower than the no-action cost of ₹123,600.

### Feature Importance

The most important Random Forest features included:

1. `support_calls_90d`
2. `recency_days`
3. `tenure_months`

The number of support calls was the strongest feature in the model.

Logistic Regression coefficients also showed:

- Positive relationship for `support_calls_90d`.
- Negative relationship for `tenure_months`.
- Positive relationship for `n_failed_6m`.

These results indicate that frequent support calls, shorter tenure and failed recharges can be useful indicators of churn risk.

### Model Saving and Verification

The trained model was saved as:

`outputs/churn_model.joblib`

Test predictions were saved as:

`outputs/test_scores.csv`

The saved model was reloaded and verified by comparing its probabilities and predictions with the original test results. Both probability and prediction matches were confirmed.

## Part C

### Customer Segmentation

K-Means clustering was used to group subscribers based on:

- Tenure.
- Hours watched per week.
- Monthly recharge amount.

The features were standardised before clustering.

Different cluster values from K=2 to K=8 were evaluated using inertia and silhouette scores.

### K-Means Evaluation

| K | Inertia | Silhouette Score |
|---:|---:|---:|
| 2 | 3728.2 | 0.420 |
| 3 | 2813.0 | 0.346 |
| 4 | 2193.9 | 0.340 |
| 5 | 1781.1 | 0.343 |
| 6 | 1502.5 | 0.344 |
| 7 | 1292.8 | 0.364 |
| 8 | 1191.4 | 0.336 |

K=4 was selected because it provided four useful and understandable business segments.

### Final Customer Segments

| Segment | Subscribers | Average Tenure (Months) | Average Viewing Hours | Average Recharge (₹) | Churn Rate |
|---|---:|---:|---:|---:|---:|
| Low Engagement | 593 | 23.58 | 7.08 | 301.33 | 22.43% |
| Established | 543 | 34.16 | 22.24 | 559.73 | 13.44% |
| Premium | 480 | 34.20 | 33.64 | 942.32 | 10.62% |
| At-Risk | 784 | 6.32 | 14.85 | 513.51 | 32.78% |

The At-Risk segment had the highest churn rate of 32.78%.

The Premium segment had the lowest churn rate of 10.62% and the highest average recharge amount.

The segmentation results were saved in `outputs/segments.csv`.

### New Subscriber Assignment

A new subscriber profile was tested using the trained K-Means model.

Example subscriber:

- Tenure: 4 months.
- Viewing hours per week: 15.
- Monthly recharge: ₹520.

The subscriber was assigned to the At-Risk segment.

The prediction was checked against the distance to the cluster centres.

### Correlation Analysis

Correlation analysis was performed on subscriber viewing behaviour.

The following strong correlations were identified:

| Features | Correlation |
|---|---:|
| Total viewing hours and HD viewing hours | 0.979 |
| Total viewing hours and sports viewing hours | 0.947 |
| Total viewing hours and channels watched | 0.938 |
| HD viewing hours and sports viewing hours | 0.927 |
| HD viewing hours and channels watched | 0.921 |
| Sports viewing hours and channels watched | 0.891 |

These results show strong relationships between different viewing activity features.

### Revenue Prediction

Linear Regression, Ridge Regression and Lasso Regression were evaluated to predict the next-cycle recharge amount.

The dataset contained 1,886 non-churned subscribers with known next-cycle recharge values.

The data was split into:

- Training: 1,508 records.
- Testing: 378 records.

### Initial Model Results

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Linear Regression | 20.16 | 24.70 | 0.993 |
| Ridge Regression | 20.12 | 24.66 | 0.993 |
| Lasso Regression | 19.99 | 24.54 | 0.9931 |

GridSearchCV was used to tune Ridge and Lasso models.

Best Ridge configuration:

- Alpha: 0.01.
- Best cross-validation R²: 0.9941.

Best Lasso configuration:

- Alpha: 0.1.
- Best cross-validation R²: 0.9941.

Lasso feature selection removed the following features by assigning them zero coefficients:

- `tenure_months`
- `hours_watched_per_week`
- `channels_watched`

### Coefficient Stability Experiment

A coefficient stability experiment was performed using five random training samples.

| Model | Coefficient Standard Deviation |
|---|---:|
| Linear Regression | 2.1747 |
| Ridge Regression | 1.0012 |

Ridge Regression showed lower coefficient variation in this experiment, indicating more stable coefficient estimates.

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

The priority list is based on the held-out test subscribers, whose actual churn outcomes are available for evaluation. It demonstrates the prioritisation method rather than a prospective evaluation of future subscribers.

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

The client was tested for different response conditions, including authentication errors, missing resources, token limits, and rate-limit recovery.

In the rate-limit test, 30 logical requests were made. Three rate-limited responses were recovered through retries, resulting in 33 total HTTP request attempts.

### Support Ticket Classification

Support tickets were classified using three prompt approaches:

- Weak zero-shot prompting.
- Strong zero-shot prompting.
- Few-shot prompting.

A total of 146 readable tickets were evaluated.

### Classification Results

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

### Extraction Results

| Result | Count |
|---|---:|
| Total tickets | 150 |
| Valid extracted records | 146 |
| Manual review records | 4 |

The four records requiring manual review were:

- T0018
- T0059
- T0104
- T0141

The extraction process handled invalid JSON and schema validation errors. Some records required retries, while records that still failed validation were marked for manual review.

The extracted records were saved in `outputs/ticket_extractions.jsonl`.

### Retrieval-Augmented Generation

A RAG system was created using ChromaDB and the Sentence Transformers embedding model `all-MiniLM-L6-v2`.

Five policy documents were added to the knowledge base:

1. Cancellation policy.
2. Plan change policy.
3. Recharge and refund policy.
4. Technical support policy.
5. Retention offers policy.

The documents were divided into overlapping text chunks and stored in ChromaDB.

### Chunk Size Comparison

Two chunk configurations were compared.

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

### RAG Evaluation

The RAG evaluation dataset contained 16 questions:

- 12 answerable questions.
- 4 unanswerable questions.

For the selected chunk configuration:

- All 12 answerable questions received correct grounded answers.
- All 4 unanswerable questions received the fallback response.
- Top-1 retrieval was successful for all 12 answerable questions.
- The keyword baseline achieved 9 correct retrievals out of 12.

The similarity scores were also examined to help distinguish answerable questions from unanswerable questions. The rejection threshold was approximately 0.32.

The separation between the lowest answerable similarity score and the highest unanswerable similarity score was relatively narrow. This means the threshold should be evaluated further using a larger and more varied question set.

The evaluation also tested prompts designed to produce unsupported answers. This highlighted the importance of grounding responses in retrieved policy documents rather than relying only on the language model.

Evaluation files:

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

### Risk Categories

- High risk: churn probability of 0.40 or above.
- Medium risk: churn probability of 0.20 or above and below 0.40.
- Low risk: churn probability below 0.20.

### Retention Actions

Retention actions include:

- Auto-renew setup call and 7-day grace extension.
- 15% loyalty discount on the next three recharges.
- Free add-on pack for two months.
- No retention offer when the subscriber does not meet the conditions.

### Final Copilot Results

- Total retention briefs generated: 15.
- High-risk subscribers: 14.
- Medium-risk subscribers: 1.
- Low-risk subscribers: 0.

Recommended actions:

| Recommended Action | Count |
|---|---:|
| Auto-renew setup call and 7-day grace extension | 3 |
| 15% loyalty discount | 4 |
| Free add-on pack for two months | 7 |
| No retention offer | 1 |

All 15 generated briefs passed the validation checks for subscriber IDs, risk categories and policy sources.

The results were saved in `outputs/retention_briefs.jsonl`.

The available dataset does not contain complete historical retention offer acceptance information. Eligibility for offers accepted within the previous 180 days must therefore be checked manually before applying an offer.

## Limitations and Next Steps

### Limitations

- The project uses synthetic subscriber and recharge data rather than real Tata Play customer records.
- The churn model is trained and evaluated on the available dataset, so its performance may differ on real customer data.
- The retention priority list is based on predicted churn probabilities and estimated recharge amounts.
- The priority list uses test subscribers with known outcomes and is not a prospective evaluation.
- The available dataset does not contain complete historical retention offer acceptance information.
- Eligibility for offers accepted within the previous 180 days must be checked manually before applying an offer.
- The RAG system depends on the content and quality of the available policy documents.
- The RAG similarity threshold has a relatively narrow separation between answerable and unanswerable questions.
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

**Data**

- `data/clean/subscribers.csv`
- `data/clean/recharges.csv`
- `data/clean/plans.csv`
- `data/tataplay.db`

**Models and Evaluation**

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