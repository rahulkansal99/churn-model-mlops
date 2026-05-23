# Bank Term Deposit Prediction - MLOps Pipeline

## Overview

This project implements an end-to-end MLOps pipeline for predicting whether a bank client will subscribe to a term deposit service. The solution covers model development, containerization with Docker, deployment on AWS EC2, and live inference testing.

---

## Business Problem

A leading bank runs marketing campaigns to offer financial products such as term deposits. However, reaching out to every potential client is expensive and time-consuming. The goal is to **identify the right customers to target**—those most likely to accept the offer—thereby reducing costs and increasing conversion rates.

This is a **binary classification problem** with an imbalanced target variable (`y`: yes/no).

---

## Project Structure

```
deployment_files/
├── app.py                                    # Flask REST API
├── Dockerfile                                # Docker configuration
├── requirements.txt                          # Python dependencies
├── final_logistic_regression_model.joblib    # Trained model pipeline
└── sample_request.json                       # Sample API request payload
```

---

## Dataset

- **Source:** `bank-additional.csv`
- **Rows:** 4,119
- **Features:** 20 input features + 1 target variable (`y`)
- **Target Distribution:** Highly imbalanced (no: 3,668 | yes: 451)

### Key Features

| Feature | Description |
|---------|-------------|
| `age` | Client's age |
| `job` | Type of job |
| `marital` | Marital status |
| `education` | Education level |
| `duration` | Last contact duration (seconds) - strongest predictor |
| `campaign` | Number of contacts during this campaign |
| `pdays` | Days since last contact from previous campaign |
| `poutcome` | Outcome of previous marketing campaign |
| `emp.var.rate` | Employment variation rate |
| `euribor3m` | Euribor 3 month rate |

---

## Model Development

### Preprocessing Pipeline

1. **Target Encoding:** Converted `yes/no` to binary `1/0`
2. **Feature Engineering:** 
   - Replaced `pdays = 999` with `0` to handle "never contacted" cases
   - Created derived feature `pdays_was_contacted`
3. **Transformations:**
   - `StandardScaler` for numeric features
   - `OneHotEncoder` for categorical features (with `handle_unknown='ignore'`)

### Model Selection

| Model | ROC-AUC | F1-Score | Status |
|-------|---------|----------|--------|
| **Logistic Regression** | 0.9209 | 0.4429 | ✅ Selected |
| Decision Tree (Baseline) | 0.6464 | 0.3810 | ❌ Overfit |
| Decision Tree (Tuned) | 0.9016 | 0.4459 | ⚠️ Less stable |

### Final Model Performance (Test Set)

- **ROC-AUC:** 0.9282
- **F1-Score:** 0.5405
- **Confusion Matrix:**
  ```
  [[716  18]
   [ 50  40]]
  ```

The model is serialized using `joblib` as `final_logistic_regression_model.joblib`.

---

## REST API

### Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | GET | Health check - returns `{"status": "ok"}` |
| `/predict` | POST | Returns prediction and probability |

### Sample Request

```json
{
  "data": {
    "age": 35,
    "job": "admin.",
    "marital": "married",
    "education": "university.degree",
    "default": "no",
    "housing": "yes",
    "loan": "no",
    "contact": "cellular",
    "month": "may",
    "day_of_week": "mon",
    "duration": 120,
    "campaign": 2,
    "pdays": 999,
    "previous": 0,
    "poutcome": "nonexistent",
    "emp.var.rate": 1.1,
    "cons.price.idx": 93.994,
    "cons.conf.idx": -36.4,
    "euribor3m": 4.857,
    "nr.employed": 5191
  }
}
```

### Sample Response

```json
{
  "results": [
    {
      "prediction": 0,
      "probability_yes": 1.9378862429060303e-30
    }
  ]
}
```

---

## Docker Setup

### Dockerfile

```dockerfile
FROM python:3.11-slim

WORKDIR /app

COPY . /app

RUN pip install --no-cache-dir -r requirements.txt

EXPOSE 5000

CMD ["python", "app.py"]
```

### Build & Run Locally

```bash
# Navigate to deployment folder
cd deployment_files

# Build Docker image
docker build -t bank-subscription-api .

# Run container
docker run -p 5000:5000 bank-subscription-api
```

### Test Locally

```bash
# Health check
curl http://127.0.0.1:5000/health

# Prediction
curl -X POST http://127.0.0.1:5000/predict \
  -H "Content-Type: application/json" \
  -d @sample_request.json
```

---

## AWS Deployment

### EC2 Instance Configuration

| Setting | Value |
|---------|-------|
| Instance Type | t3.micro (free tier) |
| AMI | Amazon Linux 2 |
| Key Pair | SSH key (.ppk for PuTTY) |

### Security Group Rules

| Type | Port | Source | Purpose |
|------|------|--------|---------|
| SSH | 22 | My IP | Instance access |
| Custom TCP | 5000 | 0.0.0.0/0 | Public API access |

### Setup Commands (via SSH/PuTTY)

```bash
# Update system packages
sudo dnf update -y

# Install Docker
sudo dnf install docker -y

# Start and enable Docker
sudo systemctl start docker
sudo systemctl enable docker

# Add user to docker group
sudo usermod -aG docker ec2-user

# Logout and reconnect, then verify
docker ps
```

### File Transfer (via WinSCP)

Transfer these files to EC2:
- `app.py`
- `Dockerfile`
- `requirements.txt`
- `final_logistic_regression_model.joblib`
- `sample_request.json`

### Build & Run on EC2

```bash
# Navigate to deployment folder
cd /home/ec2-user/deployment_files

# Build Docker image
docker build -t bank-subscription-api:latest .

# Run container in detached mode
docker run -d -p 5000:5000 bank-subscription-api:latest

# Verify container is running
docker ps
```

---

## Testing the Deployed API

### Health Check

```bash
curl http://<EC2_PUBLIC_IP>:5000/health
```

**Expected Response:** `{"status": "ok"}`

### Prediction Test (using curl)

```bash
curl -X POST http://<EC2_PUBLIC_IP>:5000/predict \
  -H "Content-Type: application/json" \
  -d '{"data": {"age": 35, "job": "admin.", "marital": "married", "education": "university.degree", "default": "no", "housing": "yes", "loan": "no", "contact": "cellular", "month": "may", "day_of_week": "mon", "duration": 120, "campaign": 2, "pdays": 999, "previous": 0, "poutcome": "nonexistent", "emp.var.rate": 1.1, "cons.price.idx": 93.994, "cons.conf.idx": -36.4, "euribor3m": 4.857, "nr.employed": 5191}}'
```

### Prediction Test (using Postman)

1. Set request type to **POST**
2. Enter URL: `http://<EC2_PUBLIC_IP>:5000/predict`
3. Set Headers: `Content-Type: application/json`
4. Add JSON body from `sample_request.json`
5. Send request

---

## Dependencies

```
flask==3.0.3
pandas==2.2.2
scikit-learn==1.5.1
joblib==1.4.2
numpy==2.0.1
```

---

## Key Takeaways

- **Pipeline Approach:** All preprocessing steps are wrapped in a scikit-learn Pipeline, ensuring consistency between training and inference
- **Model Persistence:** The entire pipeline (preprocessing + model) is serialized together using joblib
- **Containerization:** Docker ensures the application runs identically across local and cloud environments
- **Cloud Deployment:** AWS EC2 provides a scalable, publicly accessible endpoint
- **Production-Ready API:** Flask API includes health checks and handles predictions

---