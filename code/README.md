# Support Triage Agent

A terminal-based multi-domain support triage agent for the HackerRank Orchestrate Challenge.  
The system processes support tickets across HackerRank, Claude, and Visa and generates safe, grounded responses using only the provided support corpus.

---

## 🚀 Approach

The solution follows a structured pipeline:

### 1. Input Processing
- Reads support tickets from CSV
- Handles missing or noisy subject and company fields

### 2. Domain & Request Classification
- Infers platform (HackerRank / Claude / Visa) from issue text
- Classifies request type into:
  - product_issue
  - bug
  - feature_request
  - invalid

### 3. Risk & Safety Assessment
- Detects sensitive queries (fraud, billing, account access, disputes)
- Implements out-of-scope detection for unrelated queries
- Applies safe escalation logic for high-risk or uncertain cases

### 4. Retrieval (RAG)
- Searches only the provided support corpus (`../data`)
- Uses lexical similarity to retrieve relevant documents

### 5. Decision Logic
- Replies only when:
  - Relevant documentation is found
  - Query is low-risk
- Otherwise escalates to human support

### 6. Response Generation
- Produces grounded, non-hallucinated responses
- Ensures all answers are based strictly on retrieved content

---

## 🛡️ Key Features

- Out-of-scope query detection (e.g., unrelated questions)
- Safe handling of sensitive cases (fraud, billing, disputes)
- No external APIs or internet usage
- Deterministic and explainable decision-making
- Strictly avoids hallucinated responses

---

## ▶️ Run

```bash
python main.py
```

## Optional

```bash
python main.py --input ../support_tickets/support_tickets.csv --output ../support_tickets/output.csv
```

## 📄 Output Format

The generated CSV contains:

- issue  
- subject  
- company  
- response  
- product_area  
- status  
- request_type  
- justification  

## 📁 Project Structure

```
code/
main.py # Core triage agent implementation
README.md # Project documentation

data/
... # Provided support corpus (HackerRank, Claude, Visa)

support_tickets/
support_tickets.csv # Input tickets
output.csv # Generated predictions
```

## 🎯 Design Philosophy

- **Safety over completeness** → Prefer escalation over incorrect answers  
- **Grounded responses only** → No external knowledge used  
- **Robust to noisy input** → Works even if subject/company are missing  

---

## ✅ Summary

This system simulates a real-world support triage workflow by combining:

- classification  
- retrieval  
- safety-aware decision-making  

to produce reliable and explainable support responses.