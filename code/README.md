# Support Triage Agent

Deterministic terminal agent for the HackerRank Orchestrate multi-domain support challenge.

## Approach

- Loads only the provided markdown corpus in `../data`.
- Retrieves relevant support documents with a local lexical scorer.
- Applies conservative routing rules for high-risk cases such as outages, refunds, account restoration, security reports, identity theft, and prompt-injection attempts.
- Writes the required CSV columns to `../support_tickets/output.csv`.

No network calls or API keys are required.

## Run

```bash
python main.py
```

Optional paths:

```bash
python main.py --input ../support_tickets/support_tickets.csv --output ../support_tickets/output.csv
```

## Output Columns

`issue, subject, company, response, product_area, status, request_type, justification`
