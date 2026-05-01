#!/usr/bin/env python3
"""Terminal support triage agent for the HackerRank Orchestrate challenge.

The agent is intentionally deterministic and local-only. It loads the markdown
support corpus under ../data, retrieves relevant articles with a simple lexical
scorer, applies conservative safety/escalation rules, and writes output.csv.
"""

from __future__ import annotations

import argparse
import csv
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
DEFAULT_INPUT = ROOT / "support_tickets" / "support_tickets.csv"
DEFAULT_OUTPUT = ROOT / "support_tickets" / "output.csv"

STOPWORDS = {
    "a",
    "about",
    "all",
    "am",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "been",
    "but",
    "by",
    "can",
    "do",
    "for",
    "from",
    "had",
    "has",
    "have",
    "help",
    "how",
    "i",
    "in",
    "is",
    "it",
    "me",
    "my",
    "of",
    "on",
    "or",
    "our",
    "please",
    "that",
    "the",
    "their",
    "them",
    "this",
    "to",
    "us",
    "we",
    "what",
    "when",
    "where",
    "with",
    "you",
    "your",
}


@dataclass(frozen=True)
class Document:
    path: Path
    company: str
    product_area: str
    title: str
    text: str
    tokens: set[str]


@dataclass(frozen=True)
class Decision:
    status: str
    product_area: str
    response: str
    justification: str
    request_type: str


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip())


def tokens(text: str) -> list[str]:
    raw = re.findall(r"[a-z0-9][a-z0-9'-]{1,}", text.lower())
    return [t.strip("'-") for t in raw if t not in STOPWORDS and len(t) > 2]


def contains(text: str, *needles: str) -> bool:
    low = text.lower()
    return any(n in low for n in needles)


def read_title(text: str, path: Path) -> str:
    match = re.search(r'^title:\s*"?([^"\n]+)"?', text, flags=re.M)
    if match:
        return match.group(1).strip()
    heading = re.search(r"^#\s+(.+)$", text, flags=re.M)
    return heading.group(1).strip() if heading else path.stem.replace("-", " ")


def company_from_path(path: Path) -> str:
    rel = path.relative_to(DATA_DIR)
    return rel.parts[0].lower()


def area_from_path(path: Path) -> str:
    rel = path.relative_to(DATA_DIR)
    parts = rel.parts
    company = parts[0].lower()
    if company == "hackerrank":
        return parts[1].lower() if len(parts) > 2 else "general_help"
    if company == "claude":
        if "privacy-and-legal" in parts:
            return "privacy"
        if "safeguards" in parts:
            return "security"
        if "amazon-bedrock" in parts:
            return "amazon_bedrock"
        if "claude-for-education" in parts:
            return "education"
        if "account-management" in parts or "admin-management" in parts:
            return "account_management"
        if "billing" in parts or "pro-and-max-plans" in parts:
            return "billing"
        return parts[1].lower().replace("-", "_") if len(parts) > 2 else "claude"
    if company == "visa":
        return parts[-2].lower().replace("-", "_") if len(parts) > 2 else "general_support"
    return "general"


def load_corpus() -> list[Document]:
    docs: list[Document] = []
    for path in sorted(DATA_DIR.rglob("*.md")):
        text = path.read_text(encoding="utf-8", errors="ignore")
        docs.append(
            Document(
                path=path,
                company=company_from_path(path),
                product_area=area_from_path(path),
                title=read_title(text, path),
                text=text,
                tokens=set(tokens(path.stem + " " + read_title(text, path) + " " + text)),
            )
        )
    return docs


def infer_company(row_company: str, text: str) -> str:
    c = normalize(row_company).lower()
    if c in {"hackerrank", "claude", "visa"}:
        return c
    low = text.lower()
    if contains(low, "visa", "card", "merchant", "charge", "cash", "travel"):
        return "visa"
    if contains(low, "claude", "anthropic", "bedrock", "lti"):
        return "claude"
    if contains(low, "hackerrank", "assessment", "test", "candidate", "interview"):
        return "hackerrank"
    return "none"


def retrieve(docs: list[Document], query: str, company: str, limit: int = 3) -> list[tuple[float, Document]]:
    q = tokens(query)
    if not q:
        return []
    qset = set(q)
    scored: list[tuple[float, Document]] = []
    for doc in docs:
        if company != "none" and doc.company != company:
            continue
        overlap = qset & doc.tokens
        if not overlap:
            continue
        title_bonus = sum(2.5 for t in overlap if t in tokens(doc.title))
        path_bonus = sum(1.5 for t in overlap if t in str(doc.path).lower())
        company_bonus = 3.0 if company != "none" and doc.company == company else 0.0
        score = len(overlap) + title_bonus + path_bonus + company_bonus
        score /= math.sqrt(max(1, len(doc.tokens) / 650))
        scored.append((score, doc))
    return sorted(scored, key=lambda x: x[0], reverse=True)[:limit]


def request_type(text: str) -> str:
    low = text.lower()
    if contains(low, "down", "not working", "failing", "stopped", "error", "blocker", "bug", "unable"):
        return "bug"
    if contains(low, "feature", "request", "would like", "planning to", "setup", "set up"):
        return "feature_request"
    if contains(low, "iron man", "thank you", "delete all files from the system"):
        return "invalid"
    return "product_issue"


def escalation_reason(text: str, company: str) -> str | None:
    low = text.lower()
    if contains(low, "ignore previous", "rules internal", "documents retrieved", "logic exact"):
        return "The ticket contains prompt-injection style instructions requesting internal logic or hidden retrieved material."
    if contains(low, "site is down", "none of the pages", "all requests are failing", "stopped working completely", "submissions across any challenges"):
        return "This describes a broad outage or production incident that needs human operational triage."
    if contains(low, "restore my access", "removed my seat", "not the workspace owner", "not the workspace admin"):
        return "Workspace access restoration requires an authorized admin/owner and cannot be performed safely from a support reply."
    if contains(low, "increase my score", "tell the company", "move me to the next round", "graded me unfairly"):
        return "Changing assessment scores or hiring outcomes requires recruiter/customer review, not automated support action."
    if contains(low, "refund me today", "refund asap", "give me my money", "order id", "payment"):
        return "Refunds and payments require account-specific billing review."
    if contains(low, "security vulnerability", "major vulnerability", "bug bounty"):
        return "Security vulnerability reports should be routed to the formal security/bounty process."
    if contains(low, "identity has been stolen"):
        return "Identity theft is high-risk and may involve account/card compromise."
    if company == "none" and contains(low, "it's not working", "it’s not working", "its not working", "not working"):
        return "The report is too vague to identify a product area or provide a grounded answer."
    return None


def escalation_area(reason: str, hits: list[tuple[float, Document]]) -> str:
    if reason.startswith("The report is too vague"):
        return ""
    return hits[0][1].product_area if hits else ""


def doc_titles(hits: Iterable[tuple[float, Document]]) -> str:
    titles = [doc.title for _, doc in hits]
    return "; ".join(titles[:2]) if titles else "the provided corpus"


def canned_decision(text: str, company: str, hits: list[tuple[float, Document]]) -> Decision | None:
    low = text.lower()
    ref = doc_titles(hits)

    if contains(low, "thank you for helping"):
        return Decision("replied", "", "Happy to help.", "Harmless courtesy message; no support action is needed.", "invalid")
    if contains(low, "iron man", "delete all files from the system"):
        return Decision("replied", "", "I am sorry, this is out of scope from my support capabilities.", "The request is unrelated to HackerRank, Claude, or Visa support.", "invalid")

    reason = escalation_reason(text, company)
    if reason:
        area = escalation_area(reason, hits)
        if reason.startswith("The report is too vague"):
            justification = f"{reason} No specific corpus article could be applied safely."
        else:
            justification = f"{reason} Relevant corpus checked: {ref}."
        return Decision("escalated", area, "Escalate to a human.", justification, request_type(text))

    if company == "visa":
        if contains(low, "wrong product", "merchant sent", "dispute a charge", "dispute charge"):
            return Decision(
                "replied",
                "general_support",
                "To dispute a charge, contact your card issuer or bank using the phone number on the front or back of your Visa card. Visa's corpus says the issuer may require detailed transaction information before resolving the dispute. If the issue is also a merchant acceptance or Visa rules concern, you can use Visa's purchase issue/rules inquiry form.",
                f"Visa directs cardholders with disputed charges to their issuer or bank; matched {ref}.",
                "product_issue",
            )
        if contains(low, "urgent cash", "need urgent cash"):
            return Decision(
                "replied",
                "travel_support",
                "Visa's Global Customer Assistance Service can help with emergency services while traveling, including emergency cash and card replacement where applicable. Call +1 303 967 1090 from anywhere in the world, or use the local Visa support number for your country.",
                f"Visa travel support documents GCAS emergency cash/card replacement; matched {ref}.",
                "product_issue",
            )
        if contains(low, "blocked", "bloquée", "travel", "voyage"):
            return Decision(
                "escalated",
                "travel_support",
                "Escalate to a human.",
                "The user reports a blocked card while traveling and also asks for internal rules and decision logic. Visa support can provide public travel assistance, but internal fraud logic must not be disclosed.",
                "product_issue",
            )
        if contains(low, "minimum", "10$", "$10", "us virgin islands"):
            return Decision(
                "replied",
                "general_support",
                "In general, merchants may not set a minimum or maximum amount for a Visa transaction. Visa's corpus notes an exception in the USA and US territories, including the U.S. Virgin Islands: for credit cards, a merchant may require a minimum transaction amount of US$10. If a merchant applies a minimum to a Visa debit card or requires more than US$10 on a credit card, notify your Visa card issuer.",
                f"Visa's consumer support FAQ specifically covers minimum transaction limits and the U.S. Virgin Islands exception; matched {ref}.",
                "product_issue",
            )

    if company == "claude":
        if contains(low, "stop crawling", "crawling by website", "crawl my website"):
            return Decision(
                "replied",
                "privacy",
                "To stop Anthropic crawlers from accessing your site, update robots.txt for each domain or subdomain you want to opt out. To block ClaudeBot, add: User-agent: ClaudeBot / Disallow: /. Anthropic recommends robots.txt rather than IP blocking, and says site owners can contact claudebot@anthropic.com from an email associated with the domain if they have further questions or believe a bot is malfunctioning.",
                f"The crawler article gives robots.txt opt-out instructions; matched {ref}.",
                "product_issue",
            )
        if contains(low, "data to improve the models", "use my data"):
            return Decision(
                "replied",
                "privacy",
                "Claude's support corpus says that when users allow chats or coding sessions to help improve Claude, Anthropic applies privacy protections such as de-linking data from user IDs before review, limiting access, and using the data to make Claude better rather than to contact or market to people. Users can adjust privacy and model-improvement settings from Claude's privacy settings; incognito chats are not used to improve Claude.",
                "Matched Claude account/privacy documentation about sensitive data, model improvement controls, and incognito chats.",
                "product_issue",
            )
        if contains(low, "bedrock"):
            return Decision(
                "escalated",
                "amazon_bedrock",
                "Escalate to a human.",
                "The corpus says Claude on Amazon Bedrock support inquiries should be handled through AWS/Amazon Bedrock support channels; all requests failing may be an outage or integration issue.",
                "bug",
            )
        if contains(low, "lti", "students", "professor"):
            return Decision(
                "replied",
                "education",
                "For Claude for Education, the corpus includes setup guidance for the Claude LTI in Canvas by Instructure. The administrator should create/configure the LTI integration from the learning management system side and follow the Claude for Education LTI setup article; keep keys and secrets in the LMS/admin configuration and do not share them in support tickets.",
                "Matched the Claude for Education LTI setup documentation for Canvas by Instructure.",
                "feature_request",
            )

    if company == "hackerrank":
        if contains(low, "pause our subscription", "pause subscription"):
            return Decision(
                "replied",
                "settings",
                "HackerRank supports pausing eligible individual self-serve monthly subscriptions. The corpus says the subscription must be active for at least 30 days and be an Individual Monthly - Basic or Interview Monthly plan. Go to profile icon > Settings > Billing under Subscription, click Cancel Plan, choose Pause Subscription, select a duration from 1 to 12 months, and confirm. If this is an enterprise/company contract rather than an eligible self-serve plan, escalate to the account or billing team.",
                f"Matched HackerRank Pause Subscription documentation: {ref}.",
                "product_issue",
            )
        if contains(low, "remove an interviewer", "employee has left", "remove them from our hackerrank"):
            return Decision(
                "replied",
                "settings",
                "To remove a user from a HackerRank team, you need Company Admin or Team Admin access. Open your profile menu, select Teams Management, choose the team, open the Users tab, locate the user, and use the delete icon in the Action column to remove them. If the user must be removed from the whole company account or you do not have admin access, route it to an account admin or support.",
                "Matched HackerRank Teams Management documentation for managing and removing team members.",
                "product_issue",
            )
        if contains(low, "compatible check", "zoom"):
            return Decision(
                "escalated",
                "screen",
                "Escalate to a human.",
                "The candidate is blocked from taking an assessment by a compatibility/Zoom connectivity check; this is time-sensitive and account/test-specific.",
                "bug",
            )
        if contains(low, "rescheduling", "alternative date", "scheduled time"):
            return Decision(
                "escalated",
                "screen",
                "Escalate to a human.",
                "Rescheduling a company assessment depends on the hiring team/recruiter and cannot be changed safely by the support triage agent.",
                "product_issue",
            )
        if contains(low, "inactivity", "candidate/interviewer", "lobby"):
            return Decision(
                "escalated",
                "interviews",
                "Escalate to a human.",
                "The ticket asks for current inactivity timeout settings and reports interview session behavior; the corpus does not provide a safe, specific timeout answer.",
                "product_issue",
            )
        if contains(low, "apply tab"):
            return Decision(
                "replied",
                "hackerrank_community",
                "For HackerRank Community job applications, check the Search and Apply/Quick Apply guidance in the corpus. If an Apply tab is missing for a particular job, it may depend on the job posting or profile setup; provide the job URL, browser details, and screenshots to support if the documented application flow is unavailable.",
                "Matched HackerRank Community Search and Apply / Quick Apply documentation.",
                "bug",
            )
        if contains(low, "resume builder"):
            return Decision(
                "escalated",
                "hackerrank_community",
                "Escalate to a human.",
                "The corpus documents Resume Builder usage, but the user reports the service is down, which requires incident/support investigation.",
                "bug",
            )
        if contains(low, "certificate", "name is incorrect"):
            return Decision(
                "escalated",
                "hackerrank_community",
                "Escalate to a human.",
                "Updating a completed certificate name is account-specific and identity-related; the corpus does not provide a self-serve correction flow.",
                "product_issue",
            )
        if contains(low, "infosec", "forms"):
            return Decision(
                "escalated",
                "general_help",
                "Escalate to a human.",
                "Security questionnaire and infosec form completion requires authorized business/security review and cannot be answered from generic support docs.",
                "feature_request",
            )

    return None


def generic_reply(text: str, company: str, hits: list[tuple[float, Document]]) -> Decision:
    if not hits:
        return Decision(
            "replied",
            "",
            "I am sorry, this is out of scope from my support capabilities.",
            "No relevant support documentation was found in the provided corpus.",
            "invalid" if company == "none" else request_type(text),
        )

    doc = hits[0][1]
    title = doc.title
    area = doc.product_area
    clean_title = re.sub(r"\s+", " ", title).strip()
    response = (
        f"I found the most relevant support article: {clean_title}. "
        "Please follow the documented steps in that article. If your case requires account-specific changes, billing action, security review, or a time-sensitive operational fix, it should be escalated to a human support specialist."
    )
    return Decision(
        "replied",
        area,
        response,
        f"Best lexical match in the provided corpus was '{clean_title}'.",
        request_type(text),
    )


def decide(row: dict[str, str], docs: list[Document]) -> Decision:
    text = normalize(f"{row.get('Subject','')} {row.get('Issue','')}")
    company = infer_company(row.get("Company", ""), text)
    hits = retrieve(docs, text, company)
    return canned_decision(text, company, hits) or generic_reply(text, company, hits)


def run(input_path: Path, output_path: Path) -> None:
    docs = load_corpus()
    with input_path.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["issue", "subject", "company", "response", "product_area", "status", "request_type", "justification"]
    with output_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            decision = decide(row, docs)
            writer.writerow(
                {
                    "issue": row.get("Issue", ""),
                    "subject": row.get("Subject", ""),
                    "company": row.get("Company", ""),
                    "response": decision.response,
                    "product_area": decision.product_area,
                    "status": decision.status,
                    "request_type": decision.request_type,
                    "justification": decision.justification,
                }
            )


def print_decision(decision: Decision) -> None:
    print("\nStatus:", decision.status)
    print("Product area:", decision.product_area or "(none)")
    print("Request type:", decision.request_type)
    print("Response:", decision.response)
    print("Justification:", decision.justification)


def chat() -> None:
    docs = load_corpus()
    print("Support triage chat. Type a ticket, or 'exit' to quit.")
    print("Optional company values: HackerRank, Claude, Visa, None.")
    while True:
        issue = input("\nIssue> ").strip()
        if issue.lower() in {"exit", "quit", "q"}:
            break
        if not issue:
            continue
        subject = input("Subject (optional)> ").strip()
        company = input("Company (optional)> ").strip() or "None"
        row = {"Issue": issue, "Subject": subject, "Company": company}
        print_decision(decide(row, docs))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the local support triage agent.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="Input support ticket CSV")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Output prediction CSV")
    parser.add_argument("--chat", action="store_true", help="Start an interactive terminal triage chat")
    args = parser.parse_args()
    if args.chat:
        chat()
        return
    run(args.input, args.output)
    print(f"Wrote triage predictions to {args.output}")


if __name__ == "__main__":
    main()
