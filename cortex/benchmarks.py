"""Built-in synthetic knowledge corpus and evaluation benchmark suite."""
from __future__ import annotations

from .eval import EvalCase

SYNTHETIC_DOCUMENTS = (
    {
        "source": "refund-policy.md",
        "text": (
            "# Refund Policy\n"
            "## Eligibility\n"
            "Refund requests must be submitted within thirty days of purchase and require a valid order number.\n"
            "## Processing\n"
            "Approved refunds are credited to the original payment method within five business days."
        ),
    },
    {
        "source": "security-guide.md",
        "text": (
            "# Security Guide\n"
            "## API Keys\n"
            "Rotate API keys every ninety days and never commit secrets to source control.\n"
            "## Authentication\n"
            "All administrative endpoints require single sign-on with multi-factor authentication."
        ),
    },
    {
        "source": "deployment.md",
        "text": (
            "# Deployment Runbook\n"
            "## Rollouts\n"
            "Production services deploy using blue-green rollouts with automated health checks.\n"
            "## Rollbacks\n"
            "If error rates exceed two percent for three minutes, trigger an immediate rollback."
        ),
    },
)

SYNTHETIC_EVAL_CASES = (
    EvalCase(question="How many days to request a refund with an order number?", expected_sources=["refund-policy.md"]),
    EvalCase(question="How often should API keys be rotated?", expected_sources=["security-guide.md"]),
    EvalCase(question="When should a deployment rollback happen?", expected_sources=["deployment.md"]),
    EvalCase(question="What is the lunar gravity of Europa?", expect_abstain=True),
)
