"""
Rule Validation for Hotspot Agent.

Provides structured rule discovery with:
- Confidence calculation based on evidence
- Automatic categorization
- Threshold-based saving (rules vs questions)
"""

import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

logger = logging.getLogger(__name__)


class RuleCategory(Enum):
    """Categories for discovered rules."""
    NAMING = "naming"                  # File/function/variable naming conventions
    ARCHITECTURE = "architecture"      # Code organization and structure
    PATTERNS = "patterns"              # Design patterns (factory, singleton, etc.)
    ERROR_HANDLING = "error_handling"  # How errors are handled
    TESTING = "testing"                # Testing conventions
    SECURITY = "security"              # Security patterns
    LOGGING = "logging"                # Logging conventions
    DOCUMENTATION = "documentation"    # Documentation patterns
    IMPORTS = "imports"                # Import organization
    TYPING = "typing"                  # Type annotation patterns
    API = "api"                        # API design patterns
    DATABASE = "database"              # Database patterns


class ConfidenceLevel(Enum):
    """Confidence levels for rules."""
    HIGH = "high"      # >= 0.8, auto-save as confirmed rule
    MEDIUM = "medium"  # 0.5-0.8, save as question for review
    LOW = "low"        # < 0.5, do not save


@dataclass
class Evidence:
    """Evidence supporting a rule."""
    file_path: str
    line_start: int
    line_end: int
    snippet: str
    explanation: str = ""

    def to_dict(self) -> dict:
        return {
            "file_path": self.file_path,
            "line_start": self.line_start,
            "line_end": self.line_end,
            "snippet": self.snippet[:500],  # Limit snippet length
            "explanation": self.explanation,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Evidence":
        return cls(
            file_path=data.get("file_path", ""),
            line_start=data.get("line_start", 0),
            line_end=data.get("line_end", 0),
            snippet=data.get("snippet", ""),
            explanation=data.get("explanation", ""),
        )


@dataclass
class RuleCandidate:
    """
    A potential rule before validation.

    Confidence is calculated based on:
    - Number of evidence examples
    - Consistency of evidence
    - Presence of counter-examples
    """
    title: str
    text: str
    category: RuleCategory
    evidence: list[Evidence] = field(default_factory=list)
    counter_examples: list[Evidence] = field(default_factory=list)
    scope: str = "global"
    llm_confidence: float = 0.5  # Confidence from LLM

    @property
    def evidence_count(self) -> int:
        return len(self.evidence)

    @property
    def confidence(self) -> float:
        """
        Calculate confidence based on evidence.

        Confidence factors:
        - Base from LLM assessment (0.3 weight)
        - Evidence count bonus (0.4 weight)
        - Counter-example penalty
        - Consistency bonus
        """
        if self.evidence_count == 0:
            return min(self.llm_confidence * 0.5, 0.3)

        # Base confidence from LLM (30% weight)
        base = self.llm_confidence * 0.3

        # Evidence count bonus (40% weight)
        # 1 example = 0.1, 2 = 0.2, 3 = 0.3, 4+ = 0.4
        evidence_score = min(self.evidence_count / 10, 0.4)

        # Consistency bonus (20% weight)
        # If all evidence is from similar file types or patterns
        consistency_bonus = 0.2 if self._is_consistent() else 0.1

        # Counter-example penalty (up to -0.3)
        counter_penalty = min(len(self.counter_examples) * 0.1, 0.3)

        # Calculate final confidence
        confidence = base + evidence_score + consistency_bonus - counter_penalty

        # Clamp to valid range
        return max(0.0, min(1.0, confidence))

    def _is_consistent(self) -> bool:
        """Check if evidence is internally consistent."""
        if len(self.evidence) < 2:
            return False

        # Check if evidence comes from files with similar patterns
        file_patterns = set()
        for e in self.evidence:
            # Extract directory pattern
            parts = e.file_path.split("/")
            if len(parts) > 1:
                file_patterns.add(parts[-2] if len(parts) > 1 else parts[0])

        # If evidence comes from diverse locations, it's more consistent
        return len(file_patterns) >= 2

    @property
    def confidence_level(self) -> ConfidenceLevel:
        """Get confidence level classification."""
        conf = self.confidence
        if conf >= 0.8:
            return ConfidenceLevel.HIGH
        elif conf >= 0.5:
            return ConfidenceLevel.MEDIUM
        return ConfidenceLevel.LOW

    def should_save_as_rule(self) -> bool:
        """Check if this should be saved as a confirmed rule."""
        return (
            self.confidence >= 0.8 and
            self.evidence_count >= 3
        )

    def should_save_as_question(self) -> bool:
        """Check if this should be saved as a question for review."""
        return (
            0.5 <= self.confidence < 0.8 or
            (self.confidence >= 0.8 and self.evidence_count < 3)
        )

    def to_rule_dict(self) -> dict:
        """Convert to dictionary for saving as rule."""
        return {
            "title": self.title,
            "text": self.text,
            "category": self.category.value,
            "confidence": self.confidence,
            "evidence": [e.to_dict() for e in self.evidence],
            "scope": self.scope,
        }

    def to_question_dict(self) -> dict:
        """Convert to dictionary for saving as question."""
        confidence_note = ""
        if self.confidence >= 0.8:
            confidence_note = f" (High confidence {self.confidence:.2f} but only {self.evidence_count} examples)"
        else:
            confidence_note = f" (Confidence: {self.confidence:.2f})"

        return {
            "text": f"Potential rule needs verification: {self.title}{confidence_note}",
            "context": f"{self.text}\n\nCategory: {self.category.value}\nEvidence count: {self.evidence_count}",
            "examples": [
                {"file_path": e.file_path, "snippet": e.snippet[:200]}
                for e in self.evidence[:3]
            ],
            "priority": "high" if self.confidence >= 0.7 else "medium",
        }


class RuleValidator:
    """
    Validates and processes rule candidates.

    Processing logic:
    - High confidence (>=0.8) with 3+ evidence -> auto-save as rule
    - Medium confidence (0.5-0.8) -> save as question for review
    - Low confidence (<0.5) -> discard
    """

    MIN_EVIDENCE_FOR_HIGH_CONFIDENCE = 3
    HIGH_CONFIDENCE_THRESHOLD = 0.8
    MEDIUM_CONFIDENCE_THRESHOLD = 0.5

    def __init__(self):
        """Initialize rule validator."""
        self.processed_rules: list[RuleCandidate] = []
        self.rules_saved = 0
        self.questions_saved = 0
        self.discarded = 0

    def process_candidate(self, candidate: RuleCandidate) -> dict:
        """
        Process a rule candidate and determine action.

        Args:
            candidate: The rule candidate to process

        Returns:
            dict with 'action' (save_rule, save_question, discard, needs_evidence)
            and relevant data
        """
        self.processed_rules.append(candidate)

        if candidate.should_save_as_rule():
            self.rules_saved += 1
            return {
                "action": "save_rule",
                "data": candidate.to_rule_dict(),
            }
        elif candidate.should_save_as_question():
            self.questions_saved += 1
            return {
                "action": "save_question",
                "data": candidate.to_question_dict(),
            }
        elif candidate.confidence >= 0.5 and candidate.evidence_count < self.MIN_EVIDENCE_FOR_HIGH_CONFIDENCE:
            # Could be high confidence with more evidence
            return {
                "action": "needs_evidence",
                "data": {
                    "title": candidate.title,
                    "current_evidence": candidate.evidence_count,
                    "needed": self.MIN_EVIDENCE_FOR_HIGH_CONFIDENCE,
                },
            }
        else:
            self.discarded += 1
            return {
                "action": "discard",
                "reason": f"Low confidence ({candidate.confidence:.2f}) with {candidate.evidence_count} evidence",
            }

    def create_candidate_from_llm_output(self, rule_data: dict) -> Optional[RuleCandidate]:
        """
        Create a RuleCandidate from LLM output.

        Args:
            rule_data: Dict with title, text, confidence, category, evidence, scope

        Returns:
            RuleCandidate or None if invalid data
        """
        if not rule_data.get("title") or not rule_data.get("text"):
            return None

        # Parse category
        category_str = rule_data.get("category", "patterns")
        try:
            category = RuleCategory(category_str)
        except ValueError:
            category = RuleCategory.PATTERNS

        # Parse evidence
        evidence = []
        for e in rule_data.get("evidence", []):
            if isinstance(e, dict):
                evidence.append(Evidence.from_dict(e))

        return RuleCandidate(
            title=rule_data["title"],
            text=rule_data["text"],
            category=category,
            evidence=evidence,
            scope=rule_data.get("scope", "global"),
            llm_confidence=rule_data.get("confidence", 0.5),
        )

    def get_stats(self) -> dict:
        """Get validation statistics."""
        return {
            "total_processed": len(self.processed_rules),
            "rules_saved": self.rules_saved,
            "questions_saved": self.questions_saved,
            "discarded": self.discarded,
        }


def categorize_rule(title: str, text: str) -> RuleCategory:
    """
    Attempt to categorize a rule based on its content.

    Args:
        title: Rule title
        text: Rule text

    Returns:
        Best matching RuleCategory
    """
    combined = f"{title} {text}".lower()

    # Keyword-based categorization
    category_keywords = {
        RuleCategory.NAMING: ["name", "naming", "convention", "prefix", "suffix", "case"],
        RuleCategory.ARCHITECTURE: ["structure", "folder", "directory", "module", "organization", "layer"],
        RuleCategory.ERROR_HANDLING: ["error", "exception", "try", "catch", "throw", "handle"],
        RuleCategory.TESTING: ["test", "spec", "mock", "fixture", "assert", "expect"],
        RuleCategory.SECURITY: ["auth", "security", "permission", "token", "encrypt", "sanitize"],
        RuleCategory.LOGGING: ["log", "logger", "debug", "info", "warn", "error level"],
        RuleCategory.DOCUMENTATION: ["comment", "docstring", "document", "readme", "jsdoc"],
        RuleCategory.IMPORTS: ["import", "require", "from", "module import"],
        RuleCategory.TYPING: ["type", "typing", "annotation", "interface", "generic"],
        RuleCategory.API: ["endpoint", "route", "api", "request", "response", "http"],
        RuleCategory.DATABASE: ["database", "query", "model", "schema", "migration", "orm"],
    }

    best_match = RuleCategory.PATTERNS
    best_score = 0

    for category, keywords in category_keywords.items():
        score = sum(1 for kw in keywords if kw in combined)
        if score > best_score:
            best_score = score
            best_match = category

    return best_match
