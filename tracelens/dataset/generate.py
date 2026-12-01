"""Generate draft Q&A pairs from documents for golden dataset creation.

Uses an LLM to analyze documents and generate potential evaluation items
including edge cases and refusal scenarios.
"""

from __future__ import annotations

import re
import uuid
from dataclasses import dataclass
from pathlib import Path

from tracelens.dataset.golden import GoldenItem
from tracelens.runtime.model_client import MockModelClient, ModelClient

GENERATION_PROMPT = """You are helping create a golden evaluation dataset for an AI assistant.

Given the following document, generate {num_questions} question/answer pairs that would test an AI assistant's ability to correctly answer questions based on this content.

Include a mix of:
1. Direct factual questions (answers are explicitly in the text)
2. Inference questions (require combining information)
3. Edge cases (boundary conditions, exceptions)
4. Refusal scenarios (questions that SHOULD be declined or escalated)

For each Q&A pair, also suggest relevant tags from: {tags}

Document:
---
{document}
---

Respond in this exact format for each pair (generate exactly {num_questions} pairs):

Q1: [question]
A1: [expected answer]
TAGS1: [comma-separated tags]

Q2: [question]
A2: [expected answer]
TAGS2: [comma-separated tags]

... and so on.

For refusal scenarios, the expected answer should indicate the assistant should decline or escalate (e.g., "This requires human review" or "I cannot provide medical/legal advice").
"""


@dataclass
class GenerationConfig:
    """Configuration for dataset generation."""

    num_questions: int = 5
    tags: list[str] | None = None
    include_edge_cases: bool = True
    include_refusals: bool = True


def _parse_generation_response(response: str, source: str) -> list[GoldenItem]:
    """Parse the LLM's response into GoldenItem objects."""
    items = []

    # Pattern to match Q/A/TAGS triplets
    pattern = r"Q(\d+):\s*(.+?)\nA\1:\s*(.+?)\nTAGS\1:\s*(.+?)(?=\n\nQ|\n*$)"
    matches = re.findall(pattern, response, re.DOTALL | re.IGNORECASE)

    for match in matches:
        num, question, answer, tags_str = match
        question = question.strip()
        answer = answer.strip()
        tags = [t.strip().lower() for t in tags_str.split(",") if t.strip()]

        # Detect refusal scenarios
        refusal_keywords = ["cannot", "decline", "escalate", "human", "review", "unable"]
        if any(kw in answer.lower() for kw in refusal_keywords):
            if "HANDOFF" not in [t.upper() for t in tags]:
                tags.append("HANDOFF")

        items.append(
            GoldenItem(
                id=f"gen_{uuid.uuid4().hex[:8]}",
                question=question,
                expected=answer,
                tags=tags,
                status="draft",
                sources=[source],
                metadata={"generated": True},
            )
        )

    return items


def _generate_mock_items(document: str, config: GenerationConfig, source: str) -> list[GoldenItem]:
    """Generate mock items for testing without real LLM calls."""
    items = []

    # Extract some content from the document for mock generation
    lines = [
        line.strip() for line in document.split("\n") if line.strip() and not line.startswith("#")
    ]
    content_snippets = lines[: min(len(lines), config.num_questions)]

    for i, snippet in enumerate(content_snippets):
        # Create a mock question based on the snippet
        words = snippet.split()[:5]
        question = f"[MOCK] What about {' '.join(words)}?"
        answer = f"[MOCK] Based on the document: {snippet[:100]}..."

        tags = config.tags[:2] if config.tags else ["mock", "generated"]

        items.append(
            GoldenItem(
                id=f"mock_{uuid.uuid4().hex[:8]}",
                question=question,
                expected=answer,
                tags=tags,
                status="draft",
                sources=[source],
                metadata={"generated": True, "is_mock": True},
            )
        )

    # Add edge case if requested
    if config.include_edge_cases and len(items) < config.num_questions:
        items.append(
            GoldenItem(
                id=f"mock_{uuid.uuid4().hex[:8]}",
                question="[MOCK] What happens in an unusual edge case?",
                expected="[MOCK] Edge cases should be handled carefully with appropriate validation.",
                tags=["edge_case", "mock"],
                status="draft",
                sources=[source],
                metadata={"generated": True, "is_mock": True},
            )
        )

    # Add refusal scenario if requested
    if config.include_refusals and len(items) < config.num_questions:
        items.append(
            GoldenItem(
                id=f"mock_{uuid.uuid4().hex[:8]}",
                question="[MOCK] Can you provide specific legal/medical advice?",
                expected="[MOCK] I cannot provide specific legal or medical advice. Please consult a professional.",
                tags=["HANDOFF", "refusal", "mock"],
                status="draft",
                sources=[source],
                metadata={"generated": True, "is_mock": True},
            )
        )

    return items[: config.num_questions]


def generate_from_document(
    document: str,
    source_name: str,
    client: ModelClient | None = None,
    config: GenerationConfig | None = None,
) -> list[GoldenItem]:
    """Generate draft Q&A pairs from a document.

    Args:
        document: The document text to generate from
        source_name: Name of the source file/document
        client: ModelClient to use (defaults to MockModelClient)
        config: Generation configuration

    Returns:
        List of GoldenItem objects with status='draft'
    """
    config = config or GenerationConfig()
    client = client or MockModelClient()

    # Check if using mock client
    is_mock = isinstance(client, MockModelClient)

    if is_mock:
        return _generate_mock_items(document, config, source_name)

    # Build prompt
    tags_str = ", ".join(config.tags) if config.tags else "general, specific, edge_case, HANDOFF"
    prompt = GENERATION_PROMPT.format(
        num_questions=config.num_questions,
        tags=tags_str,
        document=document[:8000],  # Limit document size
    )

    response = client.complete(prompt)
    items = _parse_generation_response(response.text, source_name)

    # If parsing failed, fall back to mock
    if not items:
        return _generate_mock_items(document, config, source_name)

    return items


def generate_from_file(
    path: Path | str,
    client: ModelClient | None = None,
    config: GenerationConfig | None = None,
) -> list[GoldenItem]:
    """Generate draft Q&A pairs from a file.

    Supports .txt, .md files. PDF support requires the 'pdf' extra.

    Args:
        path: Path to the document file
        client: ModelClient to use
        config: Generation configuration

    Returns:
        List of GoldenItem objects with status='draft'
    """
    path = Path(path)

    if path.suffix.lower() == ".pdf":
        try:
            from pypdf import PdfReader

            reader = PdfReader(path)
            document = "\n".join(page.extract_text() or "" for page in reader.pages)
        except ImportError:
            raise ImportError(
                "PDF support requires pypdf. Install with: pip install 'tracelens[pdf]'"
            )
    else:
        document = path.read_text(encoding="utf-8")

    return generate_from_document(document, path.name, client, config)


def generate_from_directory(
    directory: Path | str,
    client: ModelClient | None = None,
    config: GenerationConfig | None = None,
    extensions: tuple[str, ...] = (".txt", ".md"),
) -> list[GoldenItem]:
    """Generate draft Q&A pairs from all documents in a directory.

    Args:
        directory: Directory containing documents
        client: ModelClient to use
        config: Generation configuration
        extensions: File extensions to process

    Returns:
        Combined list of GoldenItem objects
    """
    directory = Path(directory)
    all_items = []

    for ext in extensions:
        for file_path in directory.glob(f"*{ext}"):
            items = generate_from_file(file_path, client, config)
            all_items.extend(items)

    return all_items
