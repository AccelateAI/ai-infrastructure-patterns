"""
Multi-model router — route requests to the cheapest model that meets quality requirements.

Strategy: classify request complexity, then route to the appropriate tier.
- Simple factual queries → cheap fast model (gpt-4o-mini)
- Complex reasoning / long context → powerful model (gpt-4o, claude-opus)
- Code generation → code-specialized model

This is the pattern that can 10× your LLM cost efficiency without sacrificing quality.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from enum import Enum
from typing import Any

import openai

_client = openai.AsyncOpenAI()


class Complexity(str, Enum):
    SIMPLE = "simple"      # factual lookup, classification, short extraction
    MODERATE = "moderate"  # multi-step reasoning, summarization
    COMPLEX = "complex"    # code gen, long-context analysis, math


@dataclass
class RoutingDecision:
    complexity: Complexity
    model: str
    reasoning: str


MODEL_TIERS = {
    Complexity.SIMPLE: "gpt-4o-mini",
    Complexity.MODERATE: "gpt-4o-mini",
    Complexity.COMPLEX: "gpt-4o",
}

# Override per task type if needed
TASK_TYPE_OVERRIDES: dict[str, str] = {
    "code_generation": "gpt-4o",
    "math": "gpt-4o",
}


async def classify_complexity(query: str, context_length: int = 0) -> RoutingDecision:
    """Use a cheap model to classify complexity before routing to an expensive one."""
    # Heuristic fast path — avoid LLM call for obvious cases
    if context_length > 8000:
        return RoutingDecision(
            complexity=Complexity.COMPLEX,
            model=MODEL_TIERS[Complexity.COMPLEX],
            reasoning="Long context requires high-capacity model",
        )
    if len(query.split()) < 15 and "?" in query:
        return RoutingDecision(
            complexity=Complexity.SIMPLE,
            model=MODEL_TIERS[Complexity.SIMPLE],
            reasoning="Short factual query — cheap model sufficient",
        )

    response = await _client.chat.completions.create(
        model="gpt-4o-mini",  # always use cheap model for routing
        messages=[
            {
                "role": "system",
                "content": """Classify this query's complexity. Return JSON only.
Categories:
- simple: factual lookup, yes/no, short extraction
- moderate: multi-step reasoning, summarization, comparison
- complex: code generation, mathematical reasoning, long document analysis

Return: {"complexity": "simple|moderate|complex", "reasoning": "<one sentence>"}""",
            },
            {"role": "user", "content": query},
        ],
        response_format={"type": "json_object"},
        max_tokens=64,
        temperature=0,
    )

    data = json.loads(response.choices[0].message.content or "{}")
    complexity = Complexity(data.get("complexity", "moderate"))
    return RoutingDecision(
        complexity=complexity,
        model=MODEL_TIERS[complexity],
        reasoning=data.get("reasoning", ""),
    )


async def routed_complete(query: str, context: str = "", **kwargs: Any) -> dict:
    """Complete a query using the model tier matched to its complexity."""
    decision = await classify_complexity(query, context_length=len(context.split()))

    messages = []
    if context:
        messages.append({"role": "system", "content": f"Context:\n{context}"})
    messages.append({"role": "user", "content": query})

    response = await _client.chat.completions.create(
        model=decision.model,
        messages=messages,
        **kwargs,
    )

    return {
        "content": response.choices[0].message.content,
        "model_used": decision.model,
        "complexity": decision.complexity.value,
        "routing_reasoning": decision.reasoning,
        "input_tokens": response.usage.prompt_tokens,
        "output_tokens": response.usage.completion_tokens,
    }
