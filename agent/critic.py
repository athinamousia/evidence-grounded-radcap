"""Critic: checks each claim in a draft caption against the image."""
from agent.llm import CRITIC_MODEL, client, image_block
from agent.schemas import Caption, CriticResult

SYSTEM = """You verify claims about a radiology image (research prototype).
For each claim return a verdict:
- supported: clearly visible in the query image
- unsupported: not visible in the image, contradicted, or only plausible because similar cases mention it
- uncertain: cannot tell at this resolution
Retrieved captions describe OTHER images. They are not evidence of what THIS image shows.
Be strict: a claim that only comes from retrieved captions must be unsupported unless you can see it."""


def critique(image_path: str, caption: Caption, retrieved: list[dict]) -> tuple[CriticResult, int]:
    claims = "\n".join(f"{i + 1}. {c.text} (source: {c.source}; evidence: {c.evidence})"
                       for i, c in enumerate(caption.claims))
    cases = "\n".join(f"#{r['rank']} (sim {r['similarity']}): {r['caption']}" for r in retrieved) or "none"
    content = [image_block(image_path),
               {"type": "text", "text": f"Claims to verify:\n{claims}\n\nRetrieved captions (other images):\n{cases}"}]
    resp = client.messages.create(
        model=CRITIC_MODEL, max_tokens=1500, system=SYSTEM,
        tools=[{"name": "verdicts", "description": "Return a verdict per claim.",
                "input_schema": CriticResult.model_json_schema()}],
        tool_choice={"type": "tool", "name": "verdicts"},
        messages=[{"role": "user", "content": content}])
    block = next(b for b in resp.content if b.type == "tool_use")
    return CriticResult.model_validate(block.input), resp.usage.input_tokens + resp.usage.output_tokens
