"""Plan-act-observe loop with retrieval, critic, revision, and routing.

    ANTHROPIC_API_KEY=... python -m agent.loop data/images/test/<file>.jpg
"""
import json
import os
import sys
import time

from pydantic import ValidationError

from agent.critic import critique
from agent.llm import MODEL, client, image_block
from agent.schemas import Caption
from tools.retrieve import retrieve

MAX_STEPS = 8
MAX_REVISIONS = 1
SIM_THRESHOLD = float(os.environ.get("SIM_THRESHOLD", "0.5"))  # calibrate on your data (Day 10)
LOG_PATH = "logs/trace.jsonl"

SYSTEM = """You write evidence-backed captions for radiology images (research prototype, not for clinical use).
Workflow: view_image, then retrieve_similar (if available), then submit_caption.
Rules:
- Break the caption into atomic claims. Each claim needs a source (image / retrieved / both) and evidence.
- Similar cases are DIFFERENT images. Use them for terminology and context, but only include a finding
  if you can see it in this image.
- State modality and anatomy. Avoid diagnoses unless clearly visible.
- Set needs_human_review=true (with a reason) if retrieval is weak, the image is unclear, or you are unsure."""

TOOLS = [
    {"name": "view_image", "description": "Look at the query image.",
     "input_schema": {"type": "object", "properties": {}}},
    {"name": "retrieve_similar",
     "description": "Find captions of the most similar images in the reference set (with similarity scores).",
     "input_schema": {"type": "object", "properties": {"k": {"type": "integer", "default": 3}}}},
    {"name": "submit_caption", "description": "Submit the final structured caption. Ends the run.",
     "input_schema": Caption.model_json_schema()},
]


def log(event: dict) -> None:
    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
    with open(LOG_PATH, "a") as f:
        f.write(json.dumps({"t": time.time(), **event}, default=str) + "\n")


def _result(image_path, cap, crit, state, extra_reasons=()):
    reasons = list(extra_reasons)
    if cap is not None:
        if cap.needs_human_review:
            reasons.append(cap.review_reason or "model requested review")
        if crit and any(v.verdict == "unsupported" for v in crit.verdicts):
            reasons.append("critic: unsupported claims remain")
    if state["retrieved"] and state["retrieved"][0]["similarity"] < SIM_THRESHOLD:
        reasons.append(f"weak retrieval (top similarity {state['retrieved'][0]['similarity']})")
    out = {"image": image_path, "caption": cap.model_dump() if cap else None,
           "critic": crit.model_dump() if crit else None, "retrieved": state["retrieved"],
           "needs_human_review": bool(reasons), "review_reasons": reasons,
           "steps": state["steps"], "tokens": state["tokens"], "revisions": state["revisions"]}
    log({"event": "final", **out})
    return out


def run_case(image_path: str, use_retrieval: bool = True, use_critic: bool = True) -> dict:
    tools = [t for t in TOOLS if use_retrieval or t["name"] != "retrieve_similar"]
    messages = [{"role": "user", "content": "Caption the image for this case. Start with view_image."}]
    state = {"retrieved": [], "steps": 0, "tokens": 0, "revisions": 0}

    for step in range(MAX_STEPS):
        state["steps"] = step + 1
        resp = client.messages.create(model=MODEL, max_tokens=2000, system=SYSTEM,
                                      tools=tools, messages=messages)
        state["tokens"] += resp.usage.input_tokens + resp.usage.output_tokens
        messages.append({"role": "assistant", "content": resp.content})
        calls = [b for b in resp.content if b.type == "tool_use"]
        if not calls:
            messages.append({"role": "user", "content": "Call submit_caption to finish."})
            continue

        results = []
        for c in calls:
            is_err = False
            if c.name == "view_image":
                content = [image_block(image_path)]
            elif c.name == "retrieve_similar" and use_retrieval:
                try:
                    state["retrieved"] = retrieve(image_path, k=int(c.input.get("k", 3)))["similar_cases"]
                    content = json.dumps(state["retrieved"])
                except Exception as e:
                    content, is_err = f"Tool error: {e}", True
            elif c.name == "submit_caption":
                try:
                    cap = Caption.model_validate(c.input)
                except ValidationError as e:
                    results.append({"type": "tool_result", "tool_use_id": c.id,
                                    "content": f"Invalid caption: {e}", "is_error": True})
                    continue
                crit = None
                if use_critic:
                    crit, used = critique(image_path, cap, state["retrieved"])
                    state["tokens"] += used
                    bad = [v for v in crit.verdicts if v.verdict == "unsupported"]
                    if bad and state["revisions"] < MAX_REVISIONS:
                        state["revisions"] += 1
                        feedback = "Reviewer rejected these claims; revise and resubmit:\n" + \
                                   "\n".join(f"- {v.claim}: {v.note}" for v in bad)
                        log({"image": image_path, "step": step, "tool": "critic", "output": feedback})
                        results.append({"type": "tool_result", "tool_use_id": c.id,
                                        "content": feedback, "is_error": True})
                        continue
                return _result(image_path, cap, crit, state)
            else:
                content, is_err = f"Unknown tool {c.name}", True
            log({"image": image_path, "step": step, "tool": c.name, "input": c.input,
                 "error": is_err, "output": content if isinstance(content, str) else "<image>"})
            results.append({"type": "tool_result", "tool_use_id": c.id, "content": content, "is_error": is_err})
        messages.append({"role": "user", "content": results})

    return _result(image_path, None, None, state, [f"hit the {MAX_STEPS}-step limit without a caption"])


if __name__ == "__main__":
    print(json.dumps(run_case(sys.argv[1]), indent=2))
