"""Shared LLM client, config, and image helpers."""
import base64
import io
import os

from anthropic import Anthropic
from PIL import Image

MODEL = os.environ.get("AGENT_MODEL", "claude-sonnet-5-5")
CRITIC_MODEL = os.environ.get("CRITIC_MODEL", MODEL)  # ideally a different model than the agent
client = Anthropic()


def image_block(path: str, max_side: int = 1024) -> dict:
    img = Image.open(path).convert("RGB")
    img.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    return {"type": "image",
            "source": {"type": "base64", "media_type": "image/jpeg",
                       "data": base64.b64encode(buf.getvalue()).decode()}}
