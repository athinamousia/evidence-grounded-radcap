# radcite: evidence-cited radiology captions (research prototype, not a clinical tool)

An agent that captions radiology images from ROCOv2. It views the image, retrieves similar cases,
drafts a caption as atomic claims with evidence, has a critic verify each claim against the image,
revises once, and routes uncertain cases to human review.

    pip install -r requirements.txt
    python -m scripts.prepare_data --n-index 3000 --n-test 100
    python -m tools.retrieve                         # build the index
    export ANTHROPIC_API_KEY=...
    python -m agent.loop data/images/test/<file>.jpg # one case; trace in logs/trace.jsonl
    python -m eval.run_eval --n 50                   # full agent
    python -m eval.run_eval --n 50 --no-critic       # ablations
    python -m eval.run_eval --n 50 --no-retrieval

Notes
- Test images come from a different split than the retrieval index. Never index test images.
- Calibrate SIM_THRESHOLD (default 0.5) from the similarity distribution on your data.
- Set CRITIC_MODEL to a different model than AGENT_MODEL if you can; a model grading its own work is weaker.
- Token-F1 is crude. Upgrade to BERTScore or concept (CUI) overlap, and read a sample of outputs by hand.
