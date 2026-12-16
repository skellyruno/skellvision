# SkellVision R2 — multi-model research foundation

2026-12-16. Experimental source, not trained model or production release. R1 source and its tests retained. The remote repository was observed empty; no remote source overwritten. This kit does not bundle upstream weights or code, and performs no automated download, paid request or upload. CPU-only environment; no actual neural video produced. No dependencies installed.

## Reuse, don't reinvent
- Wan 2.2: 5B TI2V native command adapter in `skellvision.py`; larger text/image and Animate models listed for future qualification. Official https://github.com/Wan-Video/Wan2.2 and https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B.
- LTX 2.5: https://github.com/Lightricks/LTX-2 and https://huggingface.co/Lightricks/LTX-2.5; upstream trainer and distilled audio/video pipelines. Pretrained weights: https://huggingface.co/Lightricks/LTX-2.5-Pre-Trained.
- Kandinsky 6 Lite/Pro: https://github.com/kandinskylab/kandinsky-6; follow official linked weight releases, not guessed identifiers.
- Helios: https://github.com/PKU-YuanGroup/Helios; long-video checkpoints and training/distillation code.
- HunyuanVideo 1.5: https://github.com/Tencent-Hunyuan/HunyuanVideo-1.5.
- MiniMax H3: https://github.com/MiniMax-AI/MiniMax-H3 and https://huggingface.co/MiniMaxAI/MiniMax-H3. Local H3-Base is not the entire hosted 2K system; Context-IR is not released as a local open component.
- Musubi Tuner: https://github.com/kohya-ss/musubi-tuner; use supported architectures for LoRA training rather than duplicate their trainer. LightX2V https://github.com/ModelTC/LightX2V for accelerated inference. ComfyUI https://github.com/Comfy-Org/ComfyUI as an optional local engine.

Review actual component and weights terms before use or redistribution; registry metadata is not a license audit. Preserve attribution, pin upstream revisions, record hashes and isolate environments. Do not mix incompatible tensors or imply ownership of upstream weights. No model checkpoints or private data included.

## Run
Python 3.10+; `python -m unittest -v` (original media probe tests need FFmpeg and ffprobe). `python portfolio.py` prints the model portfolio. `python skellvision.py hardware` probes NVIDIA GPU memory. `python skellvision.py generate --help` shows the R1 native Wan adapter options. `python skellvision.py audit-dataset --help` shows dataset provenance audit. R1 adapter requires a compatible trusted upstream installation and locally downloaded original weights, a 24 GiB GPU class and explicit local execution approval. Consult the upstream README for installation; do not download all heavyweight models at once.

`workflow.prepare/submit/history` accepts operator-supplied, reviewed ComfyUI API-format JSON and an explicit allowed node class list; it changes only scalar prompt and seed fields. No prebuilt model-specific graphs are supplied. It contacts only loopback, disables proxy use and refuses redirects. This is not a sandbox: trusted workflow inputs and custom node code may access local resources, launch operations or call the network; isolate ComfyUI externally, avoid remote API nodes and do not expose the server to the internet. `history` returns metadata only; import generated videos from trusted output locations after media validation. Live tests used a synthetic HTTP server, not ComfyUI. No automatic retries.

## Qualification protocol
1. Stage one verified backend and weights at a time. Hash checkpoint files and lock upstream dependencies. Capture device, versions, precision, quantization, peak VRAM, wall and accelerator time. Reject failed runs. Preserve exact original settings and weights.
2. Collect independently sourced authorized training/validation/test clips, group by character/location/source. R1 audit rejects identical files and group leakage; perceptual duplication requires separate checks. Do not train on holdout clips or private recordings without authorization.
3. Compare individual models against the SkellVision system at matched output specs, hardware, task, seeds and total GPU-seconds ceiling (include all candidates, retries and rerankers). Include first load time separately. Use blinded human ratings for prompt fidelity, motion, anatomy, temporal consistency, scene coherence, visual quality and audio sync. Avoid favoring still footage; record failure rates. Validate objective metrics independently.
4. `portfolio.route` uses matched validation rows only, eligible explicitly qualified installations and a fixed GPU budget. `portfolio.compare` reports paired descriptive deltas, win/loss counts and GPU time; does not estimate statistical significance, check actual media hashes or certify correctness of user-supplied scores. No automatic promotion. The tests use synthetic scores. For multiple comparisons use preregistered metrics, independent holdouts and uncertainty estimates; never optimize against test results.
5. Research contributions: shot/character memory, evidence-routed local specialists, controlled best-of-N, motion and consistency rerankers, authorized LoRA training, distillation, precision/quantization ablations. A routing win is system-level, not proof of a better single foundation model. Only promote a model after repeatable independent wins; document failures.

## Ecosystem boundary
SkellMind supplies approved scene intent and memory via future versioned interfaces; Skell Motion consumes qualified artifacts; SkellForge and SkellNative can independently optimize kernels and validate correctness. R2 does not modify these repos. No API server, UI, real model training, checkpoint execution, Kling comparison, or Windows GPU test completed.

## Evidence and handoff
See TEST_RESULTS.txt; test fixtures exercise original media plumbing, benchmark validation and loopback HTTP transport. CPU-only PyTorch detected; GitHub DNS unavailable in container. Connector confirmed the public SkellVision repo had no branches or commits before this work; no public upload or initial main mutation was performed. Master directive and SkellWorld AGENTS recovered; Quick4 setup note recovered, full archive unavailable and no JUCE/UI work required. Source archive includes SHA256 manifest. Next gate: recover cached or owner-authorized weights on a CUDA system and qualify actual Wan inference; then add reviewed workflow fixtures for each specialist and execute matched evaluation.
