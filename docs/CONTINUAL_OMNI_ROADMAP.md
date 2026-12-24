# Continual-Learning Omni Architecture Roadmap

> **Project Status:** Paused (December 2026) after completing the 4-GPU multimodal architecture validation suite (Gates 1–3) and locking the Hybrid 3:1 Omni-HWA core design. Kept here as the north-star technical blueprint for resuming work later.

---

## 1. Core Vision: Moving Beyond Static "Baked-Cake" Models

Standard foundation models behave like baked cakes: once pretraining finishes, the weights are frozen and changing behavior or adding skills requires re-baking or risking catastrophic forgetting.

The long-term goal of this project is a **living, continually-growing multimodal AI architecture** — combining **Brain + Eyes/Ears + Voice + Imagination (Image & Video)** — that starts from a strong base level of intelligence and improves measurably over time through a continual RL / sleep-wake loop rather than static one-shot training.

### Why Static Models Go Rigid
1. **Catastrophic forgetting:** Updating shared dense weights overwrites existing capabilities.
2. **Loss of plasticity:** Long-trained dense neurons lose their ability to absorb new distributions cleanly.

### Four-Part Continual Growth Loop
1. **Frozen Core + Growing Experts:** Keep a strong base backbone intact and spawn or route new Sparse MoE experts or modular LoRA skill adapters as new domains and modalities arrive, adding capacity instead of overwriting old skills.
2. **Fast-and-Slow Memory (Sleep–Wake Loop):** Adapt quickly during active use with fast associative memory (Holographic Hopfield slots or Test-Time Training), then consolidate high-value experience during offline sleep cycles with replay buffers to prevent forgetting.
3. **Verifiable RL Loop:** Generate candidate rollouts, score them automatically via verifiers, reward models, or human preference ratings, and update only the active skill modules (e.g. via GRPO) so performance compounds over time.
4. **Shared Multimodal Bus:** Plug vision, audio, voice, code/shader, and generative image/video heads onto one shared latent/hidden-state interface instead of gluing disconnected tools together via text prompts alone.

---

## 2. Four-Organ Multimodal Blueprint

A diffusion/flow-matching video model cannot reason on its own. Base intelligence should start from a strong open-weight multimodal LLM/Omni backbone, with **Hybrid 3:1 Omni-HWA** acting as the linear-scaling **Imagination** organ plugged directly into its hidden states (the Transfusion / BAGEL pattern).

| Organ | Role | Candidate Open-Weight Bases | Continual Growth Mechanism |
| --- | --- | --- | --- |
| **Brain** | Reasoning, planning, memory, tool use, RL | Qwen-Omni / 30B–35B MoE or dense VLM bases | Growing Sparse MoE / LoRA skill experts + nightly GRPO RL + replay |
| **Eyes + Ears** | Live vision, screen, and audio perception | Native VLM vision (ViT) + audio encoders | Continual concept & preference adapters |
| **Voice** | Real-time expressive speech synthesis | Native Omni audio tokens or fast local neural codec/TTS | Speaker, prosody, and style adapters |
| **Imagination** | Image + long-horizon 1080p video + 32 kHz audio synthesis | **Hybrid 3:1 Omni-HWA** head over frozen video/audio VAEs | Reward/aesthetic RL + personal style experts + rollout-aligned MoE upscaling |

### Two Wiring Topologies to Explore Upon Resuming
- **Option A — Unified Single-Backbone ("Living Omni Model"):** Start from a 7B–14B Brain + Eyes + Voice base, freeze the core, and attach the Hybrid 3:1 Omni-HWA Imagination head directly to its hidden states so the model reasons and imagines natively in one shared space.
- **Option B — Modular Living Organ Stack:** Pair a fast 30B–35B Brain with dedicated Voice and Hybrid 3:1 Omni-HWA Imagination engines unified by a single continual-learning skill router and nightly sleep–wake RL loop that upgrades each organ's experts independently without forgetting.

---

## 3. Empirical Findings Locked Before Pausing (December 2026)

Before designing the continual-learning loop, we ran a strictly controlled **4-GPU Architecture Validation Suite (Gates 1–3)** across unified **512p Image + 56-frame 512p Video + 32 kHz Stereo Audio** flow matching (independent `sigma_vid` and `sigma_aud` noise levels so one backbone natively supports T2I/inpainting, A2V, V2A, and joint AV generation), plus a 2-stage Sparse MoE 512p upscaler experiment.

### Gates 1–3 Controlled Shootout (4 Matched Contenders)

All four contenders shared identical data, flow-matching loss, 3D Video + continuous-time Audio RoPE, and matched active parameters (`Scale S1 ~95M active`, `Scale S2 ~270M active`, iso-compute wall-clock budgets of 45m / 90m):

| Contender | Core Mixer | Gate 1 Overfit (Vid / Img) | Gate 3A S1 Val (95M, 45m) | Gate 3B S2 Val (270M, 90m) | S2 Unseen 512p (Full / Mouth / Late) | 1080p Step Latency (S2) |
| --- | --- | --- | --- | --- | --- | --- |
| **C1 Dense DiT** (Control) | 100% Full 3D FlashAttn-2 | 19.05 / 18.57 dB | 0.4621 | 0.4736 | 18.89 / 18.27 / 17.77 dB | 5,649 ms (1.00×) |
| **C3 Hybrid 3:1 Omni-HWA** *(Winner)* | 75% Pure O(N) (Fused Hopfield + Shifted 3D Window + Wave3D) + 25% Global Attn | 18.43 / 17.82 dB | 0.4756 | 0.4883 | **19.18 / 18.85 / 18.45 dB** | **4,287 ms (1.32× faster)** |
| **C2 Pure O(N) Omni-HWA** | 100% Pure O(N) (0 global layers) | 18.26 / 17.12 dB | 0.5013 | 0.5186 | 13.71 / 15.01 / 11.16 dB *(collapsed)* | 3,841 ms (1.47× faster) |
| **C4 Pure O(N) + Sparse MoE** | Pure O(N) + 1 shared / 6 routed top-2 MoE | 18.68 / 17.71 dB | 0.5631 | 0.5955 | 12.58 / 14.09 / 11.14 dB *(collapsed)* | 4,507 ms (1.25× faster) |

### Key Architectural Takeaways
1. **Scale Hybrid 3:1 Omni-HWA, Not Zero-Global Pure O(N):** Pure O(N) Wave + 128-slot Hopfield + Shifted 3D Window nearly matched Dense DiT on single-frame 512p images (`0.433` vs `0.403`) and 32 kHz audio (`0.814` vs `0.806`), but squeezing 256 Frame-0 spatial tokens through 128 Hopfield slots without any global anchor caused severe temporal collapse on unseen 56-frame video (`13.71 dB`). Putting **1 global attention layer every 4 blocks (Hybrid 3:1)** eliminated the collapse completely, beat 100% Dense DiT across every unseen pixel metric (`+0.29 dB` Full, `+0.58 dB` Mouth, `+0.68 dB` Late frames), tied on 32 kHz audio (`0.810` vs `0.806`), and crossed ahead of Dense DiT on speed above 768p (`1.32×` faster at 1080p, with VRAM around `10.0 GB`).
2. **MoE Must Use Fused Grouped-GEMM Dispatch:** Sparse MoE routing stayed balanced (`0.991–0.9998` normalized entropy) and boosted Gate 1 memorization capacity, but an un-fused Python expert loop cost ~2.7× wall-clock overhead. Future MoE layers inside Hybrid 3:1 should use fused grouped-GEMM kernels.
3. **Two-Stage MoE Upscaling Works — But Needs Rollout Alignment:** A 424.5M (226.3M active) Sparse MoE + 3D PatchGAN 512p upscaler ran **3× faster** than monolithic 512p (`5.14s` vs `15.48s`), reached `17.83×` audio-to-mouth sensitivity, and hit **`27.46 dB`** on clean 256p inputs — exposing an `8.6 dB` exposure-bias gap (`27.46` vs `18.86 dB`) when fed real Stage-1 rollouts because it trained only on clean ground-truth 256p latents. When resuming, Stage-2 refiners should be fine-tuned directly on Stage-1 rollouts + partial-noise refinement so they repair Stage-1 artifacts instead of copying them.

---

## 4. Recommended First Milestones When Resuming

1. **Select the Open-Weight Multimodal Brain Base:** Benchmark top current open-weight Omni/VLM models for reasoning, vision, audio, and adapter-friendliness.
2. **Prove Non-Forgetting Continual Skill Growth (Toy-to-Real Gate):** Train sequential Skill A -> Skill B -> Skill C modular MoE/LoRA experts via verifiable GRPO RL + nightly replay consolidation, verifying `<1%` regression on Skill A after adding Skills B and C.
3. **Wire Hybrid 3:1 Omni-HWA as the Imagination Organ:** Connect the validated Hybrid 3:1 block (with fused MoE + unified independent-noise AV interface) to the Brain's hidden states and run a closed-loop aesthetic/verifier RL growth test.
