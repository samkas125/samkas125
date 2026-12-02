# Samatva Kasat

CS + AI at Carnegie Mellon (Dec 2027). I work on LLM post-training, reinforcement learning, and inference systems.

Most recently, I was an SDE intern on the LLM inference engine at **Amazon AGI Foundations**, where I implemented parallel-drafting speculative decoding for Nova 2 Lite. It cut time per output token by 24% at lower speculation depths and up to 55% at higher ones.

[LinkedIn](https://linkedin.com/in/samatva) · [Hugging Face](https://huggingface.co/samkas125)

## Post-training and RL

**[lfm-clarify](https://github.com/samkas125/lfm-clarify)**: LoRA fine-tuning of a 1.2B model to ask a clarifying question when a tool call is ambiguous, and to act when it isn't. Success on ambiguous requests went from 6% to 89% on held-out synthetic requests, and from 12% to 70% on unseen tool domains. The [model](https://huggingface.co/samkas125/LFM2.5-1.2B-Clarify), [12K-example dataset](https://huggingface.co/datasets/samkas125/ask-vs-guess), and evaluator are public.

**[MCTS_LLM](https://github.com/samkas125/MCTS_LLM)**: A self-improvement pipeline for math reasoning. Tree search over a vLLM-served model generates step-by-step traces, and the search values feed into GRPO rewards.

**[ultimate-tictactoe](https://github.com/samkas125/ultimate-tictactoe)**: AlphaZero-style self-play with MCTS, plus a minimax agent. You can play against the trained model.

**[legal-sentence-classification](https://github.com/samkas125/legal-sentence-classification)**: BERT-large fine-tuned to classify legal sentences by rhetorical role, with 89% accuracy. The [model](https://huggingface.co/samkas125/bert-large-legal-sentence-classification) is on Hugging Face.

## Systems and inference

**Tracing graph compiler and CUDA code generator** (CMU 10-414, code not public): A ~20k-line, torch.compile-style compiler with SSA passes, operator and attention fusion, a static memory planner, and CUDA Graphs. It runs 10–41× faster than the uncompiled framework on a T4.

**[flashindex](https://github.com/samkas125/flashindex)**: An HNSW vector index in C++ with SIMD distance kernels, a custom allocator, and Python bindings.

**[HTM_simulator](https://github.com/samkas125/HTM_simulator)**: A hardware transactional memory simulator with performance analysis.

## Tools

Python, C++, CUDA, PyTorch, Hugging Face (Transformers, PEFT), vLLM, NVIDIA Nsight Systems
