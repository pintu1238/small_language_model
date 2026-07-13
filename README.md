# Small Language Model (SLM) Fine-Tuning Pipeline using Unsloth

This repository contains an end-to-end, object-oriented framework to fine-tune Small Language Models (SLMs) like **Phi-3, Gemma-2, DeepSeek-R1-Distill, and TinyLlama** using **Unsloth** and Hugging Face's **TRL (Transformer Reinforcement Learning)**. 

Optimized to run seamlessly on consumer-grade hardware or free cloud instances (like Google Colab T4 GPU) by leveraging 4-bit quantization and manual OpenAI Triton kernels.

---

##  Features
* **Memory Efficient:** 4-bit QLoRA activation via Unsloth reduces VRAM footprint by up to 70% with zero accuracy loss.
* **Speed Booster:** Leverages ultra-fast Triton kernels for core operations (Softmax, Cross-Entropy, RoPE).
* **Automated Data Processing:** Smart fallback mechanisms to infer and format unstructured/structured datasets (Alpaca, ShareGPT, Dolly, and custom Pharmacy data).
* **Object-Oriented Design:** Modular `FineTuneConfig` and `UnslothFineTuner` classes for production-grade experiment management.

---

##  Installation & Setup

Ensure you have a GPU runtime enabled (CUDA 12.8 compatible). Run the following commands to set up the environment:

```bash
pip install -U torch torchvision torchaudio xformers --index-url [https://download.pytorch.org/whl/cu128](https://download.pytorch.org/whl/cu128)
pip install -U unsloth
pip install -U transformers==4.56.2 datasets==4.3.0
pip install -U --no-deps trl==0.22.2
