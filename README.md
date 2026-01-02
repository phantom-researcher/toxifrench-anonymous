# ToxiFrench: Benchmarking and Enhancing Language Models for French Toxicity Detection

[![Hugging Face Model](https://img.shields.io/badge/Hugging%20Face-Model-blue?style=flat-square&logo=huggingface)](https://huggingface.co/phantom-researcher/toxifrench-anonymous)
[![Hugging Face Dataset](https://img.shields.io/badge/Hugging%20Face-Dataset-blue?style=flat-square&logo=huggingface)](https://huggingface.co/datasets/phantom-researcher/toxifrench-anonymous)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=flat-square)](./LICENSE)

**Author:** Phantom-Researcher  
**Affiliations:** Anomymized for peer review
**Email:** anonymized for peer review

---

> ⚠️ **Content Warning** : This project contains examples of toxic language, including hate speech and insults, included for research purposes.

---

## Overview

**ToxiFrench** addresses the lack of culturally relevant, human-annotated, large-scale French toxicity datasets. While English toxicity detection is well-established, French models often lack a deep grasp of cultural and linguistic nuances, such as coded toxicity.

---

## The ToxiFrench Dataset

We release a native dataset of **53,622 French online comments** spanning from 2011 to 2025.

---

## Model & Methodology

We introduce a novel **CoT fine-tuning strategy** using a **Dynamic Weighted Loss (DWL)** to improve "faithfulness"—ensuring the model's final conclusion aligns with its reasoning steps.

In [the code](./training/FineTuning/utils/dynamic_weigthed_loss.py), we implemented DWL to enhance the model's reasoning capabilities. It is designed when we want to assign different weights to tokens belonging to different parts of the output sequence, such as reasoning steps versus final answers.

**Result:** Our fine-tuned **Qwen3-4B** achieves **87% accuracy**, outperforming `GPT-4o` (84%) and `DeepSeek-R1` (84%) on our benchmark.

---

## Installation

Create the optimized environment (Python 3.12, CUDA-enabled) using the provided YAML:

```bash
conda env create -f environment.yml
conda activate ToxiFrench
```

For running training scripts, you might need to configure `accelerate`:

```bash
accelerate config
```

## Citation 

If you find ToxiFrench useful for your research, please consider citing our paper:

```bibtex
@misc{
      Anonymized For Peer Review,
}
```

## License

This project is licensed under the MIT License - see the [LICENSE](./LICENSE) file for details.