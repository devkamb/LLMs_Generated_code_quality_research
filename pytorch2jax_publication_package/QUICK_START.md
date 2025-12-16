# Quick Start Guide - PyTorch→JAX Translation Research

**Get started with our research package in 5 minutes.**

---

## 🎯 What's in This Package?

This is a **clean, publication-ready** research package containing ONLY the essential artifacts:

✅ **The Paper** - Final PDF + LaTeX source + all figures
✅ **Prompts** - All 5 tested strategies
✅ **Fine-Tuning Data** - 212 training pairs + results
✅ **Dataset** - KernelBench 212 kernels
✅ **Evaluation Tools** - Complete AQS pipeline

❌ **NOT included:** Version history, review iterations, paper drafts (see full archive for those)

---

## 📊 Key Results at a Glance

### Baseline Performance
- **Reference AQS:** 69.6 mean, 70.0 median (on 212 kernels)

### Best Prompt (Checklist)
- **AQS:** 70.8 (+1.7% improvement)
- **Works on:** Easy/medium kernels (L1/L2)
- **Fails on:** Hard kernels (L3: 24.7, L4: 0.0)

### Fine-Tuning (GPT-4o-mini)
- **L1 (Easy):** 78.4 AQS (+12.5% - BIG WIN!)
- **Overall:** 68.0 AQS (-2.3% due to L3/L4 failures)

### Error Breakdown
- 40% PRNG key handling
- 30% Control-flow issues
- 20% Missing imports
- 10% Shape/dtype mismatches

---

## 🚀 Quick Actions

### 1. Read the Paper (2 minutes)
```bash
cd paper/
open LLM_s_Code_Translation_research_paper.pdf
```

### 2. See the Best Prompt (30 seconds)
```bash
cat prompts/prompts/translate_jax_checklist.md
```
This is the Checklist prompt that achieved 70.8 AQS.

### 3. Try the Fine-Tuned Model (1 minute)
```python
from openai import OpenAI
client = OpenAI()

pytorch_code = """
import torch
def softmax(x):
    return torch.softmax(x, dim=-1)
"""

response = client.chat.completions.create(
    model="ft:gpt-4o-mini-2024-07-18:school:pytorch2jax:Cmrw4w7b",
    messages=[
        {"role": "system", "content": "Translate PyTorch to JAX/Flax."},
        {"role": "user", "content": pytorch_code}
    ]
)

print(response.choices[0].message.content)
```

### 4. Verify Paper Numbers (30 seconds)
```bash
cd evaluation_tools/
python verify_paper_numbers.py
```
Checks all numbers in the paper against actual data files.

### 5. Explore the Dataset (1 minute)
```bash
cd data/
ls -lh
# See the 212 PyTorch→JAX kernel pairs
```

---

## 📁 Directory Layout

```
pytorch2jax_publication_package/
├── README.md                  ← Full documentation (read this!)
├── QUICK_START.md             ← This file
│
├── paper/                     ← The Research Paper (2.5 MB)
│   ├── LLM_s_Code_Translation_research_paper.pdf
│   ├── paper.tex
│   └── img/                   (5 figures)
│
├── prompts/                   ← Prompt Engineering (1.9 MB)
│   ├── prompts/               (5 prompt strategies)
│   └── prompt_runs/           (24 result summaries)
│
├── fine_tuning/               ← Fine-Tuning Data (1.1 MB)
│   ├── ft_data.jsonl          (212 training pairs)
│   └── run_ft_gpt4omini_full.jsonl (results)
│
├── data/                      ← Dataset (2.2 MB)
│   └── [212 kernel pairs + metadata]
│
└── evaluation_tools/          ← Evaluation Scripts (60 KB)
    ├── verify_paper_numbers.py
    ├── llm_ice_evaluator.py
    ├── evaluate_metrics.py
    ├── structure_analyzer.py
    └── runcode.py
```

---

## 🔬 Understanding AQS (Our Quality Metric)

**AQS = Automatic Quality Score (0-100 scale)**

### Formula:
```
AQS = 100 × (0.60×ICE + 0.25×Runtime + 0.15×Structure)
```

### Components:

**1. ICE (60% weight) - Semantic Correctness**
- GPT-4 judges: "Is this useful? Is it correct?"
- Usefulness: 0-4 scale
- Correctness: 0-4 scale
- Inspired by ICE-Score (Terry Yue Zhuo, 2024)

**2. Runtime (25% weight) - Execution Test**
- Does translated code run without errors?
- Faster execution = better score

**3. Structure (15% weight) - Static Analysis**
- Correct imports?
- Valid function signatures?
- Proper API usage?

### Why AQS > BLEU?
- **BLEU:** Only counts matching words/tokens
- **AQS:** Checks if code actually WORKS

**Example:**
- Code with high BLEU score but crashes → AQS = 0
- Code with low BLEU score but runs perfectly → AQS = 85

---

## 🎯 Use Cases

### For Researchers:
- **Reproduce our results** using evaluation tools
- **Extend our work** with new prompt strategies
- **Compare methods** against our baseline (69.6 AQS)

### For Practitioners:
- **Use the fine-tuned model** for PyTorch→JAX translation
- **Adapt the Checklist prompt** for your use case
- **Learn from error taxonomy** (avoid PRNG/control-flow issues)

### For Students:
- **Read the paper** to understand systematic evaluation
- **Study the prompts** to learn prompt engineering
- **Explore the code** to see LLM evaluation pipelines

---

## 🛠️ Prerequisites

To run the evaluation tools, you need:

```bash
# Python 3.9+
python --version

# Install dependencies
pip install openai tqdm pathlib statistics

# Set OpenAI API key
export OPENAI_API_KEY="your-key-here"
```

For fine-tuning:
- OpenAI API access with fine-tuning enabled
- See `fine_tuning/ft_data.jsonl` for data format

---

## 💡 Most Common Questions

### Q: "Can I use your fine-tuned model?"
**A:** Yes! Model ID: `ft:gpt-4o-mini-2024-07-18:school:pytorch2jax:Cmrw4w7b`
Works great on easy PyTorch kernels, struggles on complex ones.

### Q: "Which prompt should I use?"
**A:** Use **Checklist** (`translate_jax_checklist.md`) - it's our best performer (70.8 AQS).

### Q: "How do I compute AQS for my translations?"
**A:** Use the 3-step pipeline in `evaluation_tools/`:
1. Run code → get runtime scores
2. Call ICE evaluator → get semantic scores
3. Run evaluate_metrics.py → get final AQS

### Q: "Why did L3/L4 fail so badly?"
**A:** Hard kernels require:
- Explicit PRNG keys (JAX-specific)
- Functional control flow (`jax.lax.cond` instead of `if`)
- Deep understanding of framework paradigm shifts

Current models pattern-match but don't reason deeply about semantics.

### Q: "Where are the paper review/iteration files?"
**A:** This is a **clean publication package**. Version history is in the full archive:
`pytorch2jax_research_archive/4_documentation/`

---

## 📚 What to Read First

**10 seconds:** This file (QUICK_START.md)

**2 minutes:** Open `paper/LLM_s_Code_Translation_research_paper.pdf` - read abstract

**5 minutes:** Look at Figure 2 (results bar chart) and Table 6 (fine-tuning results)

**10 minutes:** Read the full paper - it's only 10 pages

**30 minutes:** Explore prompts in `prompts/prompts/` and compare strategies

**1 hour:** Run `verify_paper_numbers.py` and examine the evaluation pipeline

---

## 🔗 External Links

**Fine-Tuned Model:**
- Available via OpenAI API
- Model ID in all scripts and README

**KernelBench Dataset:**
- Source: ScalingIntelligence research
- We use 212 success-only pairs

**ICE-Score Paper:**
- Terry Yue Zhuo et al. (2024)
- Foundation for our AQS metric

---

## ⚡ One-Liner Summary

**"We tested 5 prompts and fine-tuning on 212 PyTorch→JAX kernels. Both improved easy cases (+12% max) but catastrophically failed on hard cases (-100% worst). Main issue: PRNG keys (40% of errors)."**

---

## 📦 Package vs Full Archive

| Feature | Publication Package | Full Archive |
|---------|-------------------|--------------|
| **Paper (final)** | ✅ PDF + LaTeX | ✅ Same |
| **Prompts** | ✅ All 5 strategies | ✅ Same |
| **Fine-tuning data** | ✅ Training + results | ✅ Same |
| **Dataset** | ✅ 212 kernels | ✅ Same |
| **Evaluation tools** | ✅ All scripts | ✅ Same |
| **Version history** | ❌ Excluded | ✅ All reviews/iterations |
| **Paper drafts** | ❌ Only final | ✅ All versions |
| **Review notes** | ❌ Excluded | ✅ 3 review sessions |
| **Total size** | 7.7 MB | 14 MB |

**When to use which:**
- **Publication Package** (this) → For reproducing results, citing research, using artifacts
- **Full Archive** → For understanding the research process, seeing how paper evolved

---

## 🎬 Next Steps

1. ✅ Read the paper (`paper/LLM_s_Code_Translation_research_paper.pdf`)
2. ✅ Try the Checklist prompt (`prompts/prompts/translate_jax_checklist.md`)
3. ✅ Verify numbers (`cd evaluation_tools/ && python verify_paper_numbers.py`)
4. ✅ Explore the dataset (`cd data/ && ls -lh`)
5. ✅ Use the fine-tuned model (see Python example above)

---

**Questions?** See full README.md for detailed documentation.

**Want more context?** See the full research archive for version history.

**Ready to reproduce?** All scripts, data, and prompts are included. Good luck! 🚀

---

**Created:** December 16, 2025
**Package Size:** 7.7 MB
**Status:** ✅ Clean, publication-ready, fully reproducible
