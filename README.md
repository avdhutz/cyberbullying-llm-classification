# A Comparative Evaluation of Large Language Models for Cyberbullying Classification

Code and results for a master's thesis evaluating five large language models — two commercial (GPT-5 Mini, Claude Sonnet 4.5) and three open-source (Gemma-2B, Mistral-7B, Llama-2-13B) — on cyberbullying detection across English, Hinglish (code-mixed Hindi-English), and Bengali text. The study compares zero-shot prompting, structured prompting, LoRA fine-tuning, ensemble voting, and LLM-based adjudication of model disagreements.

**Author:** Avdhut Zolekar
**Advisor:** Prof. Rajeev Raje
**Institution:** Indiana University Indianapolis, Luddy School of Informatics, Computing, and Engineering
**Degree:** M.S. in Computer Science

## Repository structure

```
notebooks/
  english/
    EN_Phase1_ZeroShot.ipynb                    # zero-shot baseline, all 5 models
    EN_Phase2_CORE.ipynb                        # structured prompting, commercial models
    EN_Phase3_FineTuning.ipynb                  # LoRA fine-tuning, open-source models
    EN_Phase4_Ensemble_Phase5_Adjudication.ipynb # ensemble voting + GPT adjudication
  hinglish/
    HN_Phase1_ZeroShot.ipynb
    HN_Phase2_CORE.ipynb
    HN_Phase3_FineTuning.ipynb
    HN_Phase4_5_Ensemble_Adjudication.ipynb
  bengali/
    BN_Phase3_4_5_FineTuning_Ensemble_Adjudication.ipynb  # fine-tuning + ensemble + adjudication

results/
  english/    predictions, checkpoints, and per-model error CSVs
  hinglish/
  bengali/
```

Bengali only covers fine-tuning, ensemble, and adjudication — zero-shot and structured-prompting phases were not run for that language.

## Phases

| Phase | Name | Description |
|---|---|---|
| 1 | Zero-Shot Baseline | All 5 models, no examples or guidance |
| 2 | Structured Prompting | CORE framework, commercial models only |
| 3 | LoRA Fine-Tuning | Open-source models |
| 4 | Ensemble Analysis | Post-hoc voting strategies over fine-tuned model predictions |
| 5 | Live Adjudication | GPT arbitrates cases where the top two models disagree |

Phase 5 is post-hoc ensemble combination with a zero-shot arbitrator, not true model collaboration — the arbitrator sees each model's label but the models never see each other's output before predicting.

## Results

### English (1,500 held-out tweets)

| Model | Phase | Method | Acc | Precision | Recall | F1 | MCC |
|---|---|---|---|---|---|---|---|
| GPT-5 Mini | 1 | Zero-Shot | 73.45% | 92.39% | 72.83% | 0.814 | 0.404 |
| Claude Sonnet 4.5 | 1 | Zero-Shot | 50.53% | 96.36% | 39.72% | 0.563 | 0.286 |
| Gemma-2B | 1 | Zero-Shot | 61.00% | 91.96% | 56.20% | 0.698 | 0.292 |
| Mistral-7B | 1 | Zero-Shot | 58.00% | 93.86% | 50.87% | 0.660 | 0.302 |
| Llama-2-13B | 1 | Zero-Shot | 60.87% | 94.11% | 54.54% | 0.691 | 0.327 |
| GPT-5 Mini | 2 | CORE | 71.91% | 90.97% | 72.11% | 0.805 | 0.359 |
| Claude Sonnet 4.5 | 2 | CORE | 52.13% | 95.31% | 42.30% | 0.586 | 0.283 |
| Gemma-2B | 3 | Fine-Tuned | 90.20% | 89.92% | 98.83% | 0.942 | 0.668 |
| Mistral-7B | 3 | Fine-Tuned | 87.67% | 87.63% | 98.50% | 0.928 | 0.568 |
| Llama-2-13B | 3 | Fine-Tuned | 92.80% | 92.66% | 98.83% | 0.957 | 0.763 |

### Hinglish (1,500 held-out tweets)

| Model | Phase | Method | Acc | Precision | Recall | F1 | MCC |
|---|---|---|---|---|---|---|---|
| GPT-5 Mini | 1 | Zero-Shot | 83.47% | 80.59% | 91.35% | 0.856 | — |
| Claude Sonnet 4.5 | 1 | Zero-Shot | 82.29% | 87.30% | 78.47% | 0.827 | — |
| Gemma-2B | 1 | Zero-Shot | 56.33% | 49.27% | 70.45% | 0.581 | — |
| Mistral-7B | 1 | Zero-Shot | 64.43% | 51.75% | 88.62% | 0.652 | — |
| Llama-2-13B | 1 | Zero-Shot | 59.40% | 77.54% | 33.29% | 0.466 | — |
| GPT-5 Mini | 2 | CORE | 84.07% | 85.27% | 85.17% | 0.852 | — |
| Gemma-2B | 3 | Fine-Tuned | 91.73% | 91.82% | 92.95% | 0.924 | 0.834 |
| Mistral-7B | 3 | Fine-Tuned | 94.53% | 93.12% | 97.03% | 0.950 | 0.891 |
| Llama-2-13B | 3 | Fine-Tuned | 94.40% | 92.20% | 97.90% | 0.950 | 0.889 |

### Bengali (1,500 held-out comments)

Dataset: Bengali Cyberbullying Detection Dataset (Ahmed et al., 2021), 44,001 Facebook comments, binary merge.

| Model | Phase | Method | Acc | Precision | Recall | F1 | MCC |
|---|---|---|---|---|---|---|---|
| Gemma-2B | 3 | Fine-Tuned | 88.33% | 89.55% | 92.94% | 0.912 | 0.740 |
| Mistral-7B | 3 | Fine-Tuned | 88.13% | 89.44% | 92.73% | 0.911 | 0.736 |
| Llama-2-13B | 3 | Fine-Tuned | 89.47% | 90.42% | 93.76% | 0.921 | 0.765 |

### Ensemble and adjudication

| Language | Best Single Model | Best Ensemble | Gain | Adjudication Beats Majority-Vote Bar? |
|---|---|---|---|---|
| English | Llama-2-13B (0.763) | Llama+Gemma intersection (0.772) | +0.009 | No |
| Hinglish | Mistral-7B (0.891) | Llama+Mistral intersection (0.910) | +0.019 | No |
| Bengali | Llama-2-13B (0.765) | No ensemble beats it | +0.000 | Yes |

## Key findings

- **Fine-tuning consistently beats prompting.** Across all three languages, LoRA fine-tuning on open-source models outperforms zero-shot and structured prompting on commercial models by a wide margin.
- **Recall saturates across model sizes** on English fine-tuned models (98.5–98.8%) regardless of parameter count; precision is what separates them.
- **Pre-training conservatism persists through fine-tuning** — the precision ordering of fine-tuned models mirrors their zero-shot false-positive ordering, across all three languages.
- **Structured prompting (CORE) shows no consistent gain** over zero-shot prompting under controlled evaluation, and fails outright on models below ~13B parameters.
- **Ensemble gains track model-quality parity.** When the fine-tuned models are close in performance (English, Hinglish), voting exploits complementary errors. When one model dominates (Bengali), voting adds nothing.

## Setup

These notebooks were built and run on Google Colab (Colab Pro, A100 GPU for fine-tuning runs). To run them yourself:

1. Install dependencies: `pip install -r requirements.txt`
2. Add the following as Colab secrets (`Secrets` panel, left sidebar) or environment variables:
   - `OPENAI_API_KEY`
   - `ANTHROPIC_API_KEY`
   - `HF_TOKEN` (needed to pull the gated `meta-llama/Llama-2-13b-chat-hf` weights)
3. Open-source models are loaded via Hugging Face Transformers with 4-bit NF4 quantization.
4. `results/` contains the prediction and checkpoint CSVs each notebook produces, so evaluation cells can be re-run against existing predictions without repeating the (expensive) generation or fine-tuning steps.

## Citation

If you reference this work, please cite:

```
Zolekar, A. (2026). A Comparative Evaluation of Large Language Models for
Cyberbullying Classification. Master's Thesis, Indiana University Indianapolis.
```

## License

MIT — see [LICENSE](LICENSE).
