# Wisdom Dataset Repository

Welcome to the **Wisdom** repository. This repository contains data, inference generation modules, and evaluation pipelines designed to benchmark Large Language Models (LLMs) on proverb explanation, domain classification, and cross-cultural equivalent discovery.

The project is structurally organized around three core tasks:
1. **Proverb Explanation:** Assessing a model's capability to interpret and explain the figurative meaning of proverbs.
2. **Proverb Classification:** Assessing a model's ability to categorize proverbs into thematic domains.
3. **Equivalence Finding:** Evaluating a model's capacity to map culturally or semantically equivalent proverbs across different sets.

---

## 📂 Repository Structure

The project layout is divided into three primary functional directories:

```text
wisdom/
├── datasets/                  # Folder 1: Source data splits & benchmarks
│   ├── wisdombase.xlsx
│   ├── wisdombridge.xlsx
│   ├── test1.xlsx
│   └── test2.xlsx
│
├── inference_scripts/         # Folder 2: LLM inference task runners
│   ├── explain_proverbs.py
│   ├── classify_proverbs.py
│   └── find_equivalent.py
│
└── evaluation_scripts/        # Folder 3: Metric calculations & scorers
    ├── evaluate_classification.py
    ├── evaluate_explanation.py
    └── evaluate_equivalence.py
```

### Section 2: Datasets & Inference Scripts
---

## 📊 1. Datasets (`/datasets`)

This folder houses the reference corpora and experimental validation subsets used throughout the benchmark:

* **`wisdombase.xlsx`**: The foundational master dataset containing the core proverb repository and baseline definitions.
* **`wisdombridge.xlsx`**: A bridging dataset containing cross-cultural, cross-lingual, or cross-domain proverb alignments.
* **`test1.xlsx`**: Evaluation benchmark subset 1 (configured for primary explanation and classification pipelines).
* **`test2.xlsx`**: Evaluation benchmark subset 2 (configured for multi-aspect mapping and equivalent-matching pipelines).

---

## 🚀 Getting Started
Ensure you have your environment variables or API keys properly exported (e.g., OpenAI, Mistral, or Qwen credentials) depending on your execution target.
```bash
pip install -r requirements.txt
```


## 🤖 2. Inference Scripts (`/inference_scripts`)

These scripts interface with target language models to generate task predictions. They ingest a specific dataset partition and save the generated completions into distinct directories under `models_inference/`.

### 📝 Task A: Proverb Explanation
Generates natural language interpretations exploring the figurative and contextual meaning of given proverbs.
```bash
python explain_proverbs.py --model_name gpt-5.4-2026-03-05 --dataset_path test1.xlsx --output_file models_inference/Explanation/explanations_gpt_4o.xlsx
```

### 🏷️ Task B: Proverb Classification
Categorizes proverbs into predefined thematic buckets, archetypes, or semantic classifications.
```bash
python classify_proverbs.py --model_name mistral --dataset_path test1.xlsx --output_file models_inference/classification/categories_mistral.xlsx
```

### 🔁 Task C: Finding Equivalents
Prompts the model to discover culturally or semantically analogous proverbs across distinct structural sets based on source proverb inputs.
```bash
python find_equivalent.py --model_name qwen --dataset_path test2.xlsx --output_file models_inference/Equivalence/equivalence_qwen.xlsx
```

### Section 3: Evaluation & Getting Started
---

## 📐 3. Evaluation Scripts (`/evaluation_scripts`)

After creating model outputs, use this module to compute accuracy, F1-scores, or text-similarity metrics against your ground truth benchmarks. The evaluation scripts parse target inference folders to evaluate model metrics.

### Example: Running Classification Evaluation
To score your classification outputs, pass the directory containing your inference generations as an argument:
```bash
python evaluate_classification.py --inference_folder \models_inference\classification
```

(Follow a similar pattern for evaluating explanation and equivalence results using their respective evaluation scripts).
