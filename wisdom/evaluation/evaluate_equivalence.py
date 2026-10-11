import argparse, sys, glob, os
import pandas as pd
from tqdm import tqdm
import evaluate
import numpy as np
from sentence_transformers import SentenceTransformer, util
from bert_score import score
import matplotlib.pyplot as plt
import seaborn as sns

SBERT_MODEL = SentenceTransformer("intfloat/multilingual-e5-base")
BERT_SCORE = evaluate.load("bertscore")
SACRE_BLEU = evaluate.load("sacrebleu")
REGION_MAP = {
    "Modern Standard Arabic": "Arab World",
    "Classical Arabic": "Arab World",

    "Morocco": "North Africa",
    "Algeria": "North Africa",
    "Tunisia": "North Africa",
    "Libya": "North Africa",
    "Egypt": "North Africa",
    "Mauritania": "North Africa",

    "Palestine": "Levant",
    "Jordan": "Levant",
    "Syria": "Levant",

    "Bahrain": "Arabian Peninsula",
    "Oman": "Arabian Peninsula",
    "Kuwait": "Arabian Peninsula",
    "Qatar": "Arabian Peninsula",
    "Saudi Arabia": "Arabian Peninsula",
    "United Arab Emirates": "Arabian Peninsula",
    "Yemen": "Arabian Peninsula",
    "Arabian Peninsula": "Arabian Peninsula",

    "China": "South Asia",
    "Hindi": "South Asia",
    "Kashmiri": "South Asia",

    "Catalan": "Europe and USA",
    "Danemark": "Europe and USA",
    "English": "Europe and USA",
    "France": "Europe and USA",
    "Germany": "Europe and USA",
    "Italy": "Europe and USA",
    "Luxembourg": "Europe and USA",
    "Spain": "Europe and USA",
    "Portugal": "Europe and USA",
}

def main():

    parser = argparse.ArgumentParser(description="equivalence_evaluation")
    parser.add_argument(
        "--inference_folder",
        dest="inference_folder",
        type=str,
        help="The path to the inference folder",
        default="inference",
    )
    args = parser.parse_args()


    files = glob.glob(os.path.join(args.inference_folder, "*.xlsx"))
    print(f"Evaluating {len(files)} files...")


    all_results = []
    all_lang_data = []

    for file_path in files:
        model_name = os.path.basename(file_path)

        print(f"\nProcessing: {model_name}...")

        dataset = pd.read_excel(file_path)

        result = evaluate_equivalence(dataset)
        sbert_mean = np.mean(result["sbert"])
        bertscore_mean = np.mean(result["bertscore"])

        print("\n===== FINAL RESULTS =====")
        print("SACREBLEU:", result["sacrebleu"])
        print("SBERT:", sbert_mean)
        print("BERTScore F1:", bertscore_mean)
        print("EM:", result["exact_match"])

        all_results.append((model_name, result["sacrebleu"], sbert_mean, bertscore_mean, result["exact_match"]))

        

        lang_df = evaluate_by_language(dataset)
        lang_out_file = file_path.replace(".xlsx", "_language_results.csv")
        lang_df["model"] = os.path.basename(file_path)
        all_lang_data.append(lang_df)
        lang_df.round(4).to_csv(lang_out_file, index=False)


        region_pair_df = evaluate_by_region_pair(dataset)
        matrix = region_pair_df.pivot_table(
            index="src_region",
            columns="tgt_region",
            values="sbert",   # or bertscore / hybrid score
            aggfunc="mean"
        )
        matrix.to_csv(f"results/cross_region_matrix_sbert_{model_name}.csv")

        plt.figure(figsize=(10, 7))

        sns.heatmap(
            matrix,
            annot=True,
            fmt=".2f",
            cmap="viridis",
            linewidths=0.5
        )

        plt.xlabel("Target Region")
        plt.ylabel("Source Region")

        plt.tight_layout()

        plt.savefig(f"results/cross_region_heatmap_{model_name}.pdf", format="pdf", bbox_inches="tight")

        plt.close()
    pd.DataFrame(all_results, columns=["file","sacrebleu", "sbert", "bertscore", "exact_match"]).round(4).to_csv(
        "results/equivalence_results.csv", index=False
    )

    if all_lang_data:
        full_lang_df = pd.concat(all_lang_data, ignore_index=True)
        
        full_lang_df = full_lang_df.rename(columns={
            "sacrebleu": "SacreBLEU",
            "sbert": "SS",
            "bertscore": "BertScore",
            "exact_match": "EM",
        })
        # overall per-language (across all models)
        aggregated_lang = full_lang_df.groupby("language").agg({
            "SacreBLEU": "mean",
            "SS": "mean",
            "BertScore": "mean",
            "EM": "mean",
        }).reset_index()

        aggregated_lang["Region"] = aggregated_lang["language"].map(REGION_MAP).fillna("Unknown")
        aggregated_lang = aggregated_lang.sort_values(by="Region")
        aggregated_lang.round(4).to_csv("results/equivalence_results_by_language.csv", index=False)

        aggregated_region = full_lang_df.groupby("region").agg({
            "SacreBLEU": "mean",
            "SS": "mean",
            "BertScore": "mean",
            "EM": "mean",
            "count": "sum"
        }).reset_index()

        aggregated_region.round(4).to_csv(
            "results/equivalence_results_by_region.csv",
            index=False
        )

def compute_sbert_similarity(references, predictions):
    ref_emb = SBERT_MODEL.encode(references, convert_to_tensor=True)
    pred_emb = SBERT_MODEL.encode(predictions, convert_to_tensor=True)

    cosine_scores = util.cos_sim(pred_emb, ref_emb)

    scores = []
    for i in range(len(references)):
        scores.append(cosine_scores[i][i].item())

    return scores

def clean(texts):
    return [t if isinstance(t, str) and t.strip() else "N/A" for t in texts]

def compute_bertscore(references, predictions):


    predictions = clean(predictions)
    references = clean(references)

    result = BERT_SCORE.compute(
        predictions=predictions, references=references, model_type="xlm-roberta-base"
    )

    return result["f1"]


def compute_sacrebleu(references, predictions):

    references = [[ref] for ref in references]

    result = SACRE_BLEU.compute(
        predictions=predictions, references=references
    )

    return result["score"]


def compute_exact_match(references, predictions):
    result = [1 if ref == pred else 0 for ref, pred in zip(references, predictions)]
    return sum(result) / len(result) if result else 0.0

def clean_text_column(series):
    return (
        series.fillna("")        # remove NaN
        .astype(str)             # force string
        .replace(r"^\s*$", "", regex=True)
        .tolist()
    )

def evaluate_equivalence(dataset):

    references = clean_text_column(dataset["Target Proverb"])
    predictions = clean_text_column(dataset["Generated Proverb"])

    semantic_similarity_scores = compute_sbert_similarity(references, predictions)
    bertscore_scores = compute_bertscore(references, predictions)
    sacrebleu_score = compute_sacrebleu(references, predictions)
    exact_match = compute_exact_match(references, predictions)

    return {"sacrebleu":sacrebleu_score, "sbert": semantic_similarity_scores, "bertscore": bertscore_scores, 'exact_match': exact_match}

    

def evaluate_by_language(dataset):
    results = []

    grouped = dataset.groupby("Source Language")

    for language, group in grouped:
        references = clean_text_column(group["Target Proverb"])
        predictions = clean_text_column(group["Generated Proverb"])


        sbert_scores = compute_sbert_similarity(references, predictions)
        bert_scores = compute_bertscore(references, predictions)
        sacrebleu_score = compute_sacrebleu(references, predictions)
        exact_match = compute_exact_match(references, predictions)


        results.append({
            "region": REGION_MAP.get(language, "Unknown"),
            "language": language,
            "count": len(group),
            "sacrebleu": sacrebleu_score,
            "sbert": float(np.mean(sbert_scores)),
            "bertscore": float(np.mean(bert_scores)),
            'exact_match': exact_match
        })

    return pd.DataFrame(results)

def get_region(lang):
    return REGION_MAP.get(lang, "Unknown")

def evaluate_by_region_pair(dataset):
    results = []

    dataset["src_region"] = dataset["Source Language"].map(get_region)
    dataset["tgt_region"] = dataset["Target Language"].map(get_region)

    grouped = dataset.groupby(["src_region", "tgt_region"])

    for (src_region, tgt_region), group in grouped:

        references = clean_text_column(group["Target Proverb"])
        predictions = clean_text_column(group["Generated Proverb"])

        sbert_scores = compute_sbert_similarity(references, predictions)
        bert_scores = compute_bertscore(references, predictions)
        sacrebleu_score = compute_sacrebleu(references, predictions)
        exact_match = compute_exact_match(references, predictions)

        results.append({
            "src_region": src_region,
            "tgt_region": tgt_region,
            "count": len(group),
            "sacrebleu": sacrebleu_score,
            "sbert": float(np.mean(sbert_scores)),
            "bertscore": float(np.mean(bert_scores)),
            "exact_match": exact_match
        })

    return pd.DataFrame(results)

# python evaluate_equivalence.py --inference_folder C:\Users\salmane\Desktop\commonsense\Inference\models_inference\Equivalence


if __name__ == "__main__":
    sys.exit(main())
