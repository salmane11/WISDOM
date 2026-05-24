import argparse, sys, glob, os
import pandas as pd
from tqdm import tqdm
import evaluate
import numpy as np
from sentence_transformers import SentenceTransformer, util
from bert_score import score

#SBERT_MODEL = SentenceTransformer("all-mpnet-base-v2")
SBERT_MODEL = SentenceTransformer("all-MiniLM-L6-v2")
BERT_SCORE = evaluate.load("bertscore")
SACRE_BLEU = evaluate.load("sacrebleu")


REGION_MAP = {
    "Modern Standard Arabic ": "Arab World",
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

    "Mandarin": "South Asia",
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

    parser = argparse.ArgumentParser(description="explanation_evaluation")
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
    all_category_results = []
    all_lang_data = []

    for file_path in files:
        model_name = os.path.basename(file_path)
        print(f"\nProcessing: {model_name}...")

        dataset = pd.read_excel(file_path)

        result = evaluate_explanations(dataset)
        sbert_mean = np.mean(result["sbert"])
        bertscore_mean = np.mean(result["bertscore"])

        print("\n===== FINAL RESULTS =====")
        print("SACREBLEU:", result["sacrebleu"])
        print("SBERT:", sbert_mean)
        print("BERTScore F1:", bertscore_mean)

        all_results.append((model_name, result["sacrebleu"], sbert_mean, bertscore_mean))

        # CATEGORY
        cat_results = evaluate_by_category(dataset)
        for category, metrics in cat_results.items():
            all_category_results.append({
                "file": model_name,
                "Category": category,
                "sacrebleu": metrics["sacrebleu"],
                "sbert": metrics["sbert"],
                "bertscore": metrics["bertscore"]
            })

        # LANGUAGE
        lang_df = evaluate_by_language(dataset)
        lang_out_file = file_path.replace(".xlsx", "_language_results.csv")
        lang_df["model"] = os.path.basename(file_path)
        all_lang_data.append(lang_df)
        lang_df.round(4).to_csv(lang_out_file, index=False)


    pd.DataFrame(all_results, columns=["file","sacrebleu", "sbert", "bertscore"]).to_csv(
        "results/explanation_results.csv", index=False
    )
    pd.DataFrame(all_category_results).to_csv(
        "results/explanation_results_by_category.csv", index=False
    )

    if all_lang_data:
        full_lang_df = pd.concat(all_lang_data, ignore_index=True)
        
        # overall per-language (across all models)
        aggregated_lang = full_lang_df.groupby("language").agg({
            "BLEU": "mean",
            "SS": "mean",
            "BERTScore": "mean",
        }).reset_index()
        
        aggregated_lang["Region"] = aggregated_lang["language"].map(REGION_MAP).fillna("Unknown")
        aggregated_lang = aggregated_lang.sort_values(by="Region")
        aggregated_lang.round(4).to_csv("results/explanation_results_by_language.csv", index=False)

        aggregated_region = full_lang_df.groupby("region").agg({
            "BLEU": "mean",
            "SS": "mean",
            "BERTScore": "mean",
            "count": "sum"
        }).reset_index()

        aggregated_region.round(4).to_csv(
            "results/explanation_results_by_region.csv",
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


def compute_bertscore(references, predictions):

    result = BERT_SCORE.compute(
        predictions=predictions, references=references, lang="en"
    )

    return result["f1"]


def compute_sacrebleu(references, predictions):

    references = [[ref] for ref in references]

    result = SACRE_BLEU.compute(
        predictions=predictions, references=references
    )

    return result["score"]

def clean_text_column(series):
    return (
        series.fillna("")        # remove NaN
        .astype(str)             # force string
        .replace(r"^\s*$", "", regex=True)
        .tolist()
    )

def evaluate_explanations(dataset):

    references = clean_text_column(dataset["English Explanation"])
    predictions = clean_text_column(dataset["Generated Explanation"])

    semantic_similarity_scores = compute_sbert_similarity(references, predictions)
    bertscore_scores = compute_bertscore(references, predictions)
    sacrebleu_score = compute_sacrebleu(references, predictions)

    return {"sacrebleu":sacrebleu_score, "sbert": semantic_similarity_scores, "bertscore": bertscore_scores}

    


def evaluate_by_category(dataset):
    results = {}

    grouped = dataset.groupby("Category")

    for category, group in grouped:
        references = clean_text_column(group["English Explanation"])
        predictions = clean_text_column(group["Generated Explanation"])

        sbert_scores = compute_sbert_similarity(references, predictions)
        bert_scores = compute_bertscore(references, predictions)
        sacrebleu_score = compute_sacrebleu(references, predictions)


        results[category] = {
            "sacrebleu": sacrebleu_score,
            "sbert": float(np.mean(sbert_scores)),
            "bertscore": float(np.mean(bert_scores)),
        }

    return results
    

def evaluate_by_language(dataset):
    results = []

    for lang, group in dataset.groupby("Language"):
        references = clean_text_column(group["English Explanation"])
        predictions = clean_text_column(group["Generated Explanation"])

        sbert_scores = compute_sbert_similarity(references, predictions)
        bert_scores = compute_bertscore(references, predictions)
        sacrebleu_score = compute_sacrebleu(references, predictions)

        results.append({
            "region": REGION_MAP.get(lang, "Unknown"),
            "language": lang,
            "count": len(group),
            "BLEU": sacrebleu_score,
            "SS": float(np.mean(sbert_scores)),
            "BERTScore" : float(np.mean(bert_scores))
        })

    return pd.DataFrame(results)

# python evaluate_explanations.py --inference_folder C:\Users\salmane\Desktop\commonsense\Inference\models_inference\Explanation


if __name__ == "__main__":
    sys.exit(main())
