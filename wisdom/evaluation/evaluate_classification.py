import argparse, sys, glob, os
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, f1_score, precision_score, confusion_matrix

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
    parser = argparse.ArgumentParser(description="classification_evaluation")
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

        result = evaluate_classification(dataset)

        print("\n===== FINAL RESULTS =====")
        print(f"Accuracy: {result['accuracy']:.4f}")
        print(f"Weighted Precision: {result['precision_weighted']:.4f}")
        print(f"Weighted F1: {result['f1_weighted']:.4f}")

        all_results.append(
            (model_name, result["accuracy"], result["precision_weighted"], result["f1_weighted"])
        )

        lang_df = evaluate_by_language(dataset)
        lang_out_file = file_path.replace(".xlsx", "_language_results.csv")
        lang_df["model"] = os.path.basename(file_path)
        all_lang_data.append(lang_df)
        lang_df.round(4).to_csv(lang_out_file, index=False)

    pd.DataFrame(
        all_results,
        columns=["Model", "Accuracy","Precision", "F1"]
    ).round(4).to_csv("results/classification_results.csv", index=False, encoding="utf-8")

    if all_lang_data:
        full_lang_df = pd.concat(all_lang_data, ignore_index=True)
        
        full_lang_df = full_lang_df.rename(columns={
            "accuracy": "Accuracy",
            "precision_weighted": "Precision",
            "f1_weighted": "F1"
        })
        # overall per-language (across all models)
        aggregated_lang = full_lang_df.groupby("language").agg({
            "Accuracy": "mean",
            "Precision": "mean",
            "F1": "mean",
        }).reset_index()

        aggregated_lang["Region"] = aggregated_lang["language"].map(REGION_MAP).fillna("Unknown")
        aggregated_lang = aggregated_lang.sort_values(by="Region")
        aggregated_lang.round(4).to_csv("results/classification_results_by_language.csv", index=False)

        aggregated_region = full_lang_df.groupby("region").agg({
            "Accuracy": "mean",
            "Precision": "mean",
            "F1": "mean",
            "count": "sum"
        }).reset_index()

        aggregated_region.round(4).to_csv(
            "results/classification_results_by_region.csv",
            index=False
        )
        


def evaluate_classification(dataset):

    # Clean / ensure strings
    y_true = dataset["Category"].astype(str).tolist()
    y_pred = dataset["Generated Category"].astype(str).tolist()

    accuracy = accuracy_score(y_true, y_pred)
    f1_weighted = f1_score(y_true, y_pred, average="weighted")
    precision_weighted = precision_score(y_true, y_pred, average="weighted", zero_division=0)

    report = classification_report(y_true, y_pred, zero_division=0)

    cm = confusion_matrix(y_true, y_pred)

    return {
        "accuracy": accuracy,
        "f1_weighted": f1_weighted,
        "precision_weighted": precision_weighted,
        "report": report,
        "confusion_matrix": cm,
    }


def evaluate_by_language(dataset):
    results = []

    for lang, group in dataset.groupby("Language"):
        y_true = group["Category"].astype(str).tolist()
        y_pred = group["Generated Category"].astype(str).tolist()

        results.append({
            "region": REGION_MAP.get(lang, "Unknown"),
            "language": lang,
            "count": len(group),
            "accuracy": accuracy_score(y_true, y_pred),
            "f1_weighted": f1_score(y_true, y_pred, average="weighted", zero_division=0),
            "precision_weighted" : precision_score(y_true, y_pred, average="weighted", zero_division=0)
        })

    return pd.DataFrame(results)



# python evaluate_classification.py --inference_folder C:\Users\salmane\Desktop\commonsense\Inference\models_inference\classification


if __name__ == "__main__":
    sys.exit(main())