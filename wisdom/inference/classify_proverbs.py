import argparse, sys
import pandas as pd
from openai import OpenAI
from google import genai
from tqdm import tqdm
import anthropic
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

OPENAI_CLIENT = OpenAI(
    api_key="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"
)
GEMINI_CLIENT = genai.Client(api_key="AIzaSyCgU2Hde4MianKrMcEApecfqbX-vjx4XDI")
DEEPSEEK_CLIENT = OpenAI(
    api_key="sk-dde5dfc84f7645c7870030001b8fbf27",
    base_url="https://api.deepseek.com",
)

CLAUDE_CLIENT = anthropic.Anthropic(
    api_key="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"
)

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,     
    bnb_4bit_quant_type="nf4",         
    bnb_4bit_compute_dtype="bfloat16"
)

# QWEN_TOKENIZER = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")
# QWEN_MODEL = AutoModelForCausalLM.from_pretrained(
#     "Qwen/Qwen3-8B", quantization_config=bnb_config, device_map="auto"
# )

# LLAMA_TOKENIZER = AutoTokenizer.from_pretrained("meta-llama/Llama-3.1-8B-Instruct")
# LLAMA_MODEL = AutoModelForCausalLM.from_pretrained(
#     "meta-llama/Llama-3.1-8B-Instruct", quantization_config=bnb_config, device_map="auto"
# )

# MISTRAL_TOKENIZER = AutoTokenizer.from_pretrained("mistralai/Mistral-7B-Instruct-v0.2")
# MISTRAL_MODEL = AutoModelForCausalLM.from_pretrained(
#     "mistralai/Mistral-7B-Instruct-v0.2", quantization_config=bnb_config, device_map="auto"
# )


def main():
    parser = argparse.ArgumentParser(description="commonsense_inference")
    parser.add_argument(
        "--model_name",
        dest="model_name",
        type=str,
        help="The model name",
        default="gpt-4o",
    )
    parser.add_argument(
        "--dataset_path",
        dest="dataset_path",
        type=str,
        help=" The dataset path",
        default="explanations_test.xlsx",
    )
    parser.add_argument(
        "--output_file",
        dest="output_file",
        type=str,
        help="The path to the output file",
        default="explanations_gpt-4o.xlsx",
    )
    args = parser.parse_args()

    dataset = pd.read_excel(args.dataset_path)
    
    if "gpt" in args.model_name:
        result = explain_with_gpt(dataset, args.model_name)
    if "gemini" in args.model_name:
        result = explain_with_gemini(dataset, args.model_name)
    if "deepseek" in args.model_name:
        result = explain_with_deepseek(dataset, args.model_name)
    if "claude" in args.model_name:
        result = explain_with_claude(dataset, args.model_name)
    if "qwen" in args.model_name:
        result = explain_with_qwen(dataset)
    if "llama" in args.model_name:
        result = explain_with_llama(dataset)
    if "mistral" in args.model_name:
        result = explain_with_mistral(dataset)

    result.to_excel(args.output_file, index=False)

def compose_prompt (language, proverb):
    return f"""You are an expert in world proverbs, cultural anthropology, and linguistics.

        Task: Select exactly one category from the list below that best describes the given proverb.

        Context:
        - Language/Culture: {language}
        - Proverb: "{proverb}"

        Possible categories:
        - Fate, Religion & Providence
        - Wisdom, Knowledge & Experience
        - Character, Ethics & Morality
        - Human Nature, Emotions & Psychological States
        - Family, Love & Gender
        - Friendship, Conflict & Social Relations
        - Social Norms, Etiquette & Customs
        - Communication & Speech
        - Power, Justice & Governance
        - Wealth, Work & Economic Life
        - Time, Change & Life Circumstances
        - Nature, Animals & Environment
        - Daily Life, Health & Material Living
        - Success, Strategy & Ambition
        - Humor, Irony, Paradox & Folly
        - Life, Death & Existential Reflection
        - Hospitality, Generosity & Reciprocity
        - Luck & Chance
        - Appearance vs. Reality
        - Self & Identity

        Requirements:
        1. Output Format: Provide EXACTLY the name of the chosen category. Do not include introductory text, conversational filler, punctuation, or any additional information.
        2. Accuracy & Constraints: Write the category exactly as it is written in the provided list.

        Category: """


def explain_with_qwen(dataset):
    for index, row in tqdm(
        dataset.iterrows(), total=len(dataset), desc="Processing Proverbs"
    ):

        prompt = compose_prompt(row['Language'], row['Proverb'])

        messages = [{"role": "user", "content": prompt}]
        text = QWEN_TOKENIZER.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        model_inputs = QWEN_TOKENIZER([text], return_tensors="pt").to(QWEN_MODEL.device)

        generated_ids = QWEN_MODEL.generate(**model_inputs, max_new_tokens=124)
        output_ids = generated_ids[0][len(model_inputs.input_ids[0]) :].tolist()

        try:
            # rindex finding 151668 (</think>)
            think_index = len(output_ids) - output_ids[::-1].index(151668)
        except ValueError:
            think_index = 0

        content = QWEN_TOKENIZER.decode(
            output_ids[think_index:], skip_special_tokens=True
        ).strip("\n")
        if index == 0:
            thinking_content = QWEN_TOKENIZER.decode(
                output_ids[:think_index], skip_special_tokens=True
            ).strip("\n")
            print(prompt)
            print(thinking_content)
            print(content)
        dataset.loc[index, "Generated Category"] = content

    return dataset


def explain_with_llama(dataset):
    for index, row in tqdm(
        dataset.iterrows(), total=len(dataset), desc="Processing Proverbs"
    ):

        prompt = compose_prompt(row['Language'], row['Proverb'])

        messages = [{"role": "user", "content": prompt}]
        text = LLAMA_TOKENIZER.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        model_inputs = LLAMA_TOKENIZER([text], return_tensors="pt").to(
            LLAMA_MODEL.device
        )

        generated_ids = LLAMA_MODEL.generate(**model_inputs, max_new_tokens=124)
        output_ids = generated_ids[0][len(model_inputs.input_ids[0]) :].tolist()
        content = LLAMA_TOKENIZER.decode(output_ids, skip_special_tokens=True).strip(
            "\n"
        )

        if index == 0:
            print(prompt)
            print(content)
        dataset.loc[index, "Generated Category"] = content

    return dataset


def explain_with_mistral(dataset):
    for index, row in tqdm(
        dataset.iterrows(), total=len(dataset), desc="Processing Proverbs"
    ):

        prompt = compose_prompt(row['Language'], row['Proverb'])

        messages = [{"role": "user", "content": prompt}]
        text = MISTRAL_TOKENIZER.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        model_inputs = MISTRAL_TOKENIZER([text], return_tensors="pt").to(
            MISTRAL_MODEL.device
        )

        generated_ids = MISTRAL_MODEL.generate(**model_inputs, max_new_tokens=124)
        output_ids = generated_ids[0][len(model_inputs.input_ids[0]) :].tolist()
        content = MISTRAL_TOKENIZER.decode(output_ids, skip_special_tokens=True).strip(
            "\n"
        )

        if index == 0:
            print(prompt)
            print(content)
        dataset.loc[index, "Generated Category"] = content

    return dataset


def explain_with_gpt(dataset, model_name):
    for index, row in tqdm(
        dataset.iterrows(), total=len(dataset), desc="Processing Proverbs"
    ):

        prompt = compose_prompt(row['Language'], row['Proverb'])

        try:
            response = OPENAI_CLIENT.responses.create(
                model=model_name,
                input=[
                    {
                        "role": "user",
                        "content": [{"type": "input_text", "text": prompt}],
                    }
                ],
            )

            extracted_text = response.output_text
            if index == 0:
                print(prompt)
                print(extracted_text)
            dataset.loc[index, "Generated Category"] = extracted_text

        except Exception as e:
            print(f"ERROR: {e}")
            return dataset
    return dataset


def explain_with_gemini(dataset, model_name):
    for index, row in tqdm(
        dataset.iterrows(), total=len(dataset), desc="Processing Proverbs"
    ):

        prompt = compose_prompt(row['Language'], row['Proverb'])

        try:
            response = GEMINI_CLIENT.models.generate_content(
                model=model_name,
                contents=prompt,
            )

            extracted_text = response.text
            if index == 0:
                print(prompt)
                print(extracted_text)
            dataset.loc[index, "Generated Category"] = extracted_text

        except Exception as e:
            print(f"ERROR: {e}")
            return dataset
    return dataset


def explain_with_deepseek(dataset, model_name):
    for index, row in tqdm(
        dataset.iterrows(), total=len(dataset), desc="Processing Proverbs"
    ):

        prompt = compose_prompt(row['Language'], row['Proverb'])

        try:

            response = DEEPSEEK_CLIENT.chat.completions.create(
                model=model_name,
                messages=[
                    {
                        "role": "user",
                        "content": prompt,
                    }
                ],
                stream=False,
                reasoning_effort="high",
                extra_body={"thinking": {"type": "enabled"}},
            )

            extracted_text = response.choices[0].message.content
            if index == 0:
                print(prompt)
                print(extracted_text)
            dataset.loc[index, "Generated Category"] = extracted_text

        except Exception as e:
            print(f"ERROR: {e}")
            return dataset
    return dataset


def explain_with_claude(dataset, model_name):
    for index, row in tqdm(
        dataset.iterrows(), total=len(dataset), desc="Processing Proverbs"
    ):

        prompt = compose_prompt(row['Language'], row['Proverb'])

        try:
            message = CLAUDE_CLIENT.messages.create(
                model=model_name,
                max_tokens=124,
                messages=[{"role": "user", "content": prompt}],
            )

            extracted_text = message.content[0].text
            if index == 0:
                print(prompt)
                print(extracted_text)
            dataset.loc[index, "Generated Category"] = extracted_text

        except Exception as e:
            print(f"ERROR: {e}")
            return dataset
    return dataset


# python classify_proverbs.py --model_name gpt-5.4-2026-03-05 --dataset_path test1.xlsx --output_file models_inference/classification/categories_gpt_54.xlsx
# python classify_proverbs.py --model_name gemini-3-flash-preview --dataset_path test1.xlsx --output_file models_inference/classification/categories_gemini.xlsx
# python classify_proverbs.py --model_name claude-haiku-4-5-20251001 --dataset_path test1.xlsx --output_file models_inference/classification/categories_claude.xlsx
# python classify_proverbs.py --model_name deepseek-v4-flash --dataset_path test1.xlsx --output_file models_inference/classification/categories_deepseek.xlsx
# python classify_proverbs.py --model_name llama --dataset_path test1.xlsx --output_file models_inference/classification/categories_llama.xlsx
# python classify_proverbs.py --model_name qwen --dataset_path test1.xlsx --output_file models_inference/classification/categories_qwen.xlsx
# python classify_proverbs.py --model_name mistral --dataset_path test1.xlsx --output_file models_inference/classification/categories_mistral.xlsx



if __name__ == "__main__":
    sys.exit(main())
