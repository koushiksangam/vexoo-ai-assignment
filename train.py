import numpy as np
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, Trainer, TrainingArguments
from peft import LoraConfig, get_peft_model

def run_fine_tuning_setup():
    # Dataset Handling: GSM8K from Hugging Face
    print("Loading GSM8K dataset...")
    dataset = load_dataset("openai/gsm8k", "main")
    
    # 3000 samples for training, 1000 for evaluation
    train_data = dataset["train"].select(range(3000))
    test_data = dataset["test"].select(range(1000))

    # Tokenization (LLaMA architecture)
    model_id = "meta-llama/Llama-3.2-1B"
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    tokenizer.pad_token = tokenizer.eos_token
    
    model = AutoModelForCausalLM.from_pretrained(model_id)

    # Fine-tuning Strategy: LoRA (Efficient Adaptation)
    lora_config = LoraConfig(
        r=8,
        lora_alpha=32,
        target_modules=["q_proj", "v_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM"
    )
    model = get_peft_model(model, lora_config)

    def tokenize_function(examples):
        inputs = [q + " " + a for q, a in zip(examples['question'], examples['answer'])]
        return tokenizer(inputs, padding="max_length", truncation=True, max_length=256)

    tokenized_train = train_data.map(tokenize_function, batched=True)
    tokenized_test = test_data.map(tokenize_function, batched=True)

    # Evaluation: Exact Match accuracy
    def compute_metrics(eval_preds):
        logits, labels = eval_preds
        predictions = np.argmax(logits, axis=-1)
        # Check for exact matches between predicted tokens and labels
        accuracy = (predictions == labels).mean()
        return {"exact_match_accuracy": accuracy}

    # Training Loop Configuration
    training_args = TrainingArguments(
        output_dir="./gsm8k_lora_results",
        per_device_train_batch_size=4,
        gradient_accumulation_steps=4,
        learning_rate=2e-4,
        num_train_epochs=1,
        logging_steps=10,
        evaluation_strategy="steps"
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_train,
        eval_dataset=tokenized_test,
        compute_metrics=compute_metrics
    )

    print("Setup Complete. Training loop ready to execute.")
    # trainer.train() # Commented out to prevent heavy local compute usage

if __name__ == "__main__":
    run_fine_tuning_setup()