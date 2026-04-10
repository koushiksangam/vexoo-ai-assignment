**Vexoo Labs AI Engineer Assignment**

---

##### This folder contains my solutions for the Vexoo Labs assignment, focusing on document ingestion and model fine tuning.

##### 

* ##### **Files Included:**

##### ingestion.py: Implementation of the sliding window and knowledge pyramid.

##### train.py: Setup script for fine tuning LLaMA 3.2 1B on the GSM8K dataset.

report.pdf: Summary of architecture and the bonus question.

---

* ##### **Setup Instructions:**

##### Step 1: Install Dependencies

Open your terminal or command prompt. Type the following line and press Enter: pip install transformers datasets peft torch

---

##### Step 2: Running Part 1 (Document Ingestion)

Run the script directly in your terminal. It includes a small sample text to demonstrate the sliding window and pyramid retrieval logic. Type this and press Enter: python ingestion.py

---

##### Step 3: Running Part 2 (Model Training Setup)

Type this and press Enter: python train.py

---

##### Note on Part 2: The script handles data loading, tokenization, and LoRA setup. The actual training command is commented out at the bottom of the script to prevent accidental heavy GPU usage on local machines. You will also need Hugging Face credentials to download the LLaMA weights if you choose to run the full training loop.

