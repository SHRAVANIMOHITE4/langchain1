import os
from dotenv import load_dotenv
from langchain_huggingface import HuggingFacePipeline
from transformers import pipeline, AutoTokenizer, AutoModelForCausalLM
import torch

# 1. Load environment variables
load_dotenv()

# 2. Setup model and tokenizer
model_id = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    device_map="auto",
    torch_dtype=torch.float32
)

# 3. Create transformers pipeline
pipe = pipeline(
    "text-generation",
    model=model,
    tokenizer=tokenizer,
    max_new_tokens=20,
    temperature=0.7,
    do_sample=True
)

# 4. Wrap in LangChain HuggingFacePipeline
llm = HuggingFacePipeline(pipeline=pipe)

# 5. Invoke model

result = llm.invoke("What is the capital of Germany? Answer in one sentence.")

print(result)