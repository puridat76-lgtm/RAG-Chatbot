from transformers import AutoTokenizer, AutoModelForCausalLM

model_name = "bigscience/bloomz-1b1"

def load_model():
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name)
    return tokenizer, model
