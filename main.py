from fastapi import FastAPI
from transformers import pipeline

app = FastAPI()

# Load model (small model recommended)
generator = pipeline(
    "text-generation",
    model="mistralai/mistral-7b-instruct:free"
)

@app.get("/")
def root():
    return {"status": "online"}

@app.post("/chat")
def chat(prompt: str):
    output = generator(prompt, max_new_tokens=150)
    return {
        "response": output[0]["generated_text"]
    }
