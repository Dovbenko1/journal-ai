from sentence_transformers import SentenceTransformer

print("Loading model...")

model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

print("Model loaded!")

text = "Koło naukowe: Apple"

embedding = model.encode(text)

print("Embedding created!")
print("Vector size:", len(embedding))
print("First 5 values:", embedding[:5])