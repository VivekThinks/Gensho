
import json
from paddleocr import PaddleOCR

# Initialize the Korean OCR model
ocr = PaddleOCR(
    lang="korean",
    device="cpu"
)

# Image to process
image_path = "backend/Vasco.png"

print("Reading image...")

# Run OCR
results = ocr.predict(image_path)

# Store recognized text in a structured format
ocr_data = []

for result in results:
    texts = result["rec_texts"]
    scores = result["rec_scores"]
    boxes = result["rec_boxes"]

    for text, score, box in zip(texts, scores, boxes):
        ocr_data.append({
            "text": text,
            "confidence": float(score),
            "coordinates": box.tolist()
        })

# Save results as JSON
with open("backend/ocr_results.json", "w", encoding="utf-8") as file:
    json.dump(ocr_data, file, ensure_ascii=False, indent=4)

print("OCR results saved successfully!")
