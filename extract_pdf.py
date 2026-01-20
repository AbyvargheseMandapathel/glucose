import pypdf
import sys

pdf_path = "Exploring_Nutritional_Influence_on_Blood_Glucose_Forecasting_for_Type_1_Diabetes_Using_Explainable_AI.pdf"

try:
    reader = pypdf.PdfReader(pdf_path)
    text = ""
    for page in reader.pages:
        text += page.extract_text() + "\n"
    
    with open("pdf_content.txt", "w", encoding="utf-8") as f:
        f.write(text)
    
    print("PDF content extracted to pdf_content.txt")
    print(text[:2000]) # Print first 2000 chars to check
except Exception as e:
    print(f"Error reading PDF: {e}")
