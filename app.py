
import streamlit as st
import torch
from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification

labels = {0:'Business',1:'Health',2:'Sports',3:'Technology'}

tokenizer = DistilBertTokenizerFast.from_pretrained("./saved_model")
model = DistilBertForSequenceClassification.from_pretrained("./saved_model")

st.title("Document Classifier")

text = st.text_area("Enter document")

if st.button("Classify"):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True)
    with torch.no_grad():
        outputs = model(**inputs)

    probs = torch.softmax(outputs.logits, dim=1)
    conf, pred = torch.max(probs, dim=1)

    st.success(f"Category: {labels[pred.item()]}")
    st.write(f"Confidence: {conf.item()*100:.2f}%")
