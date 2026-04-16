# Jag importerar alla bibliotek som behövs
import streamlit as st
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

# Jag läser in FAQ-dokumentet och delar upp det i frågor och svar
def load_faq():
    faq = []
    with open("faq.txt", "r", encoding="utf-8") as f:
        lines = f.readlines()
        question = ""
        answer = ""
        for line in lines:
            line = line.strip()
            # Jag identifierar rader som börjar med "Fråga:" och "Svar:"
            if line.startswith("Fråga:"):
                question = line.replace("Fråga:", "").strip()
            elif line.startswith("Svar:"):
                answer = line.replace("Svar:", "").strip()
                faq.append((question, answer))
    return faq

# Jag laddar in FAQ-datan
faq_data = load_faq()

# Jag laddar en förtränad språkmodell som kan omvandla text till vektorer
model = SentenceTransformer('paraphrase-MiniLM-L6-v2')

# Jag separerar frågorna och svaren i egna listor
questions = [q for q, a in faq_data]
answers = [a for q, a in faq_data]

# Jag omvandlar alla FAQ-frågor till vektorer (embeddings)
# Detta gör det möjligt att jämföra användarens fråga med FAQ-frågorna
question_embeddings = model.encode(questions)

# Jag sätter upp Streamlit-sidan
st.title("💬 TechSupport AB - Kundtjänst (Offline)")
st.write("Hej! Jag är TechSupport ABs chattbot. Ställ en fråga så hjälper jag dig!")

# Jag skapar en textruta där användaren kan skriva sin fråga
user_input = st.text_input("Skriv din fråga här:")

if st.button("Skicka") and user_input:
    # Jag omvandlar användarens fråga till en vektor
    input_emb = model.encode([user_input])
    
    # Jag jämför användarens fråga med alla FAQ-frågor med cosine similarity
    sims = cosine_similarity(input_emb, question_embeddings)
    
    # Jag hittar den FAQ-fråga som liknar mest
    best_idx = np.argmax(sims)
    
    # Jag visar svaret om likheten är tillräckligt hög (över 50%)
    if sims[0][best_idx] > 0.5:
        st.write("**Svar:**", answers[best_idx])
    else:
        st.write("Jag hittar tyvärr inget svar på din fråga.")

st.markdown("---")
st.caption("Denna chattbot använder RAG-teknik och körs helt lokalt utan API-nyckel.")

# ============================================================
# HUR DENNA MODELL HADE KUNNAT ANVÄNDAS I VERKLIGHETEN
# ============================================================
# Denna chattbot hade kunnat användas av ett riktigt företag för att
# automatisera kundsupport dygnet runt utan att behöva ha personal tillgänglig.
# Fördelen med denna lokala lösning är att ingen data skickas till externa servrar.
#
# MÖJLIGHETER:
# - Sparar tid och pengar för företaget genom automatiserad support
# - Tillgänglig 24/7 vilket ökar kundnöjdheten
# - Ingen API-kostnad eftersom modellen körs lokalt
# - Säkrare för känslig data eftersom inget skickas externt
#
# UTMANINGAR:
# - Chattboten kan bara svara på frågor som finns i FAQ-dokumentet
# - Kräver mer datorkraft än en molnbaserad lösning
# - Svårare att uppdatera och underhålla än en molnlösning
#
# ETISKA PERSPEKTIV:
# - Det är viktigt att kunden alltid vet att de pratar med en bot och inte en människa
# - Boten ska alltid kunna hänvisa kunden till en mänsklig handläggare vid behov
# - Eftersom allt körs lokalt hanteras personuppgifter säkrare
# ============================================================