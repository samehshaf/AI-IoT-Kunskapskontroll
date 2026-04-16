# Jag importerar alla bibliotek som behövs
import streamlit as st
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# Min API-nyckel till Google Gemini
GOOGLE_API_KEY = "din-riktiga-nyckel"

# Jag laddar in mitt FAQ-dokument
@st.cache_resource
def ladda_dokument():
    loader = TextLoader("faq.txt", encoding="utf-8")
    dokument = loader.load()
    
    text_splitter = CharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    bitar = text_splitter.split_documents(dokument)
    
    # Jag använder en gratis lokal embedding-modell
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    )
    databas = FAISS.from_documents(bitar, embeddings)
    retriever = databas.as_retriever()
    
    # Jag använder Gemini 2.5 Flash som är den senaste gratis modellen
    llm = ChatGoogleGenerativeAI(
        model="gemini-2.0-flash-lite",
        google_api_key=GOOGLE_API_KEY,
        temperature=0.3
    )
    
    prompt = ChatPromptTemplate.from_template("""
    Du är en hjälpsam kundtjänstbot för TechSupport AB.
    Svara bara baserat på informationen nedan.
    Om du inte hittar svaret, säg att du inte vet.
    
    Information: {context}
    
    Fråga: {question}
    """)
    
    kedja = (
        {"context": retriever, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    
    return kedja

# Jag sätter upp Streamlit-sidan
st.title("💬 TechSupport AB - Kundtjänst")
st.write("Hej! Jag är TechSupport ABs chattbot. Ställ en fråga så hjälper jag dig!")

kedja = ladda_dokument()

fraga = st.text_input("Skriv din fråga här:")

if st.button("Skicka"):
    if fraga:
        with st.spinner("Tänker..."):
            svar = kedja.invoke(fraga)
        st.write("**Svar:**", svar)
    else:
        st.write("Skriv en fråga först!")

st.markdown("---")
st.caption("Denna chattbot använder RAG-teknik och är baserad på TechSupport ABs FAQ.")

# ============================================================
# HUR DENNA MODELL HADE KUNNAT ANVÄNDAS I VERKLIGHETEN
# ============================================================
# Denna chattbot hade kunnat användas av ett riktigt företag för att
# automatisera kundsupport dygnet runt utan att behöva ha personal tillgänglig.
#
# MÖJLIGHETER:
# - Sparar tid och pengar för företaget genom automatiserad support
# - Tillgänglig 24/7 vilket ökar kundnöjdheten
# - Kan enkelt uppdateras med ny information genom att uppdatera FAQ-dokumentet
# - Skalbar lösning som kan hantera många kunder samtidigt
#
# UTMANINGAR:
# - Chattboten kan ge felaktiga svar om dokumentet inte är uppdaterat
# - Känslig kundinformation måste hanteras varsamt enligt GDPR
# - Kunder kan bli frustrerade om chattboten inte förstår deras fråga
#
# ETISKA PERSPEKTIV:
# - Det är viktigt att kunden alltid vet att de pratar med en bot och inte en människa
# - Boten ska alltid kunna hänvisa kunden till en mänsklig handläggare vid behov
# - Personuppgifter som delas i chatten måste hanteras enligt GDPR
# ============================================================