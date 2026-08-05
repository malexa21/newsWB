import os
from dotenv import load_dotenv

from langchain.chains.summarize import load_summarize_chain
from langchain_community.document_loaders import PyPDFLoader
from langchain_openai import ChatOpenAI

load_dotenv()

def summarize_pdf(file_path, custom_prompt=""):
    loader = PyPDFLoader(file_path)
    docs = loader.load_and_split()
    llm = ChatOpenAI(temperature=0, model_name="gpt-3.5-turbo")
    chain = load_summarize_chain(llm, chain_type='map_reduce')
    summary = chain.invoke(docs)

return summary