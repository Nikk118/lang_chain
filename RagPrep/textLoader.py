from langchain_classic.text_splitter import TokenTextSplitter,RecursiveCharacterTextSplitter
from langchain_classic.document_loaders import PyPDFLoader,TextLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_classic.vectorstores import FAISS


# loader=TextLoader("file.txt")
loader=PyPDFLoader("resume.pdf")

data=loader.load()

embedding=HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)
splitter=RecursiveCharacterTextSplitter(
   chunk_size=800,
   chunk_overlap=100
)

chunks=splitter.split_documents(data)

db=FAISS.from_documents(chunks,embedding)

retriever =db.as_retriever()
results=retriever._get_relevant_documents("about nikhil projects",k=2)

for r in results:
    print(r.page_content)
    break

db.save_local("faiss_index")