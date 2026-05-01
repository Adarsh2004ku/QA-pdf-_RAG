from langchain_community.document_loaders import PyPDFLoader

data = PyPDFLoader("Complete ML Notes.pdf").load()
print(data[15].page_content)