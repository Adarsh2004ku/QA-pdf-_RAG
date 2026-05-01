from langchain_community.document_loaders import TextLoader

data = TextLoader("example.txt").load()
print(data[0].page_content)