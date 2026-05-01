from langchain_community.document_loaders import WebBaseLoader
url = "https://www.apple.com/in/macbook-air/?afid=p240%7Cgo~cmp-11182149775~adg-109263621733~ad-780589903604_kwd-2470748113850~dev-c~ext-~prd-~mca-~nt-search&cid=aos-in-kwgo-txt-mac-mac--"
data = WebBaseLoader(url).load()
print(len(data))