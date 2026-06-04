import os,hashlib
from langchain_chroma import Chroma
from utils.config_handler import chroma_conf
from model.factory import embed_model
from langchain_text_splitters import RecursiveCharacterTextSplitter
from utils.path_tools import get_abs_path
from utils.file_handler import txt_loader,pdf_loader, listdir_with_allowed_type, get_file_md5_hex
from utils.logger_handler import logger

def check_md5(md5_str:str):
    if not os.path.exists(chroma_conf["md5_hex_store"]):
        return False
    with open(chroma_conf["md5_hex_store"],"r",encoding="utf-8") as f:
        for line in f:
            if line.strip() == md5_str:
                return True
    return False

def save_md5(md5_str:str):
    """将传入的md5字符串记录到文件内保存"""
    with open(chroma_conf["md5_hex_store"],"a",encoding="utf-8") as f:
        f.write(md5_str+"\n")

def get_file_documents(read_path: str):
    if read_path.endswith("txt"):
        return txt_loader(read_path)
    if read_path.endswith("pdf"):
        return pdf_loader(read_path)
    return []


class VectorStoreService:
    def __init__(self):
        self.vector_store = Chroma(
            collection_name=chroma_conf["collection_name"],
            embedding_function=embed_model,
            persist_directory=chroma_conf["persist_directory"]
        )
        self.spliter = RecursiveCharacterTextSplitter(
            chunk_size = chroma_conf["chunk_size"],
            chunk_overlap = chroma_conf["chunk_overlap"],
            separators = chroma_conf["separators"],
            length_function=len,
        )
    
    def get_retriever(self, data: str = "", filename: str = ""):
        """返回向量检索器，方便加入chain"""
        return self.vector_store.as_retriever(search_kwargs={"k":chroma_conf["k"]})
    
    def load_document(self):
        """将传入的字符串进行向量化，存入向量库中"""
        allowed_type_files = listdir_with_allowed_type(
            get_abs_path(chroma_conf["data_path"]),
            tuple(chroma_conf["allow_knowledge_file_type"])
        )

        for file in allowed_type_files:
            md5_hex = get_file_md5_hex(file)

            if check_md5(md5_hex):
                logger.info(f"[加载知识库]{file}内容已存在于知识库内，跳过")
                continue
            
            try:
                documents = get_file_documents(file)
                if not documents:
                    logger.warning(f"[加载知识库]{file}内无有效文本内容，跳过")
                    continue
                split_document = self.spliter.split_documents(documents)

                if not split_document:
                    logger.warning(f"[加载知识库]{file}分片后无有效文本内容，跳过")
                    continue
                # 添加至向量库
                self.vector_store.add_documents(split_document)
                # 保存md5，避免重复
                save_md5(md5_hex)
                logger.info(f"[加载知识库]{file}内容加载成功")
            except Exception as e:
                # exc_info为True会记录详细报错堆栈，如果为False仅记录报错信息本身
                logger.error(f"[加载知识库]{file}加载失败：{str(e)}",exc_info=True)
                continue
