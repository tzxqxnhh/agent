import os,hashlib
from utils.logger_handler import logger


def get_file_md5_hex(filepath: str):
    """获取文件的md5的十六进制字符串"""
    if not os.path.exists(filepath):
        logger.error(f"[md5计算]文件{filepath}不存在")

def listdir_with_allowed_type():
    """返回文件夹内的文件列表（允许的文件后缀）"""
    pass

def pdf_loader():
    pass

def txt_loader():
    pass