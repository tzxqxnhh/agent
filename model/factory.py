"""
模型工厂模块
使用工厂模式统一创建对话模型和嵌入模型实例
根据 base_url 自动选择 ChatOpenAI 或 ChatDeepSeek:
  - base_url 含 "deepseek.com" → ChatDeepSeek (DeepSeek 官网)
  - 其他 (如 siliconflow.cn) → ChatOpenAI (OpenAI 兼容 API)
模块加载时即创建全局单例: chat_model / embed_model
"""
from abc import ABC, abstractmethod
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_deepseek import ChatDeepSeek
from utils.config_handler import rag_conf, agent_conf


def _create_chat_model(config: dict):
    """根据 base_url 自动选择合适的对话模型类"""
    base_url = config.get("base_url", "")
    if "deepseek.com" in base_url:
        return ChatDeepSeek(**config)
    else:
        return ChatOpenAI(**config)


class BaseModelFactory(ABC):
    """模型工厂抽象基类"""

    @abstractmethod
    def generator(self):
        """子类实现具体模型创建逻辑，返回模型实例"""
        pass


class ChatModelFactory(BaseModelFactory):
    """对话模型工厂，支持多配置切换，只需修改使用的 key"""

    def generator(self):
        return _create_chat_model(agent_conf["deepseek-v4"])


class EmbeddingsFactory(BaseModelFactory):
    """嵌入模型工厂 (BAAI/bge-m3 via SiliconFlow)"""

    def generator(self):
        return OpenAIEmbeddings(**rag_conf["embedding"])


# 全局单例，项目其他模块直接 import 使用
chat_model = ChatModelFactory().generator()
embed_model = EmbeddingsFactory().generator()