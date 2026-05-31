"""
测试 config_handler 读取 YAML 配置，并创建嵌入模型和对话模型
"""
import sys
from utils.config_handler import rag_conf, agent_conf, chroma_conf, prompt_conf
from langchain_openai import OpenAIEmbeddings
from langchain_deepseek import ChatDeepSeek


def test_load_yaml():
    """测试 YAML 配置加载"""
    print("=" * 50)
    print("测试1: 检查 YAML 配置加载")
    print("=" * 50)

    print("\n[agent_conf] 对话模型配置:")
    for k, v in agent_conf.get("deepseek", {}).items():
        print(f"  {k}: {v}")

    print("\n[rag_conf] 嵌入模型配置:")
    for k, v in rag_conf.get("embedding", {}).items():
        print(f"  {k}: {v}")

    print("\n[chroma_conf] 向量库配置:")
    print(f"  {chroma_conf}")

    print("\n[prompt_conf] 提示词配置:")
    print(f"  {prompt_conf}")


def test_create_embedding():
    """测试创建嵌入模型"""
    print("\n" + "=" * 50)
    print("测试2: 创建嵌入模型 (OpenAIEmbeddings)")
    print("=" * 50)

    config = rag_conf["embedding"]
    print(f"  配置参数: {list(config.keys())}")

    embedding = OpenAIEmbeddings(**config)
    print(f"  嵌入模型创建成功: {embedding.model}")

    return embedding


def test_create_chat_model():
    """测试创建对话模型"""
    print("\n" + "=" * 50)
    print("测试3: 创建对话模型 (ChatDeepSeek)")
    print("=" * 50)

    config = agent_conf["deepseek"]
    print(f"  配置参数: {list(config.keys())}")

    chat_model = ChatDeepSeek(**config)
    print(f"  对话模型创建成功: {chat_model.model_name}")

    return chat_model


def test_embedding_call(embedding):
    """测试嵌入模型实际调用"""
    print("\n" + "=" * 50)
    print("测试4: 嵌入模型实际调用")
    print("=" * 50)

    test_texts = ["你好世界", "Hello World"]
    print(f"  输入文本: {test_texts}")

    vectors = embedding.embed_documents(test_texts)
    print(f"  返回向量数量: {len(vectors)}")
    print(f"  向量维度: {len(vectors[0])}")
    print(f"  向量前5维: {vectors[0][:5]}")


def test_chat_call(chat_model):
    """测试对话模型实际调用"""
    print("\n" + "=" * 50)
    print("测试5: 对话模型实际调用")
    print("=" * 50)

    messages = [{"role": "user", "content": "请用一句话介绍你自己"}]
    print(f"  输入: {messages[0]['content']}")

    response = chat_model.invoke(messages)
    print(f"  回复: {response.content}")


if __name__ == "__main__":
    try:
        # 读配置
        test_load_yaml()

        # 创建模型
        emb = test_create_embedding()
        llm = test_create_chat_model()

        # 实际调用
        test_embedding_call(emb)
        test_chat_call(llm)

        print("\n" + "=" * 50)
        print("全部测试通过!")
        print("=" * 50)

    except Exception as e:
        print(f"\n[错误] {type(e).__name__}: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        sys.exit(1)
