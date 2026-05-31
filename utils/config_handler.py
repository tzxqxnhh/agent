"""
yaml
k: v格式
"""
import yaml
from utils.path_tools import get_abs_path

import yaml
from utils.path_tools import get_abs_path

def _load_yaml(file_name: str) -> dict:
    """通用 YAML 加载函数"""
    path = get_abs_path(f"config/{file_name}")
    with open(path, "r", encoding="utf-8") as f:
        return yaml.load(f, Loader=yaml.FullLoader)

# 模块级配置对象，但通过统一入口创建，更清晰
rag_conf = _load_yaml("rag.yml")
chroma_conf = _load_yaml("chroma.yml")
prompt_conf = _load_yaml("prompt.yml")
agent_conf = _load_yaml("agent.yml")