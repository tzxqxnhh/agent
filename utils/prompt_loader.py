from utils.config_handler import prompt_conf
from utils.path_tools import get_abs_path
from utils.logger_handler import logger


def load_prompts(prompt_name:str):
    try:
        prompt_path = get_abs_path(prompt_conf[f"{prompt_name}"])
    except KeyError as e:
        logger.error(f"[加载提示词]在yaml配置项中没有{prompt_name}配置项")
        raise e
    except Exception as e:
        logger.error(f"[加载提示词]获取{prompt_name}路径时出错: {str(e)}")
        raise e
    try:
        return open(prompt_path,"r",encoding="utf-8").read()
    except Exception as e:
        logger.error(f"[加载提示词]解析{prompt_name}提示词时出错,{str(e)}")
        raise e