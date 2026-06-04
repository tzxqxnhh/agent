from langchain_core.tools import tool
from rag.rag_service import RagSummarizeService
import random, os, csv
from utils.config_handler import agent_conf
from utils.path_tools import get_abs_path
from utils.logger_handler import logger


rag = RagSummarizeService()
user_ids = ["1001","1002","1003","1004","1005","1006","1007","1008","1009","1010",]
month_arr = ["2025-01", "2025-02", "2025-03", "2025-04", "2025-05", "2025-06",
             "2025-07", "2025-08", "2025-09", "2025-10", "2025-11", "2025-12", ]
external_data = None

@tool(description="从向量存储中检索参考资料")
def rag_sumarize(query:str) -> str:
    return rag.rag_summarize(query)

@tool(description="获取指定城市的天气，以消息字符串形式返回")
def get_weather(city: str) -> str:
    return f"城市{city}天气为晴天，气温26摄氏度，空气湿度50%，南风1级，AQI21，最近6小时降雨概率极低"

@tool(description="获取用户所在城市名称，以纯字符串形式返回")
def get_user_location() -> str:
    return random.choice(["武汉","深圳","北京","广州"])

@tool(description="获取用户ID，以纯字符串形式返回")
def get_user_id() -> str:
    return random.choice(user_ids)

@tool(description="获取当前月份，以纯字符串形式返回")
def get_current_month() -> str:
    return random.choice(month_arr)

def generate_external_data():
    """
    读取外部 CSV 文件，返回嵌套字典结构：
    {
        "user_id": {
            "month": {"特征": ..., "效率": ..., "耗材": ..., "对比": ...},
            ...
        },
        ...
    }
    """
    global external_data
    if external_data:
        return external_data

    external_data_path = get_abs_path(agent_conf["external_data_path"])
    if not os.path.exists(external_data_path):
        raise FileNotFoundError(f"外部数据文件{external_data_path}不存在")
    external_data = {}

    with open(external_data_path,"r",encoding="utf-8") as f:
        reader = csv.reader(f)
        # 读取并清理表头
        raw_headers = next(reader)
        headers = [h.strip().replace('"','') for h in raw_headers]

        # 建立列名到索引的映射
        try:
            idx_user = headers.index("用户ID")
            idx_feature = headers.index("特征")
            idx_efficiency = headers.index("清洁效率")
            idx_consumables = headers.index("耗材")
            idx_comparison = headers.index("对比")
            idx_time = headers.index("时间")
        except ValueError as e:
            raise ValueError(f"CSV文件缺少必要列：{e}")
        
        for row in reader:
            if not row:
                continue
            try:
                user_id = row[idx_user]
                time = row[idx_time]
                external_data.setdefault(user_id,{})[time] = {
                    "特征": row[idx_feature],
                    "效率": row[idx_efficiency],
                    "耗材": row[idx_consumables],
                    "对比": row[idx_comparison],
                }
            except IndexError:
                print(f"警告：跳过格式不正确的行:{row}")
                logger.warning(f"警告：跳过格式不正确的行:{row}")
                continue
    return external_data
        

@tool(description="从外部系统中获取指定用户在指定月份的使用记录，以纯字符串形式返回，如果未检索到返回空字符串")
def fetch_external_data(user_id:str,month:str) -> str:
    generate_external_data()
    try:
        return external_data[user_id][month]
    except KeyError:
        logger.warning(f"[检索外部数据]未能检测到用户{user_id}在{month}的使用记录数据")
        return ""

@tool(description="无入参，无返回值，调用后触发中间件自动为报告生成的场景动态注入上下文信息，为后续提示词切换提供上下文信息")
def fill_context_for_report():
    return "fill_context_for_report已调用"

ALL_TOOLS = [
    rag_sumarize,
    get_weather,
    get_user_location,
    get_user_id,
    get_current_month,
    fetch_external_data,
    fill_context_for_report,
]