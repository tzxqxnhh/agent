from langchain.agents.middleware import wrap_tool_call, before_model, dynamic_prompt, ModelRequest
from langchain.tools.tool_node import ToolCallRequest
from typing import Callable
from langchain_core.messages import ToolMessage
from langgraph.types import Command
from utils.logger_handler import logger
from langchain.agents import AgentState
from langgraph.runtime import Runtime
from utils.prompt_loader import load_prompts


@wrap_tool_call
def monitor_tool(
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], ToolMessage | Command],
) -> ToolMessage | Command:
    """
    监控工具执行
    request：请求的数据封装
    handler：执行的函数本身
    """
    logger.info(f"[工具监控]执行工具-{request.tool_call['name']} 传入参数-{request.tool_call['args']}")

    try:
        result = handler(request)
        logger.info(f"[工具监控]工具 {request.tool_call['name']} 调用成功")
        if request.tool_call['name'] == "fill_context_for_report":
            request.runtime.context['report'] = True
        return result
    except Exception as e:
        logger.error(f"[工具监控]工具 {request.tool_call['name']} 调用失败，原因：{str(e)}")
        raise e

@before_model
def log_before_model(
    state: AgentState,
    runtime: Runtime,
):
    """
    模型执行前输出日志
    state: 整个Agent中的状态记录
    runtime: 记录了整个执行过程中的上下文信息
    """
    logger.info(f"[模型执行前日志]即将调用模型，附带{len(state['messages'])}条消息")
    logger.debug(f"[模型执行前日志] {type(state['messages'][-1]).__name__}: {state['messages'][-1].content.strip()}")
    return None

@dynamic_prompt     # 在每一次提示词生成之前调用此函数
def report_prompt_switch(request: ModelRequest):
    """动态切换提示词（主提示词/报告提示词）"""
    is_report = request.runtime.context.get("report")
    if is_report:
        logger.info("[提示词切换]已切换至报告提示词report_prompt")
        return load_prompts("report_prompt")
    return load_prompts("main_prompt")

ALL_MIDDLEWARES = [
    monitor_tool,
    log_before_model,
    report_prompt_switch,
]