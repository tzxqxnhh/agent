from langchain.agents import create_agent
from model.factory import chat_model
from utils.prompt_loader import load_prompts
from agent.tools.agent_tools import ALL_TOOLS
from agent.tools.middleware import ALL_MIDDLEWARES


class ReactAgent():
    def __init__(self):
        self.agent = create_agent(
            model = chat_model,
            system_prompt=load_prompts("main_prompt"),
            tools=ALL_TOOLS,
            middleware=ALL_MIDDLEWARES,
        )

    def execute_stream(self, query:str):
        input_dict = {
            "messages":[
                {"role":"user","content":query},
            ]
        }
        # context参数就是上下文runtime中的信息，就是我们做提示词切换的标记
        for chunk in self.agent.stream(input_dict, stream_mode="values", context={"report":False}):
            latest_message = chunk["messages"][-1]
            if latest_message:
                yield latest_message.content.strip() + "\n"