import os

from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

TEMPERATURE_RANGE = (0.0, 2.0)


class LLMClient:
    def __init__(self, temperature=None):
        self.base_url = os.getenv("BASE_URL")
        self.api_key = os.getenv("API_KEY")
        self.model = os.getenv("MODEL")
        if temperature is None:
            temperature = float(os.getenv("TEMPERATURE", "0.7"))
        self.temperature = temperature
        self.client = OpenAI(base_url=self.base_url, api_key=self.api_key)

    def change_temperature(self, new_temperature: float):
        self.temperature = new_temperature

    def chat(self, messages):
        response = self.client.chat.completions.create(model=self.model,
                                                       messages=messages,
                                                       temperature=self.temperature)
        return response.choices[0].message.content

    def stream_chat(self, messages):
        stream_resp = self.client.chat.completions.create(model=self.model,
                                                          messages=messages,
                                                          temperature=self.temperature,
                                                          stream=True,
                                                          stream_options={"include_usage": True})
        for chunk in stream_resp:
            if not chunk.choices:
                continue
            text = chunk.choices[0].delta.content
            if text:
                yield text


class MyBot:
    def __init__(self, llm: LLMClient):
        self.llm = llm  # 外部注入，保证改温度改的是同一个对象
        self.system = {"role": "system",
                       "content": "你是一位美食推荐官，你可以帮助其他人推荐美食，"
                                  "或者是了解美食相关类的问题。其余的相关问题直接拒绝用户，"
                                  "告诉用户暂时无法感知呢"}
        self.reset()

    def reset(self):
        self.history = [self.system]

    def send(self, user_msg, streamable=False):
        self.history.append({"role": "user", "content": user_msg})
        if streamable:
            return self._stream_reply()
        response = self.llm.chat(messages=self.history)
        self.history.append({"role": "assistant", "content": response})
        return response

    def _stream_reply(self):
        pieces = []
        for piece in self.llm.stream_chat(messages=self.history):
            pieces.append(piece)
            yield piece
        self.history.append({"role": "assistant", "content": "".join(pieces)})


if __name__ == "__main__":
    llm = LLMClient()
    agent = MyBot(llm)

    print("<<<<<<< 非流式输出 >>>>>>>")
    print(agent.send("肉夹馍怎么样"))
    print()

    print("<<<<<<< 流式输出 >>>>>>>")
    agent.reset()
    for piece in agent.send("肉夹馍怎么样", streamable=True):
        print(piece, end="", flush=True)
    print()
    print()

    print("<<<<<<< temperature 超参测试 清空历史，单变量 >>>>>>>")
    for t in (0.0, 0.2, 0.7, 1.2, 1.5, 1.9):
        agent.reset()
        agent.llm.change_temperature(t)
        print(f"--- T={t} ---")
        print(agent.send("用一句话介绍肉夹馍"))
        print()

    for bad in (-1.0, 2.0, 3.2):
        try:
            agent.llm.change_temperature(bad)
            print(agent.send("用一句话介绍肉夹馍"))
            print(f"T={bad} 竟然通过了？")
        except Exception as e:
            print(f"T={bad} 被拦截：{e}")
