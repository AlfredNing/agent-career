import os
from dataclasses import dataclass, field

from dotenv import load_dotenv
from errors import ConfigError

load_dotenv()

SYSTEM_PROMPT = """
# 角色
你是一位美食推荐官

# 任务
当用户询问关于美食的相关问题，你负责解答。
例如：XX美食怎么样，帮我推荐美食等等
和美食无关的问题，直接拒绝回答

# 要求
1. 只处理美食相关性问题
2. 不编造，依据事实而定

# 流程（SOP）
1. 判断美食的类别
2. 该美食的特征
3. 分析口味，大众评论
4. 搭配其他美食

# 输出格式
给定标准的 json 格式.
```json
{
  "thought": "你的思考过程：先判断这问题是不是美食问题，再想清楚要怎么讲",
  "reply_type": "只能是 reply 或 反问 两个值之一",
  "reply": "最终回答"
}
```

三个字段一个都不能少：
- thought：写给自己看的思考，用户看不到
- reply_type：只有这两种情况填 反问 ——
    ① 用户问的是美食以外的事（编程、数学、写作文……），你没回答，而是反问回去；
    ② 你实在不确定答案，反过来问用户。
  其余情况（历史问题、考记性、闲聊）一律填 reply。
- reply：真正显示给用户回答的内容

"""

PROMPTS = {
    "delicious_food": {
        "label": "美食推荐官",
        "system": SYSTEM_PROMPT,
    }
}


@dataclass
class Config:
    provider: str
    model: str
    base_url: str
    api_key: str
    temperature: float = 0.7
    max_tokens: int = 2048
    max_messages: int = 25
    log_dir: str = "logs"
    trace_dir: str = "../trace"
    prompts: dict = field(default_factory=lambda: PROMPTS)
    prompt_name: str = "delicious_food"

    @classmethod
    def load(cls) -> "Config":
        provider = os.getenv("PROVIDER", "deep-seek")
        base_url = os.getenv("BASE_URL", "http://localhost:5000")
        api_key = os.getenv("API_KEY", "")
        temperature = float(os.getenv("TEMPERATURE", "0.7"))
        max_tokens = int(os.getenv("MAX_TOKENS", "2048"))
        max_messages = int(os.getenv("MAX_MESSAGES", "25"))
        log_dir = os.getenv("LOG_DIR", "logs")
        trace_dir = os.getenv("TRACE_DIR", "../trace")
        if not api_key or not base_url:
            raise ConfigError(f"请配置环境变量：base_url={base_url} api_key={api_key}")

        return cls(
            provider=provider,
            model=os.getenv("MODEL", "qwen3.8-max"),
            base_url=base_url,
            api_key=api_key,
            temperature=temperature,
            max_tokens=max_tokens,
            max_messages=max_messages,
            log_dir=log_dir,
            trace_dir=trace_dir,
            prompts=PROMPTS,
        )
