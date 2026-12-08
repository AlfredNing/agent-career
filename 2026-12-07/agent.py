from datetime import datetime
import json
import time
import uuid
from pathlib import Path
from typing import Iterator

from openai import OpenAI

from config import Config, PROMPTS
from errors import LLMError, ConfigError, AgentError


class LLMClient:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.last_usage: dict = {}
        self._client = OpenAI(base_url=cfg.base_url, api_key=cfg.api_key)

    def chat(self, messages: list[dict]):
        resp = self._retry(lambda: self._client.chat.completions.create(
            model=self.cfg.model,
            messages=messages,
            temperature=self.cfg.temperature,
            max_tokens=self.cfg.max_tokens,
        ))
        self.last_usage = self._usage_of(resp)
        return resp.choices[0].message.content or ""

    def stream(self, messages: list[dict]) -> Iterator[dict]:
        self.last_usage = {}
        stream = self._retry(lambda: self._client.chat.completions.create(
            model=self.cfg.model,
            messages=messages,
            temperature=self.cfg.temperature,
            max_tokens=self.cfg.max_tokens,
            stream=True,
            stream_options={"include_usage": True},
        ))

        for chunk in stream:
            if chunk.choices and chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content
            if getattr(chunk, "usage", None):
                self.last_usage = self._usage_of(chunk)
        return

    def _retry(self, fn, times=3):
        for i in range(times):
            try:
                return fn()
            except Exception as e:
                if i == times - 1:
                    raise LLMError(f"模型调用失败（已重试 {times} 次）：{e}") from e
                time.sleep(2 ** i)
        return None

    @staticmethod
    def _usage_of(resp) -> dict:
        u = getattr(resp, "usage", None)
        if not u:
            return {}
        return {
            "prompt_tokens": u.prompt_tokens,
            "completion_tokens": u.completion_tokens,
            "total_tokens": u.total_tokens,
        }


class ChatMessageHistory:
    def __init__(self, system: str, max_messages: int = 25):
        self.system = system
        self.max_messages = max_messages
        self.messages: list[dict] = []

    def add_user_message(self, text: str) -> None:
        self.messages.append({"role": "user", "content": text})

    def add_ai_message(self, text: str) -> None:
        self.messages.append({"role": "assistant", "content": text})

    def build(self) -> list[dict]:
        recent = self.messages[-self.max_messages:]
        if recent and recent[0]["role"] == "assistant":
            recent = recent[1:]
        return [{"role": "system", "content": self.system}] + recent

    def clear(self) -> None:
        self.messages.clear()


class PromptTemplate:
    def __init__(self, template: dict | None = None):
        self.templates = template or PROMPTS

    def system(self,name:str) -> str:
        if name not in self.templates:
            raise ConfigError(f"没有名为 {name} 的 Prompt，可选：{self.names()}")
        return self.templates[name]["system"]

    def labels(self,name:str) -> str:
        return self.templates[name].get("label",name)

    def names(self) -> list[str]:
        return list(self.templates)
def json_output_parser(text:str) -> dict:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.split("\n",1)[-1]
        cleaned = cleaned.split("```",1)[0]
    start,end = cleaned.find("{"),cleaned.rfind("}")
    if start != -1 and end > start:
        cleaned = cleaned[start:end + 1]

    try:
        data =  json.loads(cleaned)
    except json.JSONDecodeError:
        return {"thought": "", "reply-type": "reply", "reply": text.strip()}

    for alt in ("reply_type", "replyType", "type"):
        if alt in data and "reply-type" not in data:
            data["reply-type"] = data.pop(alt)
    for alt in ("content", "answer", "text"):
        if alt in data and "reply" not in data:
            data["reply"] = data.pop(alt)
    return {
        "thought": str(data.get("thought", "")),
        "reply-type": str(data.get("reply-type", "reply")),
        "reply": str(data.get("reply", "")).strip() or text.strip(),
    }


class TraceLogger:
    def __init__(self,log_dir:str = "logs",trace_dir: str = "../trace"):
        self.dir = Path(log_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.file = self.dir / f"trace_{int(time.time())}.log"

        self.trace_dir = Path(trace_dir)
        self.trace_dir.mkdir(parents=True, exist_ok=True)

    def start(self,session_id:str, prompt_name:str,model:str) -> dict:
        return {
            "trace_id": uuid.uuid4().hex[:8],
            "session_id": session_id,
            "name": "chat",
            "prompt": prompt_name,
            "model": model,
            "start_time": datetime.now().isoformat(timespec="milliseconds"),
            "_t0": time.perf_counter(),  # 内部用，最后会删掉
            "spans": [],
        }

    def span(self, trace: dict, name: str, started_at: float, duration_ms: int, **detail) -> None:
        """
        往这次 trace 里加一步（span）：
        started_at 是这一步开始时刻（time.perf_counter()），用来算"从第几毫秒开始"，
        和 duration_ms 一起，就能画出这一步在整条时间线上的位置和长度。
        """
        trace["spans"].append({
            "name": name,
            "start_ms": int((started_at - trace["_t0"]) * 1000),
            "duration_ms": duration_ms,
            **detail,
        })

    def finish(
        self,
        trace: dict,
        *,
        question: str,
        output: dict,
        first_token_ms: int | None = None,
        usage: dict | None = None,
        error: str | None = None,
    ) -> dict:
        """收尾：补上耗时、结果、错误，然后写两个文件。"""
        latency_ms = int((time.perf_counter() - trace.pop("_t0")) * 1000)
        trace.update({
            "end_time": datetime.now().isoformat(timespec="milliseconds"),
            "latency_ms": latency_ms,          # 整个请求的墙上时间
            "first_token_ms": first_token_ms,
            "status": "error" if error else "ok",
            "input": {"question": question},
            "output": output,
            "usage": usage or {},
            "error": error,
        })

        self._write_jsonl(trace)
        self._write_trace_file(trace)
        print(f"[{trace['trace_id']}] {trace['status']} {trace['latency_ms']}ms -> {self.file.name}")
        return trace


    def _write_jsonl(self, trace: dict) -> None:
        """一行一条，方便机器统计。"""
        line = {
            "trace_id": trace["trace_id"],
            "session_id": trace["session_id"],
            "prompt": trace["prompt"],
            "ts": trace["start_time"],
            "question": trace["input"]["question"],
            "answer": str(trace["output"].get("reply", ""))[:200],
            "reply_type": trace["output"].get("reply-type"),
            "latency_ms": trace["latency_ms"],
            "first_token_ms": trace["first_token_ms"],
            "usage": trace["usage"],
            "status": trace["status"],
            "error": trace["error"],
        }
        with self.file.open("a", encoding="utf-8") as f:
            f.write(json.dumps(line, ensure_ascii=False) + "\n")

    def _write_trace_file(self, trace: dict) -> None:
        path = self.trace_dir / f"session-{trace['session_id']}.json"
        data = {"session_id": trace["session_id"], "updated_at": trace["end_time"], "traces": []}
        if path.exists():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                pass                                    # 文件坏了就重开一个
        data["updated_at"] = trace["end_time"]
        data["traces"].append(trace)
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

class Agent:
    def __init__(self,prompt_name:str | None = None,session_id:str |None = None) :
        self.cfg = Config.load()
        self.llm = LLMClient(self.cfg)
        self.prompts = PromptTemplate(self.cfg.prompts)
        self.logger = TraceLogger(self.cfg.log_dir,self.cfg.trace_dir)

        self.session_id = session_id or uuid.uuid4().hex[:6]
        self.prompt_name = prompt_name or self.cfg.prompt_name
        self.history = ChatMessageHistory(
            system=self.prompts.system(self.prompt_name),
            max_messages=self.cfg.max_messages,
        )

        self.last_result: dict = {}

    def chat(self, text: str) -> str:
        """一次性返回：内部就是"把流式收完"，这样两条路只有一份逻辑。"""
        parts = list(self.stream_chat(text))
        return "".join(parts)

    def stream_chat(self, text: str) -> Iterator[str]:
        trace = self.logger.start(self.session_id, self.prompt_name, self.cfg.model)

        # ---- 步骤 1：把这句话存进历史，并组装这次要发的上下文 ----
        t = time.perf_counter()
        self.history.add_user_message(text)
        messages = self.history.build()
        self.logger.span(trace, "build_context", t, self._ms(t),
                         detail=f"共 {len(messages)} 条（system + 最近 {self.cfg.max_messages} 条）")

        # ---- 步骤 2：调模型，边收边给 ----
        t = time.perf_counter()
        first_token_ms: int | None = None
        parts: list[str] = []
        try:
            for piece in self.llm.stream(messages):
                if first_token_ms is None:
                    first_token_ms = self._ms(trace["_t0"])   # 首字延迟：用户感知快慢的关键
                parts.append(piece)
                yield piece
        except AgentError as e:
            self.history.messages.pop()                 # 失败的一轮不进历史
            self.logger.span(trace, "llm_call", t, self._ms(t), status="error", error=str(e))
            self.logger.finish(trace, question=text, output={"reply": "".join(parts)},
                               first_token_ms=first_token_ms, error=str(e))
            self.last_result = {"error": str(e), "trace_id": trace["trace_id"]}
            raise

        raw = "".join(parts)
        self.logger.span(trace, "llm_call", t, self._ms(t), status="ok",
                         first_token_ms=first_token_ms, usage=self.llm.last_usage)

        # ---- 步骤 3：把模型吐的字符串，解析成结构化结果 ----
        t = time.perf_counter()
        parsed = json_output_parser(raw)
        self.logger.span(trace, "parse_output", t, self._ms(t),
                         detail=f"reply-type={parsed['reply-type']}")

        # ---- 步骤 4：收尾，写日志和 trace ----
        t = time.perf_counter()
        self.history.add_ai_message(parsed["reply"])
        self.logger.span(trace, "save_history", t, self._ms(t),
                         detail=f"共 {len(self.history.messages)} 条")
        trace = self.logger.finish(trace, question=text, output=parsed,
                                   first_token_ms=first_token_ms, usage=self.llm.last_usage)

        self.last_result = {
            "trace_id": trace["trace_id"],
            "parsed": parsed,
            "latency_ms": trace["latency_ms"],
            "first_token_ms": first_token_ms,
            "usage": self.llm.last_usage,
        }
    def new_session(self) -> None:
        """清空历史，相当于开一个新对话。"""
        self.history.clear()

    @staticmethod
    def _ms(t0: float) -> int:
        return int((time.perf_counter() - t0) * 1000)

if __name__ == '__main__':
    # client = LLMClient(Config.load())
    # resp = client.chat([{
    #     "role": "user",
    #     "content": "肉夹馍怎么样"
    # }])

    # resp = client.stram([{
    #     "role": "user",
    #     "content": "肉夹馍怎么样"
    # }])
    # for chunk in resp:
    #     print(chunk)

    agent = Agent("delicious_food")

    resp = agent.chat("肉夹馍怎么样")
    print(resp)
