"""
BEP：
原文（str）
-> NFC 归一化（str）
-> 分段(str)
-> 块（str）
-> 可见字符(str,"ä")
-> 字词（str）
-> id(int)
"""

import sys
import json
import regex
import unicodedata
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")   # Windows GBK 控制台防崩
MODEL_DIR = Path(__file__).resolve().parents[1] / "Qwen3.8-27B"


# unicode to bytes 编码处理 256 个字节到字符的处理
def bytes_to_unicode() -> dict[int,str]:
    # 188个字节本来就可以出现现实的字节
    visible = []
    for lo,hi in [(0x21, 0x7E), (0xA1, 0xAC), (0xAE, 0xFF)]:
        for b in range(lo, hi + 1):
            visible.append(b)

    # 字节值映射到同名字符
    table = {}
    for b in visible:
        table[b] = chr(b)


    # 剩余68个不可见字节 按字节值排队
    n = 0
    for b in range(256):
        if b not in table:
            table[b] = chr(256 + n)
            n += 1
    return table

def test_bytes_to_unicode():
    t = bytes_to_unicode()
    print(len(t), len(set(t.values())))            # 256 256
    print(repr(t[0x00]), repr(t[0x0A]), repr(t[0x20]), repr(t[0xAD]))
    print("".join(t[b] for b in "中".encode()))    # ä¸Ń

    assert len(t) == 256
    assert len(set(t.values())) == 256             # 双射，不能有重复
    assert t[0x20] == "Ġ" and t[0x0A] == "Ċ"
    assert "".join(t[b] for b in "中".encode()) == "ä¸Ń"
    print("STEP1 OK")


def load_merge(path:Path) -> dict[tuple[str,str],int] : 
    """
    加载merge.txt 返回 (前一个片段，后一个片段)： 优先级
    """
    ranks: dict[tuple[str,str],int] = {}
    text = path.read_text(encoding="utf-8")
    for i, line in enumerate(text.splitlines()):
        if not line:
            continue
        left,right = line.split(" ")
        ranks[(left,right)] = i
    return ranks

def test_load_merge():
    ranks = load_merge(MODEL_DIR / "merges.txt")
    print("规则条数",len(ranks))
    print("第0条:", ranks[("Ġ", "Ġ")], "第1条:", ranks[("ĠĠ", "ĠĠ")], "第2条:", ranks[("i", "n")])

    assert len(ranks) == 247587
    assert ranks[("Ġ", "Ġ")] == 0
    assert ranks[("ĠĠ", "ĠĠ")] == 1
    assert ranks[("i", "n")] == 2
    print("STEP2 OK")


def load_vab(path:Path) -> dict[str,int]:
    """
    读取vocab.json 返回文本片段 -> id的映射
    """
    return json.loads(path.read_text(encoding="utf-8"))

def load_rules(path:Path):
    """
    从tokenizer.json中读取规则
    - 切块正则
    - 切块方式
    - 特殊token
    """
    cfg = json.loads(path.read_text(encoding="utf-8"))
    split = cfg["pre_tokenizer"]["pretokenizers"][0] # 第0个=split
    pattern = split["pattern"]["Regex"]
    behavior = split["behavior"]
    special = {t["content"]: t["id"] for t in cfg["added_tokens"]} # 特殊token
    return pattern, behavior, special

def test_load_vab_and_rules():
    vocab = load_vab(MODEL_DIR / "vocab.json")
    pattern, behavior, special = load_rules(MODEL_DIR / "tokenizer.json")

    print("词表条数",len(vocab))
    print("特殊token",len(special), " | 切块方式",behavior)
    print("正则前 50 个字",pattern[:50])
    print("vocab['Ġ'] =", vocab["Ġ"], "| im_start =", special["<|im_start|>"])

    assert len(vocab) == 248044
    assert vocab["Ġ"] == 220
    assert len(special) == 33
    assert special["<|im_start|>"] == 248045

    # 验证
    table = bytes_to_unicode()
    rev = {i: t for t, i in vocab.items() if i < 256}
    assert set(table.values()) == set(rev.values())
    print("STEP3 OK")



def bpe(piece: str, ranks: dict[tuple[str, str], int]) -> list[str]:
    parts = list(piece)

    while len(parts) > 1:
        pairs = set(zip(parts, parts[1:]))                              # 所有相邻对，去重
        best = min(pairs, key=lambda p: ranks.get(p, float("inf")))     # rank 最小的一对
        if best not in ranks:                                           # 一个都查不到 -> 结束
            break

        merged, i = [], 0
        while i < len(parts):
            if i < len(parts) - 1 and (parts[i], parts[i + 1]) == best:
                merged.append(parts[i] + parts[i + 1])
                i += 2                                                  # 跳 2，防重叠
            else:
                merged.append(parts[i])
                i += 1
        parts = merged

    return parts
       
def test_bpe():
    ranks = load_merge(MODEL_DIR / "merges.txt")
    assert bpe("hello", ranks) == ["hello"]
    assert bpe("internationalization", ranks) == ["international", "ization"]
    assert bpe("unbelievable", ranks) == ["un", "belie", "vable"]
    assert bpe("Ġthe", ranks) == ["Ġthe"]
    print("STEP4 OK")


def pretokenize(text:str,pattern:str) -> list[str]:
    return regex.findall(pattern, text)

def test_pretokenize():
    pattern, behavior, special = load_rules(MODEL_DIR / "tokenizer.json")

    cases = {
        "中国。 的首都，是 北京": ['中国', '。', ' 的首都', '，是', ' 北京'],
        "hello123": ["hello", "1", "2", "3"],
        "don't stop": ["don", "'t", " stop"],
    }
    for text, expect in cases.items():
        got = pretokenize(text, pattern)
        print(repr(text), "->", got)
        assert got == expect, (text, got, expect)
        assert "".join(got) == text          # 一个字符都不能丢
    print("STEP5 OK")


def split_special(text: str, special: dict[str, int]) -> list[tuple[str, int | None]]:
    """把文本切成若干段：返回 [(片段, id或None)]
       id 不是 None 的片段 = 特殊 token，直接取这个 id；
       id 是 None 的片段   = 普通文本，才继续走后面几道手。
    """
    if not special:
        return [(text, None)]

    pat = "(" + "|".join(
        regex.escape(t) for t in sorted(special, key=len, reverse=True)
    ) + ")"
    return [(p, special.get(p)) for p in regex.split(pat, text) if p]

def test_split_special():
    _, _, special = load_rules(MODEL_DIR / "tokenizer.json")

    for s in [
        "<|im_start|>中国的首都是北京！~<|endoftext|>",
        "没有特殊token",
        "<|im_end|><|im_start|>",
        "<slide>hi</slide>",
    ]:
        print(repr(s), "->", split_special(s, special))

    got = split_special("<|im_start|>你好<|im_end|>", special)
    assert got == [("<|im_start|>", 248045), ("你好", None), ("<|im_end|>", 248046)]
    print("STEP6 OK")

class BPETokenizer:
    def __init__(self,modir_dir:Path):
        self.table = bytes_to_unicode()
        self.ranks = load_merge(modir_dir / "merges.txt")
        self.vocab = load_vab(modir_dir / "vocab.json")
        self.pattern, self.behavior, self.special = load_rules(modir_dir / "tokenizer.json")
    
    def encode(self, text:str) -> list[int]:
        """把文本编码成 id 列表"""
        ids = []
        for seg,sid in split_special(text, self.special):
            if sid is not None:
                ids.append(sid)
                continue
            seg = unicodedata.normalize("NFC", seg)  # NFC 归一化
            for piece in pretokenize(seg, self.pattern): # 切块
                mapped = "".join(self.table[b] for b in piece.encode())  # 字节映射
                for tok in bpe(mapped, self.ranks):             # BPE
                    ids.append(self.vocab[tok])                 # 查表
        return ids


    
if __name__ == "__main__":
    # test_bytes_to_unicode()
    # test_load_merge()
    # test_load_vab_and_rules()
    # test_bpe()
    # test_pretokenize()
    # test_split_special()
    tk = BPETokenizer(MODEL_DIR)
    print(tk.encode("<|im_start|>中国的首都是北京！~<|endoftext|>"))


    
    s2 = """Language is essentially a complex, intricate system of human expressions governed by grammatical rules. It poses a significant challenge to develop capable AI algorithms for comprehending and grasping a language. As a major approach, language modeling has been widely studied for language understanding and generation in the past two decades, evolving from statistical language models to neural language models. Recently, pre-trained language models (PLMs) have been proposed by pre-training Transformer models over large-scale corpora, showing strong capabilities in solving various NLP tasks. Since researchers have found that model scaling can lead to performance improvement, they further study the scaling effect by increasing the model size to an even larger size. Interestingly, when the parameter scale exceeds a certain level, these enlarged language models not only achieve a significant performance improvement but also show some special abilities that are not present in small-scale language models. To discriminate the difference in parameter scale, the research community has coined the term large language models (LLM) for the PLMs of significant size. Recently, the research on LLMs has been largely advanced by both academia and industry, and a remarkable progress is the launch of ChatGPT, which has attracted widespread attention from society. The technical evolution of LLMs has been making an important impact on the entire AI community, which would revolutionize the way how we develop and use AI algorithms. In this survey, we review the recent advances of LLMs by introducing the background, key findings, and mainstream techniques. In particular, we focus on four major aspects of LLMs, namely pre-training, adaptation tuning, utilization, and capacity evaluation. Besides, we also summarize the available resources for developing LLMs and discuss the remaining issues for future directions."""

    print(tk.encode(s2))

    s3 = """<slide>
  <style><fill><fillColor color="rgb(255,255,255)"/></fill></style>
  <data>
    <shape type="rect" topLeftX="0" topLeftY="0" width="960" height="6"><fill><fillColor color="rgb(72,116,203)"/></fill></shape>
    <shape type="text" topLeftX="60" topLeftY="56" width="840" height="40"><content textType="title" fontSize="28" color="rgb(15,20,35)" bold="true"><p>从一个最简单的神经网络说起</p></content></shape>

    <img src="XJ2BbvR3yoFTqqxGsNacPj0tnGc" topLeftX="60" topLeftY="120" width="480" height="320"/>

    <shape type="text" topLeftX="570" topLeftY="130" width="340" height="30"><content textType="headline" fontSize="16" color="rgb(15,20,35)" bold="true"><p>它干的事</p></content></shape>
    <shape type="text" topLeftX="570" topLeftY="165" width="340" height="28"><content textType="body" fontSize="14" color="rgb(15,20,35)"><p>输入 784 个像素（28×28）</p></content></shape>
    <shape type="text" topLeftX="570" topLeftY="195" width="340" height="28"><content textType="body" fontSize="14" color="rgb(15,20,35)"><p>输出 0-9 中是哪个数字</p></content></shape>

    <shape type="text" topLeftX="570" topLeftY="250" width="340" height="30"><content textType="headline" fontSize="16" color="rgb(72,116,203)" bold="true"><p>大模型 = 把这件事放大一万倍</p></content></shape>
    <shape type="text" topLeftX="570" topLeftY="285" width="340" height="28"><content textType="body" fontSize="14" color="rgb(15,20,35)"><p>输入不是像素，是几千个 token</p></content></shape>
    <shape type="text" topLeftX="570" topLeftY="315" width="340" height="28"><content textType="body" fontSize="14" color="rgb(15,20,35)"><p>输出不是 10 个数字，是 24 万词表里挑一个</p></content></shape>

    <shape type="rect" topLeftX="570" topLeftY="370" width="340" height="60" presetHandlers="4"><fill><fillColor color="rgb(247,248,250)"/></fill><border color="rgb(220,224,230)" width="1"/></shape>
    <shape type="text" topLeftX="585" topLeftY="378" width="310" height="20"><content textType="caption" fontSize="11" color="rgb(90,96,112)"><p>配套视频）</p></content></shape>
    <shape type="text" topLeftX="585" topLeftY="400" width="310" height="24"><content textType="body" fontSize="12" color="rgb(72,116,203)"><p><a href="https://www.bilibili.com/video/av16577449/">视频看懂大模型训练</a></p></content></shape>

    <shape type="text" topLeftX="860" topLeftY="500" width="60" height="20"><content textType="caption" fontSize="10" color="rgb(90,96,112)" textAlign="right"><p>03 / 23</p></content></shape>
  </data>
  <note></note>
</slide>
"""

    print(tk.encode(s3))


    print("思考模式 vs 指令模式参数差异分析",
          """
          1. 思考模式的temperature更高的原因是: 
          首先temperature 控制的是概率分布的平滑程度，越高发散性越强，
          思考模式重在试错，增加其他路径解决问题的可能性。
          如果太低，路径控制在最高概率的途径，后面所有的解释都是为错误结论做辩解。
          2. 指令模式低的原因：
          指令模式是直接给最终答案，温度低，高概率的token被放大，结果更加快速稳定
          业务上选择：稳定，可复现，把答案交给用户。
          """,
          """
          3. presence_penalty 存在惩罚，抑制文本重复的参数 
          区间范围是：0-2
          指令模式是一次性的回答，最容易陷入重复。1.5 打断重复。
          """)
    print("""
推理加速的方法
        核心思路：减少显存读写，降低计算量，提供并发调度效率
        
        1. kv cache
        2. 模型结构轻量化 MOE 架构：大参数 低激活量
        3. 硬件层面的优化：算子融合/FlashDecoding
        4. 调度系统优化：随机采样: 一次性快速采出来未来几个token、连续批处理

""")

