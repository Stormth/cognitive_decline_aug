"""图片描述任务的"事实原子"表（Cookie Theft 版式，TJU-AD task_2_1 / ADReSS）。

为什么单独建一份（README C15）：
本项目的"显式 marker 控制"原设计只盯 filler/repetition。但在 TJU-AD 上实测（n=345）：

    filler      正常 2.96  vs 受损 2.27   d=-0.31  p=0.007   ← 方向与临床预期相反
    repetition  正常 1.24  vs 受损 1.33   d=+0.07  p=0.51    ← 无信号
    n_atoms     正常 5.50  vs 受损 4.79   d=-0.29  p=0.010   rho(MoCA)=+0.188 p=4e-4

也就是说：**内容覆盖（说出多少个图内要素）才是这条语料里可测的认知信号**，
表面不流畅度不是。所以控制轴要从"标记预算"换成"原子覆盖"，原子表必须可复用、
可核对、可写进 prompt 与过滤。

注意：这是**代理指标**（关键词匹配，不是人工标注的内容单元），
只用于研究内部的控制与对照，不能当作临床评分。
"""
import re

# 每个原子：中文名 + 关键词正则（覆盖 ASR 转录里的常见同义说法）
ATOMS = {
    "woman":    ("母亲/妈妈", r"妈妈|母亲|女的|妇女|阿姨|太太|主妇"),
    "girl":     ("女孩", r"女孩|姐姐|妹妹|小姑娘|女娃|小女"),
    "boy":      ("男孩", r"男孩|弟弟|哥哥|小男孩|男娃|小男"),
    "stool":    ("凳子", r"凳|板凳|椅子|方凳"),
    "cookie":   ("饼干桶", r"饼干|罐子|桶|糖罐|点心"),
    "water":    ("水/水池", r"水|水池|水槽|龙头"),
    "overflow": ("水溢出", r"溢|流出来|漫出来|淌|满地"),
    "dishes":   ("洗碗/盘子", r"盘子|碗|碟|洗"),
    "curtain":  ("窗帘", r"窗帘|帘子|帘"),
    "outside":  ("窗外", r"窗外|外面|外边|院子|户外"),
    "fall":     ("摔倒/危险", r"摔|倒|跌|危险|翻"),
}
ATOM_KEYS = list(ATOMS)

# 核心原子：判断"这段描述有没有跑题"时至少要看这几个
CORE_ATOMS = ["woman", "stool", "cookie", "water", "fall"]


def atom_hits(text, keys=None):
    """返回该条文本命中的原子名列表（顺序按 ATOMS 定义）。"""
    keys = keys or ATOM_KEYS
    if not text:
        return []
    return [k for k in keys if re.search(ATOMS[k][1], text)]


def atom_count(text):
    return len(atom_hits(text))


def atom_profile(records, text_col="transcript"):
    """逐条原子画像：命中数、命中集合、每百字密度。"""
    out = []
    for r in records:
        t = r.get(text_col) or ""
        hits = atom_hits(t)
        out.append({
            "sample_id": r.get("sample_id"),
            "speaker": r.get("speaker"),
            "label": r.get("label"),
            "moca": r.get("moca"),
            "n_atoms": len(hits),
            "atoms": hits,
            "atom_per_100": len(hits) / max(len(t), 1) * 100,
        })
    return out


def atom_prompt(keep_k=None, drop=None, lang="zh"):
    """把原子清单转成 prompt 片段：列出图内要素，可指定"只说其中 K 条"。

    keep_k=None 表示不限制（只说"尽量覆盖"）；给定时要求只说出其中 K 条，
    其余不提也不编造 —— 这是把"原子丢失"从副作用变成可控变量。
    """
    names = "、".join(v[0] for v in ATOMS.values())
    dropped = "、".join(ATOMS[k][0] for k in (drop or []))
    if lang != "zh":
        return ""
    if keep_k is None:
        return f"图中可辨认的要素有：{names}。尽量覆盖你能确定的部分，不确定的不要编造。"
    s = (f"图中可辨认的要素有：{names}（共 {len(ATOMS)} 个）。"
         f"本次只说清其中大约 {keep_k} 个，其余不必提，也绝不能编造。")
    if dropped:
        s += f"特别是：不要提到{dropped}。"
    return s
