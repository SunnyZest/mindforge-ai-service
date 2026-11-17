"""文本分块与语义层级切分器。

为什么要分块：LLM 的上下文有限，而且检索时按「片段」召回比按「整篇」精准得多。

切分演进策略：
  1. 【Markdown 语法树与层级感知】：解析 #、##、### 标题，维护标题面包屑路径（Breadcrumbs），
     将 [父标题 > 子标题] 注入到分块中，保证每个片段在向量库中都有完整的语义主干，避免上下文丢失。
  2. 【简历与结构化文档核心语义块保护】：自动识别「工作经历」、「项目经历」、「专业技能」
     等大纲及内部具体项目/工作条目，一个完整的项目绝不切成两半，保持项目语义完整性。
  3. 【滑动窗口与重叠（Chunk Overlap）】：若单个章节内容超过 chunk_size，在章节内部采用
     自然边界递归降级（段落 → 换行 → 句号 → 逗号）进行滑动窗口切分，相邻子块保留 chunk_overlap
     个字符重叠，且每个子块均继承当前章节的面包屑路径及 (续) 标识。
  4. 【纯文本平滑兜底】：无 Markdown 标题与语义大纲的普通长文本，自动降级为标准的
     自然边界滑动窗口切分，向后完全兼容。
"""

import logging
import re
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)

# 自然标点切分优先级：段落 → 换行 → 句末标点 → 分号 → 逗号
_SPLIT_PATTERNS = ["\n\n", "\n", "。", "！", "？", ". ", "! ", "? ", "；", "; ", "，", ", "]

# 匹配标准 Markdown 标题：# 一级标题, ## 二级标题 ... ###### 六级标题
_MD_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")

# 匹配简历与求职文档核心章节标题（支持带有括号、序号、序号标点等格式）
_RESUME_SECTION_RE = re.compile(
    r"^(?:【|\[|\()?(?:(?:一|二|三|四|五|六|七|八|九|十|\d+)[\.、\s]*)?"
    r"(工作经历|工作背景|工作履历|工作经验|项目经历|项目经验|主要项目|"
    r"专业技能|核心技能|技术特长|技术栈|IT技能|"
    r"教育背景|教育经历|学历信息|"
    r"个人优势|自我评价|个人总结|个人简介|实习经历|"
    r"求职意向|资格证书|培训经历|荣誉奖项)"
    r"(?:】|\]|\))?\s*[:：]?\s*$",
    re.IGNORECASE,
)

# 匹配工作经历或项目经历下的独立子条目（如项目名、时间+公司行）
_PROJECT_ITEM_RE = re.compile(
    r"^(?:(?:项目(?:名称|[一二三四五六七八九十\d]+)?[:：\s]+)|"
    r"(?:\d{4}[.\-/年]\d{1,2}\s*[-~至到—–]\s*(?:\d{4}[.\-/年]\d{1,2}|至今|现在|目前))|"
    r"(?:◆|■|●|▶)\s*)"
)


@dataclass
class _Section:
    level: int
    title: str
    path: list[str]
    lines: list[str] = field(default_factory=list)


def split(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """把长文本切成带重叠与层级语义上下文的片段。

    Args:
        text: 待切分的文本（支持纯文本、Markdown、简历、技术文档等）
        chunk_size: 单个片段的目标字符数上限
        chunk_overlap: 相邻片段的重叠字符数

    Returns:
        片段列表；文本为空时返回空列表，文本短于 chunk_size 时原样返回
    """
    text = text.strip()
    if not text:
        return []

    if chunk_overlap >= chunk_size:
        raise ValueError(f"chunk_overlap({chunk_overlap}) 必须小于 chunk_size({chunk_size})")

    # 尝试结构化解析（Markdown 语法树 + 简历语义块）
    sections = _parse_sections(text)
    meaningful_sections = [s for s in sections if any(line.strip() for line in s.lines)]
    structured_sections = [s for s in sections if s.path]

    # 若全文无明显结构（纯白话长文或单一大段）
    if not structured_sections:
        if len(text) <= chunk_size:
            return [text]
        plain_chunks = _split_plain(text, chunk_size, chunk_overlap)
        logger.debug("纯文本分块完成：原文 %d 字符 → %d 个片段", len(text), len(plain_chunks))
        return plain_chunks

    # 只有一个单节且总长度在 chunk_size 内，无需切分
    if len(meaningful_sections) <= 1 and len(text) <= chunk_size:
        return [text]

    chunks: list[str] = []

    for sec in sections:
        body = "\n".join(sec.lines).strip()
        if not body:
            continue

        prefix = f"[{' > '.join(sec.path)}]\n" if sec.path else ""
        full = f"{prefix}{body}"

        if len(full) <= chunk_size:
            # 语义块完整容纳：完整保留为一个 chunk，保护项目/技能不被切断
            chunks.append(full)
        else:
            # 章节超长（如一个详尽的大项目描述超过了 chunk_size）：
            # 在保留面包屑的前提下，在章节内部做滑动窗口递归切分
            avail_size = max(chunk_size - len(prefix), chunk_size // 2)
            sub_chunks = _split_plain(body, avail_size, chunk_overlap)
            for i, sc in enumerate(sub_chunks):
                sub_prefix = prefix if i == 0 else f"[{' > '.join(sec.path)} (续)]\n"
                chunks.append(f"{sub_prefix}{sc}")

    # 清理：去掉纯空白片段
    chunks = [c.strip() for c in chunks if c.strip()]
    logger.debug("层级语义分块完成：原文 %d 字符 → %d 个片段", len(text), len(chunks))
    return chunks


def estimate_tokens(text: str) -> int:
    """粗略估算 token 数。

    不追求精确 —— 这个值只用于统计展示，不影响检索。
    经验值：中文 1 字 ≈ 1 token，英文 4 字符 ≈ 1 token。
    """
    if not text:
        return 0
    chinese = len(re.findall(r"[\u4e00-\u9fff]", text))
    other = len(text) - chinese
    return max(1, chinese + other // 4)


# ---------- 内部：层级结构解析 ----------


def _parse_sections(text: str) -> list[_Section]:
    """解析文本的标题大纲与层级结构。

    逐行扫描并构建标题层级栈：
      - Markdown 标题（# ~ ######）：按井号数量确定 1~6 级
      - 简历核心大纲（【工作经历】等）：作为 2 级标题
      - 工作/项目大纲下的具体经历或项目：作为 3 级子标题
    """
    lines = text.split("\n")
    stack: list[tuple[int, str]] = []
    sections: list[_Section] = []
    current_lines: list[str] = []
    current_level = 0
    current_title = ""

    for line in lines:
        stripped = line.strip()
        m_md = _MD_HEADING_RE.match(stripped)
        m_resume = _RESUME_SECTION_RE.match(stripped)

        is_heading = False
        level = 0
        title = ""

        if m_md:
            is_heading = True
            level = len(m_md.group(1))
            title = m_md.group(2).strip()
        elif m_resume:
            is_heading = True
            level = 2
            title = m_resume.group(1).strip()
        elif current_level >= 2 and any(k in "".join(s[1] for s in stack) for k in ["工作", "项目", "经历"]) and _PROJECT_ITEM_RE.match(stripped):
            is_heading = True
            level = 3
            # 截取标题前 40 字符作为子项名称
            title = stripped[:40].strip()

        if is_heading:
            if current_lines or current_title:
                path = [s[1] for s in stack]
                sections.append(_Section(current_level, current_title, path, current_lines))
                current_lines = []
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, title))
            current_level = level
            current_title = title
        else:
            current_lines.append(line)

    if current_lines or current_title:
        path = [s[1] for s in stack]
        sections.append(_Section(current_level, current_title, path, current_lines))

    return sections


# ---------- 内部：通用纯文本滑动窗口切分 ----------


def _split_plain(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """纯文本的自然边界滑动窗口切分。"""
    atoms = _split_to_atoms(text)

    chunks: list[str] = []
    current = ""

    for atom in atoms:
        # 单个原子就超过 chunk_size（比如一整段没有标点的超长字符）→ 硬切
        if len(atom) > chunk_size:
            if current:
                chunks.append(current)
                current = ""
            chunks.extend(_hard_split(atom, chunk_size, chunk_overlap))
            continue

        if len(current) + len(atom) <= chunk_size:
            current += atom
        else:
            if current:
                chunks.append(current)
            # 用上一段的尾部作为重叠，保证跨片段的上下文连续
            tail = current[-chunk_overlap:] if chunk_overlap and current else ""
            current = tail + atom

    if current:
        chunks.append(current)

    return [c.strip() for c in chunks if c.strip()]


def _split_to_atoms(text: str) -> list[str]:
    """按自然边界把文本拆成原子片段。"""
    return _recursive_split(text, 0)


def _recursive_split(text: str, level: int) -> list[str]:
    if level >= len(_SPLIT_PATTERNS):
        return [text]

    sep = _SPLIT_PATTERNS[level]
    parts = text.split(sep)

    if len(parts) == 1:
        # 这个分隔符切不开，换下一个
        return _recursive_split(text, level + 1)

    result: list[str] = []
    for i, part in enumerate(parts):
        if not part:
            continue
        # 把分隔符补回去（除了最后一段），保持原文完整
        piece = part + sep if i < len(parts) - 1 else part
        result.append(piece)
    return result


def _hard_split(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """没有任何自然边界可用时的兜底：按固定长度硬切。"""
    step = max(1, chunk_size - chunk_overlap)
    return [text[i : i + chunk_size] for i in range(0, len(text), step) if text[i : i + chunk_size].strip()]
