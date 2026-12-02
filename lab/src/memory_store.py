from __future__ import annotations

import hashlib
import math
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

from config import DEFAULT_CONFIDENCE_THRESHOLD
from vi_text import find_known_locations, normalize_text, split_sentences

# Schema gợi ý (CHO SẴN): các field mà câu hỏi recall trong `lab/raw-data/` cần tới.
# Không bắt buộc lưu đúng dạng key-value này (lưu câu khẳng định nguyên văn rồi truy xuất
# theo từ khoá cũng được); tách fact thành field có cấu trúc là hướng bonus "Entity extraction".
PROFILE_FIELDS = {
    "name": "Tên",
    "location": "Nơi ở hiện tại",
    "profession": "Nghề nghiệp hiện tại",
    "response_style": "Style trả lời mong muốn",
    "interests": "Mối quan tâm kỹ thuật",
    "favorite_drink": "Đồ uống yêu thích",
    "favorite_food": "Món ăn yêu thích",
    "pet": "Thú cưng",
}

# Định dạng User.md: một header rồi mỗi fact một dòng "- <field>: <value>".
PROFILE_HEADER = "# User.md\n"
# Field nhiều giá trị: gộp item mới vào item cũ thay vì ghi đè.
MERGE_FIELDS = {"interests", "response_style"}
MERGE_LIMIT = 10
# Field định danh: có confidence riêng, bị chặn bởi mệnh đề phủ định/nhiễu.
IDENTITY_FIELDS = {"name", "location", "profession"}

_FACT_LINE = re.compile(r"^- ([a-z_]+): (.*)$", re.MULTILINE)
_SAFE_ID = re.compile(r"[a-z0-9_-]{1,64}")


# ---------------------------------------------------------------------------
# CP1a: estimator + persistent profile store
# ---------------------------------------------------------------------------


def estimate_tokens(text: str) -> int:
    """Ước lượng token dùng chung cho mọi phép đếm: ceil(số ký tự sau strip / 4), chuỗi rỗng = 0."""

    stripped = (text or "").strip()
    return math.ceil(len(stripped) / 4) if stripped else 0


def messages_tokens(messages: list[dict[str, str]]) -> int:
    """Tổng token của một danh sách message (mỗi message đếm đúng một lần)."""

    return sum(estimate_tokens(message.get("content", "")) for message in messages)


def merge_items(old: str, new: str, limit: int = MERGE_LIMIT) -> str:
    """Gộp hai danh sách "a, b" theo casefold; item được nhắc lại chuyển về cuối (mới nhất)."""

    items: list[str] = []
    for raw in [*old.split(","), *new.split(",")]:
        item = normalize_text(raw)
        if not item:
            continue
        # Giữ cách viết của lần đầu, nhưng chuyển item vừa được nhắc lại về cuối (mới nhất).
        first = next((existing for existing in items if existing.casefold() == item.casefold()), item)
        items = [existing for existing in items if existing.casefold() != item.casefold()]
        items.append(first)
    return ", ".join(items[-limit:])


@dataclass
class UserProfileStore:
    """Persistent storage for `User.md`: mỗi user một file `<root>/<user dir>/User.md`."""

    root_dir: Path

    def path_for(self, user_id: str) -> Path:
        if not isinstance(user_id, str) or not user_id.strip():
            raise ValueError("user_id must be a non-empty string")
        raw = unicodedata.normalize("NFC", user_id)
        if any(ch in raw for ch in ("/", "\\", ":", "\x00")) or ".." in raw:
            raise ValueError(f"unsafe user_id: {user_id!r}")
        if _SAFE_ID.fullmatch(raw):
            name = raw
        else:
            # ID lạ (Unicode, chữ hoa, dấu chấm...): slug ASCII + hash để hai ID khác nhau không
            # bao giờ chung file (kể cả trên FS không phân biệt hoa thường). Dấu "." không có trong
            # _SAFE_ID nên tên dạng này không thể trùng một ID an toàn.
            slug = unicodedata.normalize("NFKD", raw).encode("ascii", "ignore").decode("ascii").lower()
            slug = re.sub(r"[^a-z0-9_-]+", "-", slug).strip("-")[:40] or "user"
            name = f"{slug}.{hashlib.sha256(raw.encode('utf-8')).hexdigest()[:10]}"
        root = Path(self.root_dir)
        path = root / name / "User.md"
        if not path.resolve().is_relative_to(root.resolve()):
            raise ValueError(f"user_id escapes profile root: {user_id!r}")
        return path

    def read_text(self, user_id: str) -> str:
        path = self.path_for(user_id)
        return path.read_bytes().decode("utf-8") if path.is_file() else ""

    def write_text(self, user_id: str, content: str) -> Path:
        path = self.path_for(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        # Ghi bytes để không bị đổi newline trên Windows: file_size luôn = số byte UTF-8 của content.
        path.write_bytes(content.encode("utf-8"))
        return path

    def edit_text(self, user_id: str, search_text: str, replacement: str) -> bool:
        if not search_text:
            return False
        content = self.read_text(user_id)
        if search_text not in content:
            return False
        self.write_text(user_id, content.replace(search_text, replacement, 1))
        return True

    def file_size(self, user_id: str) -> int:
        path = self.path_for(user_id)
        return path.stat().st_size if path.is_file() else 0

    def facts(self, user_id: str) -> dict[str, str]:
        """Đọc các dòng "- field: value" từ User.md trên đĩa (dòng sau cùng của một field thắng)."""

        return {
            match.group(1): match.group(2).strip()
            for match in _FACT_LINE.finditer(self.read_text(user_id))
            if match.group(2).strip()
        }

    def upsert_facts(self, user_id: str, updates: dict[str, str]) -> list[str]:
        """Ghi fact vào User.md: field đã có thì sửa đúng dòng đó (edit_text), chưa có thì nối thêm.

        Field trong MERGE_FIELDS được gộp item. Trả về danh sách field thực sự thay đổi.
        """

        changed: list[str] = []
        for key, value in updates.items():
            value = normalize_text(value)
            if not value:
                continue
            content = self.read_text(user_id)
            matches = list(re.finditer(rf"^- {re.escape(key)}: (.*)$", content, re.MULTILINE))
            if matches:
                old_line = matches[-1].group(0)
                if key in MERGE_FIELDS:
                    value = merge_items(matches[-1].group(1), value)
                new_line = f"- {key}: {value}"
                if old_line == new_line:
                    continue
                self.edit_text(user_id, old_line, new_line)
            else:
                if not content.strip():
                    content = PROFILE_HEADER
                elif not content.endswith("\n"):
                    content += "\n"
                self.write_text(user_id, content + f"- {key}: {value}\n")
            changed.append(key)
        return changed

    def remove_fact(self, user_id: str, key: str) -> str | None:
        """Xóa dòng "- key: value" khỏi User.md (dùng cho decay); trả về value đã xóa hoặc None."""

        matches = list(re.finditer(rf"^- {re.escape(key)}: (.*)\n?", self.read_text(user_id), re.MULTILINE))
        if not matches:
            return None
        self.edit_text(user_id, matches[-1].group(0), "")
        return matches[-1].group(1).strip()


# ---------------------------------------------------------------------------
# CP1b: fact extraction (rule-based, có confidence)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FactCandidate:
    field: str
    value: str
    confidence: float
    reason: str


QUESTION_WORDS = ("gì", "đâu", "nào", "ai", "sao", "bao nhiêu")
ROLE_HEADS = (
    "engineer", "developer", "manager", "scientist", "designer", "analyst", "researcher",
    "architect", "consultant", "intern", "kỹ sư", "lập trình viên", "giáo viên", "bác sĩ",
    "sinh viên", "nhà nghiên cứu",
)
# Thuật ngữ kỹ thuật để lọc "mối quan tâm" (viết hoa toàn bộ = so khớp phân biệt hoa thường,
# tránh nhầm "AI" với từ "ai" của tiếng Việt).
TECH_TERMS = (
    "Python", "AI", "MLOps", "LLM", "RAG", "agent", "ML", "machine learning", "data", "backend",
    "frontend", "DevOps", "cloud", "Docker", "Kubernetes", "SQL", "Java", "JavaScript",
    "TypeScript", "Rust", "Go", "evaluation", "benchmark", "memory",
)
STYLE_TAGS = (
    (re.compile(r"ngắn gọn|\bngắn\b|\bgọn\b|lan man"), "ngắn gọn"),
    (re.compile(r"(\d+)\s*bullet"), "{n} bullet"),
    (re.compile(r"bullet|gạch đầu dòng"), "bullet"),
    (re.compile(r"rõ ý"), "rõ ý"),
    (re.compile(r"cấu trúc"), "có cấu trúc"),
    (re.compile(r"ví dụ thực (tế|chiến)"), "có ví dụ thực {m}"),
    (re.compile(r"trade-off"), "so sánh trade-off"),
    (re.compile(r"định lượng|số liệu"), "có số liệu"),
)

_RECALL_START = re.compile(
    r"(?:^|[,;:]\s*)(nhắc lại|nhắc giúp|hãy nhắc|tóm tắt|bạn (có )?biết|cho mình biết|bạn thử nhớ lại|nhớ lại xem|bạn (có thể )?nhắc)"
)
_CLAUSE_SPLIT = re.compile(r"[,;:]|\s(?=(?:nhưng|chứ|dù|để|nếu|thì|tuy)\s)")
_NEGATION = re.compile(
    r"không còn|chứ không|không phải|đừng|không sống|trước đó|trước đây|lúc đầu|hồi trước|hồi xưa|\bcũ\b"
    r"|\btừng\b|năm ngoái|\bquê\b|sinh ra|\bnghỉ\b|\bcựu\b"
)
# Chuyến đi ngắn: nếu mệnh đề "để …" sau đó là chuyến đi thì mệnh đề trước cũng không phải nơi ở.
_TRAVEL = re.compile(r"họp|công tác|du lịch|\bghé\b|đi chơi|\bthăm\b|hội thảo|conference|phỏng vấn|có việc")
_NOISE = re.compile(_TRAVEL.pattern + r"|đùa|giỡn|nói vui|ví dụ|giả sử")
# Câu hỏi không có dấu "?": động từ hỏi lại hoặc tiểu từ nghi vấn cuối câu.
_QUESTION_CUE = re.compile(r"(?:^|[,;:]\s*|\s)(có phải|cho (?:mình|tôi|em) hỏi|bạn (?:có|còn) nhớ|nói lại|liệt kê)(?!\w)")
_QUESTION_TAIL = re.compile(r"(?:\bkhông|\bnhỉ|\bchưa|\bà|\bhả|phải không|đúng không)\s*[.!…]*$")
_CORRECTION = re.compile(r"\bgiờ\b|đính chính|thực ra|chuyển sang|không còn|đã chuyển|từ tuần này")
_HEDGE = re.compile(r"hình như|có lẽ|chắc là|có thể|đang cân nhắc|dự định|định (chuyển|sang|về|làm)|\bsắp\b|\bsẽ\b")
_RESIDENCE_CUE = re.compile(r"\bở\b|sống|nơi ở|chuyển (về|sang|ra|đến|tới|vào)|dọn (về|ra|đến|tới|vào)")
_MOVE_BETWEEN = re.compile(r"^\s*(sang|qua|về lại|về|ra|tới|đến|vào)\s*$")
_ROLE = re.compile(
    r"(\blàm\b|\blà\b|\bsang\b|\bnghề\b)\s+((?:[^\s,.;:!?]+\s+){0,2}?(?:"
    + "|".join(re.escape(head) for head in ROLE_HEADS)
    + r"))(?!\w)",
    re.IGNORECASE,
)
# Nghề không có trong ROLE_HEADS: "công việc của mình là kế toán", "mình làm nghề luật sư".
_JOB_IS = re.compile(
    r"(?:\bnghề(?:\s+nghiệp)?|\bcông việc)(?:\s+(?:của\s+)?(?:mình|tôi|em))?(?:\s+(?:hiện tại|bây giờ|chính|vẫn|thì))*\s+là\s+([^,.;!?]+)"
    r"|\blàm nghề\s+([^,.;!?]+)",
    re.IGNORECASE,
)
_VI_ROLE_HEADS = {"kỹ sư", "lập trình viên", "giáo viên", "bác sĩ", "sinh viên", "nhà nghiên cứu"}
_ROLE_STOP = {"ở", "tại", "cho", "của", "và", "nhưng", "với", "từ", "trong", "nữa", "rồi", "nhé", "thì", "để", "chứ"}
_LEADING_TRIGGERS = re.compile(r"^(?:(?:sang|làm|là|nghề)\s+)+", re.IGNORECASE)
_NAME_TRIGGER = re.compile(
    r"(?:\b(?:mình|tôi|em|anh|chị)\s+tên(?:\s+là)?|\btên\s+(?:của\s+)?(?:mình|tôi|em)\s+là)\s+",
    re.IGNORECASE,
)
_STYLE_CUE = re.compile(r"trả lời|giải thích|\bstyle\b|trình bày|văn phong")
_INTEREST_TRIGGER = re.compile(
    r"(?:\bthích\b|quan tâm(?:\s+nhiều)?(?:\s+(?:đến|tới))?|đang học(?:\s+thêm)?(?:\s+về)?|đọc về)\s+(.+)",
    re.IGNORECASE,
)
_OWNER = r"(?:\s+của\s+(?:mình|tôi|em))?"
_DRINK = re.compile(
    r"(?:(?:đồ|thức|nước)\s+uống\s+(?:yêu thích|ưa thích|ruột)" + _OWNER + r"\s*(?:là|:)|thích uống)\s+([^,.;!?]+)",
    re.IGNORECASE,
)
_FOOD = re.compile(
    r"(?:món(?:\s+ăn)?\s+(?:yêu thích|ưa thích|ruột)" + _OWNER + r"\s*(?:là|:)|thích ăn)\s+([^,.;!?]+)",
    re.IGNORECASE,
)
_PET = re.compile(
    r"\bnuôi\s+(?:(?:một|1|hai|2)\s+)?(?:(?:bé|con|chú|em|cô)\s+)?([^\s,.;!?]+(?:\s+tên(?:\s+là)?\s+[^\s,.;!?]+)?)",
    re.IGNORECASE,
)
_TRAILING = re.compile(r"\s+(như cũ|nữa|nhất|nhé|nha)$", re.IGNORECASE)


def is_recall_request(sentence: str) -> bool:
    """Câu hỏi hoặc lời nhờ nhắc lại thông tin (không phải lời khẳng định để ghi nhớ)."""

    text = normalize_text(sentence).casefold()
    if not text:
        return False
    if text.endswith("?"):
        return True
    if _RECALL_START.search(text) and not re.search(r"\blà\b", text):
        return True
    if _QUESTION_CUE.search(text) or _QUESTION_TAIL.search(text):
        return True
    return "giúp mình" in text and re.search(r"\b(gì|đâu|nào)\b", text) is not None


def _is_question_value(value: str) -> bool:
    # So khớp phân biệt hoa thường: "AI engineer" không phải từ hỏi "ai".
    words = value.split()
    return not words or words[0] in QUESTION_WORDS or "gì" in (word.casefold() for word in words)


def _clean_value(value: str) -> str:
    value = normalize_text(value).strip(" .,:;!?")
    previous = None
    while previous != value:
        previous, value = value, _TRAILING.sub("", value).strip(" .,:;!?")
    return value


def _clauses(sentence: str) -> list[str]:
    return [part.strip() for part in _CLAUSE_SPLIT.split(sentence) if part and part.strip()]


def _blocked(clause: str) -> bool:
    lowered = clause.casefold()
    return bool(_NEGATION.search(lowered) or _NOISE.search(lowered) or lowered.startswith("nếu"))


def _clause_spans(sentence: str) -> list[tuple[int, str, bool]]:
    """(vị trí bắt đầu, mệnh đề, bị chặn?) — mệnh đề "để <chuyến đi>" chặn luôn mệnh đề ngay trước nó."""

    spans, cursor = [], 0
    for clause in _clauses(sentence):
        start = sentence.find(clause, cursor)
        start = start if start >= 0 else cursor
        spans.append([start, clause, _blocked(clause)])
        cursor = start + len(clause)
    for index in range(len(spans) - 1):
        following = spans[index + 1][1].casefold()
        if following.startswith("để") and _TRAVEL.search(following):
            spans[index][2] = True
    return [tuple(span) for span in spans]


_FIRST_PERSON = {"mình", "tôi", "em", "anh", "chị"}
_OTHER_OWNERS = {
    "bạn", "vợ", "chồng", "ba", "bố", "mẹ", "má", "cha", "gái", "trai", "sếp", "ty", "team", "nhóm", "nhà",
    "đình", "con", "cháu", "ông", "bà", "yêu", "xóm", "hàng", "quê", "lab", "trường",
}


def _subject_owner(prefix: str) -> str:
    """Chủ ngữ gần nhất trước vị trí fact: "self" (mình/tôi…), "other" (bạn mình, vợ mình, công ty mình…), "none"."""

    raw = prefix.split()
    for index in range(len(raw) - 1, -1, -1):
        token = raw[index].strip(".,;:!?\"'()").casefold()
        if token not in _FIRST_PERSON:
            continue
        if index == 0 or raw[index - 1][-1] in ".,;:!?":
            return "self"
        before = raw[index - 1].casefold()
        if before == "của":
            owner_noun = raw[index - 2].casefold() if index >= 2 else ""
            return "self" if owner_noun in _JOB_WORDS or owner_noun == "ở" else "other"
        if before == "nghiệp" and index >= 2 and raw[index - 2].casefold() == "đồng":
            return "other"
        return "other" if before in _OTHER_OWNERS else "self"
    return "none"


def _identity_confidence(sentence: str, clause: str) -> tuple[float, str]:
    if _HEDGE.search(sentence.casefold()):
        return 0.4, "hedged"
    if _CORRECTION.search(clause.casefold()):
        return 0.95, "correction"
    return 0.9, "explicit"


def _extract_location(sentence: str) -> FactCandidate | None:
    lowered = sentence.casefold()
    mentions = find_known_locations(sentence)
    # "từ X sang/vào/về lại Y": Y là nơi ở mới (nếu không phải chuyện quá khứ / của người khác).
    for (first, start_a), (second, start_b) in zip(mentions, mentions[1:]):
        between = sentence[start_a + len(first):start_b]
        before = sentence[:start_a]
        if (
            before.casefold().rstrip().endswith("từ")
            and _MOVE_BETWEEN.match(between)
            and not _NEGATION.search(before.casefold())
            and _subject_owner(before) != "other"
        ):
            confidence = 0.4 if _HEDGE.search(lowered) else 0.95
            return FactCandidate("location", second, confidence, "move-from-to")
    found = None
    for start, clause, blocked in _clause_spans(sentence):
        if blocked or not _RESIDENCE_CUE.search(clause.casefold()):
            continue
        locations = find_known_locations(clause)
        if not locations:
            continue
        owner = _subject_owner(sentence[: start + clause.find(locations[-1][0]) if locations[-1][0] in clause else start + len(clause)])
        if owner == "other" or (owner == "none" and "nơi ở" not in clause.casefold()):
            continue
        confidence, reason = _identity_confidence(sentence, clause)
        found = FactCandidate("location", locations[-1][0], confidence, reason)
    return found


_PRONOUNS = {"mình", "tôi", "em", "anh", "chị"}
_JOB_WORDS = {"nghề", "nghiệp", "việc"}
_ADVERBS = {"đang", "vẫn", "hiện", "tại", "đã", "cũng", "thì", "nay", "vừa", "mới", "còn", "chỉ"}


def _self_subject(before: str) -> bool:
    """Với trigger "là": chủ ngữ ngay trước (bỏ qua trạng từ) phải là ngôi thứ nhất hoặc "nghề".

    Chặn "đây là phần sinh viên…", "bạn của mình là designer…" nhưng giữ "nghề của mình vẫn là…".
    """

    tokens = [token.strip(".,;:!?").casefold() for token in before.split()]
    while tokens and tokens[-1] in _ADVERBS:
        tokens.pop()
    if not tokens:
        return False
    if tokens[-1] in _JOB_WORDS or tokens[-1] in {"giờ", "bây"}:
        return True
    if tokens[-1] in _PRONOUNS:
        if len(tokens) >= 2 and tokens[-2] == "của":
            return len(tokens) >= 3 and tokens[-3] in _JOB_WORDS
        return True
    return False


def _role_value(clause: str, match: re.Match[str]) -> str:
    value = _LEADING_TRIGGERS.sub("", _clean_value(match.group(2)))
    value = re.sub(r"^(?:một|1)\s+", "", value, flags=re.IGNORECASE)
    # Đầu nghề tiếng Việt thường có bổ ngữ phía sau: "kỹ sư phần mềm", "giáo viên toán".
    if any(value.casefold().endswith(head) for head in _VI_ROLE_HEADS):
        extra = []
        for raw in clause[match.end():].split()[:2]:
            word = raw.strip(".,;:!?")
            if not word or word.casefold() in _ROLE_STOP:
                break
            extra.append(word)
            if raw != word:
                break
        value = " ".join([value, *extra])
    return value


def _extract_profession(sentence: str) -> FactCandidate | None:
    found = None
    for start, clause, blocked in _clause_spans(sentence):
        if blocked:
            continue
        matched = False
        for match in _ROLE.finditer(clause):
            prefix = sentence[:start] + clause[: match.start()]
            if _subject_owner(prefix) == "other":
                continue
            if match.group(1).casefold() == "là" and not _self_subject(prefix):
                continue
            value = _role_value(clause, match)
            if value and not _is_question_value(value):
                confidence, reason = _identity_confidence(sentence, clause)
                found, matched = FactCandidate("profession", value, confidence, reason), True
        if not matched:
            for match in _JOB_IS.finditer(clause):
                prefix = sentence[:start] + clause[: match.start()]
                value = _clean_value(match.group(1) or match.group(2))
                if _subject_owner(prefix) == "other" or not value or len(value.split()) > 4 or _is_question_value(value):
                    continue
                confidence, reason = _identity_confidence(sentence, clause)
                found = FactCandidate("profession", value, confidence, reason)
    return found


def _extract_name(sentence: str) -> FactCandidate | None:
    for clause in _clauses(sentence):
        if _NEGATION.search(clause.casefold()):
            continue
        match = _NAME_TRIGGER.search(clause)
        if not match:
            continue
        tokens = []
        for raw in clause[match.end():].split()[:5]:
            token = raw.strip(".,;:!?\"'()")
            if not token or not token[0].isupper():
                break
            tokens.append(token)
            if raw != token and raw[-1] in ".,;:!?":
                break
        if tokens:
            confidence, reason = _identity_confidence(sentence, clause)
            return FactCandidate("name", " ".join(tokens), confidence, reason)
    return None


def _extract_style(sentence: str) -> FactCandidate | None:
    lowered = sentence.casefold()
    if not _STYLE_CUE.search(lowered):
        return None
    tags: list[str] = []
    for pattern, tag in STYLE_TAGS:
        match = pattern.search(lowered)
        if not match:
            continue
        if tag == "bullet" and any(t.endswith(" bullet") for t in tags):
            continue
        if "{n}" in tag:
            tag = tag.format(n=match.group(1))
        elif "{m}" in tag:
            tag = tag.format(m=match.group(1))
        if tag not in tags:
            tags.append(tag)
    return FactCandidate("response_style", ", ".join(tags), 0.9, "style") if tags else None


def _term_in(item: str, term: str) -> bool:
    flags = 0 if term.isupper() or term == "Go" else re.IGNORECASE
    return re.search(rf"(?<!\w){re.escape(term)}(?!\w)", item, flags) is not None


def _extract_interests(sentence: str) -> FactCandidate | None:
    match = _INTEREST_TRIGGER.search(sentence)
    if not match:
        return None
    items = []
    for raw in re.split(r",\s*|\s+và\s+", match.group(1).rstrip(" .!")):
        item = re.sub(r"^(?:và|cả|nhiều)\s+", "", _clean_value(raw), flags=re.IGNORECASE)
        if item and len(item) <= 40 and any(_term_in(item, term) for term in TECH_TERMS):
            items.append(item)
    return FactCandidate("interests", ", ".join(items), 0.9, "interest") if items else None


def _extract_simple(sentence: str, pattern: re.Pattern[str], key: str) -> FactCandidate | None:
    match = pattern.search(sentence)
    if not match:
        return None
    value = _clean_value(re.split(r"\s+(?:nhưng|chứ|để)\s+", match.group(1))[0])
    if not value or _is_question_value(value):
        return None
    return FactCandidate(key, value, 0.9, "explicit")


def extract_profile_candidates(message: str) -> list[FactCandidate]:
    """Tách câu, bỏ câu hỏi/lời nhờ nhắc lại, rồi trích fact kèm confidence theo thứ tự xuất hiện."""

    candidates: list[FactCandidate] = []
    for sentence in split_sentences(message):
        if is_recall_request(sentence):
            continue
        for extractor in (_extract_name, _extract_location, _extract_profession, _extract_style, _extract_interests):
            candidate = extractor(sentence)
            if candidate:
                candidates.append(candidate)
        for pattern, key in ((_DRINK, "favorite_drink"), (_FOOD, "favorite_food"), (_PET, "pet")):
            candidate = _extract_simple(sentence, pattern, key)
            if candidate:
                candidates.append(candidate)
    return candidates


def merge_candidates(candidates: list[FactCandidate], threshold: float) -> dict[str, str]:
    """Gộp candidate đủ tin cậy thành dict field → value (field lặp lại: cái sau thắng / gộp item)."""

    facts: dict[str, str] = {}
    for candidate in candidates:
        if candidate.confidence < threshold:
            continue
        if candidate.field in MERGE_FIELDS and candidate.field in facts:
            facts[candidate.field] = merge_items(facts[candidate.field], candidate.value)
        else:
            facts[candidate.field] = candidate.value
    return facts


def extract_profile_updates(message: str) -> dict[str, str]:
    """Convert raw user text into stable profile facts (chỉ giữ fact có confidence ≥ ngưỡng mặc định)."""

    return merge_candidates(extract_profile_candidates(message), DEFAULT_CONFIDENCE_THRESHOLD)


# ---------------------------------------------------------------------------
# CP1c: summary + compact memory
# ---------------------------------------------------------------------------

NOTE_CHARS = 100


def _parse_summary(summary: str) -> tuple[dict[str, str], list[str]]:
    facts: dict[str, str] = {}
    notes: list[str] = []
    for line in summary.splitlines():
        if line.startswith("Facts: "):
            for item in line[len("Facts: "):].split("; "):
                key, sep, value = item.partition("=")
                if sep and key.strip() and value.strip():
                    facts[key.strip()] = value.strip()
        elif line.startswith("- ") and not line.startswith("- (đã nén"):
            notes.append(line[2:])
    return facts, notes


def summarize_messages(messages: list[dict[str, str]], max_items: int = 6) -> str:
    """Tóm tắt heuristic: giữ mọi fact ổn định (fact mới ghi đè fact cũ) + tối đa `max_items` ghi chú
    ngắn mới nhất. Message role "summary" là summary trước đó và được kế thừa."""

    facts: dict[str, str] = {}
    notes: list[str] = []
    compacted = 0

    def add_fact(key: str, value: str) -> None:
        facts[key] = merge_items(facts[key], value) if key in MERGE_FIELDS and key in facts else value

    for message in messages:
        role, content = message.get("role", ""), message.get("content", "")
        if role == "summary":
            old_facts, old_notes = _parse_summary(content)
            for key, value in old_facts.items():
                add_fact(key, value)
            notes.extend(old_notes)
            continue
        compacted += 1
        if role != "user":
            continue  # assistant chỉ diễn đạt lại memory, không mang fact mới
        for key, value in extract_profile_updates(content).items():
            add_fact(key, value)
        snippet = normalize_text(content)
        if snippet:
            notes.append(snippet if len(snippet) <= NOTE_CHARS else snippet[:NOTE_CHARS].rstrip() + "…")
    notes = notes[-max_items:] if max_items > 0 else []
    lines = []
    if facts:
        lines.append("Facts: " + "; ".join(f"{key}={value}" for key, value in facts.items()))
    lines.append("Notes:")
    lines.extend(f"- {note}" for note in notes) if notes else lines.append(f"- (đã nén {compacted} message)")
    return "\n".join(lines)


@dataclass
class CompactMemoryManager:
    """Compact memory cho thread dài: giữ nguyên `keep_messages` message gần nhất, nén phần cũ vào summary."""

    threshold_tokens: int
    keep_messages: int
    state: dict[str, dict[str, object]] = field(default_factory=dict)

    def append(self, thread_id: str, role: str, content: str) -> None:
        thread = self.state.setdefault(thread_id, {"messages": [], "summary": "", "compactions": 0})
        messages: list[dict[str, str]] = thread["messages"]  # type: ignore[assignment]
        messages.append({"role": role, "content": content})
        keep = max(0, int(self.keep_messages))
        load = estimate_tokens(thread["summary"]) + messages_tokens(messages)  # type: ignore[arg-type]
        # Ngưỡng là điều kiện kích hoạt: nén đúng một lần mỗi append, chỉ khi có phần cũ để nén.
        if load > self.threshold_tokens and len(messages) > keep:
            cut = len(messages) - keep
            old, thread["messages"] = messages[:cut], messages[cut:]
            prior = [{"role": "summary", "content": thread["summary"]}] if thread["summary"] else []
            thread["summary"] = summarize_messages(prior + old)
            thread["compactions"] = int(thread["compactions"]) + 1  # type: ignore[arg-type]

    def context(self, thread_id: str) -> dict[str, object]:
        thread = self.state.get(thread_id)
        if thread is None:
            return {"messages": [], "summary": "", "compactions": 0}
        return {
            "messages": [dict(message) for message in thread["messages"]],  # type: ignore[union-attr]
            "summary": thread["summary"],
            "compactions": thread["compactions"],
        }

    def compaction_count(self, thread_id: str) -> int:
        thread = self.state.get(thread_id)
        return int(thread["compactions"]) if thread else 0  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Dùng chung cho hai agent: khóa thread theo user, gấp fact, trả lời từ fact
# ---------------------------------------------------------------------------

_REQUEST_PATTERNS = (
    ("name", re.compile(r"\btên\b|là ai")),
    ("location", re.compile(r"ở đâu|nơi ở|\bsống\b|\bở\b")),
    ("profession", re.compile(r"\bnghề|làm gì|công việc")),
    ("response_style", re.compile(r"\bstyle\b|kiểu trả lời|cách trả lời|văn phong|trả lời.*thích")),
    ("interests", re.compile(r"quan tâm|sở thích")),
    ("favorite_drink", re.compile(r"uống")),
    ("favorite_food", re.compile(r"\bmón\b|ăn gì")),
    ("pet", re.compile(r"\bnuôi\b|thú cưng|con gì")),
)
_SELF_SUMMARY = re.compile(r"là ai|tóm tắt.*về mình|mô tả.*mình")
ACK_RESPONSE = "Đã ghi nhận."


def thread_key(user_id: str, thread_id: str) -> str:
    """Khóa nội bộ của một thread: tách theo user để hai user trùng thread_id không dùng chung lịch sử."""

    return f"{len(user_id)}:{user_id}|{thread_id}"


def fold_facts(messages: list[dict[str, str]]) -> dict[str, str]:
    """Gấp tuần tự fact từ các user message (fact sau ghi đè fact trước, field nhiều giá trị được gộp)."""

    facts: dict[str, str] = {}
    for message in messages:
        if message.get("role") != "user":
            continue
        for key, value in extract_profile_updates(message.get("content", "")).items():
            facts[key] = merge_items(facts[key], value) if key in MERGE_FIELDS and key in facts else value
    return facts


def is_question(message: str) -> bool:
    """Tin nhắn có câu hỏi / lời nhờ nhắc lại không (khi đó agent trả lời từ memory thay vì chỉ ghi nhận)."""

    if any(is_recall_request(sentence) for sentence in split_sentences(message)):
        return True
    lowered = normalize_text(message).casefold()
    return bool(re.search(r"\b(gì|đâu|nào)\b|bao nhiêu", lowered) or re.search(r"(?<!\w)ai(?!\w)", normalize_text(message)))


def requested_fields(message: str) -> list[str]:
    """Các field mà câu hỏi đang hỏi, theo thứ tự PROFILE_FIELDS."""

    lowered = normalize_text(message).casefold()
    wanted = {key for key, pattern in _REQUEST_PATTERNS if pattern.search(lowered)}
    if _SELF_SUMMARY.search(lowered):
        wanted |= {"name", "profession", "interests"}
    return [key for key in PROFILE_FIELDS if key in wanted]


def answer_from_facts(message: str, facts: dict[str, str]) -> str:
    """Câu trả lời offline xác định: chỉ nêu giá trị hiện hành của field được hỏi, không chép lại câu hỏi."""

    fields = requested_fields(message) if is_question(message) else []
    if not fields:
        return ACK_RESPONSE
    parts = []
    for key in fields:
        label = PROFILE_FIELDS[key].lower()
        parts.append(f"{label}: {facts[key]}" if facts.get(key) else f"chưa có thông tin về {label}")
    return "Theo những gì mình nhớ: " + "; ".join(parts) + "."
