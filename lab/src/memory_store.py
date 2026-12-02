from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from hashlib import sha256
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

# Bonus knobs. `LabConfig` is frozen, so they live here.
STATED_CONFIDENCE = 0.9  # plain first-person assertion: "Mình đang sống ở Huế."
HABIT_CONFIDENCE = 0.8  # habit, not an explicit favourite: "Mình vẫn uống trà đá."
INFERRED_CONFIDENCE = 0.75  # drink guessed from a "thích A, B và C" list
HEDGED_CONFIDENCE = 0.4  # B1: "hình như", "có lẽ", "sẽ"... stays below the 0.7 default
DECAY_HALF_LIFE_TURNS = 500  # B2: confidence halves every N user turns the fact is not restated
NEVER_DECAY = ("name",)  # identity is stated once and must not fade
LIST_CAPS = {"interests": 8, "response_style": 6}  # these accumulate; every other field is replaced


def estimate_tokens(text: str) -> int:
    """~4 characters per token, rounded up; 0 for blank text. Shared by both agents."""

    stripped = (text or "").strip()
    return (len(stripped) + 3) // 4 if stripped else 0


# --------------------------------------------------------------------------- profile file

_FACT_LINE = re.compile(r"^- (\w+): (.*) <!-- conf=([0-9.]+) seen=(\d+) -->$")
_TURN_LINE = re.compile(r"^<!-- turn: (\d+) -->$")

Fact = tuple[str, float, int]  # value, confidence, user turn when last stated


@dataclass
class UserProfileStore:
    """One `User.md` per user under `root_dir`.

    Facts are bullet lines with their confidence and the user turn they were last stated in,
    kept in an HTML comment so the file still reads as plain Markdown. Lines that are not
    facts (hand-written notes) are preserved untouched.
    """

    root_dir: Path

    def path_for(self, user_id: str) -> Path:
        if not isinstance(user_id, str) or not user_id.strip():
            raise ValueError("user_id must be a non-empty string")
        # Readable slug + hash of the raw id: two different ids never share a folder (even on
        # case-insensitive disks) and `..`, `/`, `\`, `C:` can never leave root_dir.
        slug = re.sub(r"[^a-z0-9_-]+", "-", user_id.casefold()).strip("-")[:40] or "user"
        return self.root_dir / f"{slug}-{sha256(user_id.encode('utf-8')).hexdigest()[:12]}" / "User.md"

    def read_text(self, user_id: str) -> str:
        path = self.path_for(user_id)
        return path.read_bytes().decode("utf-8") if path.exists() else ""

    def write_text(self, user_id: str, content: str) -> Path:
        path = self.path_for(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_bytes(content.encode("utf-8"))  # bytes: no newline translation on Windows
        os.replace(tmp, path)  # atomic: a crash never leaves a half-written profile
        return path

    def edit_text(self, user_id: str, search_text: str, replacement: str) -> bool:
        content = self.read_text(user_id)
        if not search_text or search_text not in content:
            return False
        self.write_text(user_id, content.replace(search_text, replacement, 1))
        return True

    def file_size(self, user_id: str) -> int:
        path = self.path_for(user_id)
        return path.stat().st_size if path.exists() else 0

    def load_profile(self, user_id: str) -> tuple[int, dict[str, Fact], list[str]]:
        """Return (user turn counter, facts, other lines)."""

        turn, facts, other = 0, {}, []
        for line in self.read_text(user_id).splitlines():
            if match := _TURN_LINE.match(line):
                turn = int(match[1])
            elif match := _FACT_LINE.match(line):
                facts[match[1]] = (match[2], float(match[3]), int(match[4]))
            else:
                other.append(line)
        return turn, facts, other

    def save_profile(self, user_id: str, turn: int, facts: dict[str, Fact], other: list[str]) -> Path:
        lines = (other or ["# User.md"]) + [f"<!-- turn: {turn} -->"]
        lines += [f"- {key}: {value} <!-- conf={conf:.2f} seen={seen} -->" for key, (value, conf, seen) in facts.items()]
        return self.write_text(user_id, "\n".join(lines) + "\n")


def decayed_confidence(field_name: str, confidence: float, age_turns: int) -> float:
    """B2: exponential decay by user turns since the fact was last stated."""

    if field_name in NEVER_DECAY:
        return confidence
    return confidence * 0.5 ** (max(0, age_turns) / DECAY_HALF_LIFE_TURNS)


def visible_facts(facts: dict[str, Fact], now_turn: int, threshold: float) -> dict[str, str]:
    """Facts still trusted at `now_turn`; stale ones stay on disk but leave the prompt."""

    return {
        key: value
        for key, (value, conf, seen) in facts.items()
        if decayed_confidence(key, conf, now_turn - seen) >= threshold
    }


def render_profile(other: list[str], facts: dict[str, str]) -> str:
    """Prompt view of User.md: notes plus trusted facts, without bookkeeping comments."""

    return "\n".join([*other, *(f"- {key}: {value}" for key, value in facts.items())]).strip()


def merge_fact(field_name: str, old: str, new: str) -> str:
    """Scalar fields: newest wins (corrections). List fields: union, newest last, capped."""

    if field_name not in LIST_CAPS or not old:
        return new
    old_items = [x for x in old.split(", ") if x]
    new_items = [x for x in new.split(", ") if x]
    if field_name == "response_style":
        # A new "chi tiết" preference cancels old "ngắn gọn" ones and vice versa.
        for group, opposite in ((_STYLE_LONG, _STYLE_SHORT), (_STYLE_SHORT, _STYLE_LONG)):
            if any(group.search(x) for x in new_items):
                old_items = [x for x in old_items if not opposite.search(x)]
    merged: dict[str, str] = {}
    for item in old_items + new_items:
        merged.pop(item.casefold(), None)  # re-mentioned items move to the end
        merged[item.casefold()] = item
    return ", ".join(list(merged.values())[-LIST_CAPS[field_name] :])


# --------------------------------------------------------------------------- extraction

_I = re.IGNORECASE
_QUESTION = re.compile(
    r"\?|\b(?:là gì|tên gì|làm gì|ở đâu|thế nào|như nào|ra sao|bao nhiêu|có biết)\b"
    r"|^(?:hãy |bạn )?(?:nhắc|tóm tắt|kể lại|cho mình biết)\b|\bnhắc lại giúp\b|\bnhắc giúp\b|\bnhớ lại xem\b",
    _I,
)
_HYPOTHETICAL = re.compile(r"^(?:nếu|giả sử|lỡ|trong trường hợp)\b", _I)
_HEDGE = re.compile(
    r"\b(?:hình như|có lẽ|chắc là|không chắc|có thể sẽ|đang cân nhắc|dự định|biết đâu|hay là|nghĩ là|sắp|sẽ)\b", _I
)
_JOKE = re.compile(r"đùa|giỡn|nói vui|giả sử", _I)
_LOC_NOISE = re.compile(r"đi họp|bay ra|công tác|du lịch|ghé qua|chỉ là nơi", _I)
_NEGATED = re.compile(
    r"\b(?:không còn|không ở|không sống|không làm|chứ không|không phải|từng|trước đây|trước kia|trước đó"
    r"|lúc đầu|ban đầu|hồi trước|quê)\b|\btừ\s*$",
    _I,
)
_CLAUSE = re.compile(r"[,;:]|\b(?:nhưng|tuy nhiên|mặc dù|dù|tuy)\b", _I)
_RESIDENCE = re.compile(r"\b(?:ở|sống|chuyển|dọn)\b", _I)
_LOC_FALLBACK = re.compile(
    r"\b(?:sống ở|sống tại|đang ở|hiện ở|chuyển (?:về|đến|tới|ra|vào)(?: sống)?(?: ở)?)\s+", _I
)
_NAME = re.compile(
    r"\b(?:(?:mình|tôi|tớ|em) tên(?: là)?|tên (?:của )?(?:mình|tôi|tớ|em)(?: là)?|gọi (?:mình|tôi) là)\s+", _I
)
_PROFESSION = re.compile(
    r"\b(?:làm(?! việc)(?: nghề)?|chuyển sang(?: làm)?"
    r"|nghề(?: nghiệp)?(?: (?:hiện tại|chính|của mình|của tôi|thì|vẫn|bây giờ))*(?: là)?"
    r"|(?:mình|tôi|tớ|em)(?: (?:vẫn|đang|hiện|giờ|đã))* là)\s+",  # bare "là" only with the user as subject
    _I,
)
_ROLE = re.compile(
    r"\b(?:engineer|developer|dev|manager|designer|scientist|analyst|researcher|architect|consultant|intern"
    r"|founder|tester|freelancer|kỹ sư|lập trình viên|giáo viên|giảng viên|bác sĩ|y tá|kế toán|luật sư"
    r"|nhân viên|sinh viên|kiến trúc sư|dược sĩ|nghiên cứu viên|quản lý)\b",
    _I,
)
_DRINK = re.compile(
    r"\bđồ uống (?:yêu thích|ưa thích|ruột)(?: của (?:mình|tôi))?(?: vẫn)? là\s+"
    r"|(?<!không )\b(?:thích|hay|thường|vẫn|chỉ) uống\s+",
    _I,
)
_FOOD = re.compile(
    r"\bmón(?: ăn)? (?:yêu thích|ưa thích|ruột|khoái khẩu)(?: của (?:mình|tôi))?(?: vẫn)? là\s+"
    r"|(?<!không )\bthích ăn\s+",
    _I,
)
_PET = re.compile(r"(?<!không )\bnuôi (?:một |hai |ba )?(?:bé |con |chú |em )?", _I)
_INTEREST = re.compile(
    r"(?<!không )(?<!giải )(?<!yêu )(?<!ưa )\b(?:thích(?! uống| ăn)|mê|quan tâm(?: nhiều| nhất| đặc biệt)? (?:đến|tới)"
    r"|học(?: thêm)? về|đọc về|tìm hiểu(?: về)?|nghiên cứu về)\s+",
    _I,
)
_INTEREST_END = re.compile(r"\b(?:vì|để|nên|khi|nhưng|hơn|chứ|nếu|mà|như|lúc|buổi|cho)\b|[.;:!?]", _I)
_NOT_INTEREST = re.compile(r"^(?:cách|các|kiểu|những|tin|cái|điều|việc|có)\b|\b(?:này|đó|kia)\b", _I)
_DRINK_WORD = re.compile(r"cà phê|cafe|coffee|trà|sinh tố|nước ép|bia|rượu|matcha|cacao|soda", _I)
_STYLE = re.compile(r"\b(?:câu trả lời|trả lời|giải thích|trình bày|style|văn phong)\b", _I)
_STYLE_END = re.compile(r"\b(?:khi|nếu|như|hơn|để|vì|giữa)\b", _I)
_STYLE_HINT = re.compile(
    r"ngắn|gọn|bullet|ví dụ|rõ|cấu trúc|trade-off|chi tiết|đầy đủ|so sánh|định lượng|từng bước|bảng|markdown"
    r"|code|tiếng việt|tiếng anh",
    _I,
)
_STYLE_SHORT = re.compile(r"ngắn|gọn", _I)
_STYLE_LONG = re.compile(r"chi tiết|đầy đủ|cặn kẽ|dài", _I)
_STOP = set(
    "cho tại ở và nữa chứ không nhưng vì để với rồi nhé mà thì từ trong khi nên đã đang của hiện được như sau "
    "này đó mình tôi tớ em anh chị bạn nó họ lúc buổi mỗi vào hơn giữa".split()
)


def _take_words(text: str, limit: int = 4) -> str:
    """Leading words of `text` up to a stop word, punctuation or `limit` words."""

    out = []
    for raw in text.split():
        word = raw.strip(",.;:!?\"'()")
        if not word or word.casefold() in _STOP:
            break
        out.append(word)
        if word != raw or len(out) == limit:
            break
    return " ".join(out)


def _capitalized(text: str, limit: int = 4) -> str:
    """Leading Capitalized Words of `text` (a person or place name)."""

    out = []
    for raw in text.split():
        word = raw.strip(",.;:!?\"'()")
        if not word or not word[0].isupper():
            break
        out.append(word)
        if word != raw or len(out) == limit:
            break
    return " ".join(out)


def is_question(text: str) -> bool:
    """Questions and recall requests ("Nhắc lại giúp mình...") carry no new facts."""

    return any(_QUESTION.search(sentence) for sentence in split_sentences(text))


def _location_candidates(clause: str) -> list[tuple[str, int]]:
    """(place, end) for places this clause says the user currently lives in."""

    found = {pos: name for name, pos in find_known_locations(clause)}
    for match in _LOC_FALLBACK.finditer(clause):  # places outside KNOWN_LOCATIONS
        name = _capitalized(clause[match.end() :])
        if name and match.end() not in found:
            found[match.end()] = name
    out, prev_end = [], 0
    for pos in sorted(found):
        name, end = found[pos], pos + len(found[pos])
        window = clause[prev_end:pos]  # only what sits between the previous place and this one
        if (
            _RESIDENCE.search(clause[:pos])
            and not _NEGATED.search(window)
            and not re.match(r"\s*(?:chỉ là|không phải)", clause[end:], _I)
            and not _LOC_NOISE.search(clause)
        ):
            out.append((name, end))
        prev_end = end
    return out


def _profession_candidates(clause: str) -> list[str]:
    out, prev_end = [], 0
    for match in _PROFESSION.finditer(clause):
        value = _take_words(clause[match.end() :])
        if value and _ROLE.search(value) and not _NEGATED.search(clause[prev_end : match.start()]):
            out.append(value)
        prev_end = match.end()
    return out


def _style_phrases(sentence: str) -> list[str]:
    matches = list(_STYLE.finditer(sentence))
    if not matches:
        return []
    tail = _STYLE_END.split(sentence[matches[-1].end() :], maxsplit=1)[0]
    phrases = []
    for part in re.split(r"[,;:]|\b(?:và|thành|theo)\b", tail, flags=_I):
        phrase = re.sub(r"^(?:dạng|kiểu|bằng)\s+", "", part.strip(" .!"), flags=_I)
        if phrase and len(phrase.split()) <= 8 and _STYLE_HINT.search(phrase):
            phrases.append(phrase)
    return phrases


def extract_profile_facts(message: str) -> dict[str, tuple[str, float]]:
    """Stable facts in `message` as {field: (value, confidence)}.

    Questions and jokes are vetoed outright; hypotheticals ("Nếu...") only keep style
    directives; hedged statements get HEDGED_CONFIDENCE. Location/profession are decided per
    clause so "giờ ở Huế chứ không còn ở Đà Nẵng" keeps only Huế.
    """

    facts: dict[str, tuple[str, float]] = {}

    def put(key: str, value: str, conf: float) -> None:
        value = value.strip(" .,")
        if value:
            old = facts.get(key, ("", 0.0))[0]
            facts[key] = (merge_fact(key, old, value), conf)

    for sentence in split_sentences(message):
        if _QUESTION.search(sentence):
            continue
        style = _style_phrases(sentence)
        if style:  # a directive, so hedging words like "khi có thể" do not weaken it
            put("response_style", ", ".join(style), STATED_CONFIDENCE)
        if _HYPOTHETICAL.search(sentence):
            continue
        conf = HEDGED_CONFIDENCE if _HEDGE.search(sentence) else STATED_CONFIDENCE

        # Clause-scoped fields. A noise clause with nothing of its own ("..., nhưng đó chỉ là
        # câu đùa" / "..., chỉ là đi công tác") cancels what earlier clauses claimed.
        clause_facts: list[tuple[str, str]] = []
        for clause in _CLAUSE.split(sentence):
            clause = clause.strip()
            if not clause:
                continue
            found = [("location", name) for name, _ in _location_candidates(clause)]
            found += [("profession", value) for value in _profession_candidates(clause)]
            if _JOKE.search(clause):
                if not found:
                    clause_facts.clear()
                continue
            if not found and _LOC_NOISE.search(clause):
                clause_facts = [fact for fact in clause_facts if fact[0] != "location"]
            clause_facts += found
        for key, value in clause_facts:
            put(key, value, conf)

        if _JOKE.search(sentence):
            continue
        if match := _NAME.search(sentence):
            put("name", _capitalized(sentence[match.end() :]), conf)
        for pattern, key in ((_DRINK, "favorite_drink"), (_FOOD, "favorite_food"), (_PET, "pet")):
            for match in pattern.finditer(sentence):
                # "đồ uống yêu thích là X" / "nuôi X" are statements; "vẫn uống X" is only a habit.
                plain = key == "pet" or " là" in match.group(0)
                put(key, _take_words(sentence[match.end() :]), min(conf, STATED_CONFIDENCE if plain else HABIT_CONFIDENCE))
        for match in _INTEREST.finditer(sentence):
            tail = _INTEREST_END.split(sentence[match.end() :], maxsplit=1)[0]
            for part in re.split(r",|\bvà\b", tail):
                item = part.strip(" .")
                if _STYLE.search(item):
                    break  # the rest of the list describes answer style, not interests
                if not 1 <= len(item.split()) <= 4 or _NOT_INTEREST.search(item):
                    continue
                if _DRINK_WORD.search(item):
                    put("favorite_drink", item, min(conf, INFERRED_CONFIDENCE))
                else:
                    put("interests", item, conf)
    return facts


def extract_profile_updates(message: str) -> dict[str, str]:
    """Facts confident enough (default threshold) to store. See `extract_profile_facts`."""

    return {
        key: value
        for key, (value, conf) in extract_profile_facts(message).items()
        if conf >= DEFAULT_CONFIDENCE_THRESHOLD
    }


# --------------------------------------------------------------------------- answers

_ASKS = {
    "name": r"\btên\b",
    "location": r"ở đâu|nơi ở|\bsống\b|đang ở|còn ở|hiện ở",
    "profession": r"nghề|làm gì|công việc",
    "response_style": r"style|kiểu trả lời|trả lời|văn phong",
    "interests": r"quan tâm|sở thích|thích gì|đam mê",
    "favorite_drink": r"uống",
    "favorite_food": r"\bmón\b|\băn\b",
    "pet": r"nuôi|thú cưng|con gì",
}


def answer_from_profile(message: str, facts: dict[str, str]) -> str:
    """Deterministic offline reply: answer only the fields asked, never echo the question."""

    if not is_question(message):
        return "Đã ghi nhận."
    text = normalize_text(message)
    asked = [key for key in PROFILE_FIELDS if re.search(_ASKS[key], text, _I)] or [k for k in PROFILE_FIELDS if k in facts]
    if not asked:
        return "Chưa có thông tin trong bộ nhớ."
    return " ".join(
        f"{PROFILE_FIELDS[key]}: {facts[key]}." if key in facts else f"Chưa có thông tin về {PROFILE_FIELDS[key].lower()}."
        for key in asked
    )


# --------------------------------------------------------------------------- compact memory

_SUMMARY_FACTS = "Facts: "


def summarize_messages(messages: list[dict[str, str]], max_items: int = 6) -> str:
    """Heuristic summary: every stable fact (never evicted) + gists of the last `max_items` messages.

    A message with role "summary" is a previous summary; its facts and gists are carried over,
    so repeated compaction never drops a fact stated at the start of the thread.
    """

    facts: dict[str, str] = {}
    gists: list[str] = []
    for message in messages:
        content = message.get("content", "")
        if message.get("role") == "summary":
            for line in content.splitlines():
                if line.startswith(_SUMMARY_FACTS):
                    for pair in line[len(_SUMMARY_FACTS) :].split(" | "):
                        key, _, value = pair.partition("=")
                        facts[key] = merge_fact(key, facts.get(key, ""), value)
                elif line.startswith("- "):
                    gists.append(line[2:])
            continue
        if message.get("role") == "user":
            for key, value in extract_profile_updates(content).items():
                facts[key] = merge_fact(key, facts.get(key, ""), value)
        first = (split_sentences(content) or [""])[0]
        if first:
            clipped = first if len(first) <= 80 else first[:79].rstrip() + "…"
            gists.append(f"{message.get('role', 'user')}: {clipped}")
    gists = list(dict.fromkeys(gists))[-max_items:]  # dedupe, keep order
    lines = [_SUMMARY_FACTS + " | ".join(f"{k}={v}" for k, v in facts.items())] if facts else []
    return "\n".join(lines + [f"- {gist}" for gist in gists])


@dataclass
class CompactMemoryManager:
    """Per-thread recent messages + running summary of everything older."""

    threshold_tokens: int
    keep_messages: int
    state: dict[str, dict[str, object]] = field(default_factory=dict)

    def append(self, thread_id: str, role: str, content: str) -> None:
        thread = self.state.setdefault(thread_id, {"messages": [], "summary": "", "compactions": 0})
        messages = thread["messages"]
        messages.append({"role": role, "content": content})
        load = estimate_tokens(thread["summary"]) + sum(estimate_tokens(m["content"]) for m in messages)
        keep = max(self.keep_messages, 0)
        # The threshold triggers compaction; it is not a hard cap (recent messages stay verbatim).
        if load > self.threshold_tokens and len(messages) > keep:
            cut = len(messages) - keep
            prior = [{"role": "summary", "content": thread["summary"]}] if thread["summary"] else []
            thread["summary"] = summarize_messages(prior + messages[:cut])
            thread["messages"] = messages[cut:]
            thread["compactions"] += 1

    def context(self, thread_id: str) -> dict[str, object]:
        thread = self.state.get(thread_id, {"messages": [], "summary": "", "compactions": 0})
        return {
            "messages": [dict(m) for m in thread["messages"]],
            "summary": thread["summary"],
            "compactions": thread["compactions"],
        }

    def compaction_count(self, thread_id: str) -> int:
        return int(self.state.get(thread_id, {}).get("compactions", 0))
