"""AI공감 다이어리 - Streamlit 버전.

오늘 있었던 일을 한 줄로 남기면 OpenAI 모델이 감정을 분석하고
공감/위로 메시지를 돌려주는 개인용 다이어리 앱.
"""

import json
import re
import uuid
from datetime import datetime
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
import os
from openai import (
    OpenAI,
    AuthenticationError,
    PermissionDeniedError,
    RateLimitError,
    APITimeoutError,
    APIConnectionError,
    APIStatusError,
)

# ---------------------------------------------------------------------------
# 설정
# ---------------------------------------------------------------------------
APP_DIR = Path(__file__).parent
ENTRIES_FILE = APP_DIR / "diary_entries.json"
MAX_LEN = 200
REQUEST_TIMEOUT_SECONDS = 30.0

EMOTION_EMOJI = {
    "기쁨": "😊",
    "슬픔": "😢",
    "분노": "😠",
    "불안": "😰",
    "지침": "😮‍💫",
    "평온": "😌",
    "설렘": "🥰",
    "속상함": "😔",
    "뿌듯함": "🙌",
    "외로움": "🌙",
    "감사함": "🙏",
    "무기력함": "🫠",
}
EMOTION_LIST = list(EMOTION_EMOJI.keys())
DEFAULT_EMOJI = "💭"

load_dotenv(dotenv_path=APP_DIR / "env")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-5.5")


# ---------------------------------------------------------------------------
# 히스토리 저장/불러오기 (localStorage 대신 로컬 JSON 파일 사용 -> 앱 재시작에도 유지)
# ---------------------------------------------------------------------------
def load_entries():
    try:
        raw = ENTRIES_FILE.read_text(encoding="utf-8")
        parsed = json.loads(raw)
        if not isinstance(parsed, list):
            return []
        return parsed
    except FileNotFoundError:
        return []
    except (json.JSONDecodeError, OSError):
        return []


def save_entries(entries):
    try:
        ENTRIES_FILE.write_text(
            json.dumps(entries, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return True
    except OSError:
        return False


def format_date(iso_string):
    try:
        dt = datetime.fromisoformat(iso_string)
    except (ValueError, TypeError):
        return iso_string
    period = "오전" if dt.hour < 12 else "오후"
    hour12 = dt.hour % 12 or 12
    return f"{dt.year}. {dt.month:02d}. {dt.day:02d}. {period} {hour12:02d}:{dt.minute:02d}"


# ---------------------------------------------------------------------------
# OpenAI 호출
# ---------------------------------------------------------------------------
@st.cache_resource
def get_client():
    return OpenAI(api_key=OPENAI_API_KEY)


def build_system_prompt():
    return "\n".join(
        [
            "당신은 사용자의 하루 기록에서 감정을 분석하고 공감하며 위로하는 다정한 상담자입니다.",
            "다음 규칙을 반드시 지키세요:",
            "1. 사용자가 남긴 한 줄 일기를 읽고, 아래 감정 카테고리 중 가장 어울리는 것을 정확히 하나만 고르세요: "
            + ", ".join(EMOTION_LIST)
            + ".",
            "2. 사용자를 평가하거나 훈계하지 마세요.",
            "3. 해결책을 강요하지 말고, 공감과 위로를 우선하세요.",
            "4. 존댓말을 사용한 따뜻하고 다정한 한국어로 답하세요.",
            "5. 위로 메시지는 2~4문장 내외로 과도하게 길지 않게 작성하세요.",
            '6. 반드시 다른 설명 없이 순수한 JSON 객체 하나만 응답하세요. 형식은 정확히 다음과 같습니다: {"emotion": "감정 라벨", "message": "공감과 위로의 메시지"}',
            "7. emotion 값은 반드시 위에 제시된 감정 카테고리 중 하나여야 합니다.",
        ]
    )


def parse_ai_response(content):
    if not content or not isinstance(content, str):
        raise ValueError("malformed_response")

    try:
        parsed = json.loads(content)
    except json.JSONDecodeError:
        match = re.search(r"\{[\s\S]*\}", content)
        if not match:
            raise ValueError("json_parse_failed")
        try:
            parsed = json.loads(match.group(0))
        except json.JSONDecodeError:
            raise ValueError("json_parse_failed")

    if not isinstance(parsed, dict):
        raise ValueError("invalid_shape")

    emotion = parsed.get("emotion")
    message = parsed.get("message")
    if (
        not isinstance(emotion, str)
        or not isinstance(message, str)
        or not emotion.strip()
        or not message.strip()
    ):
        raise ValueError("invalid_shape")

    return emotion.strip(), message.strip()


def call_ai(text):
    """OpenAI를 호출해 (emotion, message) 튜플을 반환하거나, 사용자에게 보여줄 에러 메시지를 raise한다."""
    client = get_client()
    try:
        response = client.chat.completions.create(
            model=OPENAI_MODEL,
            messages=[
                {"role": "system", "content": build_system_prompt()},
                {"role": "user", "content": text},
            ],
            max_completion_tokens=400,
            response_format={"type": "json_object"},
            timeout=REQUEST_TIMEOUT_SECONDS,
        )
    except (AuthenticationError, PermissionDeniedError):
        raise RuntimeError("AI 응답을 받아올 수 없어요. 설정을 확인해주세요.")
    except RateLimitError:
        raise RuntimeError("지금 요청이 많아 잠시 후 다시 시도해주세요.")
    except APITimeoutError:
        raise RuntimeError("응답이 지연되고 있어요. 다시 시도해주세요.")
    except APIConnectionError:
        raise RuntimeError("인터넷 연결을 확인하고 다시 시도해주세요.")
    except APIStatusError:
        raise RuntimeError("문제가 발생했어요. 잠시 후 다시 시도해주세요.")

    try:
        content = response.choices[0].message.content
        return parse_ai_response(content)
    except (ValueError, IndexError, AttributeError):
        raise RuntimeError("문제가 발생했어요. 잠시 후 다시 시도해주세요.")


# ---------------------------------------------------------------------------
# 페이지 설정 및 스타일
# ---------------------------------------------------------------------------
st.set_page_config(page_title="AI공감 다이어리", page_icon="📔", layout="centered")

st.markdown(
    """
    <style>
      :root {
        --color-bg-start: #f7ecda;
        --color-bg-end: #f2e2c8;
        --color-card: #fffaf1;
        --color-card-alt: #fdf5e8;
        --color-primary: #cf7c4c;
        --color-primary-dark: #b0602f;
        --color-text: #4a3627;
        --color-text-soft: #7a6552;
        --color-border: #e9d7bb;
      }
      .stApp {
        background: linear-gradient(160deg, var(--color-bg-start), var(--color-bg-end));
      }
      h1, h2, h3 {
        font-family: Georgia, 'Nanum Myeongjo', 'Noto Serif KR', serif !important;
        color: var(--color-primary-dark) !important;
      }
      .app-subtitle {
        text-align: center;
        color: var(--color-text-soft);
        margin-top: -8px;
        margin-bottom: 24px;
      }
      div[data-testid="stForm"] {
        background: var(--color-card);
        border: 1px solid var(--color-border);
        border-radius: 20px;
        padding: 28px;
        box-shadow: 0 10px 30px rgba(120, 72, 32, 0.14);
      }
      .stTextInput input {
        background: var(--color-card-alt) !important;
        border-radius: 14px !important;
        border: 1.5px solid var(--color-border) !important;
        color: var(--color-text) !important;
      }
      div[data-testid="stFormSubmitButton"] button {
        background: var(--color-primary) !important;
        color: #fffaf1 !important;
        border: none !important;
        border-radius: 14px !important;
        font-weight: 600 !important;
        padding: 10px 26px !important;
      }
      div[data-testid="stFormSubmitButton"] button:hover {
        background: var(--color-primary-dark) !important;
      }
      .result-card, .history-item {
        background: var(--color-card-alt);
        border: 1px solid var(--color-border);
        border-radius: 14px;
        padding: 18px 20px;
        margin-top: 16px;
      }
      .result-emotion, .history-emotion {
        display: inline-flex;
        align-items: center;
        gap: 8px;
        font-family: Georgia, 'Nanum Myeongjo', serif;
        font-weight: 700;
        color: var(--color-primary-dark);
        background: #fdf0e2;
        padding: 4px 14px;
        border-radius: 999px;
        margin-bottom: 10px;
        font-size: 0.95rem;
      }
      .history-date {
        color: var(--color-text-soft);
        font-size: 0.8rem;
      }
      .history-text {
        font-weight: 600;
        margin: 8px 0 4px;
      }
      .history-response {
        color: var(--color-text-soft);
        margin: 0;
      }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown("<h1 style='text-align:center;'>AI공감 다이어리</h1>", unsafe_allow_html=True)
st.markdown(
    "<p class='app-subtitle'>오늘 하루, 한 줄로 남기면 마음을 알아봐 드릴게요.</p>",
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# 설정 오류(키 누락) 방어
# ---------------------------------------------------------------------------
if not OPENAI_API_KEY:
    st.error(
        "환경설정을 확인해주세요. 프로젝트 폴더의 'env' 파일에 OPENAI_API_KEY가 설정되어 있어야 해요."
    )
    st.stop()

# ---------------------------------------------------------------------------
# 세션 상태 초기화
# ---------------------------------------------------------------------------
if "entries" not in st.session_state:
    st.session_state.entries = load_entries()
if "clear_diary_text" not in st.session_state:
    st.session_state.clear_diary_text = False
if "result" not in st.session_state:
    st.session_state.result = None
if "field_error" not in st.session_state:
    st.session_state.field_error = ""
if "app_error" not in st.session_state:
    st.session_state.app_error = ""
if "notice" not in st.session_state:
    st.session_state.notice = ""
if "pending_delete_id" not in st.session_state:
    st.session_state.pending_delete_id = None

if st.session_state.clear_diary_text:
    st.session_state.diary_text = ""
    st.session_state.clear_diary_text = False

# ---------------------------------------------------------------------------
# 입력 폼
# ---------------------------------------------------------------------------
with st.form("diary_form"):
    st.markdown("**오늘 있었던 일을 한 줄로 적어보세요**")
    text = st.text_input(
        "오늘 있었던 일을 한 줄로 적어보세요",
        key="diary_text",
        max_chars=MAX_LEN,
        placeholder="예: 오늘 발표를 망쳐서 너무 속상했다",
        label_visibility="collapsed",
    )
    st.caption(f"{len(text)}/{MAX_LEN}")
    if st.session_state.field_error:
        st.markdown(
            f"<p style='color:#7a2e1f; font-size:0.9rem;'>{st.session_state.field_error}</p>",
            unsafe_allow_html=True,
        )
    submitted = st.form_submit_button("마음 전하기")

if submitted:
    st.session_state.field_error = ""
    st.session_state.app_error = ""
    st.session_state.notice = ""
    st.session_state.result = None

    stripped = text.strip()
    if not stripped:
        st.session_state.field_error = "오늘 있었던 일을 한 줄로 적어주세요"
    else:
        with st.spinner("AI가 마음을 헤아리는 중..."):
            try:
                emotion, message = call_ai(stripped)
            except RuntimeError as e:
                st.session_state.app_error = str(e)
            else:
                entry = {
                    "id": uuid.uuid4().hex,
                    "date": datetime.now().isoformat(),
                    "text": stripped,
                    "emotion": emotion,
                    "aiResponse": message,
                }
                st.session_state.entries.insert(0, entry)
                saved = save_entries(st.session_state.entries)
                if not saved:
                    st.session_state.notice = (
                        "이번 기록은 임시로만 표시되고 저장되지 않을 수 있어요."
                    )
                st.session_state.result = entry
                st.session_state.clear_diary_text = True
    st.rerun()

# ---------------------------------------------------------------------------
# 상태 영역: 에러 / 결과 카드 / 안내
# ---------------------------------------------------------------------------
if st.session_state.app_error:
    st.error(st.session_state.app_error)

if st.session_state.result:
    entry = st.session_state.result
    emoji = EMOTION_EMOJI.get(entry["emotion"], DEFAULT_EMOJI)
    st.markdown(
        f"""
        <div class="result-card">
          <div class="result-emotion">{emoji} {entry['emotion']}</div>
          <p>{entry['aiResponse']}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

if st.session_state.notice:
    st.info(st.session_state.notice)

# ---------------------------------------------------------------------------
# 히스토리
# ---------------------------------------------------------------------------
st.markdown("## 지난 기록")

if not st.session_state.entries:
    st.markdown(
        "<p style='text-align:center; color:#7a6552;'>아직 기록이 없어요. 오늘의 한 줄을 남겨보세요.</p>",
        unsafe_allow_html=True,
    )
else:
    for entry in list(st.session_state.entries):
        entry_id = entry["id"]
        emoji = EMOTION_EMOJI.get(entry.get("emotion"), DEFAULT_EMOJI)
        st.markdown(
            f"""
            <div class="history-item">
              <div style="display:flex; justify-content:space-between; align-items:flex-start; gap:10px; flex-wrap:wrap;">
                <span class="history-emotion">{emoji} {entry.get('emotion') or '알 수 없음'}</span>
                <span class="history-date">{format_date(entry.get('date'))}</span>
              </div>
              <p class="history-text">{entry.get('text', '')}</p>
              <p class="history-response">{entry.get('aiResponse', '')}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if st.session_state.pending_delete_id == entry_id:
            st.warning("이 기록을 삭제할까요? 삭제하면 되돌릴 수 없어요.")
            col1, col2 = st.columns(2)
            with col1:
                if st.button("삭제 확인", key=f"confirm_{entry_id}"):
                    st.session_state.entries = [
                        e for e in st.session_state.entries if e["id"] != entry_id
                    ]
                    save_entries(st.session_state.entries)
                    st.session_state.pending_delete_id = None
                    if st.session_state.result and st.session_state.result.get("id") == entry_id:
                        st.session_state.result = None
                    st.rerun()
            with col2:
                if st.button("취소", key=f"cancel_{entry_id}"):
                    st.session_state.pending_delete_id = None
                    st.rerun()
        else:
            if st.button("삭제", key=f"delete_{entry_id}"):
                st.session_state.pending_delete_id = entry_id
                st.rerun()
