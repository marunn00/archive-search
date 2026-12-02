"""아카이브 말로 찾기 — 얇은 호스트: 페이지 설정·DB 연결·사이드바(검색 범위)·화면 이동만 담당.
각 화면은 views/ 아래 독립 모듈, 공용 부품은 ui/ 에 있다.
"""
import streamlit as st

from ui.sidebar import render_sidebar
from ui.state import get_con, init_session

st.set_page_config(page_title="아카이브 말로 찾기", page_icon=":material/movie:", layout="wide")
init_session()
con = get_con()

pages = {
    "검색": [
        st.Page("views/unified.py", title="통합 검색", icon=":material/travel_explore:", default=True),
        st.Page("views/text_search.py", title="말·자막·화면 글자", icon=":material/subtitles:"),
        st.Page("views/image_search.py", title="이미지 검색", icon=":material/image_search:"),
        st.Page("views/sound_page.py", title="음원·소리 검색", icon=":material/graphic_eq:"),
    ],
    "작업·에이전트": [
        st.Page("views/agent_workspace.py", title="위임 에이전트·프로즌 환경", icon=":material/smart_toy:"),
        st.Page("views/work_history.py", title="작업 기록·기억", icon=":material/history:"),
    ],
    "탐색": [
        st.Page("views/browse.py", title="영상 둘러보기", icon=":material/view_module:"),
        st.Page("views/facets.py", title="7개 축 개체", icon=":material/category:"),
    ],
    "관리": [
        st.Page("views/library.py", title="자료 보관함", icon=":material/inventory_2:"),
        st.Page("views/ingest_page.py", title="영상 수집·색인", icon=":material/video_library:"),
        st.Page("views/storage.py", title="RAG·색인 저장소", icon=":material/database:"),
        st.Page("views/audit.py", title="검수·처리 영수증", icon=":material/fact_check:"),
    ],
}
nav = st.navigation(pages)
render_sidebar(con)
nav.run()
