"""파생 계층 생성: 온전한 문장 복원(sentence) + 7개 축 개체 추출(entity_tag) + 축별 전용 임베딩(facet_vec)."""
import json
import re
import time

import numpy as np

from common import FACET_META, log_run
import index

# 구어·오타·의역 → 표준어 기본 별칭 사전(방송 아카이브 실측 변형 포함)
SEED_ALIASES = [
    # ASR 오타·음성 변형 보정
    ("젠술항", "젠슨 황", "person"),
    ("도고 노인", "노인", "age_group"),
    ("도권 노인", "노인", "age_group"),
    ("독거노인", "노인", "age_group"),
    ("정신급의료", "정신응급의료", "object"),
    ("공청에", "공청회", "event"),
    ("예산한", "예산안", "object"),
    ("태원", "퇴원", "event"),
    ("전문이", "의사", "occupation"),
    # 의역·구어 → 방송 표준어
    ("어르신", "노인", "age_group"),
    ("고령자", "노인", "age_group"),
    ("고령층", "노인", "age_group"),
    ("할머니", "노인", "age_group"),
    ("할아버지", "노인", "age_group"),
    ("실버", "노인", "age_group"),
    ("아이", "아동", "age_group"),
    ("어린이", "아동", "age_group"),
    ("의료진", "의사", "occupation"),
    ("전문의", "의사", "occupation"),
    ("주식 시장", "코스피", "object"),
    ("주식시장", "코스피", "object"),
    ("증시", "코스피", "object"),
    ("주가", "코스피", "object"),
    ("크게 떨어졌다", "폭락", "event"),
    ("떨어졌다", "폭락", "event"),
    ("급락", "폭락", "event"),
    ("미친 사람", "정신질환", "age_group"),
    ("정신병", "정신질환", "age_group"),
    ("물난리", "폭우", "event"),
    ("불이 난", "화재", "event"),
    ("불났다", "화재", "event"),
    ("표", "도표", "object"),
    ("차트", "도표", "object"),
    ("그래프", "도표", "object"),
    ("추경", "예산안", "object"),
    ("예결위", "국회", "location"),
]

# 7개 축 정규식 사전: {facet: [(canonical, pattern), ...]}
FACET_PATTERNS = {
    "age_group": [
        ("노인", r"독거\s*노인|도고\s*노인|도권\s*노인|고령자|고령층|초고령|어르신|노인|노년층?|실버|경로당|치매\s*환자|노후"),
        ("아동", r"아동\s*학대|어린이|영유아|신생아|미취학|초등학생|아동"),
        ("청소년", r"청소년|중학생|고등학생|미성년자?"),
        ("청년", r"청년층?|대학생|2030|사회초년생|신혼부부"),
        ("중장년", r"중장년|중년층?|장년층?"),
        ("장애인", r"발달\s*장애|장애\s*아동|장애인"),
        ("취약계층", r"취약\s*계층|저소득층?|기초\s*생활|차상위|서민"),
        ("정신질환", r"정신\s*질환자?|정신\s*응급|정신\s*건강"),
        ("피해자", r"피해자|환자"),
    ],
    "occupation": [
        ("대통령", r"대통령님?"),
        ("총리", r"국무\s*총리|부총리|총리"),
        ("장관", r"장관님?"),
        ("차관", r"차관님?"),
        ("국회의원", r"국회\s*의원|의원님?|위원님?"),
        ("위원장", r"위원장님?"),
        ("진술인", r"진술인"),
        ("교수", r"교수님?|박사님?|연구원|전문가"),
        ("의사", r"전문의|전문이|의료진|주치의|의사"),
        ("간호사", r"간호사"),
        ("기자", r"기자|앵커|특파원"),
        ("경찰", r"경찰관?|수사관"),
        ("소방관", r"소방관|소방\s*대원|구급\s*대원"),
        ("법조인", r"판사|검사|변호사"),
        ("CEO", r"\bCEO\b|대표\s*이사|회장님?|사장님?|경영진"),
        ("공무원", r"공무원|당국자"),
        ("근로자", r"근로자|노동자|직장인"),
        ("소상공인", r"소상공인|자영업자?"),
        ("농어민", r"농민|어민|축산인"),
        ("교사", r"교사|선생님|교원"),
    ],
    "object": [
        ("병상", r"응급\s*병상|공공\s*병상|치료\s*병상|병상|입원실|응급실"),
        ("병원", r"의료\s*센터|복지\s*센터|보호\s*센터|의료\s*기관|보건소|병원"),
        ("주택", r"임대\s*주택|공적\s*주택|아파트|주택|건물|부동산"),
        ("도표", r"도표|그래프|차트|슬라이드|자료\s*화면"),
        ("예산안", r"예산안|예산한|추경안?|기금\s*운용\s*계획안?"),
        ("법안", r"법률안|개정안|법안|국회법|조례"),
        ("보고서", r"보고서|서류|문서|계획서|지침"),
        ("반도체", r"반도체|인공지능|\bAI\b|\bGPU\b|칩"),
        ("로켓", r"운반\s*로켓|발사체|로켓|위성|우주선"),
        ("차량", r"자동차|차량|버스|기차|열차|철도|선박|항공기"),
        ("코스피", r"코스피|코스닥|주식\s*시장|주식|증시|주가|지수|환율|채권"),
        ("우산", r"우산"),
        ("마스크", r"마스크"),
        ("전자장치", r"전자\s*발찌|전자\s*장치|드론|미사일"),
    ],
    "period": [
        ("내년", r"내년|이듬해"),
        ("올해", r"올해|금년"),
        ("작년", r"작년|지난해"),
        ("어제", r"어제|전날"),
        ("오늘", r"오늘|금일"),
        ("최근", r"최근|요즘"),
        ("지난주", r"지난주|저번주"),
        ("지난달", r"지난달|저번달"),
        ("상반기", r"상반기"),
        ("하반기", r"하반기"),
        ("연말", r"연말|연초"),
        ("출근길", r"출근길|퇴근길|아침|새벽|개장"),
        ("야간", r"야간|심야"),
        ("계절", r"겨울|여름|장마철|봄철|가을철"),
    ],
    "event": [
        ("국무회의", r"국무\s*회의"),
        ("공청회", r"공청회|공청에"),
        ("본회의", r"본회의|전체\s*회의|상임위"),
        ("청문회", r"청문회"),
        ("기자회견", r"기자\s*회견"),
        ("브리핑", r"브리핑"),
        ("폭락", r"폭락|급락|대폭락|내려앉|하락세|하락"),
        ("폭등", r"폭등|급등|상승세|상승"),
        ("화재", r"화재|산불|불길"),
        ("방화", r"방화"),
        ("폭우", r"폭우|침수|홍수|호우|물난리"),
        ("태풍", r"태풍|지진"),
        ("재난", r"재난|참사|대형\s*사고"),
        ("가정폭력", r"가정\s*폭력|관계성\s*범죄|아동\s*학대|폭력|범죄"),
        ("복귀", r"복귀"),
        ("사퇴", r"사퇴|사임"),
        ("개입", r"개입"),
        ("순방", r"순방|정상\s*회담"),
        ("선거", r"선거|투표|표결"),
        ("발사", r"발사"),
        ("파업", r"파업|시위|집회"),
        ("확충", r"확충|증설|신설|도입|고도화"),
        ("퇴원", r"퇴원|태원|입원|치료"),
    ],
    "location": [
        ("국회", r"예산결산특별위원회|예결위|국회|위원회"),
        ("정부", r"정부|행정부|청와대|용산"),
        ("보건복지부", r"보건\s*복지부|복지부"),
        ("성평등부", r"성평등부|여성\s*가족부|여가부"),
        ("기재부", r"기획\s*재정부|기재부"),
        ("공정위", r"공정\s*거래\s*위원회|공정위"),
        ("산림청", r"산림청"),
        ("서울", r"서울|수도권|역삼동|강남"),
        ("전국", r"전국|지역\s*사회|관할\s*구역|지방"),
        ("미국", r"미국|워싱턴|백악관"),
        ("중국", r"중국|베이징"),
        ("일본", r"일본|도쿄"),
        ("북한", r"북한|평양"),
        ("엔비디아", r"엔비디아|삼성\s*전자|하이닉스"),
    ],
}

# 인물 직접 패턴(공적 인물 + 오인식 변형)
KNOWN_PERSONS = [
    ("젠슨 황", r"젠슨\s*황|젠술항"),
    ("이재명", r"이재명"),
    ("트럼프", r"도널드\s*트럼프|트럼프"),
    ("김정은", r"김정은"),
    ("머스크", r"일론\s*머스크|머스크"),
]

# 직책 앞 2~4자 한글 이름 패턴에서 제외할 일반명사
PERSON_STOP = {
    "우리", "오늘", "어제", "내일", "최근", "이번", "다음", "지난", "모든", "다른", "해당", "관계",
    "담당", "현직", "전직", "신임", "각국", "정부", "국회", "재정", "예산", "경제", "복지", "안전",
    "보건", "국방", "외교", "교육", "환경", "고용", "노동", "산업", "금융", "공정", "지방", "지역",
    "민간", "공공", "야당", "여당", "국민", "사회", "의료", "정신", "병원", "센터", "아동", "노인",
    "청년", "여성", "가족", "경찰", "소방", "검찰", "법원", "언론", "방송", "뉴스", "투자", "주식",
    "증시", "시장", "기업", "회사", "한국", "미국", "중국", "일본", "북한", "서울", "전국", "국가",
    "행안", "기재", "법무", "국토", "과기", "문체", "농림", "해수", "중기", "위원", "전체", "특별",
    "예결", "국무", "부처", "기관", "단체", "협회", "학교", "대학", "연구", "치료", "응급", "집중",
    "보호", "지원", "관리", "대응", "현장", "관련", "담당", "소속", "참석", "발표", "보도", "진행",
    "질의", "답변", "토론", "심사", "개정", "도입", "확충", "강화", "추진", "계획", "정책", "사업",
    "문제", "상황", "부분", "내용", "의견", "입장", "제안", "요청", "설명", "확인", "검토", "결정",
    "지금", "여기", "거기", "저기", "누구", "무엇", "어디", "언제", "어떻", "정말", "매우", "아주",
    "가장", "더욱", "또한", "그리고", "하지만", "그러나", "때문에", "위해서", "대해서", "통해서",
    "다섯", "네명", "세명", "두명", "한명", "여러", "많은", "일부", "대부분", "모두", "각각",
    "대한민국", "여야", "원내", "최고", "비상", "임시", "정기", "공청", "본회", "상임", "소위",
    "관계자", "담당자", "전문가", "관계부", "성평등", "보건복", "여가부", "기재부", "외교부",
    "법무부", "국방부", "교육부", "환경부", "산업부", "국토부", "복지부", "행안부", "통일부",
    "애들이", "사람이", "분들이", "우리가", "저희가", "오늘의", "내일의", "어제의",
    "여러분", "그동안", "앞으로", "현재의", "기존의", "새로운", "주요한", "핵심적",
    "이제", "전까지", "전대", "하고", "어개고", "가운데", "가족부", "행관부",
}

# 한국 주요 성씨(직책 결합 인명 오탐 방지용)
KOREAN_SURNAMES = set(
    "김이박최정강조윤장임한오서신권황안송류전홍고문양손배백허유남심노하곽성차주우구라민진지엄채원천방공현함변염여추도소석선설마길연위표명기반왕금옥육인맹제모탁국어은편용"
)
PERSON_BAD_SUFFIX = ("부", "처", "청", "원", "당", "자", "된", "한", "적", "의", "은", "는", "이", "가", "을", "를", "도", "만", "과", "와", "에", "서", "로", "들")

TITLE_PERSON_RE = re.compile(
    r"(?<![가-힣])([가-힣]{2,3})\s+(대통령|국무총리|총리|장관|차관|국회의원|의원|위원장|진술인|교수|박사|기자|앵커|대표|회장|사장|청장|원장)(?:의|가|이|은|는|을|를|도|와|과|님|들|께|께서|에게|에)?(?![가-힣])"
)
YEAR_RE = re.compile(r"(?<!\d)(20[0-9]{2}년)(?!\d)")
MONTH_DAY_RE = re.compile(r"(?<!\d)([1-9]|1[0-2])월(?:\s*([1-9]|[12][0-9]|3[01])일)?")
QUARTER_RE = re.compile(r"(?<!\d)([1-4]분기)")


def seed_aliases(con):
    for term, canonical, facet in SEED_ALIASES:
        con.execute(
            "INSERT OR IGNORE INTO alias(term, canonical, facet, source) VALUES(?,?,?,?)",
            (term, canonical, facet, "seed"),
        )
    con.commit()


def _clean_piece(raw_text):
    t = re.sub(r"^\s*>>+\s*", "", raw_text)
    t = re.sub(r"\s*>>+\s*", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    # 마침표·물음표·느낌표 뒤 띄어쓰기 누락 보정(소수점/날짜 26.10.30. 제외)
    t = re.sub(r"([.?!])([가-힣A-Za-z])", r"\1 \2", t)
    return t


def _finalize_sentence(text):
    t = re.sub(r"^\s*[,;:\-·•]+\s*", "", text).strip()
    t = re.sub(r"\s+", " ", t)
    return t


def reconstruct_sentences(con, video_id=None, gap=3.5, log=None):
    """원본 segment(불변)에서 온전한 문장(sentence)과 seg_sent_map을 결정론적으로 생성."""
    t0 = time.time()
    if video_id:
        vids = [video_id]
    else:
        vids = [r[0] for r in con.execute("SELECT video_id FROM media ORDER BY video_id")]

    kw = index.kiwi()
    total_sents = 0

    for vid in vids:
        con.execute("DELETE FROM seg_sent_map WHERE sent_id IN (SELECT sent_id FROM sentence WHERE video_id=?)", (vid,))
        con.execute("DELETE FROM sentence WHERE video_id=?", (vid,))

        tracks = [r[0] for r in con.execute("SELECT DISTINCT track FROM segment WHERE video_id=?", (vid,))]
        for track in tracks:
            segs = con.execute(
                "SELECT seg_id, start, end, text FROM segment WHERE video_id=? AND track=? ORDER BY start, seg_id",
                (vid, track),
            ).fetchall()
            if not segs:
                continue

            if track == "ocr":
                for s in segs:
                    txt = _finalize_sentence(_clean_piece(s["text"]))
                    if not txt:
                        continue
                    cur = con.execute(
                        "INSERT INTO sentence(video_id,track,start,end,text,seg_ids_json,source_rule) VALUES(?,?,?,?,?,?,?)",
                        (vid, track, s["start"], s["end"], txt, json.dumps([s["seg_id"]]), "ocr_direct"),
                    )
                    con.execute("INSERT OR IGNORE INTO seg_sent_map(seg_id,sent_id) VALUES(?,?)", (s["seg_id"], cur.lastrowid))
                    total_sents += 1
                continue

            # sub / asr: 발화 끊김(gap 초과) 또는 화자 전환(>>) 기준으로 연속 덩어리(run) 분할
            runs = []
            cur_run = []
            for s in segs:
                raw = s["text"] or ""
                has_speaker = raw.lstrip().startswith(">>")
                if cur_run and (has_speaker or (s["start"] - cur_run[-1]["end"] > gap)):
                    runs.append(cur_run)
                    cur_run = []
                cur_run.append(s)
            if cur_run:
                runs.append(cur_run)

            for run in runs:
                parts = []
                spans = []  # (char_start, char_end, seg_id, seg_start, seg_end)
                pos = 0
                for s in run:
                    cleaned = _clean_piece(s["text"])
                    if not cleaned:
                        continue
                    if parts:
                        parts.append(" ")
                        pos += 1
                    c0 = pos
                    parts.append(cleaned)
                    pos += len(cleaned)
                    spans.append((c0, pos, s["seg_id"], float(s["start"]), float(s["end"])))
                joined = "".join(parts).strip()
                if not joined:
                    continue

                # Kiwi 문장 분리기: 구어체·마침표 누락 문장도 한국어 종결어미 기반으로 온전하게 분리
                try:
                    ksents = kw.split_into_sents(joined)
                except Exception:
                    ksents = None

                raw_sents = []
                if ksents:
                    for ks in ksents:
                        raw_sents.append((ks.start, ks.end, ks.text))
                else:
                    raw_sents.append((0, len(joined), joined))

                for c_start, c_end, stext in raw_sents:
                    stext = _finalize_sentence(stext)
                    if len(stext) < 2:
                        continue
                    # 겹치는 원본 세그먼트 찾기 + 세그먼트 내부 분할 시 비율 보간으로 정밀 타임코드 계산
                    matched_spans = [sp for sp in spans if sp[1] > c_start and sp[0] < c_end]
                    if not matched_spans:
                        continue
                    first = matched_spans[0]
                    last = matched_spans[-1]
                    f_len = max(1, first[1] - first[0])
                    l_len = max(1, last[1] - last[0])
                    f_ratio = max(0.0, min(0.95, (c_start - first[0]) / f_len))
                    l_ratio = max(0.05, min(1.0, (c_end - last[0]) / l_len))
                    s_time = first[3] + (first[4] - first[3]) * f_ratio
                    e_time = last[3] + (last[4] - last[3]) * l_ratio
                    if e_time <= s_time:
                        s_time = first[3]
                        e_time = max(last[4], s_time + 0.1)

                    seg_ids = [sp[2] for sp in matched_spans]
                    cur = con.execute(
                        "INSERT INTO sentence(video_id,track,start,end,text,seg_ids_json,source_rule) VALUES(?,?,?,?,?,?,?)",
                        (vid, track, round(s_time, 3), round(e_time, 3), stext, json.dumps(seg_ids), "kiwi_stitch_v1"),
                    )
                    sent_id = cur.lastrowid
                    con.executemany(
                        "INSERT OR IGNORE INTO seg_sent_map(seg_id,sent_id) VALUES(?,?)",
                        [(sid, sent_id) for sid in seg_ids],
                    )
                    total_sents += 1

    con.commit()
    dt = time.time() - t0
    log_run(con, video_id or "*", "reconstruct_sentences", dt, items=total_sents, model="kiwi_stitch_v1")
    if log:
        log(f"온전한 문장 복원 완료: {total_sents}문장 ({dt:.1f}초)")
    return total_sents


def extract_facets_from_text(text):
    """단일 문장에서 7개 축 개체 (facet, surface, canonical, conf) 목록을 결정론적으로 추출."""
    found = []
    seen = set()

    def _add(facet, surface, canonical, conf=0.95):
        key = (facet, canonical)
        if key not in seen:
            seen.add(key)
            found.append((facet, surface.strip(), canonical.strip(), conf))

    # 1. 고정 사전 6개 축
    for facet, rules in FACET_PATTERNS.items():
        for canonical, pat in rules:
            m = re.search(pat, text, re.I)
            if m:
                _add(facet, m.group(0), canonical, 0.95)

    # 2. 시기 정밀 숫자 패턴(연도/월일/분기)
    for m in YEAR_RE.finditer(text):
        _add("period", m.group(1), m.group(1), 0.98)
    for m in MONTH_DAY_RE.finditer(text):
        surf = m.group(0).strip()
        canon = f"{m.group(1)}월" + (f" {m.group(2)}일" if m.group(2) else "")
        _add("period", surf, canon, 0.95)
    for m in QUARTER_RE.finditer(text):
        _add("period", m.group(1), m.group(1), 0.98)

    # 3. 인물(알려진 공인 + 직책 결합 이름)
    for canonical, pat in KNOWN_PERSONS:
        m = re.search(pat, text, re.I)
        if m:
            _add("person", m.group(0), canonical, 0.98)

    for m in TITLE_PERSON_RE.finditer(text):
        name, title = m.group(1), m.group(2)
        if (
            name in PERSON_STOP
            or name[0] not in KOREAN_SURNAMES
            or name.endswith(PERSON_BAD_SUFFIX)
        ):
            continue
        _add("person", f"{name} {title}", name, 0.88)

    return found


def extract_entities(con, video_id=None, log=None):
    """복원된 온전한 문장(sentence)에서 7개 축 개체를 추출해 entity_tag에 저장."""
    t0 = time.time()
    seed_aliases(con)
    if video_id:
        con.execute("DELETE FROM entity_tag WHERE video_id=?", (video_id,))
        sents = con.execute(
            "SELECT sent_id, video_id, start, end, text, seg_ids_json FROM sentence WHERE video_id=? ORDER BY start",
            (video_id,),
        ).fetchall()
    else:
        con.execute("DELETE FROM entity_tag")
        sents = con.execute(
            "SELECT sent_id, video_id, start, end, text, seg_ids_json FROM sentence ORDER BY video_id, start"
        ).fetchall()

    batch = []
    for s in sents:
        seg_ids = json.loads(s["seg_ids_json"])
        if not seg_ids:
            continue
        primary_seg = seg_ids[0]
        tags = extract_facets_from_text(s["text"])
        for facet, surface, canonical, conf in tags:
            batch.append((
                primary_seg, s["sent_id"], s["video_id"],
                float(s["start"]), float(s["end"]),
                facet, surface, canonical, conf, "rule_facet_v1",
            ))

    con.executemany(
        "INSERT INTO entity_tag(seg_id,sent_id,video_id,start,end,facet,surface,canonical,conf,source) "
        "VALUES(?,?,?,?,?,?,?,?,?,?)",
        batch,
    )
    con.commit()
    dt = time.time() - t0
    log_run(con, video_id or "*", "extract_entities", dt, items=len(batch), model="rule_facet_v1")
    if log:
        log(f"7개 축 개체 추출 완료: {len(batch)}건 ({dt:.1f}초)")
    return len(batch)


def embed_facets(con, log=None):
    """각 축(facet)별 고유 canonical 항목에 전용 임베딩을 계산해 facet_vec에 저장."""
    t0 = time.time()
    rows = con.execute(
        "SELECT facet, canonical, GROUP_CONCAT(DISTINCT surface) AS surfaces "
        "FROM entity_tag GROUP BY facet, canonical ORDER BY facet, canonical"
    ).fetchall()
    if not rows:
        return 0

    # 별칭 사전에 등록된 동의어도 축별 임베딩 프롬프트에 합쳐 축 내부 의역 검색 정확도를 높인다
    alias_map = {}
    for a in con.execute("SELECT term, canonical, facet FROM alias"):
        alias_map.setdefault((a["facet"] or "", a["canonical"]), set()).add(a["term"])

    existing = {
        (r["facet"], r["canonical"])
        for r in con.execute("SELECT facet, canonical FROM facet_vec WHERE model=?", (index.EMB_MODEL,))
    }

    todo = []
    for r in rows:
        facet, canon = r["facet"], r["canonical"]
        if (facet, canon) in existing:
            continue
        surfs = [x for x in (r["surfaces"] or "").split(",") if x and x != canon][:6]
        als = sorted(alias_map.get((facet, canon), set()) - {canon})[:6]
        extras = list(dict.fromkeys(surfs + als))
        label = FACET_META[facet]["label"]
        prompt = f"passage: [{label}] {canon}" + (f" ({', '.join(extras)})" if extras else "")
        todo.append((facet, canon, prompt))

    if not todo:
        return 0

    model = index.embedder()
    vecs = model.encode([p for _, _, p in todo], normalize_embeddings=True, convert_to_numpy=True).astype(np.float32)
    con.executemany(
        "INSERT OR REPLACE INTO facet_vec(facet, canonical, model, prompt_text, vec) VALUES(?,?,?,?,?)",
        [(f, c, index.EMB_MODEL, p, v.tobytes()) for (f, c, p), v in zip(todo, vecs)],
    )
    con.commit()
    dt = time.time() - t0
    log_run(con, "*", "embed_facets", dt, items=len(todo), model=index.EMB_MODEL)
    if log:
        log(f"7개 축 전용 임베딩 완료: {len(todo)}개 고유 개체 ({dt:.2f}초)")
    return len(todo)


def rebuild_derived(con, video_id=None, log=None):
    """온전한 문장 복원 → 7개 축 개체 추출 → 축별 전용 임베딩을 한 번에 실행."""
    seed_aliases(con)
    n_sent = reconstruct_sentences(con, video_id=video_id, log=log)
    n_ent = extract_entities(con, video_id=video_id, log=log)
    n_vec = embed_facets(con, log=log)
    return {"sentences": n_sent, "entities": n_ent, "facet_vecs": n_vec}
