"""frontend/app.py — ada studio (단일 플로우 UI).

1) 랜딩(스플래시) → Start
2) 업로드 → 5게이트(HITL) → 산출물 : 확정 디자인(다크 히어로·진행도 스텝퍼·카드)을
   임베드(components.html)하고, 임베드 안에서 브라우저가 ADA API(localhost:8000)에 직접
   fetch 로 연동. 게이트 추천(proposals)·분석 결과·현재 게이트는 GET /pipeline/gate/{job}
   (LangGraph state) 에서 받아 표시. 분석 중에는 로딩바·진행률·경과/예상시간 표시.
"""

from __future__ import annotations

import os
import time as _time
from html import escape as _html_escape

import streamlit as st
import streamlit.components.v1 as components

st.set_page_config(
    page_title="ada studio — AI 데이터 분석 에이전트",
    page_icon="🪄",
    layout="wide",
    initial_sidebar_state="collapsed",
)


st.markdown(
    """
    <style>
    @import url('https://cdn.jsdelivr.net/gh/orioncactus/pretendard@v1.3.9/dist/web/static/pretendard.min.css');
    html, body, [data-testid="stAppViewContainer"] {
        font-family: 'Pretendard', 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }
    #MainMenu, footer, [data-testid="stToolbar"], [data-testid="stDecoration"] { visibility: hidden; height: 0; }
    [data-testid="stHeader"] { background: transparent; }
    [data-testid="stAppViewContainer"] { background: #dbe7f6; }
    [data-testid="stSidebar"],
    [data-testid="collapsedControl"],
    [data-testid="stSidebarCollapsedControl"] { display: none !important; }
    .block-container { padding-top: 3rem; padding-bottom: 3rem; max-width: 1100px; margin: 0 auto; }
    .stButton > button[kind="primary"] {
        background: #1f3e5c !important; border: none !important; color: #fff !important;
        border-radius: 999px; padding: .6rem 2rem; box-shadow: 0 10px 24px rgba(31,62,92,.28);
    }
    .stButton > button[kind="primary"]:hover { background: #284e74 !important; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ===========================================================================
# 업로드 + 진행 플로우 — 확정 디자인 + API 연동 (게이트/추천/결과는 /gate=LangGraph state)
# ===========================================================================
# 프로세스 재시작마다 고유값 — React가 srcdoc 변화를 감지해 iframe 을 반드시 재생성하게 함
_FLOW_NONCE: str = _time.strftime("%Y%m%d%H%M%S")

_FLOW_HTML = """
<!doctype html><html lang="ko"><head><meta charset="utf-8">
<!-- ADA-NONCE:__NONCE__ -->
<style>
  @import url('https://cdn.jsdelivr.net/gh/orioncactus/pretendard@v1.3.9/dist/web/static/pretendard.min.css');
  :root{ --ink:#19395a; --deep:#1f3e5c; --muted:#52647d; --line:#d8e3f2; --line2:#cdddf0; }
  *{box-sizing:border-box;}
  html,body{margin:0;height:100%;}
  body{min-height:100%;background:linear-gradient(160deg,#2b4a6b 0%,#243f5c 58%,#1c3450 100%);
    font-family:'Pretendard','Inter',-apple-system,BlinkMacSystemFont,sans-serif;color:var(--ink);}
  /* 1~7단계 flow 화면 크기 = 기존 0.75 의 90% → 0.675.
     (첫 시작화면=랜딩 은 Streamlit 위젯이라 .shell 을 안 써서 그대로 유지됨.) */
  .shell{width:100%;max-width:1440px;margin:0 auto;padding:34px 40px 48px;min-height:100%;
    display:flex;flex-direction:column;justify-content:center;zoom:0.675;}
  .brand{display:flex;align-items:center;gap:18px;color:#bcd2ec;margin-bottom:26px;}
  .brand .globe{font-size:38px;}
  .brand .nm{font-size:21px;letter-spacing:.26em;font-weight:700;}
  .brand .status{margin-left:auto;font-size:21px;font-weight:600;border-radius:999px;padding:9px 24px;
    background:rgba(255,255,255,.10);border:1px solid rgba(255,255,255,.18);color:#dce7f5;}
  .brand .status.paused{background:rgba(245,196,120,.16);border-color:rgba(245,196,120,.5);color:#f3cf8a;}
  .brand .status.done{background:rgba(122,224,180,.16);border-color:rgba(122,224,180,.5);color:#9fe6c4;}
  .steps{position:relative;display:flex;justify-content:space-between;margin:8px 10px 0;}
  .steps .line{position:absolute;top:34px;left:34px;right:34px;height:4px;background:rgba(255,255,255,.16);}
  .steps .fill{position:absolute;top:34px;left:34px;height:4px;background:#9fe6c4;transition:width .3s;}
  .step{position:relative;z-index:2;flex:1;display:flex;flex-direction:column;align-items:center;gap:14px;}
  .step .dot{width:68px;height:68px;border-radius:50%;display:flex;align-items:center;justify-content:center;font-weight:800;font-size:28px;}
  .step .lab{text-align:center;line-height:1.2;}
  .step .nm{font-size:21px;color:#9fb6d4;white-space:nowrap;}
  .step .sub{font-size:16px;letter-spacing:.04em;color:#7e98ba;margin-top:5px;}
  .step.pending .dot{background:rgba(255,255,255,.08);color:#88a0bf;border:1px solid rgba(255,255,255,.20);}
  .step.done .dot{background:#9fe6c4;color:#0f4a36;}
  .step.active .dot{background:#fff;color:var(--deep);box-shadow:0 0 0 9px rgba(255,255,255,.16);}
  .step.active .nm{color:#fff;font-weight:700;}
  .step.reachable{cursor:pointer;}
  .prog-meta{display:flex;justify-content:flex-end;align-items:center;margin:20px 8px 0;color:#bcd2ec;font-size:22px;}
  .prog-meta b{color:#fff;}
  .card{background:#fff;border-radius:28px;margin:26px auto 0;width:1360px;max-width:100%;
    box-shadow:0 0 0 1px rgba(255,255,255,.10),0 36px 84px rgba(0,0,0,.42);padding:44px 52px 32px;display:flex;flex-direction:column;}
  .card h2{font-size:38px;font-weight:800;margin:0 0 6px;text-align:center;}
  .card .desc{font-size:23px;color:var(--muted);text-align:center;margin:0 0 28px;}
  .ahdr{text-align:center;}
  .ahdr .en{font-size:20px;color:#8aa0bd;font-style:italic;margin:3px 0 0;}
  .databar{display:flex;flex-wrap:wrap;gap:10px 22px;justify-content:center;align-items:center;background:#eef6ef;
    border:1px solid #cfe9d8;border-radius:14px;padding:13px 20px;margin:14px 0 4px;font-size:18px;color:#2a5e44;}
  .databar .t{font-weight:700;color:#1f7a52;}
  .databar b{color:#176a45;}
  .loadwrap{text-align:center;margin-top:24px;}
  .loadtxt{font-size:22px;color:#52647d;}
  /* 진행바를 로딩 박스(.loadwrap)와 같은 카드 전체 너비로 확장(760px 제한 해제).
     각 칸(.ms-seg)이 넓어져 라벨이 3줄→2줄로 떨어진다. */
  .progbox{margin:28px auto 0;max-width:none;text-align:center;}
  .lbar{height:20px;border-radius:10px;background:#e6edf6;overflow:hidden;max-width:760px;margin:22px auto 0;position:relative;}
  .lfill{height:100%;border-radius:10px;background:linear-gradient(90deg,#3f5d7e,#1f3e5c);transition:width .6s ease;}
  /* 진행/경과 메타 글씨 30px·진하게(700). */
  .lmeta{font-size:30px;font-weight:700;color:#7e98ba;margin-top:16px;}
  .lmeta b{color:#3f5168;}
  .lagent{font-size:19px;color:#1f7a52;margin-top:8px;}
  @keyframes adapop{0%{transform:scale(.06);opacity:0;}60%{opacity:1;}100%{transform:scale(1);opacity:1;}}
  .opts.popin{transform-origin:top center;animation:adapop .55s cubic-bezier(.2,.8,.25,1.25);}
  .lbar.indet{position:relative;}
  .lbar.indet .lfill{width:32% !important;position:absolute;top:0;left:-32%;animation:indet 1.3s ease-in-out infinite;}
  @keyframes indet{0%{left:-32%;}100%{left:100%;}}
  .diag{margin:18px auto 0;background:#fff7ec;border:1px solid #f0d9b5;color:#8a5a16;border-radius:14px;padding:16px 20px;font-size:17px;line-height:1.75;text-align:left;max-width:840px;}
  .diag code{background:#f1e7d4;border-radius:6px;padding:2px 7px;font-size:15px;}
  .diag b{color:#6a4310;}
  .dz{border:2px dashed var(--line2);background:#f7faff;border-radius:20px;padding:34px;display:flex;align-items:center;gap:26px;cursor:pointer;}
  .dz.has{border-color:#1f7a52;background:#eefbf4;}
  .dz .ic{width:56px;height:56px;color:#6f93c4;flex:none;}
  .dz .t{font-size:26px;font-weight:600;color:var(--ink);}
  .dz .s{font-size:19px;color:var(--muted);margin-top:5px;}
  .browse{border:1px solid var(--line2);background:#fff;color:var(--deep);border-radius:12px;padding:15px 28px;font-size:22px;font-weight:600;font-family:inherit;cursor:pointer;}
  .intent{width:100%;margin-top:20px;border:1px solid var(--line);border-radius:14px;padding:20px 22px;font-size:24px;background:#fff;color:var(--ink);font-family:inherit;resize:vertical;min-height:90px;}
  .intent::placeholder{color:#9aa9bd;}
  .opts{display:grid;grid-template-columns:repeat(3,1fr);gap:22px;margin-top:16px;}
  .opt{position:relative;border:2px solid #e3ecf7;border-radius:20px;background:#fff;padding:26px 26px;cursor:pointer;transition:.15s;display:flex;flex-direction:column;}
  .opt:hover{border-color:#b9cbe4;}
  .opt.sel{border-color:#1f3e5c;box-shadow:0 14px 34px rgba(31,62,92,.14);}
  .opt .onum{font-size:15px;letter-spacing:.13em;color:#9aa9bd;font-weight:700;}
  .opt .rec{display:inline-block;margin-left:9px;font-size:13px;font-weight:700;color:#1f7a52;background:#e6f7ef;border:1px solid #b7e6cf;border-radius:999px;padding:3px 11px;vertical-align:middle;}
  .opt h3{font-size:25px;font-weight:800;color:var(--ink);margin:14px 0 8px;}
  .opt p{font-size:18px;color:#52647d;line-height:1.5;margin:0 0 14px;}
  /* 글머리표 위·아래 간격 가독성 */
  .opt .ratbody{margin:0 0 14px;}
  .opt .ratline{font-size:18px;color:#52647d;line-height:1.55;margin:10px 0;padding:2px 0;}
  .opt .ratline:first-child{margin-top:0;}
  .opt .ratline:last-child{margin-bottom:0;}
  .opt .hint{font-size:15px;color:#1f7a52;background:#f0faf4;border-radius:9px;padding:8px 12px;margin:0 0 12px;}
  .opt .en2{font-size:17px;color:#8aa0bd;margin-bottom:14px;}
  .opt .time{margin-top:auto;font-size:16px;color:#8aa0bd;}
  .opt .ck{position:absolute;top:15px;right:15px;width:32px;height:32px;border-radius:50%;background:#1f3e5c;color:#fff;display:none;align-items:center;justify-content:center;font-size:17px;font-weight:800;}
  .opt.sel .ck{display:flex;}
  .opt textarea{width:100%;border:1px solid var(--line);border-radius:11px;padding:13px 15px;font-size:18px;font-family:inherit;color:var(--ink);min-height:130px;resize:vertical;}
  .res .grid2{display:grid;grid-template-columns:1fr 1fr;gap:20px;}
  .rcard{border:1px solid var(--line);border-radius:16px;background:#f7faff;padding:24px 28px;}
  .rcard h4{margin:0 0 14px;font-size:21px;color:var(--ink);}
  .rtext{font-size:18px;color:#3f5168;line-height:1.6;white-space:pre-wrap;margin:0;}
  .kpi{display:flex;gap:26px;flex-wrap:wrap;}
  .kpi .it{flex:1;min-width:120px;}
  .kpi .v{font-size:30px;font-weight:800;color:var(--deep);word-break:break-all;}
  .kpi .l{font-size:15px;color:var(--muted);margin-top:2px;}
  .chip{display:inline-block;font-size:18px;font-weight:600;color:var(--deep);background:#e6f0fc;border:1px solid var(--line2);border-radius:999px;padding:7px 16px;margin:5px 8px 0 0;}
  .chip.on{background:var(--deep);color:#fff;border-color:transparent;}
  .dlbtn{display:inline-flex;align-items:center;gap:8px;background:var(--deep);color:#fff;border-radius:14px;padding:12px 22px;text-decoration:none;font-size:18px;font-weight:700;font-family:inherit;margin:6px 8px 0 0;transition:.15s;}
  .dlbtn:hover{background:#284e74;}
  .dlbtn.unavail{background:#c0cfe0;cursor:not-allowed;pointer-events:none;}
  .err{background:#fbeaea;border:1px solid #e7b7b7;color:#a33;border-radius:14px;padding:15px 20px;font-size:19px;margin:0 0 20px;}
  /* G2 Sub-1 (주제 선정) 팝업 모달 */
  .topicmodal{position:fixed;top:0;left:0;width:100%;height:100%;background:rgba(15,30,50,.45);display:flex;align-items:center;justify-content:center;z-index:9000;padding:20px;}
  /* 전체 팝업(카드) 스크롤바 제거: overflow:hidden + flex 컬럼. 헤더/푸터 고정, OPTION 영역만 내부 스크롤. */
  .topicmodal-inner{position:relative;background:#fff;border-radius:24px;max-width:1100px;width:100%;max-height:90vh;overflow:hidden;display:flex;flex-direction:column;padding:40px;box-shadow:0 24px 64px rgba(0,0,0,.3);}
  .topichdr{text-align:center;flex:0 0 auto;}
  .topichdr h2{font-size:32px;font-weight:800;margin:0;color:var(--ink);}
  .topichdr .en{font-size:20px;color:#8aa0bd;font-style:italic;margin:4px 0 0;}
  .topichdr .stepline{margin-top:14px;display:inline-block;}
  .topichdr .stepchip{font-size:14px;color:#6b7c95;background:#f0f4fa;border-radius:999px;padding:4px 12px;vertical-align:middle;}
  .topichdr .desc{font-size:15px;color:#6b7c95;opacity:.85;margin-left:8px;white-space:nowrap;vertical-align:middle;}
  .topicwrap{display:grid;grid-template-columns:1.6fr 1fr;gap:22px;margin-top:28px;flex:1 1 auto;min-height:0;}
  @media(max-width:1100px){.topicwrap{grid-template-columns:1fr;}}
  .topicrec{display:flex;flex-direction:column;gap:12px;}
  .topiccust{display:flex;flex-direction:column;}
  .topicrec .topicopt, .topiccust .topicopt{padding:20px 22px;}
  .topiccust .topicopt h3{margin-top:10px;}
  .topiccust textarea{width:100%;border:1px solid var(--line);border-radius:11px;padding:13px 15px;font-size:17px;font-family:inherit;color:var(--ink);min-height:200px;resize:vertical;margin-top:10px;}
  /* 팝업 박스 2개 (OPTION 1 + OPTION 2) + 라디오 input */
  .topicbox{border:2px solid #e3ecf7;border-radius:20px;background:#fff;padding:24px 26px;display:flex;flex-direction:column;min-height:0;}
  .topicbox.box-active{border-color:#1f3e5c;box-shadow:0 14px 34px rgba(31,62,92,.14);}
  .topicbox .onum{font-size:13px;letter-spacing:.13em;color:#9aa9bd;font-weight:700;}
  .topicbox h3{font-size:20px;font-weight:800;color:var(--ink);margin:8px 0 16px;}
  /* 추천 주제 리스트(내용박스)만 세로 스크롤. 카드 전체는 안 넘침. */
  .topicradios{display:flex;flex-direction:column;gap:8px;flex:1 1 auto;min-height:0;overflow-y:auto;padding-right:6px;}
  .topicradio{display:flex;align-items:flex-start;gap:11px;padding:11px 13px;border-radius:11px;cursor:pointer;transition:.12s;border:1px solid transparent;}
  .topicradio:hover{background:#f5f8fc;}
  .topicradio input[type=radio]{margin-top:5px;width:18px;height:18px;cursor:pointer;flex:none;accent-color:#1f3e5c;}
  .topicradio .trtext{font-size:16px;color:var(--ink);flex:1;line-height:1.4;}
  .topicradio .rec{display:inline-block;margin-left:8px;font-size:12px;font-weight:700;color:#1f7a52;background:#e6f7ef;border:1px solid #b7e6cf;border-radius:999px;padding:2px 9px;}
  .topicradio-custom{align-items:stretch;padding:0;flex:1;}
  .topicradio-custom input[type=radio]{margin-top:18px;margin-left:13px;}
  .topicradio-custom textarea{flex:1;border:1px solid var(--line);border-radius:11px;padding:13px 15px;font-size:15px;font-family:inherit;color:var(--ink);min-height:180px;resize:vertical;margin:8px;}
  .topicfoot{display:flex;justify-content:flex-end;margin-top:28px;flex:0 0 auto;}
  .topicbtn{display:inline-flex;align-items:center;gap:8px;background:#1f3e5c;color:#fff;border:none;border-radius:999px;padding:11px 26px;font-size:17px;font-weight:700;font-family:inherit;cursor:pointer;box-shadow:0 8px 18px rgba(31,62,92,.26);}
  .topicbtn:disabled{opacity:.45;cursor:default;box-shadow:none;}
  .dgverdict{border:2px solid;border-radius:18px;padding:20px 26px;margin:18px 0;}
  .dgvt{font-size:28px;font-weight:800;} .dgvt span{font-size:20px;font-weight:600;margin-left:10px;}
  .dgverdict ul{margin:12px 0 0;padding-left:24px;font-size:19px;line-height:1.6;color:#33445a;}
  .dgnote{background:#f4f1fb;border:1px solid #d9d0ee;color:#4d3f7a;border-radius:12px;padding:12px 18px;font-size:18px;margin-bottom:16px;}
  .dgfacts{display:grid;grid-template-columns:150px 1fr;gap:10px 18px;border:1px solid var(--line);border-radius:16px;background:#f7faff;padding:20px 26px;font-size:19px;line-height:1.5;}
  .dgfacts .k{color:var(--muted);font-weight:600;} .dgfacts .v{color:var(--ink);overflow-wrap:anywhere;min-width:0;}
  .dgh{font-size:23px;font-weight:800;color:var(--ink);margin:28px 0 12px;}
  .dgtag{font-size:14px;font-weight:700;color:#fff;background:#1f4e8c;border-radius:999px;padding:3px 11px;margin-right:9px;vertical-align:middle;}
  .dgopt{font-family:inherit;font-size:18px;font-weight:600;color:var(--deep);background:#fff;border:1px solid var(--line2);border-radius:12px;padding:11px 18px;cursor:pointer;text-align:left;max-width:100%;overflow-wrap:anywhere;}
  .dgopt:hover{background:#f3f8ff;} .dgopt.on{background:var(--deep);color:#fff;border-color:var(--deep);}
  .dgsel{font-family:inherit;font-size:18px;color:var(--ink);border:1px solid var(--line2);border-radius:12px;padding:11px 16px;background:#fff;max-width:100%;}
  .dgqa{border:1px solid var(--line);border-radius:16px;padding:8px 24px 18px;background:#fff;font-size:18px;}
  .dgqa .row{display:grid;grid-template-columns:1fr minmax(160px,38%);gap:18px;padding:13px 0;border-bottom:1px solid var(--line);line-height:1.5;color:#33445a;}
  .dgqa .row>div{overflow-wrap:anywhere;min-width:0;} .dgqa .a{font-weight:700;color:var(--ink);} .dgqa .a.no{color:#b5481f;} .dgqa .dgopt{margin-top:16px;}
  /* 사람에게 묻는 팝업 */
  .ask{position:fixed;inset:0;z-index:9500;display:flex;align-items:center;justify-content:center;padding:24px;background:rgba(15,30,50,.55);}
  .askcard{display:flex;flex-direction:column;background:#fff;border-radius:24px;width:100%;max-width:820px;max-height:92vh;box-shadow:0 30px 80px rgba(10,25,45,.4);outline:none;}
  .askhead{display:flex;align-items:center;gap:14px;padding:24px 32px 0;font-size:17px;font-weight:700;color:#1f4e8c;}
  .askdots{display:flex;gap:7px;margin-left:auto;} .askdots i{width:26px;height:6px;border-radius:3px;background:#dbe4ef;} .askdots i.on{background:#1f4e8c;}
  .askbody{overflow-y:auto;padding:16px 32px 22px;}
  .asktitle{font-size:27px;font-weight:800;line-height:1.35;color:var(--ink);margin:0;overflow-wrap:anywhere;}
  .askwhy{font-size:18px;line-height:1.6;color:#52647d;margin:10px 0 18px;overflow-wrap:anywhere;}
  .askopts{display:flex;flex-direction:column;gap:11px;} .askopts .dgopt{font-size:20px;padding:16px 20px;border-radius:14px;} .askbody>.dgsel{width:100%;font-size:20px;padding:15px 18px;}
  .askai{background:#f4f1fb;border:1px solid #d9d0ee;color:#4d3f7a;border-radius:12px;padding:11px 16px;font-size:17px;line-height:1.5;margin:0 0 16px;overflow-wrap:anywhere;} .askrow .askai{font-size:15px;padding:9px 13px;margin:0 0 12px;}
  .dgwhy{font-size:16px;color:#6b7c95;margin-top:4px;overflow-wrap:anywhere;}
  .dgauto{display:flex;align-items:center;gap:14px;flex-wrap:wrap;background:#f4f1fb;border:1px solid #d9d0ee;color:#4d3f7a;border-radius:14px;padding:12px 20px;font-size:17px;margin-bottom:16px;} .dgauto .dgopt{font-size:16px;padding:8px 16px;margin-left:auto;}
  .askrow{border:1px solid var(--line);border-radius:16px;padding:16px 20px;margin-bottom:12px;} .askrow.need{border-color:#1f4e8c;}
  .askrow .t{font-size:19px;font-weight:700;color:var(--ink);overflow-wrap:anywhere;} .askrow .w{font-size:16px;color:#52647d;line-height:1.5;margin:5px 0 12px;overflow-wrap:anywhere;}
  .askrow .dgopts{display:flex;flex-wrap:wrap;gap:8px;} .askrow .dgopt{font-size:16px;padding:9px 14px;} .askrow .dgsel{font-size:17px;}
  .askalls{display:flex;gap:10px;margin:14px 0;} .askalls .dgopt{flex:1;font-size:16px;padding:11px 14px;background:#eef4fd;} .askopts+.dgsel{margin-top:11px;}
  .askopts.pick{flex-direction:row;flex-wrap:wrap;gap:9px;} .askopts.pick .dgopt{font-size:17px;padding:11px 16px;border-radius:12px;} .askopts.pick .dgopt.none{flex:1 0 100%;font-size:20px;padding:16px 20px;} .dgopt.more{border-style:dashed;color:#52647d;}
  .dgtext{width:100%;box-sizing:border-box;font-family:inherit;font-size:18px;color:var(--ink);border:1px solid var(--line2);border-radius:12px;padding:12px 16px;background:#fff;}
  .askerr{background:#fdf0ef;color:#9b2c1f;border-radius:12px;padding:12px 16px;font-size:17px;margin-bottom:14px;}
  .askfoot{display:flex;align-items:center;gap:12px;flex-wrap:wrap;padding:18px 32px 26px;border-top:1px solid var(--line);} .askfoot .sp{flex:1;}
  .askfoot button{font-family:inherit;font-size:19px;font-weight:700;border-radius:999px;padding:13px 26px;cursor:pointer;border:1px solid var(--line2);background:#fff;color:var(--deep);}
  .askfoot button.go{background:var(--deep);color:#fff;border-color:var(--deep);} .askfoot button:disabled{opacity:.4;cursor:default;} .askfoot button.later{border-color:transparent;color:#6b7c95;}
  .ask button:focus-visible,.ask select:focus-visible,.ask input:focus-visible{outline:3px solid #7fb0ee;outline-offset:2px;}
  @media (max-width:640px){.ask{padding:10px;} .askhead,.askbody,.askfoot{padding-left:18px;padding-right:18px;} .asktitle{font-size:22px;} .dgqa .row{grid-template-columns:1fr;gap:4px;}}
  .dglist{margin:0;padding-left:24px;font-size:18px;line-height:1.6;color:#33445a;} .dglist li{margin-bottom:8px;overflow-wrap:anywhere;}
  .dglist .fx{color:#6b7c95;font-size:17px;} .dglist .lv-strong,.dglist .lv-reject{color:#9b2c1f;font-weight:600;} .dglist .lv-strong .fx,.dglist .lv-reject .fx{font-weight:400;}
  .dgfold{margin-top:14px;border-top:1px solid var(--line);padding-top:12px;} .dgfoldbtn{font-family:inherit;font-size:19px;font-weight:700;color:var(--deep);background:none;border:none;cursor:pointer;padding:4px 0;} .dgfoldin{margin-top:10px;}
  .dgtblw{overflow-x:auto;} .dgtbl{border-collapse:collapse;width:100%;font-size:16px;} .dgtbl th,.dgtbl td{border-bottom:1px solid var(--line);padding:8px 10px;text-align:left;vertical-align:top;} .dgtbl th{color:var(--muted);}
  .footer{display:flex;align-items:center;gap:16px;margin-top:28px;padding-top:24px;border-top:1px solid #eef2f8;}
  .spacer{flex:1;}
  .btn{font-family:inherit;font-weight:600;border-radius:999px;cursor:pointer;font-size:24px;white-space:nowrap;display:inline-flex;align-items:center;gap:10px;}
  .btn-ghost{background:#fff;color:var(--deep);border:1px solid var(--line2);padding:15px 30px;}
  .btn-ghost:disabled{opacity:.4;cursor:default;color:#9aa9bd;}
  .btn-stop{background:#fff;color:#b5481f;border:1px solid #e7c8ba;padding:18px 48px;box-shadow:0 13px 28px rgba(181,72,31,.14);}
  .btn-stop.engaged{background:#b5481f;color:#fff;border-color:#b5481f;box-shadow:0 13px 28px rgba(181,72,31,.32);}
  .btn-stop:disabled{opacity:.45;cursor:default;box-shadow:none;}
  .btn-primary{background:var(--deep);color:#fff;border:none;padding:18px 48px;box-shadow:0 13px 28px rgba(31,62,92,.26);}
  .btn-primary.resume{background:#1f7a52;}
  .btn-primary:disabled{opacity:.45;cursor:default;box-shadow:none;}
  .btn-new{font-family:inherit;font-size:15px;font-weight:600;border-radius:999px;cursor:pointer;
    background:rgba(255,255,255,.12);border:1px solid rgba(255,255,255,.28);color:#dce7f5;
    padding:7px 18px;margin-left:auto;margin-right:12px;white-space:nowrap;}
  .btn-new:hover{background:rgba(255,255,255,.20);}
  /* 옆의 status(대기) 배지와 글자 크기(21px)·박스 높이(padding 9px) 통일. */
  .btn-home{font-family:inherit;font-size:21px;font-weight:600;border-radius:999px;cursor:pointer;
    background:rgba(255,255,255,.12);border:1px solid rgba(255,255,255,.28);color:#dce7f5;
    padding:9px 20px;margin-left:14px;margin-right:100px;white-space:nowrap;}
  .btn-home:hover{background:rgba(255,255,255,.20);}
  /* '처음(시작화면)으로' 버튼: 기본 비활성(흐림), 정지(navUnlocked) 누르면 활성+흰색 채움. */
  .btn-home:disabled{opacity:.4;cursor:default;}
  .btn-home.engaged{background:#fff;color:#1f3e5c;border-color:#fff;box-shadow:0 6px 18px rgba(0,0,0,.18);}
  .btn-home.engaged:hover{background:#eef4fb;}
  /* G1 분석 팝업 (revision 2) — G1 진입부터 G2 proposals 도착 전까지 표시. 모달 2배+. */
  .modal-overlay{position:fixed;inset:0;z-index:1000;display:flex;align-items:center;justify-content:center;padding:24px;background:rgba(20,30,50,.42);backdrop-filter:blur(10px);-webkit-backdrop-filter:blur(10px);}
  /* 모달 팝업 60% 축소. zoom:.6 (백드롭 .modal-overlay 는 미적용 → 풀스크린 유지). */
  /* 외부 스크롤바 제거(overflow:hidden) + flex 컬럼. 제목/현재작업/진행바는 고정,
     실시간 분석 영역(#modal-scroll)만 내부 스크롤. 최대 높이 = 화면의 90% (zoom .6 보정: 150vh×.6≈90vh). */
  .modal-card{position:relative;zoom:.6;display:flex;flex-direction:column;background:#fff;border-radius:32px;padding:56px 76px 48px;width:min(1300px,95%);max-height:150vh;overflow:hidden;box-shadow:0 40px 100px rgba(0,0,0,.55);animation:modalIn .42s cubic-bezier(.2,.85,.25,1.2);}
  .modal-card>#modal-body,.modal-card>#modal-pending-wrap,.modal-card>#modal-pb{flex:0 0 auto;}
  /* 실시간 분석 내용 박스 — 내용이 길어지면 이 영역만 세로 스크롤. 타자기 진행 시 자동 바닥 추적. */
  /* 부드러운 자동추적: scroll-behavior:smooth 로 줄바뀜 시 미끄러지듯 이동.
     overflow-anchor:none 으로 브라우저 기본 스크롤 앵커링(내용 추가 시 자동 보정)이 끼어들어 튀는 현상 차단. */
  #modal-scroll{flex:1 1 auto;min-height:0;overflow-y:auto;overflow-x:hidden;scrollbar-gutter:stable;scroll-behavior:smooth;overflow-anchor:none;}
  #modal-scroll::-webkit-scrollbar{width:10px;}
  #modal-scroll::-webkit-scrollbar-thumb{background:#c7d2e0;border-radius:6px;}
  #modal-scroll::-webkit-scrollbar-thumb:hover{background:#aebccf;}
  #modal-scroll::-webkit-scrollbar-track{background:transparent;}
  /* 모달 닫기 버튼 (분석은 백그라운드 유지, 팝업만 숨김) */
  .modal-close{position:absolute;top:18px;right:22px;width:44px;height:44px;border-radius:50%;border:none;background:rgba(31,62,92,.08);color:#1f3e5c;font-size:24px;font-weight:700;cursor:pointer;display:flex;align-items:center;justify-content:center;transition:background .2s,transform .15s;z-index:5;}
  .modal-close:hover{background:rgba(31,62,92,.18);transform:scale(1.08);}
  .modal-close-hint{position:absolute;top:74px;right:22px;font-size:13px;color:#8aa0bd;font-style:italic;pointer-events:none;}
  @keyframes modalIn{0%{transform:scale(.82) translateY(20px);opacity:0;}100%{transform:scale(1) translateY(0);opacity:1;}}
  .modal-title{font-size:60px;font-weight:800;color:var(--ink);text-align:center;margin:0 0 10px;line-height:1.1;}
  .modal-en{font-size:32px;color:#8aa0bd;font-style:italic;text-align:center;margin:0 0 32px;}
  .modal-card .progbox{margin-top:30px;}
  .modal-card .lbar{box-shadow:0 0 0 2px rgba(31,62,92,.10);}
  .modal-pending{background:#fffbeb;border:1px solid #fde68a;border-radius:16px;padding:22px 28px;margin-top:18px;}
  .modal-pending .t{font-weight:700;color:#92400e;margin-bottom:8px;font-size:28px;}
  .modal-pending .s{font-size:22px;color:#7c5012;line-height:1.4;}
  .modal-placeholder{text-align:center;padding:36px 0;color:#52647d;font-size:26px;}
  /* 모래시계 SVG (모던 디자인). 11초 사이클 = 10초 모래 떨어지기 + 1초 180° 회전.
     대칭 모래시계라 180° 회전 끝상태 = 0° 시작상태 (visual 동일) → loop snap 없이 자연스러움.
     0~91% (10초): 위 모래 scaleY 1→0 drain, 아래 모래 scaleY 0→1 fill, stream 표시
     91~100% (1초): 180° 회전, sand reset (회전 중 자연스럽게 마스킹) */
  .hg-svg{display:inline-block;vertical-align:middle;margin-right:8px;width:30px;height:46px;animation:hgFlip 11s ease-in-out infinite;transform-origin:50% 50%;}
  /* SVG view-box 좌표계 절대 px. transform-box:fill-box 가 일부 환경에서 안 잡혀 fallback 되는 문제 회피. */
  .hg-sand-top{transform-origin:16px 22px;animation:hgDrain 11s ease-in-out infinite;}
  .hg-sand-bot{transform-origin:16px 44px;animation:hgFill 11s ease-in-out infinite;}
  .hg-stream{animation:hgStream 11s ease-in-out infinite;}
  @keyframes hgFlip{0%,80%{transform:rotate(0deg);}100%{transform:rotate(180deg);}}
  @keyframes hgDrain{0%{transform:scaleY(1);}76%,100%{transform:scaleY(0);}}
  @keyframes hgFill{0%{transform:scaleY(0);}76%,100%{transform:scaleY(1);}}
  @keyframes hgStream{0%,3%{opacity:0;}6%,72%{opacity:1;}76%,100%{opacity:0;}}
  @keyframes cmIn{from{opacity:0;transform:translateY(10px);}to{opacity:1;transform:translateY(0);}}
  /* 모달 텍스트 타자기 효과. 글자 단위 reveal. 분석 시간 흡수용. */
  /* 긴 한 줄(공백 없는 긴 토큰: 컬럼명·경로·모델명·숫자·JSON 등)이 박스 폭을 넘어
     overflow-x:hidden 으로 잘려 "안 보이게 뒤로 작성"되던 문제 수정. pre-wrap 의 공백 줄바꿈에 더해
     overflow-wrap/word-break 로 박스 경계에서 강제 줄바꿈 → 항상 박스 안에서 줄바뀜. */
  .tw{display:inline;white-space:pre-wrap;overflow-wrap:break-word;word-break:break-word;}
  .twrow{overflow-wrap:break-word;word-break:break-word;}
  .tw-caret{display:inline-block;width:2px;height:1em;background:#1f3e5c;margin-left:2px;vertical-align:-2px;animation:twBlink 0.85s steps(2,start) infinite;opacity:.85;}
  @keyframes twBlink{to{visibility:hidden;}}
  /* 마일스톤 세그먼트 바. 각 segment = 단계의 한 agent. 완료/현재/대기 색상 구분. */
  /* 진행바 글씨 2배(13→26px)·긴 단어 2줄 자동 줄바꿈·2줄 들어가도록 바 높이 확대(48→96px).
     min-height 는 floor 일 뿐 flex 가 내용에 맞춰 더 늘어나므로 3줄 이상 라벨도 잘리지 않음. */
  .ms-bar{display:flex;width:100%;min-height:96px;background:#eef2f8;border-radius:12px;overflow:hidden;border:1px solid #d8e3f2;max-width:none;margin:0 auto;}
  .ms-seg{flex:1;display:flex;align-items:center;justify-content:center;padding:8px 10px;font-size:26px;font-weight:600;color:#7e98ba;border-right:1px solid rgba(255,255,255,.6);transition:background .35s,color .35s;min-width:0;line-height:1.3;text-align:center;word-break:keep-all;overflow-wrap:break-word;}
  .ms-seg:last-child{border-right:none;}
  .ms-seg-icon{margin-right:4px;font-weight:800;}
  .ms-seg.done{background:#1f7a52;color:#fff;}
  .ms-seg.active{background:linear-gradient(90deg,#1f3e5c,#2c5783);color:#fff;animation:msPulse 1.6s ease-in-out infinite;}
  .ms-seg.pending{background:#f7faff;color:#8aa0bd;}
  @keyframes msPulse{0%,100%{box-shadow:inset 0 0 0 0 rgba(255,255,255,0);}50%{box-shadow:inset 0 0 0 100px rgba(255,255,255,.10);}}
  /* 팝업창 진행바: progbox 760px 제한 해제로 모달도 전체 너비로 확장됨.
     모달은 zoom:.6 로 축소 렌더돼 칸당 실효 폭이 분석창보다 좁다(내용폭 약 1148px÷6칸).
     따라서 최장 라벨('하이퍼파라미터')도 2줄에 들어가도록 글씨 24px·패딩 축소로 맞춘다(3줄 방지). */
  .modal-card .ms-bar{min-height:96px;border-radius:14px;max-width:none;}
  .modal-card .ms-seg{font-size:24px;padding:12px 8px;}
  @media(max-width:1100px){ .opts,.res .grid2{grid-template-columns:1fr;} }
</style></head><body>
  <!-- 랜딩 오버레이 — G1 이전 단계 클릭 시 표시. 원본 Python 랜딩과 동일한 스타일 -->
  <div id="landingOverlay" style="display:none;position:fixed;top:0;left:0;width:100%;height:100%;
    z-index:9999;background:#dbe7f6;flex-direction:column;align-items:center;justify-content:center;
    overflow-y:auto;padding:40px 20px;font-family:'Pretendard','Inter',-apple-system,sans-serif;">
    <!-- 히어로 카드 (원본 ada_hero.png 대체 — Python fallback 과 동일한 스타일) -->
    <!-- 랜딩 콘텐츠 60% 축소 (오버레이 백드롭은 풀스크린 유지). -->
    <div style="zoom:.6;max-width:960px;width:100%;border-radius:34px;padding:80px 64px;
      background:linear-gradient(160deg,#2b4a6b 0%,#3f5d7e 100%);color:#e6eef8;text-align:center;
      box-shadow:0 32px 80px rgba(31,62,92,.34);margin-bottom:44px;">
      <svg width="148" height="148" viewBox="0 0 48 48" fill="none" style="display:block;margin:16px auto 6px">
        <path d="M10 38 L24 10 L38 38" stroke="#e6eef8" stroke-width="2.3" stroke-linejoin="round" stroke-linecap="round"/>
        <path d="M16.5 30 L31.5 30" stroke="#e6eef8" stroke-width="2.3" stroke-linecap="round"/>
      </svg>
    </div>
    <!-- 텍스트 + 버튼 -->
    <div style="text-align:center;zoom:.6;">
      <div style="font-size:72px;font-weight:800;color:#19395a;margin:0 0 18px">ada <span style="color:#2f6fed;">studio</span></div>
      <div style="font-size:24px;color:#52647d;margin:0 0 40px">다섯 번의 선택으로, 데이터를 전문가 수준 인사이트로!</div>
      <button onclick="startFromLanding()" style="font-family:inherit;font-size:20px;font-weight:600;
        border:none;border-radius:999px;cursor:pointer;background:#1f3e5c;color:#fff;
        padding:.7rem 2.4rem;box-shadow:0 10px 24px rgba(31,62,92,.28)">✦&nbsp;&nbsp;시작</button>
    </div>
  </div>
  <div class="shell">
    <div class="brand"><svg width="42" height="42" viewBox="0 0 48 48" fill="none" style="flex:0 0 auto"><path d="M10 38 L24 10 L38 38" stroke="#dce8f7" stroke-width="2.6" stroke-linejoin="round" stroke-linecap="round"/><path d="M16.5 30 L31.5 30" stroke="#dce8f7" stroke-width="2.6" stroke-linecap="round"/></svg><span class="nm" style="letter-spacing:.04em;font-size:29px;">ada&nbsp;<span style="color:#6fa8ff;">studio</span></span><span style="background:#e8f1fe;color:#1d5fd6;font-size:1.12rem;font-weight:600;letter-spacing:.06em;padding:7px 20px;border-radius:999px;flex:0 0 auto;">AI 데이터 분석 에이전트</span><span class="status" id="status">대기</span><button class="btn-home" id="homeBtn" onclick="goToStart()" disabled>← 처음(시작화면)으로</button></div>
    <div class="steps" id="steps"></div>
    <div class="card"><div class="content" id="content"></div><div id="pb-area"></div>
      <div class="footer">
        <button class="btn btn-ghost" id="prevBtn">← 이전 단계</button>
        <button class="btn btn-ghost" id="nextBtn">다음 단계 →</button>
        <span class="spacer"></span>
        <button class="btn btn-stop" id="stopBtn">⏹ 정지</button>
        <button class="btn btn-primary" id="primaryBtn">⬆ 업로드</button>
      </div>
    </div>
  </div>
  <!-- G1→G2 전환 팝업 모달 — render() 가 inModalLoading() 기반으로 표시·숨김 제어. 배경 자동 blur. -->
  <div id="modalOverlay" class="modal-overlay" style="display:none">
    <div class="modal-card">
      <button class="modal-close" id="modalCloseBtn" title="팝업 닫기 (분석은 계속 진행)" onclick="dismissModal()">✕</button>
      <div id="modal-body"></div><div id="modal-scroll"><div id="modal-insight"></div></div><div id="modal-pending-wrap"></div><div id="modal-pb"></div>
    </div>
  </div>
  <!-- G5 롤백(무인 자동 재시도) 안내 미니팝업. 우하단 고정 — 메인 모달 작성 글에 간섭 없음. -->
  <div id="rollbackBanner" style="display:none;position:fixed;right:24px;bottom:24px;z-index:99999;max-width:344px;background:#fff5f5;border:2px solid #e23b3b;border-radius:14px;box-shadow:0 12px 34px rgba(180,30,30,.30);padding:16px 18px;font-family:'Pretendard','Inter',-apple-system,sans-serif;"></div>
  <!-- G5 baseline 미달 선택 팝업: 화면 중앙 오버레이(백드롭 + 가운데 카드). -->
  <div id="baselineChoiceOverlay" style="display:none;position:fixed;inset:0;z-index:100000;background:rgba(18,28,42,.62);align-items:center;justify-content:center;padding:24px;font-family:'Pretendard','Inter',-apple-system,sans-serif;"></div>
  <!-- 1단계에서 사람에게 묻는 팝업 — updateAsk() 가 질문이 있을 때 바로 띄운다. -->
  <div id="askOverlay" class="ask" style="display:none"></div>
  <!-- 모달 ✕ 닫은 후 화면 가운데에 표시되는 '다시 열기' 버튼. 1~6단계 모두 지원.
       render() 가 modalDismissed && _shouldModalBeShown() 시점에만 display:flex 토글.
       2026-06-11 수정 — 우측 하단 floating → 화면 가운데, 크기 2배 (눈에 띄는 큰 박스 버튼). -->
  <button id="reopenModalBtn" onclick="reopenModal()" style="display:none;position:fixed;top:50%;left:50%;transform:translate(-50%,-50%) scale(.6);z-index:500;
    background:#1f3e5c;color:#fff;border:none;border-radius:24px;padding:28px 48px;font-size:34px;font-weight:600;font-family:inherit;
    cursor:pointer;box-shadow:0 20px 48px rgba(31,62,92,.4);align-items:center;justify-content:center;gap:16px;transition:transform .15s,box-shadow .2s">
    🔍 분석 모달 다시 열기
  </button>
<!-- client-side 파일 파싱 (PapaParse: CSV, SheetJS: XLSX) -->
<script src="https://cdnjs.cloudflare.com/ajax/libs/PapaParse/5.4.1/papaparse.min.js"></script>
<script src="https://cdnjs.cloudflare.com/ajax/libs/xlsx/0.18.5/xlsx.full.min.js"></script>
<script>
const steps=[{label:'데이터 진단',sub:'G1 · 업로드·점검'},{label:'분석 목표 설정',sub:'G2 · EDA'},{label:'방법론',sub:'G3 · 전처리·피처링'},{label:'모델 전략',sub:'G4 · 모델학습·하이퍼파라미터'},{label:'모델 선택',sub:'G5 · 모델튜닝·평가'},{label:'산출물',sub:'G6 · 리포트'},{label:'완료',sub:'G7 · 인사이트'}];
const N=steps.length, LAST=N-1;
const ANALYZE_EST=45;  // 분석 중 진행률 추정용(초)
// 단계(cur 0~5)별 백엔드 글로벌 progress_pct 의 범위.
// orchestrator/runner.py AGENT_PHASE_MAP 의 "해당 단계 마지막 agent 종료점" 기준.
// 백엔드는 전체 파이프라인 0~100% 로 publish 하지만, 화면은 각 단계의 0~100% 로 보여줘야
// 사용자가 "G1 안에서 14% 천장 찍고 점프" 같은 혼란을 안 겪는다.
const STAGE_RANGE=[
  [0, 18],   // G1: data_diagnosis → gate_direction
  [18, 33],  // G2: eda_agent → gate_methodology
  [33, 50],  // G3: preprocessing → feature_engineer → gate_model_strategy
  [50, 85],  // G4: model_selection → training → metrics → gate_best_model
  [85, 98],  // G5: fine_tune → eval → explainability → insight → gate_outputs
  [98, 100], // G6: report_composer → self_learning_dispatch
];
const GATE_TITLE={G2:['어떤 방식으로 분석할까요?','Choose your analysis direction'],G3:['어떤 방법론으로 진행할까요?','Choose your methodology'],G4:['어떤 모델 전략을 쓸까요?','Choose your model strategy'],G5:['어떤 모델을 채택할까요?','Pick the best model'],G6:['어떤 산출물을 만들까요?','Choose your outputs']};
// 게이트 전환 구간 (proposals 도착 전) 사용자 친화 설명.
// 카드 보일 때 (proposals 도착) = 정적 GATE_TITLE. 그 외 로딩 = 동적.
const STAGE_TRANSITION_DESC={
  1:{ko:'분석 방향 카드를 준비 중입니다',en:'Preparing analysis direction cards'},
  2:{ko:'EDA를 분석 중입니다',en:'Running EDA analysis'},
  3:{ko:'전처리·피처 엔지니어링 중입니다',en:'Running preprocessing & feature engineering'},
  4:{ko:'모델 학습 중입니다',en:'Training models'},
  5:{ko:'평가·인사이트 분석 중입니다',en:'Running evaluation & insight analysis'},
  6:{ko:'산출물을 생성 중입니다',en:'Generating outputs'}
};
// 카테고리별 헤더 매핑 (h2 + en + desc).
// 우선 G2 정적(cur=1) + G2→G3 로딩(cur=2) 만 적용. 나머지 게이트는 본인 확인 후 일괄.
const GATE_HEADER_BY_CATEGORY={
  static:{
    1:{
      tabular_ml:{h2:'어떤 정형 ML 데이터의 분석 방향으로 진행할까요?',en:'Choose your tabular ML analysis direction',desc:'분포·결측·도메인 등 정형 ML 데이터 파악을 마쳤습니다. 분석 방향을 선택해주세요.'},
      _default:{h2:'어떤 데이터의 분석 방향으로 진행할까요?',en:'Choose your data analysis direction',desc:'데이터 특성 파악을 마쳤습니다. 분석 방향을 선택해주세요.'}
    },
    2:{
      tabular_ml:{h2:'어떤 정형 ML 데이터의 방법론으로 진행할까요?',en:'Choose your tabular ML methodology',desc:'분포·상관관계·도메인 등 정형 ML EDA 분석을 마쳤습니다. 진행할 방법론을 선택해주세요.'},
      _default:{h2:'어떤 데이터의 방법론으로 진행할까요?',en:'Choose your methodology',desc:'분포·상관관계·도메인 등 EDA 분석을 마쳤습니다. 진행할 방법론을 선택해주세요.'}
    },
    3:{
      tabular_ml:{h2:'어떤 정형 ML 데이터의 모델 전략으로 진행할까요?',en:'Choose your tabular ML model strategy',desc:'인코딩·스케일링·피처 생성 등 정형 ML 전처리·피처링을 마쳤습니다. 진행할 모델 전략을 선택해주세요.'},
      _default:{h2:'어떤 데이터의 모델 전략으로 진행할까요?',en:'Choose your model strategy',desc:'인코딩·스케일링·피처 생성 등 전처리·피처링을 마쳤습니다. 진행할 모델 전략을 선택해주세요.'}
    },
    4:{
      tabular_ml:{h2:'어떤 정형 ML 데이터의 모델 선택으로 진행할까요?',en:'Choose your tabular ML model selection',desc:'후보 모델 학습·하이퍼파라미터 탐색 등 정형 ML 모델 학습을 마쳤습니다. 사용할 모델을 선택해주세요.'},
      _default:{h2:'어떤 데이터의 모델 선택으로 진행할까요?',en:'Choose your model selection',desc:'후보 모델 학습·하이퍼파라미터 탐색 등 모델 학습을 마쳤습니다. 사용할 모델을 선택해주세요.'}
    },
    5:{
      tabular_ml:{h2:'어떤 정형 ML 데이터의 산출물을 원하나요?',en:'Choose your tabular ML deliverables',desc:'교차검증·성능 비교 등 정형 ML 모델 튜닝·평가를 마쳤습니다. 원하는 산출물을 선택해주세요.'},
      _default:{h2:'어떤 데이터의 산출물을 원하나요?',en:'Choose your deliverables',desc:'교차검증·성능 비교 등 모델 튜닝·평가를 마쳤습니다. 원하는 산출물을 선택해주세요.'}
    }
  },
  loading:{
    1:{
      tabular_ml:{h2:'정형 데이터의 EDA 작업 중입니다',en:'G2 — Tabular Data EDA',desc:'정형 ML 데이터에 맞는 EDA와 방법론 후보를 평가하는 중입니다. 끝나면 자동으로 방법론 추천이 표시됩니다.'},
      _default:{h2:'데이터의 EDA 작업 중입니다',en:'G2 — Data EDA',desc:'데이터에 맞는 EDA와 방법론 후보를 평가하는 중입니다. 끝나면 자동으로 방법론 추천이 표시됩니다.'}
    },
    2:{
      tabular_ml:{h2:'정형 ML 데이터의 EDA 분석 중입니다',en:'G2 - Tabular ML Data EDA',desc:'업로드하신 정형 ML 데이터에 대해 분포·결측·상관관계·클래스 균형 분석과 방법론 후보를 평가하는 중입니다. 끝나면 자동으로 방법론 추천이 표시됩니다.'},
      _default:{h2:'데이터의 EDA 분석 중입니다',en:'G2 - Data EDA',desc:'업로드하신 데이터에 대해 EDA를 진행하고 방법론 후보를 평가하는 중입니다. 끝나면 자동으로 방법론 추천이 표시됩니다.'}
    },
    3:{
      tabular_ml:{h2:'정형 ML 데이터의 전처리 및 피처링 중입니다',en:'G3 - Tabular ML Data Preprocessing & Feature Engineering',desc:'업로드하신 정형 ML 데이터에 대해 인코딩·스케일링·결측치 처리·피처 생성을 진행하며 모델 전략 후보를 검토하는 중입니다. 검토가 끝나면 모델 전략 추천을 자동으로 보여드립니다.'},
      _default:{h2:'데이터의 전처리 및 피처링 중입니다',en:'G3 - Data Preprocessing & Feature Engineering',desc:'업로드하신 데이터에 대해 전처리·피처 엔지니어링을 진행하며 모델 전략 후보를 검토하는 중입니다. 검토가 끝나면 모델 전략 추천을 자동으로 보여드립니다.'}
    },
    4:{
      tabular_ml:{h2:'정형 ML 데이터의 모델학습 및 하이퍼파라미터 작업을 진행 중입니다',en:'G4 - Tabular ML Model Training & Hyperparameter Tuning',desc:'업로드하신 정형 ML 데이터로 후보 모델 학습과 하이퍼파라미터 탐색을 진행하며 모델 후보를 비교하는 중입니다. 비교가 끝나면 모델 선택 추천을 자동으로 보여드립니다.'},
      _default:{h2:'데이터의 모델학습 및 하이퍼파라미터 작업을 진행 중입니다',en:'G4 - Model Training & Hyperparameter Tuning',desc:'업로드하신 데이터로 모델 학습과 하이퍼파라미터 탐색을 진행하며 모델 후보를 비교하는 중입니다. 비교가 끝나면 모델 선택 추천을 자동으로 보여드립니다.'}
    },
    5:{
      tabular_ml:{h2:'정형 ML 데이터의 모델 튜닝 및 평가를 진행 중입니다',en:'G5 - Tabular ML Model Tuning & Evaluation',desc:'선택하신 정형 ML 모델로 교차검증·성능 비교·설명가능성 분석을 진행하며 산출물 후보를 준비하는 중입니다. 준비가 끝나면 산출물 선택지를 자동으로 보여드립니다.'},
      _default:{h2:'데이터의 모델 튜닝 및 평가를 진행 중입니다',en:'G5 - Model Tuning & Evaluation',desc:'선택하신 모델로 튜닝·평가를 진행하며 산출물 후보를 준비하는 중입니다. 준비가 끝나면 산출물 선택지를 자동으로 보여드립니다.'}
    },
    6:{
      tabular_ml:{h2:'정형 ML 데이터의 산출물 생성 중입니다',en:'G6 - Tabular ML Output Generation',desc:'선택하신 산출물을 바탕으로 정형 ML 분석 인사이트를 정리하는 중입니다. 정리가 끝나면 최종 산출물이 자동으로 생성됩니다.'},
      _default:{h2:'데이터의 산출물 생성 중입니다',en:'G6 - Output Generation',desc:'선택하신 산출물을 바탕으로 분석 인사이트를 정리하는 중입니다. 정리가 끝나면 최종 산출물이 자동으로 생성됩니다.'}
    }
  }
};
const API=(function(){ let p='http:',h='localhost'; try{ p=window.parent.location.protocol; h=window.parent.location.hostname; }catch(e){} if(p!=='http:'&&p!=='https:')p='http:'; if(!h)h='localhost'; if(h==='localhost'||h==='127.0.0.1') return p+'//'+h+':8000'; return p+'//'+h+'/api'; })();
// 로그인 유지용 — 서버에서 현재 세션 토큰·역할 주입(_flow_screen). '처음으로' reload 시 재인증에 사용.
var AUTH_TOKEN="__AUTH_TOKEN__", AUTH_ROLE="__AUTH_ROLE__";
// 로그인 유지(localStorage). bare F5 는 새 세션이라 AUTH_TOKEN 이 빈값("")으로 주입된다:
//   ① 토큰 살아있으면 localStorage 에 보관(다음 F5 복원용)  ② 토큰 없고 보관분 있으면 flow·해시 유지한 채
//   ?token= 로 재주입 reload → 라우팅이 세션 복원(분석 진행상태 그대로). 로그아웃은 localStorage 도 비운다.
(function(){
  try{
    var K='ada_auth_v1', ls=window.parent.localStorage, loc=window.parent.location;
    var _live=(AUTH_TOKEN && AUTH_TOKEN.indexOf('__')!==0);
    if(_live){
      var _r=(AUTH_ROLE && AUTH_ROLE.indexOf('__')!==0)?AUTH_ROLE:'analyst';
      ls.setItem(K, JSON.stringify({t:AUTH_TOKEN, r:_r}));
    }else if(loc.search.indexOf('token=')===-1){
      var raw=ls.getItem(K);
      if(raw){ var a=JSON.parse(raw);
        if(a && a.t){
          var p=new URLSearchParams(loc.search);
          p.set('token', a.t); if(a.r) p.set('role', a.r);
          window.parent.history.replaceState({}, '', loc.pathname+'?'+p.toString()+loc.hash);
          window.parent.location.reload();
        }
      }
    }
  }catch(e){}
})();
let cur=0, frontier=0, maxReached=0, paused=false, follow=true, busy=false, polling=false, pollTimer=null;
// 정지 토글: 눌림(navUnlocked=true) 상태에서만 이전/다음 단계 활성. 1~6단계(cur=0~5) 적용.
let navUnlocked=false;
let diagAnswers={}, diagOpen={}, _diagSentRound=0;  // 1단계 — 고른 답, 펼친 칸, 답을 보낸 진단의 회차
let _suppressG1Advance=false; // 사용자가 뒤로가기로 G1 으로 이동했을 때 자동 G1→G2 전환 억제
let jobId=null, fileId=null, selectedFile=null, intentText='', status={}, errMsg='';
// θ-B prefetch state.
// 파일 선택 시점에 client-side 파싱 → 백엔드 /upload/prefetch → 카테고리 LLM 미리 시작.
// G1 시작 전에 사용자가 의도 입력하는 ~10s 동안 카테고리 LLM (~15s) 흡수.
let prefetchSig=null;                  // 현재 파일의 signature
let prefetchResult=null;               // {category, target_column, auto_intent, cached}
let prefetchPolling=false;             // /prefetch/{sig} polling 중복 방지
let prefetchPreview=null;              // {rows, cols, columns} — UI 즉시 표시용
let gateData={}, selId=null, selGate=null, customText='', analyzeStart=null, animatedGate=null;
// G2 Sub-1 (주제 선정 팝업) 상태 변수
let g2SubStage='topic';          // 'topic' (디폴트) → 'direction' (선택 완료 후)
let selectedTopic={id:1};        // {id:1~5} 또는 {custom:"text"}
let topicCustomText='';          // 직접 입력 textarea 값
let g2DirectionsBusy=false;      // endpoint 호출 중 표시용
let g2DirectionsStartedAt=null;  // busy 시작 시각(ms). 버튼 라벨에 경과초 표시용.
let busyStartedAt=null, busyTimer=null;  // busy(… 처리 중) 경과초 표시용. startBusyTimer() 가 0.5초 주기로 라벨 갱신.
let g2DirectionsReady=false;     // endpoint 응답 받았는지 (resume 가드)
let _g2PrefetchedJob=null;       // 분석 방향 백그라운드 선생성을 job 당 1회만 발사하기 위한 가드.
let lastSubmittedGate=null;  // resume 후 이 게이트가 사라질 때까지 계속 폴링
let g5Checked={};  // G6 멀티선택 상태 {proposal_id: bool}
let _g5ContinueChosen=false;  // G5 baseline 미달 선택 팝업에서 '계속 진행' 누름 여부
let gateCache={};  // {G2: gateData, G3: gateData, ...} — 이전 단계 뒤로가기 시 재표시용
let _sawAnalyzingAfterSubmit=false;  // resume 후 analyzing() 상태를 거쳤는지 — stale gate 차단
// 완료된 job 재실행(예: 7→6 복귀 후 재생성) 가드. 제출 직후 직전 완료
//   status(stale 'completed')에 latch 돼 7단계로 점프·폴링중단·옛 산출물(PPT) 고착되던 버그 방지.
//   값이 set 인 동안 isCompleted()=false 로 유지 → 모달·진행바 표시 + 폴링 지속. 백엔드가 새 실행을
//   'running' 으로 전환(또는 안전 타임아웃)하면 해제되어 새 산출물 완료를 정상 표시한다.
let _awaitingResume=0;
// 재제출 시각(ms). 재실행이 너무 빨리 끝나(캐시 히트 등) 프론트가 analyzing 을 한 번도
//   못 본 경우에도 lastSubmittedGate 가 영구히 안 비워져 로딩에 고착되지 않게 하는 안전망(폴백).
//   정상 시엔 백엔드 resume_lock 로 analyzing 이 즉시 관측돼 _sawAnalyzingAfterSubmit 가 먼저 켜진다.
let _resumeSubmitMs=0;
// 모달 닫기 (사용자가 ✕ 누름). 같은 cur 동안만 유효, 다음 단계 진입 시 자동 reset.
let modalDismissed=false;
let _modalDismissedCur=-1;     // dismissed 가 발생한 cur — cur 변경되면 자동 해제
function dismissModal(){ modalDismissed=true; _modalDismissedCur=cur; try{render();}catch(e){} }
// 분석 모달 ✕ 닫은 후 다시 열기. 1~6단계(cur=0~5) 모두 동일 동작.
//   사용자가 떠다니는 "🔍 분석 모달 다시 열기" 버튼 클릭 → modalDismissed=false → render → 모달 재표시.
function reopenModal(){ modalDismissed=false; try{render();}catch(e){} }
// 주제 선정 팝업 닫기 (사용자가 ✕ 누름). 같은 cur 동안만 유효, cur 변경 시 자동 reset.
// 본문에 "🎯 주제 선정 다시 열기" 버튼이 노출되어 언제든 다시 띄울 수 있음.
let topicDismissed=false;
let _topicDismissedCur=-1;
function dismissTopic(){ topicDismissed=true; _topicDismissedCur=cur; try{render();}catch(e){} }
function reopenTopicPopup(){ topicDismissed=false; try{render();}catch(e){} }
// G2 분석 방향 백그라운드 선(先)생성 트리거.
//   주제 팝업이 뜨는 순간, 5개 주제(추천이 배열 첫번째)를 prefetch 엔드포인트로 1회 발사(fire-and-forget).
//   백엔드가 추천부터 순차 생성해 Redis 캐시에 저장 → 사용자가 '선택 완료' 누르면 즉시 응답(대기 0).
//   직접 입력(custom)은 캐시에 없어 기존대로 그 자리에서 생성된다.
//   job 당 1회만 발사(_g2PrefetchedJob 가드). 새 분석(jobId 변경)이면 자동 재발사.
function _g2FirePrefetch(d){
  if(!jobId || _g2PrefetchedJob===jobId) return;
  var tps=(d&&d.topic_proposals)||[];
  if(!tps.length) return;
  var topics=tps.slice(0,5).map(function(t){return (t&&t.title)||'';}).filter(function(s){return !!s;});
  if(!topics.length) return;
  _g2PrefetchedJob=jobId;  // 먼저 세팅 → render 반복 중 중복 발사 방지
  try{
    api('/pipeline/gate/G2/directions/prefetch/'+jobId,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({topics:topics})}).catch(function(){});
  }catch(e){}
}
// 모달 표시 후 콘텐츠 작성 시작까지 최소 대기(ms).
//   • 모달이 처음 떴을 때 잠시 "분석 중" placeholder 만 보여주고, 5초 후부터 실제 분석 내용을 작성한다.
//   • 만약 5초 경과 시점에 데이터가 아직 도착 안 했으면 placeholder 유지 → 데이터 도착 즉시(다음 render 주기) 자동 작성.
//   • cur 변경 / dismiss / 모달 닫힘 시 _modalOpenedAt 리셋되어 다음 단계에서 다시 0→5s 카운트.
let _modalOpenedAt=null;
let _modalOpenedCur=-1;
const MODAL_CONTENT_DELAY_MS=5000;
// 모달 노출 시간 폴백(ms). _shownPct 가 41% 에 못 미쳐도 분석이 이 시간만큼 진행되면 모달을 띄운다.
//   06-13 에 제거했던 시간 폴백 복원 — G4 병렬튜닝 등으로 단계가 빨라지자 41% 도달 전 다음 게이트가 도착해
//   4·5단계(G4·G5) 모달이 통째로 스킵되던 문제를 해결한다. (41% 는 1차 빠른 조건으로 유지.)
const MODAL_TIME_FALLBACK_MS=6000;
function _modalContentReady(){
  if(_modalOpenedAt==null) return false;
  return (Date.now()-_modalOpenedAt) >= MODAL_CONTENT_DELAY_MS;
}
// 타자기 작성 완료 후 다음 단계로 넘어가기까지 추가 hold 시간(ms).
//   • 모달 내 모든 타자기(_twAllDone) 가 끝난 시점부터 3초 동안 사용자가 내용을 읽을 시간 확보.
//   • 그 동안 backend 분석이 끝나(proposals 도착) 도 cur 자동 전환 / 모달 닫힘은 대기.
//   • 타자기에 새 콘텐츠가 추가되어 다시 미완료 상태가 되면 hold 카운트 리셋 → 다시 완료 후 3초.
let _twAllDoneAt=null;
const POST_TYPING_HOLD_MS=3000;
// 모달 실시간 글 '조기 전환' fix (전 단계 공통).
//   #modal-insight 가 현재 gateData 기준 '최종 콘텐츠'를 이미 렌더했는지 검사한다. 아직이면
//   (=render [A]블록이 곧 새 글로 교체 예정) 그 새 글을 타자기로 다 칠 때까지 전진을 보류해야 한다.
//   증상: poll 의 전진 체크(_modalShouldBeActive, app.py:1385)가 render 의 콘텐츠 갱신([A])보다
//   먼저 돌아, 직전 단계 글이 '완료'라고 조기 전진(3→4 등 모달 글 미완인데 다음 단계로 점프)하던 race.
//   self-resolving(stuck 없음): 콘텐츠 stale → _typingHoldComplete()=false → _modalShouldBeActive()=true
//   → [A]가 _mi._last 를 최신으로 교체(modalDismissed 여도 백그라운드 실행) → 다음 평가에서 current=true.
function _modalInsightCurrent(){
  var _mi=document.getElementById('modal-insight');
  if(!_mi) return true;                                   // 모달 DOM 없음 → 비교 불가, 차단 안 함
  var _miStale=!!(lastSubmittedGate&&!_sawAnalyzingAfterSubmit);
  var _t=modalInsightArea(_miStale?{}:gateData)||'';      // [A]블록과 동일한 데이터 선택으로 목표 콘텐츠 산출
  if(!_t) return true;                                    // 표시할 콘텐츠 없음(데이터 미도착·모달 5초 전) → _twAllDone 가 처리
  return _mi._last===_t;                                  // 화면에 찍힌 글 === 최신 목표 글 (교체 대기 없음)
}
function _typingHoldComplete(){
  // 다음 단계 글이 아직 #modal-insight 에 안 찍혔으면(곧 교체 예정) 전진 금지 — 새 글 타이핑 완료까지 대기.
  if(!_modalInsightCurrent()){ if(_twAllDoneAt!=null) _twAllDoneAt=null; return false; }
  if(!_twAllDone()){
    if(_twAllDoneAt!=null) _twAllDoneAt=null;
    return false;
  }
  // 버그픽스: _shownPct<100 가드 제거.
  //   이 함수는 "다음 게이트 proposals 가 이미 도착한 후"에만 실질적으로 호출됨 → backend 추가 publish 없음.
  //   _shownPct<100 를 유지하면 G1 등에서 progress 가 100 에 도달하지 않는 엣지케이스(95% 고착 등)에서
  //   _twAllDoneAt 영구 리셋 → hold 영구 false → 11분 넘어도 다음 단계 불가 고착 버그.
  //   새 콘텐츠 도착 시 _miEl.innerHTML 교체 → _twAllDone()=false → _twAllDoneAt=null 자동 리셋.
  //   즉 "타자기 도중 추가 콘텐츠 도착" 케이스는 _twAllDone() 가 자연스럽게 처리. 별도 가드 불필요.
  if(_twAllDoneAt==null){
    _twAllDoneAt=Date.now();
    // 정확한 3초 시점 재렌더 보장. 모달 닫힘 직후 cur 전진 + stale 해제를 즉시 수행 (다음 poll 2.5s 기다리지 않음).
    setTimeout(function(){
      try{
        // 이 콜백은 '템플릿 타이핑 완료' 시점에 예약된다. 그 뒤 LLM 수정 내용이
        //   추가 도착하면 _miEl 교체로 _twAllDone()=false → 다시 타이핑이 시작된다. 이때 예약 당시
        //   기준 3초가 지나도 타이핑은 미완이므로, 재확인 없이 전진하면 G3 분석 글 작성 도중 G4 로
        //   점프(화면 흔들림+조기 전환)하는 버그가 난다. → 콜백 발화 시점에 _typingHoldComplete() 를
        //   다시 평가해, '진짜 타이핑 완료 + 3초 hold 경과' 일 때만 다음 단계로 전진한다.
        //   (미완이면 전진 보류, 이후 새 타이핑 완료 시 재예약된 콜백이 처리.)
        if(_typingHoldComplete()){
          if(_nextGateArrived()){
            lastSubmittedGate=null; _sawAnalyzingAfterSubmit=false; follow=true;
          }
          if(follow && frontier>cur){ cur=Math.max(cur,frontier); }
        }
        render();
      }catch(_e){}
    }, POST_TYPING_HOLD_MS+50);
  }
  return (Date.now()-_twAllDoneAt) >= POST_TYPING_HOLD_MS;
}
// "다음 단계 진입" 판정: 제출한 게이트보다 '높은 번호' 게이트가 도착했는지.
//   backend 는 분석 중 일시적으로 stale 이전 게이트(예: G3 분석 중 G2)를 publish 할 수 있다(app.py:998 주석 참조).
//   curGate()!==lastSubmittedGate 만으로 해제하면 그 stale G2 에 속아 모달이 분석 도중 사라지고
//   3단계 선택화면(cur=2 본문)으로 빠지는 버그 발생. 번호 비교로 '진짜 다음 게이트(G4)'만 인정.
function _nextGateArrived(){
  const g=curGate();
  if(!lastSubmittedGate || !g) return false;
  return parseInt(g.slice(1),10) > parseInt(lastSubmittedGate.slice(1),10);
}
// 6단계(G6) 완료 race fix.
//   G6 는 다음 게이트가 없어 isCompleted() 로 종료되는데, 팝업의 실시간 분석 타이핑이 끝나기 전에
//   완료 신호가 오면 모달이 즉시 닫히고 7단계(완료 페이지)로 점프해버린다.
//   다른 단계의 "_typingHoldComplete() 전까지 전진 금지" 원칙을 G6 완료에도 동일 적용한다.
//   이 hold 동안: ① 모달 유지 ② 진행률 95% 고정 ③ 마지막 마일스톤 active(파랑) 유지.
function _g6TypingHold(){ return cur===5 && isCompleted() && !_typingHoldComplete(); }

// ── F5 새로고침 복원용 스토리지 유틸 ────────────────────────────
// 1순위: URL 해시(#ada=…) — window.parent.history.replaceState 로 기록.
//   해시는 F5 후에도 URL 에 보존되며, origin 이슈 없이 동일 세션에서 접근 가능.
// 2순위: window.parent.localStorage — 1순위 읽기 실패 시 폴백.
var _FRESH_START=false;// __FRESH_START_INJECT__
const _SK='ada_flow_v1';
function _stateRead(){
  try{
    var h=window.parent.location.hash,m=h.match(/ada=([^&]*)/);
    if(m) return decodeURIComponent(m[1]);
  }catch(e){}
  try{ return window.parent.localStorage.getItem(_SK); }catch(e){}
  return null;
}
function saveState(){
  if(!jobId) return;
  if(isFailed()){ clearState(); return; }  // 완료 시엔 유지 — F5 새로고침 후 결과 화면 복원
  // G2 Sub-1 (주제 팝업) 상태도 보존 (F5 새로고침 시 복원)
  var d=JSON.stringify({jobId:jobId,fileId:fileId,cur:cur,maxReached:maxReached,
    g2SubStage:g2SubStage,selectedTopic:selectedTopic,topicCustomText:topicCustomText,g2DirectionsReady:g2DirectionsReady,
    diagSent:_diagSentRound,diagAnswers:diagAnswers});
  try{
    var u=window.parent.location;
    window.parent.history.replaceState({}, '', u.pathname+u.search+'#ada='+encodeURIComponent(d));
  }catch(e){}
  try{ window.parent.localStorage.setItem(_SK, d); }catch(e){}
  // gateCache(이전 단계 옵션 카드) 별도 보존: F5 후에도 정지/완료 상태에서
  //   뒤로가기 시 그 단계 옵션 선택 화면이 떠야 한다(빈 캐시면 로딩 화면으로 잘못 뜸).
  //   URL 해시엔 넣지 않는다(용량 큼) — localStorage 전용. 카드 렌더 필수 필드만 트림.
  try{
    var _gc={};
    Object.keys(gateCache).forEach(function(k){
      var c=gateCache[k]||{};
      if((c.proposals&&c.proposals.length)||(c.topic_proposals&&c.topic_proposals.length)){
        _gc[k]={gate:c.gate,proposals:c.proposals||[],topic_proposals:c.topic_proposals||[],
                category:c.category,target_column:c.target_column,requested_outputs:c.requested_outputs};
      }
    });
    window.parent.localStorage.setItem(_SK+'_gc', JSON.stringify(_gc));
  }catch(e){}
}
function clearState(){
  try{ window.parent.history.replaceState({}, '', window.parent.location.pathname); }catch(e){}
  try{ window.parent.localStorage.removeItem(_SK); }catch(e){}
  try{ window.parent.localStorage.removeItem(_SK+'_gc'); }catch(e){}
}
function startFromLanding(){
  var ov=document.getElementById('landingOverlay');
  if(ov){ ov.style.display='none'; }
  resetAll();
}
function goToStart(){
  // '처음(시작화면)으로': 모든 단계에서 시작화면(랜딩)으로.
  //   부모 reload 만으로 충분 — Streamlit 은 페이지 reload 시 새 세션이라 session_state(studio_started) 가
  //   자동 초기화되고, clearState() 가 URL 을 pathname 으로(flow=1 제거) 바꾸므로 reload 후 랜딩이 뜬다.
  //   ※ 이전의 ?reset=1 + 서버 reset 처리(st.rerun) 는 reload 직후 'SessionInfo before initialized' 에러를 유발 → 제거.
  // 로그인 유지: bare reload 는 새 세션이라 auth 가 사라져 랜딩이 '로그아웃' 상태로 떴다.
  //   콘솔 진입과 동일하게 token·role 을 쿼리로 실어 랜딩으로 간다. 라우팅의 `if token` 블록이
  //   세션에 재주입(st.rerun 없이 — SessionInfo 에러 무관)하고 URL 에서 token/role 을 제거한다.
  //   flow=1 은 싣지 않으므로 랜딩(시작화면)이 로그인 유지된 채 표시된다.
  try{ if(pollTimer){ clearTimeout(pollTimer); pollTimer=null; } }catch(e){}
  try{ window.parent.localStorage.removeItem(_SK); }catch(e){}
  try{ window.parent.localStorage.removeItem(_SK+'_gc'); }catch(e){}
  try{
    if(AUTH_TOKEN && AUTH_TOKEN.indexOf('__')!==0){
      // 샌드박스에서 location.replace(새URL) 는 막히므로 replaceState(주소변경)+reload 로 토큰 실어 이동.
      var base=window.parent.location.pathname;
      window.parent.history.replaceState({}, '', base+'?token='+encodeURIComponent(AUTH_TOKEN));
      window.parent.location.reload();
      return;
    }
  }catch(e){}
  // 미로그인(토큰 없음) 폴백 — 기존처럼 bare reload 로 랜딩 복귀.
  try{ clearState(); }catch(e){}
  try{ window.parent.history.replaceState({}, '', window.parent.location.pathname); }catch(e){}
  try{ window.parent.location.reload(); return; }catch(e){}
  try{ window.location.reload(); }catch(e){}
}
function resetAll(){
  clearState();
  jobId=null; fileId=null; cur=0; frontier=0; maxReached=0;
  paused=false; navUnlocked=false; follow=true; busy=false; polling=false;
  if(pollTimer){ clearTimeout(pollTimer); pollTimer=null; }
  status={}; gateData={}; selId=null; selectedFile=null;
  intentText=''; errMsg=''; analyzeStart=null; animatedGate=null;
  gateCache={}; lastSubmittedGate=null; selGate=null; g5Checked={}; _g5ContinueChosen=false;
  diagAnswers={}; diagOpen={}; _diagSentRound=0; askKey=null; askOpen=false; _suppressG1Advance=false;
  prefetchSig=null; prefetchResult=null; prefetchPreview=null;
  _progressKey=null; _shownPct=0; _sawAnalyzingAfterSubmit=false; _stageStart=null; _barFlowPct=0;
  _awaitingResume=0; _resumeSubmitMs=0;
  // 전체 초기화 시에도 G2 주제 sub-stage 상태를 디폴트('topic')로 되돌려, 다음 분석이
  //   G2 도달 시 주제 선택 팝업부터 정상 표시되게 한다(주제 화면 → 옵션 화면 순서 복원).
  g2SubStage='topic'; selectedTopic={id:1}; topicCustomText=''; g2DirectionsReady=false;
  g2DirectionsBusy=false; topicDismissed=false; _topicDismissedCur=-1; window._g2_selectedTopicText=null;
  _twState={}; _twAllDoneAt=null; _twDotsShownAt=0;  // 전체 초기화 — 이전 타자기 잔존 제거
  render();
}
const AGENT_KO={data_diagnosis:'데이터 진단',gate_direction:'분석 방향 제안 생성',eda_agent:'탐색적 분석(EDA)',gate_methodology:'방법론 제안',preprocessing_strategist:'전처리 전략',feature_engineer:'피처 엔지니어링',preprocessing_choice:'전처리 옵션 확정',gate_model_strategy:'모델 전략 제안',model_selection:'모델 선택',hyperparameter_tuner:'하이퍼파라미터 튜닝',training_executor:'모델 학습',training_monitor:'학습 모니터링',metrics_aggregator:'지표 집계',gate_best_model:'최적 모델 선정',fine_tune_executor:'파인튜닝 실행',eval_agent:'평가',explainability:'설명가능성',insight:'인사이트 생성',gate_outputs:'산출물 선택',report_composer:'리포트 생성',
  G2:'분석 방향 제안 완료',G3:'방법론 제안 완료',G4:'모델 전략 제안 완료',G5:'최적 모델 선정 완료',G6:'산출물 선택 완료',
  error_recovery:'오류 복구 중',self_learning_dispatch:'학습 결과 저장 중'};
// 마일스톤 진행률 sub-step (단계별 5~7개 descriptive 라벨).
// backend agent 가 1~2개뿐인 단계도 내부적으로 여러 sub-task 거치므로 그걸 시각화.
// active sub-step 은 backend progress_pct → STAGE_RANGE 매핑으로 결정 (current_agent 매칭 X).
//   화면 단계 1 (cur=0, G1): 5 단계 — 데이터 진단
//   화면 단계 2 (cur=1, G2): 6 단계 — EDA·방법론
//   화면 단계 3 (cur=2, G3): 6 단계 — 전처리·피처
//   화면 단계 4 (cur=3, G4): 7 단계 — 모델 학습
//   화면 단계 5 (cur=4, G5): 6 단계 — 평가·인사이트
//   화면 단계 6 (cur=5, G6): 5 단계 — 리포트 생성
const STAGE_AGENT_FLOW={
  // 각 단계의 "도착지" 항목 (분석 방향 제안 생성 / 방법론 카드 생성 등) 은 처리 시간 없는 endpoint 라 제외.
  // G1·G6 은 5개, 그 외는 5~6개.
  G1:[
    '자료 읽기',
    '구조·품질 검사',
    '에이전트 조사',
    '판정',
    '분석 방향 준비'
  ],
  G2:[
    '통계 산출',
    '분포 분석',
    '상관관계 분석',
    '도메인 인사이트',
    '방법론 후보 평가'
  ],
  G3:[
    '전처리 전략 수립',
    '결측치·이상치 처리 방안',
    '피처 인코딩 후보 탐색',
    '피처 엔지니어링',
    '전처리 옵션 확정'
  ],
  G4:[
    '후보 모델 선정',
    '하이퍼파라미터 탐색 공간 정의',
    '하이퍼파라미터 튜닝',
    '모델 학습',
    '학습 모니터링',
    '지표 집계·검증'
  ],
  G5:[
    '파인튜닝 데이터 준비',
    '파인튜닝 실행',
    '모델 평가',
    '설명가능성 분석',
    '인사이트 생성'
  ],
  G6:[
    '결과 데이터 수집',
    '리포트 본문 합성',
    '시각화 자료 생성',
    '산출물 파일 생성',
    '학습 결과 저장'
  ]
};
function _curStageKey(){
  if(cur<0||cur>5) return null;
  return 'G'+(cur+1);  // cur=0→G1, cur=1→G2, ..., cur=5→G6
}
function _curAgentFlow(){
  const k=_curStageKey();
  return k?(STAGE_AGENT_FLOW[k]||[]):[];
}
// 단계별 추정 총 소요 시간 (초). backend progress_pct 가 publish 안 될 때 time-based fallback.
// 실측 데이터 부족하면 보수적 추정. backend 신호가 있으면 그 값이 우선 (둘 중 max 사용).
const STAGE_EST_SEC={G1:80,G2:75,G3:60,G4:240,G5:90,G6:30};
// 마일스톤 active 인덱스 — _shownPct (이미 backend + time-based 결합값) 기반 균등 분할.
// _shownPct 가 60% 이고 5 sub-steps 라면 idx=3 (4번째 sub-step active).
function _curMilestoneIdx(){
  const flow=_curAgentFlow();
  if(!flow.length) return -1;
  const pct=_shownPct||0;
  const idx=Math.floor(pct/100*flow.length);
  return Math.max(0, Math.min(flow.length-1, idx));
}
// modal-pending 의 "현재 작업: X" 라벨 — 현재 active sub-step 의 라벨.
function _curAgentLabel(){
  const flow=_curAgentFlow();
  const idx=_curMilestoneIdx();
  if(idx<0||idx>=flow.length) return '';
  return flow[idx];
}
// 단계별 동적 로딩 메시지 6개씩. 10초마다 순환. 각 단계의 실제 작업 내용을 반영.
const STAGE_LOAD_MSGS={
  0:[  // 1단계 (G1 — 데이터 진단)
    '파일을 표로 읽고 있습니다',
    '표 구조와 값의 품질을 검사하고 있습니다',
    '어떤 자료인지 조사하고 있습니다',
    '예측할 값과 정답이 새는 열을 점검하고 있습니다',
    '분석할 수 있는 자료인지 판정하고 있습니다',
    '거의 다 왔습니다. 잠시만 기다려 주세요'
  ],
  1:[  // 2단계 (G2 — EDA·방법론)
    'EDA 통계와 분포를 분석하는 중입니다',
    '컬럼 간 상관관계를 살피고 있습니다',
    'AI가 적합한 방법론을 평가하는 중입니다',
    '카테고리별 방법론 후보를 비교 중입니다',
    '방법론 카드를 생성하는 중입니다',
    '거의 다 왔습니다. 잠시만 기다려 주세요'
  ],
  2:[  // 3단계 (G3 — 전처리·피처)
    '전처리 전략을 수립하는 중입니다',
    '피처 엔지니어링 후보를 탐색 중입니다',
    '결측치·이상치 처리 방안을 검토 중입니다',
    'AI가 최적 피처 조합을 평가하는 중입니다',
    '모델 전략 카드를 생성하는 중입니다',
    '거의 다 왔습니다. 잠시만 기다려 주세요'
  ],
  3:[  // 4단계 (G4 — 모델 학습)
    '후보 모델을 선정하는 중입니다',
    '하이퍼파라미터를 튜닝하는 중입니다',
    'AI가 모델을 학습시키는 중입니다',
    '학습 모니터링과 지표를 집계 중입니다',
    '최적 모델 카드를 생성하는 중입니다',
    '거의 다 왔습니다. 잠시만 기다려 주세요'
  ],
  4:[  // 5단계 (G5 — 평가·인사이트)
    '파인튜닝을 진행하는 중입니다',
    '모델 평가를 진행하는 중입니다',
    '설명가능성 분석을 진행 중입니다',
    'AI가 인사이트를 생성하는 중입니다',
    '산출물 카드를 생성하는 중입니다',
    '거의 다 왔습니다. 잠시만 기다려 주세요'
  ],
  5:[  // 6단계 (G6 — 리포트 생성)
    '리포트를 합성하는 중입니다',
    '시각화 자료를 생성하는 중입니다',
    'AI가 최종 결과를 정리하는 중입니다',
    '학습 데이터를 자동 업데이트 중입니다',
    '결과 페이지를 준비하는 중입니다',
    '거의 다 왔습니다. 잠시만 기다려 주세요'
  ]
};
let _loadMsgIdx=0;
setInterval(function(){ _loadMsgIdx=_loadMsgIdx+1; }, 10000);  // 누적값, 모듈러로 인덱싱
function loadMsg(){
  const msgs=STAGE_LOAD_MSGS[cur]||STAGE_LOAD_MSGS[0];
  return msgs[_loadMsgIdx%msgs.length];
}
// 모래시계 SVG (모던) — g 래퍼 + clip-path + CSS scaleY 애니메이션. SMIL 없이 순수 CSS.
// 그라데이션 fill (#fbbf24 → #f59e0b) + slate-700 프레임 + 둥근 stroke 으로 현대적 룩.
const HOURGLASS_HTML='<svg class="hg-svg" width="30" height="46" viewBox="0 0 32 48" xmlns="http://www.w3.org/2000/svg">'
  +'<defs>'
  +'<linearGradient id="hgSandGrad" x1="0" y1="0" x2="0" y2="1">'
  +'<stop offset="0%" stop-color="#fbbf24"/><stop offset="100%" stop-color="#f59e0b"/>'
  +'</linearGradient>'
  +'<clipPath id="hgClipT"><polygon points="5,4 27,4 16,22"/></clipPath>'
  +'<clipPath id="hgClipB"><polygon points="5,44 27,44 16,26"/></clipPath>'
  +'</defs>'
  +'<g class="hg-sand-top" clip-path="url(#hgClipT)">'
  +'<rect x="0" y="4" width="32" height="18" fill="url(#hgSandGrad)"/></g>'
  +'<g class="hg-sand-bot" clip-path="url(#hgClipB)">'
  +'<rect x="0" y="26" width="32" height="18" fill="url(#hgSandGrad)"/></g>'
  +'<line class="hg-stream" x1="16" y1="22" x2="16" y2="26" stroke="#f59e0b" stroke-width="1.6" stroke-linecap="round"/>'
  +'<g fill="none" stroke="#475569" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
  +'<polygon points="5,4 27,4 16,22"/><polygon points="5,44 27,44 16,26"/>'
  +'<line x1="3" y1="4" x2="29" y2="4"/><line x1="3" y1="44" x2="29" y2="44"/>'
  +'</g></svg>';

function esc(s){ return String(s==null?'':s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;'); }
// 모달 텍스트 타자기 효과. 사용자 요구: "한 글자 한 글자, 천천히 — 분석 시간은 충분".
// 사용법: twSpan(text, stableKey) 로 placeholder span 생성 → _twTick 이 글자 단위로 채움.
// stableKey 가 같으면 innerHTML 재설정되어도 진행 상태(_twState) 유지 → 스트리밍 데이터 추가에 안전.
function attrEsc(s){return String(s==null?'':s).replace(/&/g,'&amp;').replace(/"/g,'&quot;').replace(/</g,'&lt;').replace(/>/g,'&gt;');}
function twSpan(text, key){
  if(text==null||text==='') return '';
  return '<span class="tw" data-tw="'+attrEsc(String(text))+'" data-twk="'+attrEsc(String(key))+'"></span>';
}
var _twState={};        // key -> {shown:N, target:'...'}
var _twTimer=null;
var _TW_STEP_MS=79;     // 글자당 ms. 약 12.7자/초. 사용자 요구로 기존 95ms 대비 20% 빠르게(95÷1.2≈79).
var _twDotsShownAt=0;   // 점 3개(⋮) 등장 시각 — 등장 후 ~800ms 정지하여 사용자가 점을 인지하게 함.
var _TW_DOTS_PAUSE_MS=800;
// 순차(sequential) 진행. DOM 순서대로 한 요소가 끝나야 다음 요소가 시작.
// 추가: 카드 도형 자체도 행(row) 단위로 등장. 그 행 카드의 타이핑이 시작될 때 도형 reveal.
// 사용자 요구: "한 줄 한 줄 사람이 직접 쓰듯 — 위에서 아래로 순서대로. 도형도 미리 안 보이고 글자랑 같이 등장".
function _twTick(){
  if(paused) return;  // 일시정지 중에는 타자기도 멈춰 화면을 그대로 고정.
  var els=document.querySelectorAll('span.tw[data-tw]');
  // [1차 패스] 상태 동기화 + 섹션 진행 분석 (상단 완료 / 하단 시작 여부)
  var hasTop=false, hasBot=false, topComplete=true, anyBotStarted=false;
  for(var i=0;i<els.length;i++){
    var el=els[i];
    var key=el.getAttribute('data-twk');
    var full=el.getAttribute('data-tw')||'';
    var st=_twState[key];
    if(!st){ st={shown:0,target:full}; _twState[key]=st; }
    if(st.target!==full){ st.target=full; if(st.shown>full.length) st.shown=full.length; }
    var card=el.closest?el.closest('.cmcard'):null;
    if(card){
      var sec=card.getAttribute('data-cmsec')||'';
      if(sec==='top'){ hasTop=true; if(st.shown<full.length) topComplete=false; }
      if(sec==='bot'){ hasBot=true; if(st.shown>0) anyBotStarted=true; }
    }
  }
  // [점 3개 visibility] 상단 완료 시점에 등장 → ~800ms 정지 후 하단 시작
  var shouldShowDots=hasTop && hasBot && topComplete;
  var dotsEl=document.querySelector('.cmdots');
  if(dotsEl){
    if(shouldShowDots){
      if(dotsEl._cmVis!==true){ dotsEl._cmVis=true; dotsEl.style.opacity='1'; dotsEl.style.visibility='visible'; if(!_twDotsShownAt) _twDotsShownAt=Date.now(); }
    } else {
      if(dotsEl._cmVis!==false){ dotsEl._cmVis=false; dotsEl.style.opacity='0'; dotsEl.style.visibility='hidden'; }
    }
  }
  var pauseActive=(shouldShowDots && !anyBotStarted && _twDotsShownAt>0 && (Date.now()-_twDotsShownAt)<_TW_DOTS_PAUSE_MS);
  // [2차 패스] 첫 미완료 요소 1글자 전진 + DOM 동기화 + 카드 행 visibility
  var advanced=false, maxStartedRow=-1;
  for(var j=0;j<els.length;j++){
    var el2=els[j];
    var key2=el2.getAttribute('data-twk');
    var full2=el2.getAttribute('data-tw')||'';
    var st2=_twState[key2];
    var card2=el2.closest?el2.closest('.cmcard'):null;
    var sec2='', row2=-1;
    if(card2){ sec2=card2.getAttribute('data-cmsec')||''; row2=parseInt(card2.getAttribute('data-cmrow')||'-1',10); }
    // 정지 중에는 하단 첫 카드 시작 차단 (상단 완료 후 ~800ms 점 노출)
    if(!advanced && st2.shown<full2.length){
      if(pauseActive && sec2==='bot' && st2.shown===0){
        /* skip — 정지 */
      } else {
        st2.shown++;
        advanced=true;
      }
    }
    if(card2 && row2>=0 && st2.shown>0 && row2>maxStartedRow) maxStartedRow=row2;
    var sig;
    if(st2.shown===0){
      sig='e';
      if(el2._twLast!==sig){ el2._twLast=sig; el2.innerHTML=''; }
    } else if(st2.shown<full2.length){
      sig='p:'+st2.shown+':'+full2.length;
      if(el2._twLast!==sig){ el2._twLast=sig; el2.innerHTML=esc(full2.slice(0,st2.shown))+'<span class="tw-caret"></span>'; }
    } else {
      sig='d:'+full2;
      if(el2._twLast!==sig){ el2._twLast=sig; el2.innerHTML=esc(full2); }
    }
  }
  // [카드 visibility] 행 인덱스 <= maxStartedRow 인 카드만 노출.
  // 하단 시작 시 상단은 모두 보이도록 보정 (anyBotStarted → 상단 카드도 강제 visible).
  var cards=document.querySelectorAll('.cmcard');
  for(var k=0;k<cards.length;k++){
    var c=cards[k];
    var r=parseInt(c.getAttribute('data-cmrow')||'-1',10);
    var s=c.getAttribute('data-cmsec')||'';
    var show=(r>=0 && r<=maxStartedRow) || (s==='top' && anyBotStarted);
    if(show){
      if(c._cmVis!==true){ c._cmVis=true; c.style.opacity='1'; c.style.visibility='visible'; }
    } else {
      if(c._cmVis!==false){ c._cmVis=false; c.style.opacity='0'; c.style.visibility='hidden'; }
    }
  }
  // [twrow visibility] 2~6단계 모달의 label row 등 — 내부 twSpan 의 shown>0 이면 행 reveal.
  // 사용자 요구: "2단계도 1단계 방식과 같이" — 행 단위로 등장.
  var twrows=document.querySelectorAll('.twrow');
  for(var t=0;t<twrows.length;t++){
    var rw=twrows[t];
    var rspans=rw.querySelectorAll('span.tw[data-tw]');
    var anyStarted=false;
    for(var u=0;u<rspans.length;u++){
      var rk=rspans[u].getAttribute('data-twk');
      var rst=_twState[rk];
      if(rst && rst.shown>0){ anyStarted=true; break; }
    }
    if(anyStarted){
      if(rw._twrVis!==true){ rw._twrVis=true; rw.style.opacity='1'; rw.style.visibility='visible'; }
    } else {
      if(rw._twrVis!==false){ rw._twrVis=false; rw.style.opacity='0'; rw.style.visibility='hidden'; }
    }
  }
  // 타자기가 한 글자라도 전진하면 분석 박스를 바닥으로 추적 → '현재 작성 중인 줄'이 항상 보이게.
  if(advanced) _modalScrollFollow();
}
// 실시간 분석 박스(#modal-scroll)가 '지금 써지고 있는 줄'을 따라가게 함.
//   [흔들림(jitter) 수정] 이전 구현은 매 글자(약 95ms)마다 caret.scrollIntoView({block:'end'}) 를 호출했다.
//   캐럿(.tw-caret)은 깜빡이는 inline 요소라 글자 추가 reflow 마다 위치가 미세 재계산되고, scrollIntoView 는
//   #modal-scroll 뿐 아니라 바깥 window 까지 스크롤시켜(게다가 .modal-card zoom:.6 와 상호작용) 위아래로 튀었다.
//   → 해결: (1) window 는 절대 건드리지 않고 sc.scrollTop 만 제어.
//          (2) 데드존 — 캐럿이 영역 하단 여백(keepBand) 위에 편안히 보이는 동안엔 아예 스크롤하지 않음
//              → 같은 줄을 타이핑하는 내내 화면이 전혀 안 움직인다(흔들림 0).
//          (3) 캐럿이 그 아래로 내려가 가려질 때만 한 번 이동 + CSS scroll-behavior:smooth 로 부드럽게 미끄러짐.
//          (4) 사용자가 위로 스크롤하면 추적 중단(읽기 방해 금지). zoom 은 캐럿으로 동적 역산해 보정.
//   ⚠️ 바닥(scrollHeight)으로 스크롤하면 안 됨: G1 컬럼 카드는 visibility:hidden 으로 '공간만 차지'하는
//   미작성 카드가 하단에 깔려 있어, 바닥으로 가면 빈 칸만 보이고 정작 현재 작성 줄이 화면 밖으로 밀린다.
function _modalScrollFollow(){
  var sc=document.getElementById('modal-scroll');
  if(!sc) return;
  var caret=sc.querySelector('.tw-caret');
  if(!caret){
    // 캐럿이 없으면(타이핑 시작 전 등) 이미 바닥 근처일 때만 바닥 추적.
    var gap=sc.scrollHeight-sc.clientHeight-sc.scrollTop;
    if(gap<120) sc.scrollTop=sc.scrollHeight;
    return;
  }
  var scR=sc.getBoundingClientRect();
  var cR=caret.getBoundingClientRect();
  // 사용자가 위로 스크롤해 캐럿이 영역 위로 사라졌으면 추적 중단.
  if(cR.bottom<scR.top-4) return;
  // zoom 보정: rect 는 화면(zoom 적용)px, scrollTop 은 레이아웃 px. 누적 zoom 을 캐럿 높이로 역산.
  var zoom=(caret.offsetHeight>0&&cR.height>0)?(cR.height/caret.offsetHeight):1;
  if(!(zoom>0.05)) zoom=1;
  // 캐럿을 영역 하단에서 keepBand(30%) 만큼 띄운 지점에 유지 → 그 위에선 움직이지 않는 데드존.
  var keepBand=scR.height*0.30;
  var delta=cR.bottom-(scR.bottom-keepBand);  // +면 캐럿이 데드존 아래로 내려가 곧 가려짐
  if(delta<=6) return;                         // 데드존 안 → 흔들림 없이 그대로 둠
  var maxTop=sc.scrollHeight-sc.clientHeight;
  var next=sc.scrollTop+delta/zoom;
  sc.scrollTop=(next>maxTop)?maxTop:next;      // CSS scroll-behavior:smooth 가 부드럽게 이동
}
function _twStart(){ if(_twTimer) return; _twTimer=setInterval(_twTick,_TW_STEP_MS); }
// 모달 내 모든 타자기 요소가 완료됐는지 확인. 분석 완료여도 타이핑 끝나기 전엔 다음 단계로 못 넘어가도록.
// 버그픽스: document 전체 querySelectorAll 사용 시 body(컬럼의미, 도메인카드 등)의 span 이 포함돼
//   body span 이 계속 새로 생성될 때 _twAllDone()=false 고착 → _twAllDoneAt 영구 리셋 → _typingHoldComplete()=false
//   → 모달 영구 stuck. #modal-insight 범위로만 제한.
function _twAllDone(){
  var _mi=document.getElementById('modal-insight');
  var els=_mi?_mi.querySelectorAll('span.tw[data-tw]'):[];
  if(!els.length) return false;  // 아직 요소 자체가 안 만들어짐(데이터 미도착) → 미완료로 간주
  for(var i=0;i<els.length;i++){
    var key=els[i].getAttribute('data-twk');
    var full=els[i].getAttribute('data-tw')||'';
    var st=_twState[key];
    if(!st || st.shown<full.length) return false;
  }
  // 9+ 컬럼 케이스: 점 3개 정지(_TW_DOTS_PAUSE_MS) 도 지나야 완료로 인정
  var dotsEl=document.querySelector('.cmdots');
  if(dotsEl && _twDotsShownAt>0 && (Date.now()-_twDotsShownAt)<_TW_DOTS_PAUSE_MS) return false;
  return true;
}
// 숫자 표시 헬퍼 — 부동소수점은 소수점 3자리, 정수는 그대로, 문자열은 원본
function fmtNum(v){
  if(v==null) return '';
  const n=Number(v);
  if(!Number.isFinite(n)) return String(v);
  if(Number.isInteger(n)) return String(n);
  return n.toFixed(3);
}
function fmtTime(s){ s=Math.max(0,Math.round(s)); const m=Math.floor(s/60), ss=s%60; return m+':'+(ss<10?'0':'')+ss; }
function curGate(){
  const g=(gateData.gate)||(status.current_gate);
  if(!(g && /^G[2-6]$/.test(g))) return null;
  // '1단계 분석중 → 2단계 분석중' 조기 전환 버그 수정.
  //   data_diagnosis 가 gate_direction(분석 방향 카드 생성, ~55초) 진입 직전
  //   gate_data 에 gate:"G2" + g2_pending=True + proposals:[] 를 미리 써둔다. 이 구간은 '실제론
  //   1단계 마무리(분석 방향 생성) 중'인데, curGate()가 'G2'를 반환하면 analyzing()=false·frontier=1
  //   이 되어 보여줄 카드도 없이 step 2('2단계 분석중')로 조기 전환된다. proposals·topic 이 하나도
  //   없으면 G2 로 보고하지 않아 step 1('1단계 분석중')을 유지하고, 실제 카드가 도착하면 정상 전환한다.
  if(g==='G2' && gateData.g2_pending
     && !(gateData.proposals||[]).filter(function(p){return !p.is_custom;}).length
     && !(gateData.topic_proposals||[]).length) return null;
  return g;
}
function hasResults(){ return !!((gateData.output_paths && Object.keys(gateData.output_paths).length) || gateData.insights || gateData.eval_result || gateData.best_model); }
function isFailed(){ return (gateData.pipeline_status==='failed') || (status.status==='failed'); }
function isCompleted(){
  // 재실행 대기 중에는 직전 완료(stale)를 완료로 보지 않는다.
  //   (완료된 job 에서 6단계로 돌아와 산출물을 추가 생성할 때, 새 실행이 시작되기 전의
  //    옛 'completed' 에 latch 돼 7단계로 점프·옛 산출물 고착되던 버그 방지.)
  if(_awaitingResume) return false;
  // 백엔드 status 를 우선 — 세 번째 fallback 조건은 G6 이후 최종 결과가 모두 갖춰진 경우만 허용.
  // (jobId && !curGate() && hasResults()) 만으로는 분석 중간에도 true 가 되어
  // clearState() 가 호출되므로, 반드시 pipeline_status 확인을 추가한다.
  if(['completed','succeeded','success'].includes(status.status)) return true;
  if(gateData.pipeline_status==='completed') return true;
  return false;
}
function analyzing(){ return !!(jobId && !curGate() && !atDiagnosis() && !isCompleted() && !isFailed()); }
// ── 1단계 데이터 진단 화면 ─────────────────────────────────────
// 지금 답을 기다리는 진단. 방금 보낸 답의 결과가 아직 안 왔으면(회차가 그대로면) null.
function waitingDiagnosis(){
  const d=gateData.diagnosis;
  return (gateData.gate==='G1' && d && (d.round||0)>_diagSentRound) ? d : null;
}
function atDiagnosis(){ return !!(jobId && !isFailed() && waitingDiagnosis()); }
// 화면에 그릴 진단 — 기다리는 것, 또는 뒤 단계에서 1단계로 되돌아왔을 때의 마지막 결과.
function shownDiagnosis(){
  if(!jobId) return null;
  return waitingDiagnosis() || (_suppressG1Advance ? (gateData.diagnosis||(gateCache.G1||{}).diagnosis||null) : null);
}
function diagChanged(){ return Object.keys(diagAnswers).length>0; }
function diagNoAi(d){ const a=(d||{}).agent||{}; return !!a.cut || /^(offline|failed)$/.test(a.status||''); }   // AI 진단을 마치지 못했다
function diagHas(v){ return Array.isArray(v) ? v.length>0 : v!=null; }   // 여러 개 고르는 질문에서 아무것도 고르지 않은 것은 답이 아니다
function diagUnanswered(d){
  return (d.questions||[]).filter(function(q){ return q.blocking && !diagHas(diagPicked(q,d)); });
}
function diagReady(d){
  const lv=(d.verdict||{}).level;
  if(diagNoAi(d) && lv!=='reject' && !!waitingDiagnosis()) return true;   // 질문에 답하기 전에도 다시 진단할 수 있다
  if(diagUnanswered(d).length) return false;
  return diagChanged() || ((lv==='pass'||lv==='caution') && !!waitingDiagnosis());
}
function diagPicked(q, d){
  if(diagAnswers[q.id]!=null) return diagAnswers[q.id];
  if(q.answer!=null) return q.answer;
  if(q.blocking) return null;   // 꼭 답해야 하는 질문은 직접 고르기 전까지 비워 둔다(추천은 글로만 표시)
  if(q.id==='target') return (d.target||{}).name;
  return q.default;
}
function diagToggle(key){ diagOpen[key]=!diagOpen[key]; render(); }
function diagActions(s){
  return (s.actions||[]).map(function(a){ return a.label+(a.on?' ('+a.on+')':'')+(a.ok?'':' — 다시 확인'); }).join(' · ');
}
function diagFold(key, title, inner){
  return '<div class="dgfold"><button class="dgfoldbtn" onclick="diagToggle(&quot;'+key+'&quot;)" aria-expanded="'+(!!diagOpen[key])+'">'
    +(diagOpen[key]?'▾ ':'▸ ')+esc(title)+'</button>'+(diagOpen[key]?'<div class="dgfoldin">'+inner+'</div>':'')+'</div>';
}
function diagAnswerText(q, d){
  const v=diagPicked(q,d); if(q.blocking ? !diagHas(v) : v==null) return null;
  if(q.kind==='text') return v==='unknown'?'뜻을 모름 — 값만 보고 진단':v;
  const name=function(x){ const o=q.options.find(function(o){return o.value===x;}); return o?o.label:x; };
  return Array.isArray(v) ? (v.map(name).join(', ')||'없음') : name(v);
}
// ── 사람에게 묻는 팝업 ─────────────────────────────────────────
// AI 가 먼저 스스로 정하고, AI 도 정하지 못한 것이 있을 때만 바로 뜬다 — 조사 전이거나 조사가 끝난 뒤.
// 고른 답은 diagAnswers 에 모아 두었다가 마지막 쪽에서 한꺼번에 보낸다.
let askKey=null, askPages=[], askAt=0, askOpen=false, askAll=false;
function askSource(){
  if(cur!==0 || !jobId || busy || isFailed()) return null;
  const d=waitingDiagnosis();
  if(d) return {key:jobId+':'+d.round, d:d};
  return _suppressG1Advance&&askAll&&shownDiagnosis() ? {key:jobId+':past', d:shownDiagnosis()} : null;
}
const ASK_TOGETHER={
  code:['값 대신 적은 표시인가요?','아래 값은 실제 값이 아니라 무응답·재지 않음을 뜻하는 표시일 수 있습니다. 표시를 값으로 쓰면 평균과 관계가 틀어집니다.'],
  leak:['예측하기 전에 이미 아는 값인가요?','아래 열은 예측하는 시점에는 아직 모르는 값일 수 있습니다. 결과가 나온 뒤에 적는 값이면 실제로 예측할 때는 쓸 수 없습니다.'],
  meaning:['이 열들은 무엇을 적은 것인가요?','이름만으로는 무슨 값인지 알 수 없는 열입니다. 뜻을 적어 주시면 있을 수 없는 값이나 나중에 적는 값을 더 찾아낼 수 있습니다. 모르는 열은 비워 두세요.'],
  range:['있을 수 없는 값인가요?','아래 값은 잘못 적은 것일 수 있습니다. 실제로 있을 수 있는 값인지 골라 주세요.'],
  entity:['같은 값이 반복되는 열은 무엇인가요?','같은 사람·설비의 기록이 여러 행이면, 그 대상을 외워서 맞힌 점수가 실력처럼 보입니다.'],
  pii:['개인정보인가요?','개인정보로 보여 가리고 분석에서 뺐습니다. 직급·지역 같은 분류 값이면 알려 주세요.'],
  number:['숫자 열인가요?','숫자와 글자가 섞여 있습니다. 글자로 두면 크기를 비교하지 못합니다.']};
const ASK_ALL=['code','range','pii'];   // 한 번에 같은 답을 골라도 되는 종류 — 나머지는 열마다 답이 다르다
function askBuild(src, all){
  const d=src.d, lv=(d.verdict||{}).level, qs=d.questions||[];
  if(lv==='reject') return [];
  const row=function(q){ return all && q.by==='ai' && q.kind!=='text' && q.id!=='target'; };   // AI 가 정한 것은 질문마다 넘기지 않고 한 쪽에 모아 보인다
  const must=qs.filter(function(q){ return q.blocking && !row(q) && (all || q.confirm || !diagHas(diagPicked(q,d))); });
  const pages=must.filter(function(q){ return !ASK_TOGETHER[q.group]; })
    .sort(function(a,b){ return (b.id==='target')-(a.id==='target'); })
    .map(function(q){ return {kind:'one', ids:[q.id]}; });
  Object.keys(ASK_TOGETHER).forEach(function(g){   // 같은 종류의 질문은 한 쪽에 모은다
    const ids=must.filter(function(q){ return q.group===g; }).map(function(q){ return q.id; });
    if(ids.length) pages.push({kind:ids.length>1||g==='meaning'?g:'one', ids:ids});
  });
  const turn=function(p){ return Math.min.apply(null, must.filter(function(q){ return p.ids.indexOf(q.id)>=0; }).map(function(q){ return q.phase||9; })); };
  pages.sort(function(a,b){ return turn(a)-turn(b); });   // 앞 차례의 답이 뒤 질문을 돕는다 — 열의 뜻을 먼저, 정답에 달린 것을 나중에
  const rest=qs.filter(function(q){ return row(q) || !q.blocking && (all || q.confirm); });   // AI 가 정한 것은 '바꾸기'를 눌렀을 때만 보인다
  if(rest.length && !diagNoAi(d)) pages.push({kind:'check', ids:rest.map(function(q){return q.id;})});
  return pages;
}
function askShow(){ askAll=true; const src=askSource(); if(!src) return; askPages=askBuild(src,true); askKey=src.key; askAt=0; askOpen=askPages.length>0; render(); askFocus(); }
function askLater(){ askOpen=false; askAll=false; render(); const b=document.getElementById('askAgainBtn'); if(b) b.focus(); }
function askFocus(){ const c=document.querySelector('#askOverlay .askcard'); if(c) c.focus(); }
function askQuestion(id){ const src=askSource(); return src ? (src.d.questions||[]).find(function(q){return q.id===id;}) : null; }
function askNewTarget(d){ return !!(diagAnswers.target && (d.target||{}).name && diagAnswers.target!==d.target.name); }
function askRows(page, d){   // 예측할 열을 바꿨으면 그 열에 달린 확인은 새 조사 뒤에 다시 묻는다
  return page.ids.filter(function(id){ return !(page.kind==='check' && askNewTarget(d) && (askQuestion(id)||{}).by_target); });
}
let askTurned=0;   // 쪽이 넘어간 때 — 두 번 누른 것이 다음 질문의 답이 되지 않게 잠깐 받지 않는다
function askPick(k, oi){
  if(Date.now()-askTurned<400) return;
  const page=askPages[askAt], q=page&&askQuestion(page.ids[k]); if(!q) return;
  const v=q.options[oi].value, src=askSource();
  if(q.kind==='multi'){
    let now=(diagPicked(q,src.d)||[]).slice(); const at=now.indexOf(v);
    if(at>=0) now.splice(at,1);
    else now=v==='__none__' ? [v] : now.filter(function(x){ return x!=='__none__'; }).concat([v]);   // '없습니다'와 열은 함께 고를 수 없다
    diagAnswers[q.id]=now;
  } else diagAnswers[q.id]=v;
  const next=page.kind==='one' && q.kind!=='multi' && askAt<askPages.length-1;
  if(next){ askAt++; askTurned=Date.now(); }
  saveState(); render(); if(next) askFocus();
}
function askPickAll(oi){ askPages[askAt].ids.forEach(function(id){ const q=askQuestion(id); if(q) diagAnswers[id]=q.options[oi].value; }); saveState(); render(); }
// 적는 칸 — 적는 동안 화면을 다시 그리지 않게 값만 담아 둔다(한글 조합이 끊기지 않게)
function askType(k, text){ const q=askQuestion(askPages[askAt].ids[k]); if(q) diagAnswers[q.id]=text.trim()||'unknown'; }
function askFill(el){   // 적어 둔 글을 칸에 되돌려 놓는다
  const src=askSource(), page=askPages[askAt]; if(!src||!page) return;
  el.querySelectorAll('.dgtext').forEach(function(box){ const q=askQuestion(page.ids[+box.getAttribute('data-k').slice(1)]), v=q&&diagPicked(q,src.d); box.value=v==null||v==='unknown'?'':v; });
}
function askBlank(d){   // 비워 둔 채 넘어간 칸은 '모름'이라는 답이다
  askPages[askAt].ids.forEach(function(id){ const q=askQuestion(id); if(q && q.kind==='text' && diagPicked(q,d)==null) diagAnswers[id]='unknown'; });
}
let askMore={};   // 긴 목록을 펼친 질문
function askShowMore(id){ askMore[id]=true; render(); }
function askGo(step){ const src=askSource(); if(step>0&&src) askBlank(src.d); askTurned=Date.now(); saveState(); askAt+=step; render(); askFocus(); }
function askDone(){
  const src=askSource(); if(!src) return;
  askBlank(src.d); saveState();
  // 직접 고른 것만 사람의 답으로 보낸다. 미리 골라 두고 다시 보인 것(confirm)은 바꾸지 않았어도 본 대로 보낸다
  askPages.forEach(function(p){
    askRows(p,src.d).forEach(function(id){ const q=askQuestion(id); if(q && q.confirm && diagHas(diagPicked(q,src.d))) diagAnswers[id]=diagPicked(q,src.d); });
  });
  const past=!waitingDiagnosis() && !diagChanged();   // 지나온 진단을 보기만 했다 — 다시 진단하지 않는다
  askAll=false;
  if(past){ askOpen=false; render(); return; }
  doResume();
}
function askQuick(q, v){ return v===q.default||v==='unknown'||v==='__none__'; }   // 긴 목록을 펼치지 않고 바로 누를 답
function askOptions(q, k, d){
  if(q.kind==='text') return '<input class="dgtext" type="text" maxlength="60" data-k="t'+k+'" aria-label="'+attrEsc(q.title)+'" placeholder="예: 나이, 결제 금액 (모르면 비워 두세요)" oninput="askType('+k+',this.value)" onchange="saveState()">';
  const picked=diagPicked(q,d), isOn=function(v){ return q.kind==='multi' ? (picked||[]).indexOf(v)>=0 : picked===v; };
  const label=function(o){ return esc(o.label)+(q.blocking&&q.default!=null&&o.value===q.default?' · 추천':''); };
  const button=function(o,j){
    return '<button class="dgopt'+(isOn(o.value)?' on':'')+(q.kind==='multi'&&o.value==='__none__'?' none':'')+'" data-k="o'+k+'-'+j+'" aria-pressed="'+isOn(o.value)+'" onclick="askPick('+k+','+j+')">'+(isOn(o.value)?'✓ ':'')+label(o)+'</button>';
  };
  if(q.kind!=='multi' && q.options.length>6){
    // 추천과 '모르겠습니다'는 목록을 펼치지 않고 바로 누를 수 있게 꺼내 둔다
    const quick=q.blocking?q.options.map(function(o,j){ return askQuick(q,o.value)?button(o,j):''; }).join(''):'';
    const inList=picked!=null&&!(q.blocking&&askQuick(q,picked));
    return (quick?'<div class="askopts">'+quick+'</div>':'')+'<select class="dgsel" data-k="s'+k+'" aria-label="'+attrEsc(q.title)+'" onchange="askPick('+k+',+this.value)">'
      +(inList?'':'<option value="" selected disabled>'+(quick?'다른 것 고르기':'골라 주세요')+'</option>')
      +q.options.map(function(o,j){ return '<option value="'+j+'"'+(inList&&isOn(o.value)?' selected':'')+'>'+label(o)+'</option>'; }).join('')+'</select>';
  }
  if(q.kind==='multi' && q.options.length>15 && !askMore[q.id]){   // 앞의 것과 이미 고른 것만 먼저 보인다
    const shown=q.options.map(function(o,j){ return j<=12||isOn(o.value)?button(o,j):''; }), hidden=shown.filter(function(x){ return !x; }).length;
    if(hidden) return shown.join('')+'<button class="dgopt more" data-k="more'+k+'" onclick="askShowMore(&quot;'+attrEsc(q.id)+'&quot;)">나머지 '+hidden+'개 보기</button>';
  }
  return q.options.map(button).join('');
}
function askAi(q){   // AI 가 그렇게 본 이유, 또는 정하지 못한 이유
  return q.ai_why ? '<div class="askai">'+(q.by==='ai'?'🤖 AI 가 정한 이유: ':'🤖 ')+esc(q.ai_why)+'</div>' : '';
}
function askHtml(src){
  const d=src.d, page=askPages[askAt], last=askAt===askPages.length-1;
  const qs=askRows(page,d).map(askQuestion).filter(Boolean);
  if(!qs.length) return '';   // 그 사이에 사라진 질문
  const ready=qs.every(function(q){ return !q.blocking || q.kind==='text' || diagHas(diagPicked(q,d)); });
  let body=errMsg?'<div class="askerr">⚠ '+esc(errMsg)+'</div>':'';
  if(page.kind==='one'){
    const q=qs[0], opts=askOptions(q,0,d);
    body+='<h2 class="asktitle" id="askTitle">'+esc(q.title)+'</h2><div class="askwhy">'+esc(q.why)+'</div>'+askAi(q)+(q.kind!=='multi'&&q.options.length>6?opts:'<div class="askopts'+(q.kind==='multi'?' pick':'')+'">'+opts+'</div>');
  } else {
    const many=ASK_TOGETHER[page.kind];
    body+='<h2 class="asktitle" id="askTitle">'+(many?many[0]:waitingDiagnosis()?'이대로 진행할까요?':'바꿀 것이 있나요?')+'</h2><div class="askwhy">'
      +(many?many[1]
        :askNewTarget(d)?'예측할 열을 바꾸면 AI 가 새 열에 맞춰 다시 조사합니다.':'지금은 아래처럼 보고 있습니다. 다른 것만 바꿔 주세요.')+'</div>'
      +(ASK_ALL.indexOf(page.kind)>=0?'<div class="askalls">'+[0,1].map(function(j){ return '<button class="dgopt" data-k="all'+j+'" onclick="askPickAll('+j+')">모두: '+esc(qs[0].options[j].label)+'</button>'; }).join('')+'</div>':'');
    body+=qs.map(function(q){
      const opts=askOptions(q,page.ids.indexOf(q.id),d), need=q.blocking&&q.kind!=='text'&&!diagHas(diagPicked(q,d));
      return '<div class="askrow'+(need?' need':'')+'"><div class="t">'+esc(many?q.column:q.title)+'</div><div class="w">'+esc(many?q.reason:q.why)+(q.kind==='multi'?' (여러 개 고를 수 있습니다)':'')+'</div>'+askAi(q)+'<div class="dgopts">'+opts+'</div></div>';
    }).join('');
  }
  return '<div class="askcard" role="dialog" aria-modal="true" aria-labelledby="askTitle" tabindex="-1">'
    +'<div class="askhead"><span>'+(diagNoAi(d)?'AI 연결이 끊겨 정하지 못한 것입니다':askAll&&!diagUnanswered(d).length?'AI 가 정한 것을 바꿀 수 있습니다':d.before_ai?'AI 가 스스로 정하지 못했습니다. 답해 주시면 조사를 시작합니다':'AI 가 스스로 정하지 못한 것입니다')+'</span>'
    +(askPages.length>1?'<span class="askdots" role="img" aria-label="'+askPages.length+'개 중 '+(askAt+1)+'번째">'+askPages.map(function(_,i){return '<i class="'+(i<=askAt?'on':'')+'"></i>';}).join('')+'</span>':'')+'</div>'
    +'<div class="askbody">'+body+'</div>'
    +'<div class="askfoot"><button class="later" data-k="later" onclick="askLater()"'+(!waitingDiagnosis()&&!diagChanged()?' hidden':'')+'>'+(askAll?'닫기':'나중에 답하기')+'</button><span class="sp"></span>'
    +(askAt>0?'<button data-k="prev" onclick="askGo(-1)">← 이전</button>':'')
    +(last?'<button class="go" data-k="go" '+(ready?'':'disabled ')+'onclick="askDone()">'+(!waitingDiagnosis()?(diagChanged()?'바꾼 답으로 다시 진단 ▸':'닫기'):page.kind==='check'?'이대로 진행 ▸':'답 보내기 ▸')+'</button>'
      :'<button class="go" data-k="next" '+(ready?'':'disabled ')+'onclick="askGo(1)">다음 →</button>')+'</div></div>';
}
function askSeen(){ return askPages[askAt].ids.filter(askQuestion).join('|')+'/'+(errMsg||''); }   // 이 쪽에 보이는 것 — 바뀌지 않았으면 적는 동안 다시 그리지 않는다
function updateAsk(){
  const el=document.getElementById('askOverlay'); if(!el) return;
  const src=askSource();
  let opened=false;
  if(src && askKey!==src.key){   // 새 질문이 왔다 — 이미 답한 것은 빼고 바로 띄운다
    askKey=src.key; askPages=askBuild(src,false); askAt=0; askAll=false; opened=askOpen=askPages.length>0 && !diagNoAi(src.d);   // AI 연결이 끊겼으면 묻지 않고 다시 진단하게 한다
  }
  if(src && askOpen && askPages[askAt] && !askPages[askAt].ids.some(askQuestion)){   // 보던 질문이 사라졌다
    askPages=askBuild(src,false); askAt=0; askOpen=askPages.length>0;
  }
  if(!src || !askOpen || !askPages[askAt]){ if(el.style.display!=='none'){ el.style.display='none'; el.innerHTML=''; el._last=null; } return; }
  const html=askHtml(src), typing=el.contains(document.activeElement) && document.activeElement.classList.contains('dgtext');
  if(el._last!==html && !(typing && el._page===askKey+'/'+askAt && el._shown===askSeen())){
    const inside=el.contains(document.activeElement), k=inside&&document.activeElement.getAttribute('data-k');
    const old=el.querySelector('.askbody'), top=old?old.scrollTop:0, page=askKey+'/'+askAt, same=el._page===page;
    el._last=html; el._page=page; el._shown=askSeen(); el.innerHTML=html; askFill(el);
    if(same) el.querySelector('.askbody').scrollTop=top;
    const back=k&&el.querySelector('[data-k="'+k+'"]'); if(back&&same) back.focus({preventScroll:true}); else if(inside) askFocus();
  }
  if(el.style.display!=='flex') el.style.display='flex';
  if(opened) askFocus();
}
document.addEventListener('keydown', function(e){
  const el=document.getElementById('askOverlay'); if(!el || el.style.display==='none') return;
  if(e.key==='Escape'){ e.preventDefault(); askLater(); return; }
  if(e.key!=='Tab') return;   // 팝업 밖으로 초점이 나가지 않게 한다
  const f=Array.from(el.querySelectorAll('button:not([disabled]),select,input')), first=f[0], end=f[f.length-1], now=document.activeElement;
  if(!first) return;
  if(!el.contains(now) || (e.shiftKey && (now===first || now.classList.contains('askcard')))){ e.preventDefault(); (e.shiftKey?end:first).focus(); }
  else if(!e.shiftKey && now===end){ e.preventDefault(); first.focus(); }
});
const DIAG_LOOK={pass:['✅','#1f7a52','#eefbf4','분석할 수 있는 자료입니다.'],caution:['⚠️','#9a6200','#fff8e8','분석할 수 있지만 조심해서 읽어야 합니다.'],
  hold:['✋','#1f4e8c','#eef4fd','질문에 답해 주시면 이어서 판정합니다.'],reject:['⛔','#b3261e','#fdf0ef','이 자료로는 분석할 수 없습니다.']};
const DIAG_AI={offline:'AI 에게 연결하지 못했습니다. AI 연결을 확인한 뒤 아래 「다시 진단」을 눌러 주세요. 지금 보이는 것은 계산으로 확인한 결과입니다.',
  failed:'AI 가 조사를 끝내지 못했습니다. 아래 「다시 진단」을 눌러 주세요. 지금 보이는 것은 계산 결과와 그때까지 확인한 것입니다.',
  cut:'AI 가 조사는 마쳤지만, 남은 것을 정하다가 연결이 끊겼습니다. 아래 「다시 진단」을 누르면 남은 것부터 이어서 정합니다.',
  out_of_steps:'AI 가 정해진 횟수 안에 조사를 끝내지 못했습니다. 확인한 것만 보여 드립니다.'};
// 1단계를 멈추지 않고 지나왔을 때, AI 가 무엇을 정했는지 2단계 화면에서 바로 볼 수 있게 한다
function diagNotice(){
  const d=gateData.diagnosis||(gateCache.G1||{}).diagnosis; if(cur!==1 || !d || d.passed==null) return '';
  const n=(d.questions||[]).filter(function(q){ return q.by==='ai'; }).length, care=(d.findings||[]).filter(function(f){ return f.level==='strong'; });
  return '<div class="dgauto"><span>1단계 데이터 진단 <b>'+esc((d.verdict||{}).label||'통과')+'</b>'+((d.target||{}).name?' · 예측할 값 <b>'+esc(d.target.name)+'</b>':'')
    +(n?' · AI 가 스스로 정한 것 <b>'+n+'개</b>':'')+(care.length?'<br>조심해서 볼 점: '+care.slice(0,2).map(function(f){ return esc(f.text); }).join(' ')+(care.length>2?' 외 '+(care.length-2)+'개':''):'')+'</span><button class="dgopt" onclick="diagBack()">보기 · 바꾸기</button></div>';
}
function diagBack(){ _suppressG1Advance=true; cur=0; follow=false; paused=false; render(); }
function diagnosisScreen(d){
  const v=d.verdict||{}, look=DIAG_LOOK[v.level]||DIAG_LOOK.hold, ag=d.agent||{}, rep=ag.report||{}, t=d.table||{}, tg=d.target||{};
  let h='<div class="ahdr"><h2>데이터 진단 결과</h2><div class="en">G1 — Data Diagnosis</div></div>';
  h+='<div class="dgverdict" style="border-color:'+look[1]+';background:'+look[2]+'"><div class="dgvt" style="color:'+look[1]+'">'+look[0]+' '+esc(v.label||'')+' <span>'+(v.level==='hold'&&diagNoAi(d)?'AI 진단을 마쳐야 다음 단계로 갈 수 있습니다.':d.stopped_by_answer?'답해 주신 내용으로는 지금 분석할 수 없습니다. 답을 바꾸거나 자료를 고쳐 다시 올려 주세요.':d.before_ai?'답해 주시면 AI 가 조사를 시작합니다.':look[3])+'</span></div>'
    +((v.reasons||[]).length?'<ul>'+v.reasons.map(function(r){return '<li>'+esc(r)+'</li>';}).join('')+'</ul>':'')
    +(v.level==='reject'?'<div style="margin-top:16px"><button class="dgopt on" id="startOverBtn" onclick="resetAll()">📁 처음으로 돌아가 다른 파일 올리기</button></div>':'')+'</div>';
  const aiNote=v.level==='reject'&&diagNoAi(d)?'AI 조사를 마치지 못해, 계산으로 확인한 결과만 보여 드립니다.':DIAG_AI[ag.cut?'cut':ag.status];
  if(aiNote) h+='<div class="dgnote">'+aiNote+'</div>';
  const facts=[];
  if(rep.summary) facts.push(['무슨 자료', rep.summary]);
  if(rep.row_meaning) facts.push(['한 행의 뜻', rep.row_meaning]);
  if(t.rows) facts.push(['크기', Number(t.rows).toLocaleString()+'행 × '+t.cols+'열']);
  if(tg.name) facts.push(['예측할 값', tg.name+' ('+(tg.type==='regression'?'숫자 맞히기':'종류 맞히기')+')'+(rep.target===tg.name&&rep.target_reason?' — '+rep.target_reason:'')]);
  if((d.inputs||[]).length) facts.push(['예측에 쓸 열', d.inputs.length+'개 — '+d.inputs.slice(0,8).join(', ')+(d.inputs.length>8?' …':'')]);
  const ex=(d.plan||{}).exclude||[]; if(ex.length) facts.push(['빼는 열', ex.slice(0,8).join(', ')+(ex.length>8?' …':'')]);
  if(facts.length) h+='<div class="dgfacts">'+facts.map(function(f){return '<div class="k">'+f[0]+'</div><div class="v">'+esc(f[1])+'</div>';}).join('')+'</div>';
  const qs=v.level==='reject'?[]:(d.questions||[]), left=diagUnanswered(d).length;
  const qaRow=function(q){
    const a=diagAnswerText(q,d), mine=q.by==='person'||diagAnswers[q.id]!=null;
    return '<div class="row"><div>'+(q.blocking&&a==null?'<span class="dgtag">꼭 필요</span>':'')+esc(q.title)
      +(q.ai_why&&!mine?'<div class="dgwhy">'+esc(q.ai_why)+'</div>':'')+'</div><div class="a'+(a==null?' no':'')+'">'+(a==null?'아직 답하지 않음':esc(a))+'</div></div>';
  };
  const open=function(q){ return q.blocking&&!diagHas(diagPicked(q,d)); }, byAi=function(q){ return q.by==='ai'&&diagAnswers[q.id]==null; };
  const groups=[['답이 필요한 것',qs.filter(open)],['직접 답한 것',qs.filter(function(q){ return !open(q)&&(q.by==='person'||diagAnswers[q.id]!=null); })],
    ['AI 가 스스로 정한 것',qs.filter(function(q){ return !open(q)&&byAi(q); })],
    ['기본값으로 둔 것',qs.filter(function(q){ return !open(q)&&!byAi(q)&&q.by!=='person'&&diagAnswers[q.id]==null&&diagAnswerText(q,d)!=null; })]];
  groups.forEach(function(g){ if(g[1].length) h+='<h3 class="dgh">'+g[0]+' '+g[1].length+'개</h3><div class="dgqa">'+g[1].map(qaRow).join('')+'</div>'; });
  if(qs.length) h+='<button class="dgopt" id="askAgainBtn" style="margin-top:14px" onclick="askShow()">'+(left?'질문 '+left+'개에 답하기':'정한 것 바꾸기')+'</button>';
  const fs=d.findings||[], lv={reject:0,hold:1,strong:2,caution:3};
  const big=fs.filter(function(f){return lv[f.level]!=null;}).sort(function(a,b){return lv[a.level]-lv[b.level];});
  const small=fs.filter(function(f){return f.level==='info';});
  const row=function(f){return '<li class="lv-'+esc(f.level)+'">'+esc(f.text)+(f.fix?'<div class="fx">→ '+esc(f.fix)+'</div>':'')+'</li>';};
  if(big.length) h+='<h3 class="dgh">찾은 문제</h3><ul class="dglist">'+big.map(row).join('')+'</ul>';
  if(small.length) h+=diagFold('info','참고 사항 '+small.length+'개','<ul class="dglist">'+small.map(row).join('')+'</ul>');
  if((d.assumptions||[]).length) h+=diagFold('assume','확인하지 못해 가정한 것 '+d.assumptions.length+'개','<ul class="dglist">'+d.assumptions.map(function(a){return '<li>'+esc(a)+'</li>';}).join('')+'</ul>');
  if((ag.steps||[]).length) h+=diagFold('steps','에이전트가 조사한 과정 '+ag.steps.length+'차례','<ol class="dglist">'+ag.steps.map(function(s){return '<li>'+esc(s.thought||'')+(s.actions&&s.actions.length?'<div class="fx">🔧 '+esc(diagActions(s))+'</div>':'')+'</li>';}).join('')+'</ol>');
  if((d.columns||[]).length){
    const KO={number:'숫자',category:'종류',text:'글',date:'날짜',empty:'빈 열'}, RO={input:'입력',id:'번호',target:'예측할 값',date:'날짜',constant:'값이 하나',unusable:'쓸 수 없음'}, cm=rep.column_meanings||{}, un=rep.unsure_columns||[];
    h+=diagFold('cols','열 '+d.columns.length+'개 자세히','<div class="dgtblw"><table class="dgtbl"><tr><th>열</th><th>뜻</th><th>종류</th><th>쓰임</th><th>빈 값</th><th>값의 가짓수</th></tr>'
      +d.columns.slice(0,200).map(function(c){ return '<tr><td><b>'+esc(c.name)+'</b></td><td>'+esc(cm[c.name]||'')+(un.indexOf(c.name)>=0?' <i>(확실하지 않음)</i>':'')+'</td><td>'+esc(KO[c.kind]||c.kind)+'</td><td>'+esc(c.pii?'개인정보 — 뺌':ex.indexOf(c.name)>=0?'뺌':c.name===tg.name?'예측할 값':(RO[c.role]||c.role))+'</td><td>'+(100*(c.missing||0)).toFixed(0)+'%</td><td>'+esc(c.n_unique)+'</td></tr>'; }).join('')+'</table></div>');
  }
  if(v.level!=='reject') h+='<div style="margin-top:22px"><button class="dgopt" onclick="resetAll()">📁 다른 파일 올리기</button></div>';
  return h;
}
// 이전 단계(뒤로가기) 게이트 표시. 정지 후 prev 로 지난 단계로 가면
//   분석/로딩 화면이 아니라 그 단계의 옵션 카드(첫 화면)가 떠야 한다.
//   기존엔 상위 단계 분석이 계속 도는 동안 analyzing()=true 라 캐시를 버리고 로딩을 띄웠다.
//   → 캐시에 실제 proposals(또는 G2 topic_proposals)가 있으면 분석 중이어도 그 카드를 복원한다.
//   (방금 제출한 게이트 case 는 호출부의 lastSubmittedGate 가드가 먼저 잡아 로딩을 유지하므로 영향 없음.)
function _gateBack(tg){
  const c=gateCache[tg];
  const ready=!!(c && (((c.proposals||[]).filter(function(p){return !p.is_custom;}).length) || ((c.topic_proposals||[]).length)));
  if(ready) return c;
  return analyzing()?{}:(gateCache[tg]||{});
}
// 시프트 후 (2026-06-04) 매핑:
//   백엔드 gate_code 'G2' (분석 방향) → 화면 cur=1  ←→  화면 G2 라벨
//   백엔드 gate_code 'G3' (방법론)    → 화면 cur=2  ←→  화면 G3 라벨
//   ...
//   백엔드 gate_code 'G6' (산출물)    → 화면 cur=5  ←→  화면 G6 라벨
// 즉 frontier = parseInt(gate_code[1]) - 1.
function computeFrontier(){
  if(isCompleted()){ frontier=LAST; return; }
  // 재진행 직후 stale 가드(버그3 fix): 방금 제출한 게이트(lastSubmittedGate)가
  //   있고 아직 분석 시작(analyzing)을 확인하기 전이면, 백엔드가 직전 단계의 stale 게이트를
  //   잠깐 반환해도 frontier 를 올리지 않는다. (예: 2단계 재진행 후 백엔드가 직전 4단계 G5 를
  //   잠깐 publish → cur 가 4단계로 점프하며 멈춘 단계부터 이어지던 버그.)
  if(lastSubmittedGate && !_sawAnalyzingAfterSubmit){ frontier=Math.min(frontier, cur); return; }
  const g=curGate();
  // 게이트 없음(분석 중): frontier=0 으로 리셋하면 follow=true 상태에서 cur 도 0 으로
  // snap-back 되어 업로드 화면이 잠깐 보이다 다음 게이트로 점프하는 현상 발생.
  // maxReached 를 사용해 이전 최고 단계를 유지.
  frontier = g ? (+g[1] - 1) : (jobId ? maxReached : 0);
}
async function api(path, opts){
  const r=await fetch(API+path, opts||{});
  const txt=await r.text();
  if(!r.ok) throw new Error('HTTP '+r.status+' '+txt.slice(0,180));
  return txt ? JSON.parse(txt) : {};
}
// client-side 파일 헤더+sample 파싱 + prefetch.
// 파일 선택 시 즉시 실행 (fire-and-forget). 실패해도 정식 업로드는 정상 동작.
async function startPrefetch(file){
  if(!file) return;
  prefetchSig=null; prefetchResult=null; prefetchPreview=null;
  try{
    const ext=(file.name.split('.').pop()||'').toLowerCase();
    let columns=[], sample=[], dtypes={};
    if(ext==='csv'||ext==='tsv'){
      // PapaParse: 첫 100행만 파싱 (Worker 모드 비활성, sync 짧음)
      const buf=await file.slice(0, 1024*256).arrayBuffer();
      let text=new TextDecoder('utf-8',{fatal:false}).decode(buf);
      if(text.includes('�')){try{text=new TextDecoder('euc-kr',{fatal:false}).decode(buf);}catch(e){}}
      // 256KB 만 (헤더+sample 충분)
      const parsed=Papa.parse(text, {header:true, skipEmptyLines:true, preview:100});
      if(parsed.errors && parsed.errors.length) console.warn('PapaParse warn', parsed.errors);
      const rows=parsed.data||[];
      if(rows.length){
        columns=Object.keys(rows[0]);
        sample=rows.slice(0, 3);
        // dtype 추정: 첫 5행 기준
        columns.forEach(function(c){
          const vals=rows.slice(0,5).map(function(r){return r[c];}).filter(function(v){return v!=null && v!=='';});
          if(!vals.length){ dtypes[c]='object'; return; }
          const allNum=vals.every(function(v){return !isNaN(Number(v));});
          dtypes[c]=allNum?'float64':'object';
        });
      }
    } else if(ext==='xlsx'||ext==='xls'){
      const buf=await file.slice(0, 1024*512).arrayBuffer();  // 512KB
      const wb=XLSX.read(buf, {type:'array', sheetRows:100});
      const sn=wb.SheetNames[0];
      const ws=wb.Sheets[sn];
      const rows=XLSX.utils.sheet_to_json(ws, {defval:null});
      if(rows.length){
        columns=Object.keys(rows[0]);
        sample=rows.slice(0, 3);
        columns.forEach(function(c){
          const vals=rows.slice(0,5).map(function(r){return r[c];}).filter(function(v){return v!=null && v!=='';});
          dtypes[c]=vals.length && vals.every(function(v){return typeof v==='number';})?'float64':'object';
        });
      }
    } else if(ext==='json'){
      const _jbuf=await file.slice(0, 1024*256).arrayBuffer();
      let text=new TextDecoder('utf-8',{fatal:false}).decode(_jbuf);
      if(text.includes('�')){try{text=new TextDecoder('euc-kr',{fatal:false}).decode(_jbuf);}catch(e){}}
      try{
        const obj=JSON.parse(text);
        const rows=Array.isArray(obj)?obj:(Array.isArray(obj.data)?obj.data:[]);
        if(rows.length && typeof rows[0]==='object'){
          columns=Object.keys(rows[0]);
          sample=rows.slice(0, 3);
        }
      }catch(e){ /* JSON parse fail — prefetch 스킵 */ }
    }
    if(!columns.length) return;  // 파싱 실패 → prefetch 스킵
    // 미리보기 표시용 — UI 즉시 갱신
    prefetchPreview={cols:columns.length, sample_rows:sample.length, columns:columns.slice(0,8)};
    render();
    // signature = sha256(sorted_columns) — 백엔드도 동일 계산
    const sortedCols=columns.slice().sort();
    const sig=await sha256(JSON.stringify(sortedCols));
    prefetchSig=sig.slice(0,32);
    // 백엔드 prefetch 호출 (fire-and-forget)
    let resp;
    try{
      resp=await api('/upload/prefetch',{
        method:'POST',
        headers:{'Content-Type':'application/json'},
        body:JSON.stringify({columns:columns, dtypes:dtypes, signature:prefetchSig, user_intent:intentText||null})
      });
    }catch(e){ console.warn('prefetch failed:', e.message); return; }
    if(resp && resp.cached && resp.category){
      // 즉시 hit — 캐시 결과 적용
      prefetchResult=resp; render();
    } else {
      // 비동기 polling 시작 (LLM 완료 ~15s 후)
      pollPrefetch(prefetchSig);
    }
  }catch(e){
    console.warn('startPrefetch error:', e.message);
  }
}

async function pollPrefetch(sig){
  if(prefetchPolling) return;
  prefetchPolling=true;
  const maxTries=20;  // 2.5s × 20 = 50s
  for(let i=0; i<maxTries; i++){
    if(!selectedFile || prefetchSig!==sig){ break; }  // 파일 변경 시 중단
    try{
      const resp=await api('/upload/prefetch/'+sig);
      if(resp && resp.ready){
        prefetchResult=resp; render(); break;
      }
    }catch(e){ /* polling 실패는 silent */ }
    await new Promise(function(r){ setTimeout(r, 2500); });
  }
  prefetchPolling=false;
}

async function sha256(str){
  const buf=new TextEncoder().encode(str);
  const hash=await crypto.subtle.digest('SHA-256', buf);
  return Array.from(new Uint8Array(hash)).map(function(b){return b.toString(16).padStart(2,'0');}).join('');
}

// busy(… 처리 중) 동안 0.5초 주기로 render → 버튼의 경과초를 갱신.
//   busy=false 가 되면 타이머가 스스로 감지해 종료(busy=false 지점마다 정리 코드 불필요).
function startBusyTimer(){
  busyStartedAt=Date.now();
  if(busyTimer) clearInterval(busyTimer);
  busyTimer=setInterval(function(){
    if(!busy){ clearInterval(busyTimer); busyTimer=null; busyStartedAt=null; return; }
    render();
  }, 500);
}
async function doUpload(){
  if(!selectedFile){ errMsg='먼저 파일을 선택하세요.'; render(); return; }
  errMsg=''; busy=true; startBusyTimer(); render();
  try{
    const fd=new FormData(); fd.append('file', selectedFile);
    const up=await api('/upload',{method:'POST',body:fd});
    fileId=up.file_id;
    const stt=await api('/pipeline/start',{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({file_id:fileId,user_intent:intentText||null,requested_outputs:[]})});
    // G1 데이터 파악 단계 유지. cur=0 으로 두고 follow=false 로 자동 전환 방지.
    // G2 proposals 도착 시점에 poll() 안에서 명시적으로 cur=1 전환 + follow=true 부여.
    // G1 단축 fix — busy=false 직후 render() 로 G1 진행 화면 즉시 표시.
    // render() 없으면 첫 poll() 완료(~2.5s)까지 업로드 화면이 그대로 남는다.
    jobId=stt.job_id; follow=false; cur=0; frontier=0; maxReached=0; busy=false;
    gateData={}; analyzeStart=Date.now(); gateCache={}; lastSubmittedGate=null;
    diagAnswers={}; diagOpen={}; _diagSentRound=0; askKey=null; askOpen=false;
    // 새 분석 시작 시 G2 주제 sub-stage 상태 초기화. 이전 분석에서 'direction' 으로
    //   넘어간 g2SubStage 가 남아 있으면 새 job 이 G2 에 도달할 때 주제 선택 팝업을 건너뛰고 바로
    //   방향 분석으로 빠지던 버그 방지(주제 화면 → 옵션 화면 순서 복원).
    g2SubStage='topic'; selectedTopic={id:1}; topicCustomText=''; g2DirectionsReady=false;
    g2DirectionsBusy=false; topicDismissed=false; _topicDismissedCur=-1; window._g2_selectedTopicText=null;
    _twState={}; _twAllDoneAt=null; _twDotsShownAt=0;  // 새 분석 — 이전 타자기 잔존 제거(새 G1 부터 fresh 타이핑)
    render();
    saveState();
    startPolling();
  }catch(e){ errMsg='업로드/시작 실패 — '+e.message; busy=false; render(); }
}
async function doResume(){
  const tg='G'+(cur+1);  // cur(화면 인덱스) → 백엔드 게이트 코드. cur=1(분석방향)=G2 ... cur=5(산출물)=G6
  const ag=curGate();
  // cur 기준으로 올바른 proposals 선택 (이전 단계 재진행 시 캐시 사용)
  const d=(ag===tg)?gateData:(gateCache[tg]||{});
  const props=(d.proposals)||[];
  // G2 가드: 주제 미선택 시 차단.
  // 단, 분석 방향 proposals(주제 선택 후 생성)가 이미 있으면 = 주제 선택 완료 상태.
  //   뒤로가기로 2단계 복귀 시 g2DirectionsReady=false 로 남아 있어도 분석 방향 카드가 떠 있으면
  //   재진행 허용(4단계→정지→2단계 복귀 후 옵션만 바꿔 재진행하는 케이스).
  if(tg==='G2' && !g2DirectionsReady && !props.filter(function(p){return !p.is_custom;}).length){
    errMsg='주제를 먼저 선택하고 "선택 완료 ▶" 를 눌러주세요.';
    render(); return;
  }
  let choice;
  if(tg==='G1'){
    const _dg=shownDiagnosis(); if(!_dg||!diagReady(_dg)) return;
    choice={answers:diagAnswers};
  } else if(tg==='G6'){
    const outs=[];
    props.forEach(function(p){ if(g5Checked[p.id]&&p.outputs){ p.outputs.forEach(function(o){outs.push(o);}); } });
    if(!outs.length){ errMsg='최소 1개 이상 산출물을 선택하세요.'; render(); return; }
    choice={outputs:outs};
  } else if(selId==='custom'){
    if(!customText.trim()){ errMsg='옵션: 분석 방향을 입력해 주세요.'; render(); return; }
    choice={adopted_rank:0, custom_intent:customText};
  } else if(selId!=null){ choice={adopted_rank:selId}; }
  else { choice={adopted_rank:(props[0]&&props[0].id)||1}; }
  // G2 일 때 선택된 주제도 choice 에 포함
  if(tg==='G2' && window._g2_selectedTopicText){ choice.topic=window._g2_selectedTopicText; }
  const gate=tg;  // curGate() 대신 cur 기준 게이트 코드 사용
  errMsg=''; busy=true; startBusyTimer(); navUnlocked=false; paused=false; _pauseStart=null; render();  // 재진행 확정 → 정지 해제(정상 진행 복귀)
  try{
    await api('/pipeline/resume/'+jobId,{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({gate:gate,choice:choice})});
    lastSubmittedGate=gate;
    if(gate==='G1'){
      _diagSentRound=(shownDiagnosis()||{}).round||0; diagAnswers={}; _suppressG1Advance=false; modalDismissed=false;
      // 진단이 바뀌면 2단계는 주제 고르기부터 다시 한다(앞 실행의 '방향 고르기' 상태가 남으면 로딩에서 멈춘다)
      g2SubStage='topic'; selectedTopic={id:1}; topicCustomText=''; g2DirectionsReady=false;
      g2DirectionsBusy=false; topicDismissed=false; _topicDismissedCur=-1; window._g2_selectedTopicText=null; _g2PrefetchedJob=null;
    }
    _awaitingResume=Date.now();  // 재실행 가드: 직전 완료 status(stale)에 latch 차단
    _resumeSubmitMs=Date.now();  // 재실행 고착 방지 안전망(폴백) 기준 시각
    // 제출 게이트 이후 캐시 삭제 — 현재 게이트(tg) 캐시는 유지(뒤로가기 복원용)
    var _tgNum=parseInt(tg[1],10);
    Object.keys(gateCache).forEach(function(k){
      if(parseInt(k.slice(1),10)>_tgNum) delete gateCache[k];
    });
    // 재진행 확정 순간에만 하위 단계 진행 결과 폐기 (frontier·maxReached 를 현재 단계로).
    //   이전 단계 이동(prevBtn)만으로는 보존되고, 재진행을 눌러야 비로소 앞 단계가 무효화된다.
    //   (정상 진행 case 는 cur===frontier===maxReached 라 no-op.) 이후 재실행으로 자연스럽게 재구축.
    maxReached=cur; frontier=cur;
    // cur 그대로 유지. 각 단계 N 화면에서 진행 누르면 그 자리에서 G(N+1) 분석 모달이 뜨고,
    // 다음 gate 의 proposals 가 도착하면 frontier 추적으로 자연스럽게 cur=N+1 로 advance.
    // (이전엔 cur=cur+1 즉시 점프 → "단계 2 분석"이 단계 3 화면에서 표시되는 오프셋 발생)
    follow=true; busy=false; gateData={}; analyzeStart=Date.now();
    _progressKey=null; _shownPct=0; _sawAnalyzingAfterSubmit=false; _stageStart=null; _barFlowPct=0;  // gate 제출 직후 리셋
    // 재진행 시 모달 타자기/도트/hold 상태도 초기화. 이전 실행에서 끝까지 타이핑된
    //   _twState 가 남아 있으면 같은 stableKey 의 새 콘텐츠가 0 부터 타이핑되지 않고 '이미 다 채워진'
    //   상태로 보이고 뒤에 글이 이어붙던 회귀 방지(재진행=그 단계 처음부터 재작성).
    _twState={}; _twAllDoneAt=null; _twDotsShownAt=0;
    saveState();
    startPolling();
  }catch(e){ errMsg='전송 실패 — '+e.message; busy=false; render(); }
}
async function poll(){
  if(!jobId) return;
  try{ status=await api('/pipeline/status/'+jobId,{}); }catch(e){ status={_err:e.message}; }
  try{ gateData=await api('/pipeline/gate/'+jobId,{}); }catch(e){ gateData={proposals:[], _err:e.message}; }
  // proposals 가 있는 게이트 응답은 캐시 — 이전 단계 뒤로가기 시 재사용
  // G2 주제 선정은 proposals 없이 topic_proposals 만 있으므로 함께 캐시한다.
  //   (미캐싱 시 polling 중 gateData.gate 가 한 번이라도 비면 _gateBack 이 {} 를 반환 →
  //    d.topic_proposals 가 사라져 주제 팝업이 깜빡이며 없어지던 버그.)
  if(gateData.gate==='G1' && gateData.diagnosis) gateCache.G1=gateData;
  if(gateData.gate && ((gateData.proposals||[]).filter(function(p){return !p.is_custom;}).length || (gateData.topic_proposals||[]).length)){
    gateCache[gateData.gate]=gateData;
  }
  // 재실행 가드 해제: 백엔드가 새 실행을 'running' 으로 전환했거나(=재실행 시작),
  //   새 게이트가 떴거나, 안전 타임아웃(150s) 경과 시 해제. 그 전까지는 isCompleted()=false 가
  //   유지돼 모달·진행바가 뜨고 폴링이 지속되며, 해제 후 새 산출물 완료가 정상 표시된다.
  if(_awaitingResume){
    if(status.status==='running' || gateData.pipeline_status==='running' || !!curGate()
       || (Date.now()-_awaitingResume > 150000)){
      _awaitingResume=0;
    }
  }
  // HTTP 4xx → 세션 만료(서버 재시작·DB 초기화): localStorage 정리 후 업로드 화면으로
  if(status._err && /HTTP 4[0-9][0-9]/.test(status._err)){
    clearState();
    jobId=null; cur=0; frontier=0; maxReached=0; polling=false;
    errMsg='이전 분석 세션이 만료됐습니다. 새 파일을 업로드해 주세요.';
    render(); return;
  }
  // job이 failed 상태이고 업로드 화면(cur=0)에 머물고 있으면 자동 초기화.
  // 사용자가 F12 → localStorage 직접 지울 필요 없이 다음 폴링 시 자동 리셋.
  // clearState()/jobId=null 만으론 메모리 status·gateData 의 failed 플래그가
  //   남아 isFailed()=true 가 고착(jobId=null → poll 조기 return 으로 영영 갱신 안 됨) → 새 파일을
  //   올려도 '⛔ 실패' 배지·배너가 안 사라지던 회귀 수정. 여기서 두 변수를 비워 잔상을 끊는다.
  //   이미 새 파일을 고른 상태면 '업로드해 주세요' 안내는 오히려 오해라 errMsg 를 비운다.
  if(isFailed() && cur===0){
    clearState();
    jobId=null; cur=0; frontier=0; maxReached=0; polling=false;
    status={}; gateData={};
    errMsg = selectedFile ? '' : '이전 분석이 실패했습니다. 새 파일을 업로드해 주세요.';
    render(); return;
  }
  computeFrontier();
  // 백엔드가 일시적으로 stale gate (예: 4단계 진행 중 G2 로 publish) 를 반환해도
  // 사용자 진행 상태를 절대 regress 시키지 않도록 보호. maxReached 는 위로만 갱신.
  maxReached=Math.max(maxReached,frontier,cur);
  if(cur===0 && jobId && !_suppressG1Advance && curGate()==='G2' && !(lastSubmittedGate && !_sawAnalyzingAfterSubmit)){
    const _g1Done=(gateData.proposals||[]).filter(function(p){return !p.is_custom;}).length;
    // Sub-1 흐름: topic_proposals 도착도 G1 종료 신호로 인정
    const _topicReady=(gateData.topic_proposals||[]).length;
    // proposals 도착해도 모달 타자기 끝까지 안 적혔으면 자동 cur 전환 차단.
    // 타자기 완료 후 3초 추가 hold (사용자 읽을 시간) — _typingHoldComplete() 로 통합.
    if((_g1Done || _topicReady) && _typingHoldComplete()){ cur=1; follow=true; }
  }
  // follow=true 여도 cur 는 절대 자동 regress 안 함. 사용자 prev 버튼 클릭 으로만 내려갈 수 있음.
  // 자동 전진은 _modalShouldBeActive()(논리 활성, dismiss 무관) 기준으로 차단.
  //   inModalLoading() 은 modalDismissed(✕ 닫음) 시 false 라, 모달을 닫으면 글 작성이 안 끝났어도
  //   전진하던 문제가 있었다. 닫기/열기는 화면 시각 토글일 뿐 — 분석·글작성·전진조건에 영향 없어야 한다.
  //   전진 조건은 '타자기 글 작성 완료 + 3초'(=_modalShouldBeActive()=false) 단일 기준으로 통일(사용자 지시).
  //   (닫아도 위 [A] _active 경로가 모달 DOM 을 살려둬 타자기가 계속 → _typingHoldComplete() 정상 → 교착 없음)
  // cur=0(1단계)→1(2단계) 전진은 위 전용 블록(_typingHoldComplete 가드 포함)으로만 한다.
  //   이 일반 follow 전진을 cur=0 에도 적용하면 버그: _modalShouldBeActive() 는 cur=0 에서 '진행률<41%'
  //   (_modalGateReady()=false)만으로도 false 를 반환(타이핑 hold 무관)한다. 느린 서버에서 gate_direction
  //   이 topic_proposals 를 만들어 curGate()='G2'(frontier=1)가 된 순간 진행바가 아직 41% 에 못 미치면,
  //   모달(1단계 분석중 + 라이브 인사이트)도 안 뜬 채 곧장 cur=1 로 점프 → "1단계 분석중인데 갑자기
  //   2단계 분석 화면으로 넘어감". cur>=1 단계는 _modalShouldBeActive() 가 타이핑 hold 를 반영하므로 안전.
  if(follow && !_modalShouldBeActive() && cur>=1) cur=Math.max(cur, frontier);
  // G6(cur=LAST-1)에서 완료되면 follow 와 무관하게 완료페이지(LAST)로 전진.
  //   산출물 선택 제출 후 follow=false 로 남으면 완료돼도 cur 이 6단계에 멈춰, 본문은 'G6 생성
  //   중' 모달인데 진행바만 7단계로 보이던 불일치 해소. 단 타이핑 hold 중에는 모달 유지(전진 보류).
  if(isCompleted() && !_g6TypingHold() && cur===LAST-1) cur=LAST;
  // cur 상한 = max(maxReached, frontier) — backend stale 일 때도 사용자 진행 단계 유지.
  cur=Math.max(0,Math.min(cur,Math.max(maxReached,frontier)));
  if(analyzing()){ if(analyzeStart==null) analyzeStart=Date.now(); } else { analyzeStart=null; }
  saveState();
  render();
  // resume 직후 Celery가 아직 task를 못 받아 Redis에 이전 게이트가 남아있을 수 있음 →
  // lastSubmittedGate 와 현재 게이트가 같으면 계속 폴링.
  // 분석 중(curGate=null)에는 유지 — 새 게이트 등장 시에만 클리어.
  // 실패·완료 시 stale 가드 즉시 해제 — 이전 단계 캐시 proposals 복원 가능하게
  // G6 타이핑 hold 중에는 lastSubmittedGate 유지 (모달 활성 조건 보존).
  if(isFailed()||(isCompleted()&&!_g6TypingHold())){ lastSubmittedGate=null; _sawAnalyzingAfterSubmit=false; }
  // resume 후 analyzing() 통과 확인 — staleRun(renderBody 의 이전 gate_data 무시) 보호용.
  if(lastSubmittedGate && analyzing()) _sawAnalyzingAfterSubmit=true;
  // G6 는 다음 게이트가 없어, 생성 중 backend gate 가 'G6' 로 남으면 analyzing()=false
  //   가 지속돼 위 줄이 _sawAnalyzingAfterSubmit 를 못 켠다 → 모달이 라이브 인사이트(g6_status/
  //   g6_output_insights) 대신 정적 플레이스홀더만 표시. G6 는 상위 stale 게이트가 없어 stale 위험이
  //   없으므로, 재실행 가드 해제(=새 실행 시작 확인) 후엔 켜서 실시간 생성 내용이 보이게 한다.
  if(lastSubmittedGate==='G6' && !_awaitingResume) _sawAnalyzingAfterSubmit=true;
  // 버그픽스: 진행 완료(다음 단계 전진) 판정을 '게이트 번호 비교 + 모달 hold 완료' 로.
  //   • _nextGateArrived(): 제출게이트보다 높은 번호(G3→G4)만 인정 → backend stale 이전 게이트(G2)에 안 속음.
  //     (구 `curGate()!==lastSubmittedGate` 는 stale G2 에 속아 모달이 분석 도중 사라지고 선택화면으로 빠짐)
  //   • _typingHoldComplete(): 모달의 실시간 분석 내용을 끝까지 작성 + 3초 hold 후에만 전진 (사용자 요구).
  //     hold 미완료면 lastSubmittedGate 유지 → inModalLoading()=true → 모달이 계속 내용 작성.
  // _sawAnalyzingAfterSubmit 가드 추가: 이전 단계(예: G3에서 정지→G2 복귀) 재진행
  //   직후 백엔드가 직전 실행의 stale 상위 게이트(G3)를 잠깐 반환하면 _nextGateArrived(G3>G2)에
  //   속아 lastSubmittedGate 를 조기 클리어 → frontier 가 G3로 올라가 cur 이 G3로 되튕기던 버그
  //   (재진행 첫 클릭이 분석으로 안 가고 화면만 깜박이며 '진행'으로 바뀜). 재제출 후 실제 분석
  //   (analyzing) 을 한 번이라도 본 뒤에만 클리어 — computeFrontier(1049)·_staleRun 과 동일 가드.
  if(_nextGateArrived() && _typingHoldComplete()
     && (_sawAnalyzingAfterSubmit || (_resumeSubmitMs && Date.now()-_resumeSubmitMs > 20000))){
    lastSubmittedGate=null;
    follow=true;  // 진행 완료 → 새 게이트로 자동 전진 복구
  }
  // G1→G2 자동 전환 대기 중에는 polling 을 유지해야 한다.
  // 백엔드가 G2 게이트 도달 시점에 analyzing()=false 가 되어 기존 조건만으론 폴링이 멈추고,
  // 그 결과 _shownPct 가 99 에 도달해도 cur 전환을 못 한 채 화면이 stuck 된다(2026-06-04 발견).
  if(atDiagnosis()){
    // 2단계에서 예측할 열을 바꿔 다시 확인할 것이 생기면 1단계 화면으로 돌아온다.
    const moved=cur>0;
    lastSubmittedGate=null; cur=0; frontier=0; maxReached=0;
    if(moved) errMsg='예측할 값이 바뀌어 1단계에서 다시 확인할 것이 생겼습니다. 아래 질문에 답해 주세요.';
    saveState(); polling=false; render(); return;
  }
  const g0Pending = (cur===0 && jobId && _shownPct < 100);
  // 게이트 코드는 잡혔는데 proposals 이 아직 비어있는 상태 — analyzing()=false 이지만 폴링 유지 필요
  // (예: G6 gate 도달 후 eval/insight 완료 전에 gate_data 가 먼저 저장된 경우)
  const gateWaitProposals = !!curGate() && !(gateData.proposals||[]).filter(function(p){return !p.is_custom;}).length;
  const keepPolling=(analyzing() || !!lastSubmittedGate || g0Pending || gateWaitProposals) && !paused;
  if(keepPolling){ pollTimer=setTimeout(poll, 2500); }
  else { polling=false; }
}
function startPolling(){ if(polling){ render(); return; } polling=true; clearTimeout(pollTimer); poll(); }

// 0.5초 틱 — 진행률 보간용 render 트리거 (현재 agent 변경에 따라 마일스톤 갱신).
// Z' 단축 제거 + cur=0→1 안전망. polling 일시 멈춤 사이에 proposals 도착 시
// poll() 다음 cycle 까지 기다리지 않고 즉시 화면 전환.
setInterval(function(){
  if(paused) return;
  if(cur===0 && jobId && !_suppressG1Advance && curGate()==='G2' && !(lastSubmittedGate && !_sawAnalyzingAfterSubmit)){
    const _p=(gateData.proposals||[]).filter(function(p){return !p.is_custom;}).length;
    // proposals 도착해도 모달 타자기 끝까지 안 적혔으면 자동 cur 전환 차단.
    // 타자기 완료 후 3초 추가 hold — _typingHoldComplete() 로 통합.
    if(_p && _typingHoldComplete()){
      cur=1; follow=true;
      saveState();
      render();
      if(!polling) startPolling();
      return;
    }
  }
  if(cur===0 && shownDiagnosis() && !busy) return;  // 진단 결과를 읽는 중
  if(!jobId && cur===0) return;  // 업로드 대기 화면 — textarea 포커스 보호
  // g2DirectionsBusy 동안에도 render → "분석 방향 생성 중 (N초)" 라벨 1초 단위 갱신.
  if(analyzing() || _shownPct < 100 || (cur===0 && jobId) || g2DirectionsBusy) render();
}, 500);

// A 트랙(2026-06-04): 백엔드 BaseAgent 가 매초 phase 단위 진행률을 publish 하므로
// 클라이언트 하드코딩(STAGE_AVG_SEC) 추정은 폐기. 백엔드 progress_pct 가 진실의 소스다.
// 클라이언트는 그 값을 충실히 따라가되 (a) 단계 전환 시 0 리셋, (b) 큰 점프(예: 30→100)만
// 부드럽게 보간(2초 안에 따라잡기), (c) 진행률이 거꾸로 가지 않도록 last-shown 유지.
//
// 단계의 의미:
//   - cur=0 (업로드)  : jobId 없으면 0, 업로드 시작 후 백엔드 진행률 따름
//   - cur=1~5 (게이트): proposals 도착 = 분석 끝 → 100% (단계 종료 신호)
//   - cur=6 (완료)   : 항상 100%
let _shownPct=0;
let _progressKey=null;
let _stageStart=null;
let _barFlowPct=0;
let _pauseStart=null;        // 정지(일시정지) 누른 시각(ms). 재시작 시 경과시간 보정용.
// 일시정지 해제(재시작): 정지 동안 흐른 시간을 _stageStart 에 더해 진행률이 튀지 않고
//   '정지한 시점부터' 자연스럽게 이어지게 한다. 폴링을 재가동해 백엔드 진행 상황을 다시 따라간다.
function _resumeFromPause(){
  paused=false; navUnlocked=false;
  if(_pauseStart){ if(_stageStart) _stageStart+=(Date.now()-_pauseStart); _pauseStart=null; }
  if(jobId && !isCompleted() && !isFailed()) startPolling();
}
let _lastSignalAt=null;      // 마지막 백엔드 신호 수신 시각(ms)
let _lastSignalPct=null;     // 마지막으로 수신한 단계 내 진행률
let _estimatedTotal=null;    // 예상 총 소요 시간(초) — eta_sec 전용, pct 역산 금지
let _completing=false;       // 완료 신호 수신 → 100% 애니메이션 중
let _estimatedFromEta=false; // eta_sec 로 _estimatedTotal 설정됐으면 true (pct override 방지)

function _stageProgress(){
  // G6 타이핑 hold 중에는 진행키를 'G6' 로 유지 (DONE 전환 시 _shownPct 0 리셋 방지).
  const key=(isFailed()?'FAIL':_g6TypingHold()?'G6':(isCompleted()||cur===LAST)?'DONE':'G'+(cur+1));
  if(_progressKey!==key){
    _progressKey=key;
    _shownPct=0; _stageStart=Date.now(); _barFlowPct=0;
    _lastSignalAt=null; _lastSignalPct=null;
    _estimatedTotal=null; _completing=false; _estimatedFromEta=false;
  }
  if(isFailed()){ _barFlowPct=0; return 0; }
  // G6 타이핑 hold 중에는 100% 점프 금지 (아래 일반 경로에서 95% 고정 유지).
  if((isCompleted()||cur===LAST)&&!_g6TypingHold()){ _shownPct=100; _barFlowPct=100; return 100; }
  if(cur===0&&!jobId){ _shownPct=0; _stageStart=null; _barFlowPct=0; return 0; }
  // jobId 도착(G1 분석 시작) 시 stageStart 기산점 — 항상 클라이언트 Date.now() 사용
  // (eta_base_ts 는 서버 시간 → 시계 차이로 elapsed 왜곡 발생 → 사용 금지)
  if(_stageStart==null&&cur===0&&jobId){ _stageStart=Date.now(); }

  // 완료 신호 감지 (즉시 100% 아님 — 아래 애니메이션 블록에서 부드럽게 처리)
  if(!_completing){
    if(cur===0){
      const g1Reached=curGate()==='G2'&&(gateData.proposals||[]).filter(function(p){return !p.is_custom;}).length;
      if(g1Reached) _completing=true;
    } else {
      const tg='G'+(cur+1); const ag=curGate();
      const _staleRun=!!(lastSubmittedGate&&!_sawAnalyzingAfterSubmit);
      const d=_staleRun?{}:((ag===tg)?gateData:_gateBack(tg));
      const ps=((d.proposals)||[]).filter(function(p){return !p.is_custom;});
      if(ps.length&&!(lastSubmittedGate===tg&&!ag)) _completing=true;
    }
  }
  if(_completing){
    // 팝업 로딩 중(proposals 미도착) → 95% 억제. proposals 도착 시 modal 닫히고 그 때 100%.
    // 완료 = 2단계로 실제 전환되는 시점. modal 닫힌 후에만 100%/'완료' 표시.
    // 모달 로딩 캡 99→95. 마지막 마일스톤이 active(진행중) 로 보이도록 일관화.
    // dismiss 무관(_modalShouldBeActive). 닫기=화면 토글일 뿐이므로,
    //   모달을 ✕로 닫아도 타이핑 완료+3초(=_modalShouldBeActive()=false) 전까지 95% 유지.
    const _cap=_modalShouldBeActive()?95:100;
    _shownPct=Math.min(_cap,_shownPct+10);
    _barFlowPct=_shownPct;
    return Math.round(_shownPct);
  }

  // backend progress_pct 와 time-based baseline 중 max.
  // backend 가 G2~G6 처럼 agent 수 적은 단계에서 publish 가 띄엄띄엄해도 시간 기반 fallback 이 진행을 보장.
  // 95% 캡 (마지막 5% 는 _completing 신호로 채워짐).
  let target=0;
  if(_stageStart!=null){
    const elSec=(Date.now()-_stageStart)/1000;
    const stageKey=_curStageKey();
    const totalSec=(STAGE_EST_SEC[stageKey]||60);
    target=Math.min(95, elSec/totalSec*100);
  }
  // 재진행 직후(새 실행 analyzing 확인 전) 에는 직전 실행의 stale 글로벌 progress_pct 를
  //   무시한다. (이전 단계 재진행 시 직전 실행의 높은 진행률이 현재 단계 STAGE_RANGE 를 넘겨 95% 로
  //   클램프 → 재진행이 0% 가 아니라 95% 부터 시작하던 버그.) 가드 해제 후엔 백엔드가 재개 시 덮어쓴
  //   신선한 progress_pct 를 따른다. 그 전까지는 시간 기반 baseline(_stageStart 0 부터) 만 사용.
  const _progStale=!!(lastSubmittedGate&&!_sawAnalyzingAfterSubmit);
  const rawP=_progStale?null:gateData.progress_pct;
  if(rawP!=null && Number.isFinite(Number(rawP))){
    const rng=STAGE_RANGE[cur];
    if(rng){
      const stageProgress=(Number(rawP)-rng[0])/(rng[1]-rng[0]);
      // 여기 도달 = _completing 아직 false(다음 게이트 proposals 미도착, 분석 진행 중).
      //   이때 rawP 가 시간기반 추정(target)보다 15%p 넘게 앞서지 못하게 캡한다. 재진행 시 EDA 가
      //   캐시히트로 8초만에 끝나 rawP 가 단계 범위 꼭대기(=95%)로 즉시 치솟은 뒤, 뒤이은 방법론 생성
      //   (~55초) 동안 모달 진행바가 95% 에 고정되던 버그 방지. → rawP 는 시간기반 +15%p 이내에서만
      //   보정에 쓰여 바가 0%부터 점진적으로 오르고, 실제 95% 핀은 proposals 도착 시 위 _completing
      //   블록이 담당한다. 정상 전진(EDA 실제 계산)에선 rawP≈시간기반이라 캡이 거의 안 걸려 무영향.
      //   모든 게이트 공통(STAGE_RANGE[cur]·시간기반 기반).
      if(stageProgress>0){
        target=Math.max(target, Math.min(Math.min(95, stageProgress*100), target+15));
      }
    }
  }
  if(target>_shownPct) _shownPct=target;
  _barFlowPct=Math.max(_barFlowPct,_shownPct);
  _shownPct=_barFlowPct;
  return Math.round(_shownPct);
}

// ETA — 실측 elapsed/pct 비율로 역산 (적응형). 백엔드 estimate 의존 없음.
// rate(%/s) = 현재 pct / 경과 시간 → 남은 시간 = (100 - pct) / rate.
// 너무 이른 시점(elapsed<5s 이거나 pct<5)에서는 rate 가 불안정해 null 반환.
function _stageEta(p){
  if(_stageStart==null||p<5) return null;
  const elSec=(Date.now()-_stageStart)/1000;
  if(elSec<5) return null;
  const rate=p/elSec;
  if(rate<=0) return null;
  return Math.max(0,(100-p)/rate);
}

function failureBlock(){
  const msg=gateData.insights||gateData.pipeline_error||status.error||'알 수 없는 오류';
  return '<div class="loadwrap"><div class="loadtxt">⛔ 분석이 실패했습니다.</div>'
    +'<div class="diag">'+esc(msg)+'<br><br>'
    +'① 워커 로그 확인: <code>docker logs --tail 200 ada-worker-pipeline</code><br>'
    +'② 워커 재기동 후 새 파일로 재시도하세요.'
    +'</div></div>';
}
function loadingBlock(){
  // 본 진행바·메타는 progressBar() 가 카드 하단에 일괄 표시 → 여기는 분석 중 텍스트와
  // 현재 agent 라벨만 출력. 백엔드 무신호 5분 이상이면 진단 안내 추가.
  if(isFailed()) return failureBlock();
  const el=analyzeStart?((Date.now()-analyzeStart)/1000):0;
  const realP=(gateData.progress_pct!=null)?gateData.progress_pct:null;
  let agentLine='';
  // stale 구간(resume 직후 analyzing 미확인) + 이전 stage agent 가 남아있는 경우 모두 숨김.
  const _agLab=_curAgentLabel();
  if(_agLab && !(lastSubmittedGate&&!_sawAnalyzingAfterSubmit)){
    agentLine='<div class="lagent">현재 작업: <b>'+esc(_agLab)+'</b></div>';
  }
  let diag='';
  if(realP==null && el>300){
    diag='<div class="diag">⚠ 백엔드에서 진행 신호가 <b>'+fmtTime(el)+'</b> 동안 없습니다. 워커가 실제로 분석 중이 아닐 가능성이 큽니다.<br>'
      +'① 워커 실행: <code>docker ps | grep worker</code> &nbsp; ② 로그: <code>docker logs --tail 120 ada-worker-pipeline</code><br>'
      +'③ <code>ANTHROPIC_API_KEY</code> 설정 여부 &nbsp; ④ 백엔드(api·worker) 파일 복사 후 <b>재기동</b> 했는지'
      +(gateData._err?('<br><b>/gate 오류:</b> '+esc(gateData._err)+' → api 미배포/미기동 의심'):'')
      +(gateData._state_error?('<br><b>state 오류:</b> '+esc(gateData._state_error)):'')
      +'</div>';
  }
  return '<div class="loadwrap"><div class="loadtxt">'+HOURGLASS_HTML+'<span id="lmsg"></span></div><div class="lagent" id="lagent"></div>'+diag+'</div>';
}
// 현재 게이트 화면이 로딩 중인지 여부 (proposals 없는 상태)
function isGateLoading(){
  if(cur<1 || cur>5) return false;
  const tg='G'+(cur+1);
  const ag=curGate();
  // contentGate 와 동일 가드(도메인 stale republish). 방금 제출한 게이트(tg)로 분석 중인데
  //   백엔드가 tg 또는 그보다 낮은 stale 게이트를 잠깐 republish 하면 진행바를 '로딩' 으로 유지한다.
  //   !ag 만 보던 기존 조건은 ag===tg(동일 게이트 stale)를 못 잡아 진행바가 사라지고 선택카드로 regress.
  const _agStaleLow = !ag || (/^G[2-6]$/.test(ag) && parseInt(ag.slice(1),10) <= parseInt(tg.slice(1),10));
  if(lastSubmittedGate===tg && _agStaleLow) return true;
  const _staleRun=!!(lastSubmittedGate&&!_sawAnalyzingAfterSubmit);
  const d=_staleRun?{}:((ag===tg)?gateData:_gateBack(tg));
  const llmProps=(d.proposals||[]).filter(function(p){return !p.is_custom;});
  return !llmProps.length;
}
// 마일스톤 세그먼트 바 (기존 .lbar 진행바를 대체).
// 단계의 agent 마다 segment 하나. 완료=초록, 현재=파랑 펄스, 대기=회색.
// 메타: "진행 N% · 경과 Y" — ETA(예상 남은 시간) 표시 제거 (사용자 요구).
function progressBar(forceShow){
  if(isFailed()) return '';
  if(cur===LAST && isCompleted()) return '';                       // G7 완료 페이지 (결과 표시) — 바 숨김
  if(cur===0 && (!jobId || shownDiagnosis())) return '';            // 업로드 전 · 진단 결과를 읽는 중
  if(cur>=1 && cur<=5 && !isGateLoading() && !forceShow) return '';  // proposals 표시 중 (모달 내부는 forceShow 로 항상 표시)
  // 본인 명시 "팝업에는 무조건 주제만". 팝업 활성 시 진행률 바 숨김.
  if(cur===1 && g2SubStage==='topic' && (gateData.topic_proposals||[]).length) return '';
  const p=_stageProgress();
  const stageEl=_stageStart?((Date.now()-_stageStart)/1000):0;
  // _stageStart 가 있고 실패·완료 상태가 아니면 단계가 진행 중 — 경과 시간 항상 표시.
  // (G1 끝에서 curGate='G2' 도달하고 proposals 미도착 transient 구간에서 analyzing()=false 가 되어
  //  isRunning 이 false 로 떨어져 경과 시간이 사라지던 버그 fix.)
  const isRunning=(_stageStart!=null)&&!isFailed()&&!isCompleted();

  // 마일스톤 세그먼트 — 단계의 agent 리스트가 곧 바의 구조.
  const flow=_curAgentFlow();
  let activeIdx=_curMilestoneIdx();
  // 모달 로딩 중(95% hold)에는 마지막 칸을 active(파랑)로 유지.
  //   실제 완료(모달 닫힘 후 p>=100) 시에만 전체 done(녹색).
  // dismiss 무관(_modalShouldBeActive): 모달을 닫아도 타이핑 완료+3초 전엔 마지막 칸 active 유지.
  if(p>=100 || (_completing && !_modalShouldBeActive())) activeIdx=flow.length;
  let barHtml='';
  if(flow.length){
    const segs=flow.map(function(ag,i){
      let cls='ms-seg';
      let icon;
      if(i<activeIdx){ cls+=' done'; icon='✓'; }
      else if(i===activeIdx){ cls+=' active'; icon='●'; }
      else { cls+=' pending'; icon=(i+1)+'.'; }
      // STAGE_AGENT_FLOW 항목이 곧 라벨 (descriptive 한국어). AGENT_KO 조회 불필요.
      const name=esc(ag);
      return '<div class="'+cls+'" title="'+name+'"><span class="ms-seg-icon">'+icon+'</span>'+name+'</div>';
    }).join('');
    barHtml='<div class="ms-bar">'+segs+'</div>';
  }

  // 메타 — 진행 % + 경과 시간. ETA 제거.
  let meta;
  if(isRunning){
    meta='<div class="lmeta">진행 <b>'+p+'%</b> · 경과 <b>'+fmtTime(stageEl)+'</b></div>';
  } else if(p>=100){
    meta='<div class="lmeta">진행 <b>'+p+'%</b> · <b>완료</b></div>';
  } else {
    meta='<div class="lmeta">진행 <b>'+p+'%</b></div>';
  }
  return '<div class="progbox">'+barHtml+meta+'</div>';
}
function gateHeader(g){
  // 동적 헤더 + 카테고리별 매핑.
  //   1) GATE_HEADER_BY_CATEGORY[mode][cur][category] 우선 (G2/G2→G3 적용)
  //   2) 매핑 없으면 GATE_TITLE / STAGE_TRANSITION_DESC 폴백
  const tt=GATE_TITLE[g]||['추천을 검토하세요','Review the recommendation'];
  const cat=(gateData.category && gateData.category!=='pending')?('<span>카테고리 <b>'+esc(gateData.category)+'</b></span>'):'';
  const tgt=gateData.target_column?('<span>타깃 <b>'+esc(gateData.target_column)+'</b></span>'):'';
  const props=(gateData.proposals||[]).filter(function(p){return !p.is_custom;});
  // G2(주제 선정)는 proposals 가 아니라 topic_proposals 를 쓴다.
  //   topic 도착도 '카드/팝업 도착(=사용자 결정 시점)'으로 인정해야 한다. 그러지 않으면
  //   cur=1(2단계 주제 선정) 도착 시 props.length===0 이라 로딩 분기로 빠져
  //   loading[cur+1]=loading[2]('EDA 분석 중') 헤더가 떠 "2단계인데 EDA 화면" 버그가 난다.
  const cardsReady=props.length || (gateData.topic_proposals||[]).length;
  const stage=STAGE_TRANSITION_DESC[cur+1];
  // 본인 명시 "강제 X". frontend 휴리스틱 override 제거.
  // backend 의 LLM 분류 결과를 그대로 신뢰. 미확정/빈값이면 _default 폴백.
  let catKey=gateData.category;
  let h2, en, desc;
  if(cardsReady){
    // proposals 또는 G2 topic_proposals 도착 = 사용자 결정 시점 (카드/팝업 표시)
    const cmap=GATE_HEADER_BY_CATEGORY.static[cur]||{};
    const byCat=cmap[catKey]||cmap._default;   // catKey 매칭 없으면 _default 사용 (어떤 데이터든 대응)
    if(byCat){ h2=byCat.h2; en=byCat.en; desc=byCat.desc||'업로드하신 데이터를 ADA가 분석해 제안한 결과입니다.'; }
    else { h2=tt[0]; en=tt[1]; desc='업로드하신 데이터를 ADA가 분석해 제안한 결과입니다.'; }
  } else if(stage){
    // 로딩 구간 = 카테고리별 헤더 우선, _default fallback, 없으면 단계 친화 폴백
    const cmap=GATE_HEADER_BY_CATEGORY.loading[cur+1]||{};
    const byCat=cmap[catKey]||cmap._default;
    if(byCat){ h2=byCat.h2; en=byCat.en; desc=byCat.desc||('곧 "'+esc(tt[0])+'" 화면이 표시됩니다.'); }
    else { h2=stage.ko; en=stage.en; desc='곧 "'+esc(tt[0])+'" 화면이 표시됩니다.'; }
  } else {
    // 폴링 대기·미정 → 기본
    h2=tt[0]; en=tt[1];
    desc='업로드하신 데이터를 ADA가 분석해 제안한 결과입니다.';
  }
  return '<div class="ahdr"><h2>'+h2+'</h2><div class="en">'+en+'</div></div>'
    +'<p class="desc">'+desc+'</p>'
    +((cat||tgt)?('<div class="databar"><span class="t">✓ 데이터 분석 완료</span>'+cat+tgt+'</div>'):'');
}
function propCard(p, idx, recId){
  const g5=curGate()==='G6';
  const sel=g5?(g5Checked[p.id]?' sel':''):((selId===p.id)?' sel':'');
  const rec=(!g5&&p.id===recId)?'<span class="rec">추천</span>':'';
  let extra='';
  if(p.models && p.models.length) extra='<div class="hint">🧩 모델: '+p.models.map(esc).join(', ')+'</div>';
  else if(p.metrics && typeof p.metrics==='object'){ const ks=Object.keys(p.metrics).slice(0,3); if(ks.length) extra='<div class="hint">📊 '+ks.map(function(k){return esc(k)+' '+esc(fmtNum(p.metrics[k]));}).join(' · ')+'</div>'; }
  else if(p.outputs && p.outputs.length){ var OL={'OUT-01':'PPT'}; extra='<div class="hint">📦 '+p.outputs.map(function(o){return esc(OL[o]||o);}).join(' · ')+'</div>'; }
  const score=(p.score!=null)?('<div class="time">⭐ 추천도 '+Math.round(p.score*100)+'%</div>'):'';
  // 글머리표 가독성: <br><br> → div 래핑 + margin (위·아래 간격)
  const ratLines = esc(p.rationale||'').split('\\n').filter(function(s){return s.trim();});
  const rat = ratLines.map(function(line){return '<div class="ratline">'+line+'</div>';}).join('');
  return '<div class="opt'+sel+'" data-pid="'+esc(p.id)+'"><div class="ck">✓</div><div class="onum">OPTION 0'+(idx+1)+rec+'</div><h3>'+esc(p.title||('제안 '+p.id))+'</h3><div class="ratbody">'+rat+'</div>'+extra+score+'</div>';
}
function customCard(n){
  const sel=(selId==='custom')?' sel':'';
  const g=curGate()||('G'+(cur+1));  // 새 컨벤션: cur=1(분석방향)→G2 ... cur=5(산출물)→G6
  const ph=g==='G6'?'예) PPT 로 정리해 주세요':'예) 1등석 여성 승객의 생존 요인을 집중 분석하고 싶어요';
  const title=g==='G6'?'직접 선택':'직접 입력';
  return '<div class="opt'+sel+'" data-pid="custom"><div class="ck">✓</div><div class="onum">OPTION 0'+(n+1)+'</div><h3>'+title+'</h3><div class="en2">Custom Direction</div>'
    +'<textarea id="cust" placeholder="'+ph+'"></textarea><div class="time">자유 입력</div></div>';
}
// G6 화면 상단에 표시할 학습·평가 리포트 카드 — best_model + eval_result 요약.
// 사용자가 산출물을 선택하기 전에 "무엇이 학습됐는지" 확인할 수 있도록 한다.
function g6ReportBlock(d){
  const bm=d.best_model;
  const ev=d.eval_result;
  let parts='';
  if(bm && typeof bm==='object'){
    const nm=bm.model_name||bm.title||'?';
    let metricLine='';
    if(bm.metrics && typeof bm.metrics==='object'){
      const ks=Object.keys(bm.metrics).slice(0,3);
      metricLine=ks.map(function(k){return '<span class="chip">'+esc(k)+' <b>'+esc(fmtNum(bm.metrics[k]))+'</b></span>';}).join('');
    }
    parts+='<div class="rcard" style="grid-column:1/-1;margin-bottom:14px">'
      +'<h4>🏆 최적 모델 · '+esc(nm)+'</h4>'
      +(metricLine?('<div style="margin-top:6px">'+metricLine+'</div>'):'')
      +'</div>';
  }
  if(ev && typeof ev==='object'){
    let inner='';
    if(ev.rationale) inner+='<p class="rtext">'+esc(ev.rationale)+'</p>';
    if(ev.metrics && typeof ev.metrics==='object'){
      const ks=Object.keys(ev.metrics).slice(0,4);
      inner+='<div style="margin-top:8px">'+ks.map(function(k){return '<span class="chip">'+esc(k)+' <b>'+esc(fmtNum(ev.metrics[k]))+'</b></span>';}).join('')+'</div>';
    }
    if(inner) parts+='<div class="rcard" style="grid-column:1/-1;margin-bottom:14px"><h4>📊 평가 결과</h4>'+inner+'</div>';
  }
  return parts;
}

// G1 단축 Z' — G2 "주제 선정" 영역 렌더링.
// data_diagnosis 가 통과할 때 도메인·column_meanings 를 미리 저장한다.
// gate_direction LLM (~55s) 진행 동안 사용자가 도메인 보면서 주제 고민 → 시간 흡수.
function g2TopicArea(d){
  const dp=(d&&d.data_profile)||{};
  const da=dp.domain_analysis||{};
  const domain=da.domain||'';
  const summary=da.dataset_summary||'';
  const tInsight=da.target_insight||'';
  const cm=da.column_meanings||{};
  if(!domain && !summary && !Object.keys(cm).length) return '';
  let cmHtml='';
  const cmKeys=Object.keys(cm).slice(0,12);
  if(cmKeys.length){
    cmHtml='<div style="margin-top:10px"><div style="font-size:18px;opacity:.7;margin-bottom:6px">컬럼 의미 ('+cmKeys.length+(Object.keys(cm).length>12?'/'+Object.keys(cm).length:'')+')</div>'
      +'<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:6px;font-size:18px">'
      +cmKeys.map(function(k,i){return '<div style="background:#fff;padding:6px 8px;border-radius:4px;border:1px solid #e2e8f0;opacity:0;animation:cmIn 0.35s ease forwards;animation-delay:'+(i*0.13).toFixed(2)+'s"><b>'+esc(k)+'</b> &nbsp;<span style="opacity:.75">'+esc(String(cm[k]))+'</span></div>';}).join('')
      +'</div></div>';
  }
  return '<div style="background:#f8fafc;border:1px solid #e2e8f0;border-radius:8px;padding:14px 16px;margin-bottom:14px">'
    +'<div style="font-size:25px;font-weight:600;color:#0f172a;margin-bottom:8px">📌 주제 선정 — 데이터 도메인</div>'
    +(domain?'<div style="font-size:18px"><span style="opacity:.7">도메인</span> &nbsp;<b>'+esc(domain)+'</b></div>':'')
    +(summary?'<div style="margin-top:6px;font-size:18px"><span style="opacity:.7">데이터셋</span> &nbsp;'+esc(summary)+'</div>':'')
    +(tInsight?'<div style="margin-top:6px;font-size:18px"><span style="opacity:.7">타깃 인사이트</span> &nbsp;'+esc(tInsight)+'</div>':'')
    +cmHtml
    +'</div>';
}

// G2 Sub-1 (주제 선정) 팝업 모달 본문.
// gateData.topic_proposals 렌더링.
// 사용자가 카드 선택 후 "선택 완료" 클릭 → POST /pipeline/gate/G2/directions/{job_id}
// 호출되어 분석 방향 LLM 이 호출되고 g2SubStage='direction' 으로 전환.
function g2TopicCards(d){
  const tps = (d && d.topic_proposals) || [];
  if(!tps.length){
    return '<div class="topicmodal"><div class="topicmodal-inner">'
      +'<div class="topichdr"><h2>🎯 주제 선정</h2><div class="en">Choose your topic</div></div>'
      +'<div style="text-align:center;padding:40px;font-size:18px;color:#8aa0bd">🔄 주제 후보 준비 중…</div>'
      +'</div></div>';
  }
  // 박스 2개 구조 (OPTION 1 = 5 라디오 그룹 / OPTION 2 = textarea).
  // 표준 <input type=radio> 사용 → 브라우저 기본 클릭·키보드 동작 보장.
  const customSelected = (selectedTopic && selectedTopic.custom !== undefined);
  const radios = tps.slice(0, 5).map(function(t, i){
    const checked = (!customSelected && selectedTopic && selectedTopic.id === t.id) ? ' checked' : '';
    const rec = (i === 0) ? '<span class="rec">추천</span>' : '';
    return '<label class="topicradio">'
      +'<input type="radio" name="topicchoice" value="'+esc(t.id)+'"'+checked+'>'
      +'<div class="trtext"><b>'+esc(t.title)+'</b>'+rec+'</div>'
      +'</label>';
  }).join('');
  const customChecked = customSelected ? ' checked' : '';
  const btnDisabled = g2DirectionsBusy
    || (customSelected && !topicCustomText.trim());
  // busy 중 경과초 표시. render 500ms 주기로 자동 갱신.
  const _gdSec = (g2DirectionsBusy && g2DirectionsStartedAt) ? Math.floor((Date.now()-g2DirectionsStartedAt)/1000) : 0;
  const btnLabel = g2DirectionsBusy ? ('… 분석 방향 생성 중 ('+_gdSec+'초)') : '선택 완료 ▶';
  return '<div class="topicmodal"><div class="topicmodal-inner">'
    +'<button class="modal-close" title="팝업 닫기 (다시 열기 버튼으로 복원 가능)" onclick="dismissTopic()">✕</button>'
    +'<div class="topichdr">'
    +'<h2>🎯 주제 선정</h2>'
    +'<div class="en">Choose your topic</div>'
    +'<div class="stepline">'
    +'<span class="stepchip">1/2</span>'
    +'<span class="desc">발표 자료(PPT) 표지 제목으로 사용할 주제를 선택해주세요</span>'
    +'</div>'
    +'</div>'
    +'<div class="topicwrap">'
    +'<div class="topicbox '+(customSelected?'':'box-active')+'">'
      +'<div class="onum">OPTION 1</div>'
      +'<h3>추천 주제</h3>'
      +'<div class="topicradios">'+radios+'</div>'
    +'</div>'
    +'<div class="topicbox '+(customSelected?'box-active':'')+'">'
      +'<div class="onum">OPTION 2</div>'
      +'<h3>직접 입력</h3>'
      +'<label class="topicradio topicradio-custom">'
        +'<input type="radio" name="topicchoice" value="custom"'+customChecked+'>'
        +'<textarea id="topiccust-ta" placeholder="원하는 주제를 입력하세요"></textarea>'
      +'</label>'
    +'</div>'
    +'</div>'
    +'<div class="topicfoot">'
    +'<button class="topicbtn" id="topicSubmitBtn"'+(btnDisabled?' disabled':'')+'>'+btnLabel+'</button>'
    +'</div>'
    +'</div></div>';
}

// 모달 노출 1차 게이트: 단계 진행률 41% 도달 OR 시간 폴백 경과.
//   (G4/G5 처럼 빨라진 단계에서 41% 도달 전 다음 게이트가 와도 모달이 뜨도록 시간 폴백을 병행한다.)
function _modalGateReady(){
  if(_shownPct>=41) return true;
  const _ana = analyzeStart ? (Date.now()-analyzeStart) : 0;
  return _ana>=MODAL_TIME_FALLBACK_MS;
}
// 모달의 "논리적 활성" 조건. modalDismissed 와 무관 — backend 분석이 진행 중이고
//   모달이 원래 떠야 하는 상태이면 true. render 가 이 값으로 콘텐츠/타자기 백그라운드 갱신 결정.
//   사용자 요구: "모달 ✕ 닫아도 글 작성은 계속 진행. 다시 열면 그동안 작성된 글이 보임."
function _modalShouldBeActive(){
  if(!jobId) return false;
  if(isFailed()) return false;
  // 정지 후 prev 로 G1(업로드 첫 화면)로 돌아온 경우엔 분석 모달을 띄우지 않는다.
  //   (업로드 드롭존을 모달이 덮어 새 분석을 못 하는 것을 방지.)
  if(cur===0 && _suppressG1Advance) return false;
  // G6 는 완료돼도 팝업 타이핑이 끝나기 전이면 모달 유지 (조기 종료·7단계 점프 방지).
  if(isCompleted() && !_g6TypingHold()) return false;
  // G6 산출물 생성 중 '선택화면 리셋' 버그 수정.
  //   G6 는 '다음 게이트'가 없어, 산출물 생성 시간이 길어지면 backend gate_data 가
  //   gate:'G6' 로 남아 curGate()='G6' → analyzing()=false → analyzeStart=null → _modalGateReady()
  //   (41% 진행률)가 충족되지 않아 아래 게이트에서 모달이 사라지고 G6 선택카드가 재노출되던 리셋.
  //   제출 직후(lastSubmittedGate==='G6')부터 완료/실패 전까지는 진행률·analyzing 과 무관하게 모달을
  //   강제 유지한다. 실제 완료(isCompleted)·실패(isFailed)는 위 두 분기가 먼저 잡아 결과/실패로 전환.
  if(cur===5 && lastSubmittedGate==='G6') return true;
  // 모달 생성 기준은 '단계 진행률 41%' 단일 기준(사용자 지시).
  //   시간 기반(15초) 폴백 전면 제거 — 늦게 뜨든 일찍 뜨든 모든 단계
  //   (cur 0~5)에서 _shownPct 가 41% 에 도달해야만 모달 노출. 41% 미만에서는 본문 카드만 표시한다.
  //   (lastSubmittedGate 가드(아래 cur>=1 분기)는 유지되어 stale 단계로 새지 않는다.)
  // 롤백(무인 자동 재시도) 중에는 41% 임계를 우회해 모달을 띄운다.
  //   진행이 길어지는 롤백 구간에서 사용자가 빈 화면만 보지 않도록(진행 상태 가시화).
  const _rbActive=!!(((gateData&&gateData.stage_partial)||{}).rollback_active);
  // 41% 단일 하드게이트 → '41% OR 시간폴백'(_modalGateReady) 으로 완화. G4/G5 모달 스킵 fix.
  if(cur>=0 && cur<=5 && !_modalGateReady() && !_rbActive) return false;
  if(cur===0){
    if(atDiagnosis()) return false;  // 진단 결과가 나왔다 — 본문에서 읽고 답한다
    const _p0=(gateData.proposals||[]).filter(function(p){return !p.is_custom;});
    if(_p0.length && curGate()==='G2' && _typingHoldComplete()) return false;
    return true;
  }
  if(cur>=1 && cur<=5){
    const currentGate='G'+(cur+1);
    const nextGate='G'+(cur+2);
    if(lastSubmittedGate!==currentGate) return false;
    const ag=curGate();
    const d=(ag===nextGate)?gateData:(gateCache[nextGate]||{});
    const llmProps=(d.proposals||[]).filter(function(p){return !p.is_custom;});
    if(llmProps.length && _typingHoldComplete()) return false;
    return true;
  }
  return false;
}
// G1 분석 팝업 (revision 2) — G1 시작(jobId 셋)부터 G2 proposals 도착 전까지 모달 유지.
// 진행 단계와 무관하게 분석 내용 표시 시점부터(=업로드 직후) 노출. 모달이 본문 내용을 대체.
// 시각적 표시 여부 (modalDismissed=true 시 false). _modalShouldBeActive 와 분리.
function inModalLoading(){
  // 사용자가 ✕ 로 모달 닫음. 같은 cur 동안만 유효, cur 변경 시 자동 해제.
  if(modalDismissed && _modalDismissedCur===cur) return false;
  if(modalDismissed && _modalDismissedCur!==cur){
    // cur 변경 → modalDismissed 해제 + 이전 단계 모달 상태 모두 리셋.
    //   dismiss 보존 로직이 새 단계로 새지 않도록 fresh start.
    modalDismissed=false;
    _twState={}; _twDotsShownAt=0;
    _modalOpenedAt=null; _modalOpenedCur=-1;
    _twAllDoneAt=null;
  }
  return _modalShouldBeActive();
}
// (구 inModalLoading 본체는 위 _modalShouldBeActive() 로 통합됨)
// 모달 전용 주제 영역 — g2TopicArea 의 2배 사이즈 버전. 사용자 요구 (글씨 2x).
function modalTopicArea(d){
  const dp=(d&&d.data_profile)||{};
  const da=dp.domain_analysis||{};
  const domain=da.domain||'';
  const summary=da.dataset_summary||'';
  const tInsight=da.target_insight||'';
  const cm=da.column_meanings||{};
  if(!domain && !summary && !Object.keys(cm).length) return '';
  let cmHtml='';
  const cmAllKeys=Object.keys(cm);
  if(cmAllKeys.length){
    // 컬럼 개수별 레이아웃 + 행 단위 순차 reveal:
    //   8개 이하: 전부 2x2 그리드. 각 행은 그 행 카드의 타이핑이 시작될 때 등장.
    //   9개 이상: 상단 4(첫 3 비타깃 + 타깃) — 중단 ⋮ — 하단 4. 도형도 행 단위로 순차 등장.
    // 카드는 초기 opacity:0;visibility:hidden 으로 숨김 → _twTick 이 data-cmrow 기반으로 reveal.
    // 점 3개(⋮)는 상단 4 카드의 타이핑이 모두 완료되어야 등장. ~800ms 정지 후 하단 시작.
    const _card=function(k,row,sec){return '<div class="cmcard" data-cmrow="'+row+'" data-cmsec="'+sec+'" style="background:#fff;padding:14px 18px;border-radius:8px;border:1px solid #e2e8f0;opacity:0;visibility:hidden;transition:opacity .35s ease"><b>'+esc(k)+'</b> &nbsp;<span style="opacity:.75">'+twSpan(String(cm[k]),'g1-cm-'+k)+'</span></div>';};
    const _grid='display:grid;grid-template-columns:repeat(2,1fr);gap:12px;font-size:22px';
    const _dots='<div class="cmdots" style="display:flex;flex-direction:column;align-items:center;gap:3px;margin:10px 0;color:#94a3b8;font-size:17px;line-height:1;font-weight:800;opacity:0;visibility:hidden;transition:opacity .4s ease"><span>·</span><span>·</span><span>·</span></div>';
    const _label='<div class="twrow" style="font-size:22px;margin-bottom:12px;opacity:0;visibility:hidden;transition:opacity .3s ease"><span style="opacity:.7">'+twSpan('컬럼 의미 ('+cmAllKeys.length+')','g1-cmlabel')+'</span></div>';
    if(cmAllKeys.length<=8){
      cmHtml='<div style="margin-top:22px">'+_label+'<div style="'+_grid+'">'
        +cmAllKeys.map(function(k,i){return _card(k,Math.floor(i/2),'all');}).join('')
        +'</div></div>';
    } else {
      const target=(d&&d.target_column)||'';
      const hasTarget=target && cmAllKeys.indexOf(target)>=0;
      let topKeys;
      if(hasTarget){
        const first3=cmAllKeys.filter(function(k){return k!==target;}).slice(0,3);
        topKeys=first3.concat([target]);
      } else {
        topKeys=cmAllKeys.slice(0,4);
      }
      const topSet={}; topKeys.forEach(function(k){topSet[k]=1;});
      const remaining=cmAllKeys.filter(function(k){return !topSet[k];});
      const botKeys=remaining.slice(-4);
      cmHtml='<div style="margin-top:22px">'+_label
        +'<div style="'+_grid+'">'+topKeys.map(function(k,i){return _card(k,Math.floor(i/2),'top');}).join('')+'</div>'
        +_dots
        +'<div style="'+_grid+'">'+botKeys.map(function(k,i){return _card(k,Math.floor(i/2)+2,'bot');}).join('')+'</div>'
        +'</div>';
    }
  }
  return '<div style="background:#f8fafc;border:1px solid #e2e8f0;border-radius:14px;padding:30px 36px;margin-bottom:20px">'
    +(domain?'<div class="twrow" style="font-size:22px;opacity:0;visibility:hidden;transition:opacity .3s ease"><span style="opacity:.7">도메인</span> &nbsp;<b style="color:#1f3e5c">'+twSpan(domain,'g1-domain')+'</b></div>':'')
    +(summary?'<div class="twrow" style="margin-top:14px;font-size:22px;line-height:1.5;opacity:0;visibility:hidden;transition:opacity .3s ease"><span style="opacity:.7">데이터셋</span> &nbsp;'+twSpan(summary,'g1-summary')+'</div>':'')
    +(tInsight?'<div class="twrow" style="margin-top:14px;font-size:22px;line-height:1.5;opacity:0;visibility:hidden;transition:opacity .3s ease"><span style="opacity:.7">타깃 인사이트</span> &nbsp;'+twSpan(tInsight,'g1-tinsight')+'</div>':'')
    +cmHtml
    +'</div>';
}
// 단계별 누적 인사이트 (모달 안 표시). 각 단계가 진행되면서 backend 가 publish 한 결과들을 모달에 노출.
// 사용자가 분석 대기 중 지루하지 않도록 진행 과정의 결과를 실시간으로 확인.
// 단계별 sub-step 진행 설명. 1단계 (G1) 처럼 milestone 진행에 따라 순차로 누적 표시.
// 각 sub-step 의 작업 내용을 한 줄씩, 완료된 것은 ✓ 녹색, 현재 작업은 ● 파랑, 미래는 숨김 (순차 reveal).
const STAGE_SUBSTEP_DESC={
  G2:[
    '📊 컬럼별 평균·표준편차·분포 통계 계산',
    '📈 히스토그램·박스플롯·왜도·첨도 분석',
    '🔗 변수 간 Pearson·Spearman 상관계수 계산',
    '🎯 도메인 관점에서 주요 패턴·이상치 식별',
    '⚖️ 카테고리별 알고리즘 후보 매칭·평가'
  ],
  G3:[
    '🧹 결측치 처리 방안·스케일링·정규화 전략 수립',
    '🔍 결측 컬럼별 imputation, 이상치 임계값 결정',
    '🏷️ 범주형 인코딩 (One-hot·Target·Frequency) 후보 평가',
    '⚙️ 파생 변수·교호작용·도메인 피처 생성',
    '✅ 최종 전처리·피처 엔지니어링 파이프라인 구성'
  ],
  G4:[
    '🧬 카테고리·데이터 특성에 맞는 모델 풀 선정',
    '🎚️ 모델별 하이퍼파라미터 그리드·범위 설정',
    '🔧 Bayesian·Random Search 로 최적 조합 탐색',
    '🏋️ Cross-validation 으로 모델 학습·검증',
    '📡 학습 곡선·과적합·수렴 여부 모니터링',
    '📊 정확도·F1·AUC 등 지표 종합 집계'
  ],
  G5:[
    '📂 파인튜닝용 데이터 분할·전처리',
    '🎯 선정된 최적 모델 파인튜닝 실행',
    '🧪 테스트 데이터로 성능 평가',
    '🔬 SHAP·Feature Importance 로 모델 해석',
    '💡 결과 기반 도메인 인사이트 도출'
  ],
  G6:[
    '📥 분석 결과·모델·메트릭 데이터 수집',
    '✍️ AI 가 분석 보고서 본문 작성',
    '📊 차트·그래프·표 자동 생성',
    '📁 PPT 산출물 파일 생성',
    '💾 결과 DB 저장 및 자기 학습 데이터 업데이트'
  ]
};
function modalSubstepProgress(){
  const stageKey=_curStageKey();
  if(stageKey==='G1') return '';  // G1 은 modalTopicArea 가 따로 처리
  const descs=STAGE_SUBSTEP_DESC[stageKey];
  if(!descs||!descs.length) return '';
  const activeIdx=_curMilestoneIdx();
  // 완료된 것 + 현재 진행 중인 것만 표시 (미래 sub-step 은 milestone 바에서만 보이고 여기는 숨김 — 순차 reveal)
  const items=descs.map(function(text,i){
    let icon, color, bg, border, suffix;
    if(i<activeIdx){
      icon='✓'; color='#15803d'; bg='#f0fdf4'; border='#bbf7d0'; suffix=' <span style="font-weight:600">완료</span>';
    } else if(i===activeIdx){
      icon='●'; color='#1d4ed8'; bg='#eff6ff'; border='#93c5fd'; suffix=' <i style="opacity:.75">진행 중…</i>';
    } else {
      return '';
    }
    return '<div style="background:'+bg+';border:1px solid '+border+';border-radius:10px;padding:14px 22px;margin-bottom:8px;font-size:22px;color:'+color+';display:flex;align-items:center;gap:12px">'
      +'<span style="font-weight:800;font-size:24px">'+icon+'</span>'
      +'<span style="flex:1">'+esc(text)+suffix+'</span>'
      +'</div>';
  }).filter(function(s){return !!s;});
  if(!items.length) return '';
  return '<div style="margin-bottom:18px">'+items.join('')+'</div>';
}
// 라벨드 row 헬퍼 — G1 의 "도메인: 여객선 사고" 패턴.
function _labelRow(label, value, opts){
  if(value==null||value==='') return '';
  opts=opts||{};
  // 1단계 방식 통일: 행 전체 hidden → 차례에 reveal + 값 타이핑.
  //   라벨(span opacity:.7) 은 row 가 reveal 될 때 함께 등장.
  var key=opts.twk||('lr-'+cur+'-'+label);
  var v=twSpan(String(value),key);
  return '<div class="twrow" style="margin-top:'+(opts.mt==null?14:opts.mt)+'px;font-size:'+(opts.fs||22)+'px;line-height:1.5;opacity:0;visibility:hidden;transition:opacity .3s ease">'
    +'<span style="opacity:.7">'+esc(label)+'</span> &nbsp;'
    +(opts.bold?('<b>'+v+'</b>'):v)
    +'</div>';
}
// 한 단계의 모달 박스 — G1 modalTopicArea 와 동일한 구조 (제목 + 라벨링된 row 들).
function _stageBox(titleEmoji, titleText, rows){
  var body=(rows||[]).filter(function(s){return !!s;}).join('');
  if(!body) return '';
  // 사용자 요구로 팝업 줄 수 제한 해제(제한 없음). 모든 row 를 그대로 렌더.
  // 박스 제목도 twrow + twSpan 으로 — 가장 먼저 등장+타이핑되고 그 다음 row 들이 순차 reveal.
  return '<div style="background:#f8fafc;border:1px solid #e2e8f0;border-radius:14px;padding:30px 36px;margin-bottom:20px">'
    +'<div class="twrow" style="font-weight:700;color:#1f3e5c;margin-bottom:6px;font-size:32px;opacity:0;visibility:hidden;transition:opacity .3s ease">'+titleEmoji+' '+twSpan(titleText,'sbtitle-'+cur+'-'+titleText)+'</div>'
    +body+'</div>';
}
// G3~G6 모달 콘텐츠 공용 헬퍼.
//   _toBullets(v, maxLen): 어떤 데이터 타입이든 (string/array/object) 불릿 항목 배열로 변환.
//   _modalSection(emoji, title, items, opts): 섹션 헤더 + 들여쓴 불릿 묶음 HTML 반환 (G2 패턴과 동일).
//   각 단계 분기에서 호출 → 글 내용은 backend 데이터 그대로, 배치만 가독성 좋게.
function _toBullets(v, maxLen){
  maxLen = maxLen || 220;
  if(v==null) return [];
  if(typeof v === 'string') return v ? [v.slice(0, maxLen)] : [];
  if(Array.isArray(v)) return v.map(function(x){ return String(x).slice(0, maxLen); }).filter(function(s){ return !!s; });
  if(typeof v === 'object'){
    return Object.keys(v).map(function(k){
      var val = v[k];
      var s = (val!=null && typeof val === 'object') ? JSON.stringify(val) : String(val==null?'':val);
      return k + ': ' + s.slice(0, maxLen);
    });
  }
  return [String(v).slice(0, maxLen)];
}
function _modalSection(emoji, title, items, opts){
  opts = opts || {};
  if(!items || !items.length) return '';
  var mt = opts.mt != null ? opts.mt : 32;
  var twkPrefix = opts.twk || ('sec-'+cur+'-'+title);
  var parts = [];
  // 섹션 헤더 (G2 그룹 헤더와 동일 스타일)
  parts.push('<div class="twrow" style="margin-top:'+mt+'px;font-size:24px;font-weight:700;color:#1f3e5c;opacity:0;visibility:hidden;transition:opacity .3s ease">'
    + emoji + ' ' + twSpan(title, twkPrefix+'-hdr')
    + '</div>');
  // 들여쓴 불릿 항목들
  items.forEach(function(item, j){
    if(item==null || item==='') return;
    parts.push('<div class="twrow" style="margin-top:8px;font-size:22px;line-height:1.55;padding-left:24px;opacity:0;visibility:hidden;transition:opacity .3s ease">'
      + '<span style="opacity:.45;margin-right:10px;font-weight:700">•</span>'
      + twSpan(String(item), twkPrefix+'-'+j)
      + '</div>');
  });
  return parts.join('');
}
// backend 인사이트 배열을 prefix("결측 처리:", "튜닝 결과:") 별 그룹화 → HTML 반환.
// G2 의 eda_insights 와 동일 패턴을 G3~G6 모두 통일 적용. 입력: 인사이트 배열 + emoji 매핑.
function _modalGroupedInsights(insights, emojiMap, twkPrefix, firstMt){
  if(!Array.isArray(insights) || !insights.length) return '';
  firstMt = firstMt != null ? firstMt : 36;
  var groups = {}; var order = [];
  insights.forEach(function(ins){
    var s = String(ins);
    var ci = s.indexOf(':');
    var prefix, val;
    if(ci>0 && ci<30){ prefix = s.slice(0,ci).trim(); val = s.slice(ci+1).trim(); }
    else { prefix = '기타'; val = s; }
    if(!groups[prefix]){ groups[prefix] = []; order.push(prefix); }
    groups[prefix].push(val);
  });
  var firstGrp = true;
  var parts = [];
  order.forEach(function(prefix){
    var em = (emojiMap && emojiMap[prefix]) || '🔬';
    parts.push('<div class="twrow" style="margin-top:'+(firstGrp?firstMt:28)+'px;font-size:24px;font-weight:700;color:#1f3e5c;opacity:0;visibility:hidden;transition:opacity .3s ease">'
      + em + ' ' + twSpan(prefix, twkPrefix+'-hdr-'+prefix)
      + '</div>');
    firstGrp = false;
    groups[prefix].forEach(function(val, j){
      parts.push('<div class="twrow" style="margin-top:8px;font-size:22px;line-height:1.55;padding-left:24px;opacity:0;visibility:hidden;transition:opacity .3s ease">'
        + '<span style="opacity:.45;margin-right:10px;font-weight:700">•</span>'
        + twSpan(val, twkPrefix+'-'+prefix+'-'+j)
        + '</div>');
    });
  });
  return parts.join('');
}
// 5초 후 백엔드 실시간 글이 오기 전 '빈 시간'을 단계별 진행 안내 문구로 채운다.
//   백엔드 stage_partial 실시간 글이 도착하면 _stageHasLive()=true → 안내 문구 대신 실제 글이 표시된다.
const STAGE_LIVE_HINTS={
  1:['데이터 분포와 기초 통계를 살펴보는 중입니다','결측치 비율과 패턴을 계산하는 중입니다','변수 간 상관관계를 분석하는 중입니다','클래스 균형(불균형)을 확인하는 중입니다','데이터에 맞는 방법론 후보를 평가하는 중입니다'],
  2:['결측치·이상치 처리 방안을 검토하는 중입니다','범주형 변수 인코딩 전략을 고르는 중입니다','스케일링·분포 변환 필요성을 분석하는 중입니다','파생 피처 후보를 탐색하는 중입니다','데이터 누수(leakage) 위험을 점검하는 중입니다'],
  3:['후보 모델을 선정하는 중입니다','하이퍼파라미터 탐색 공간을 정의하는 중입니다','교차검증으로 모델을 학습·평가하는 중입니다','지표를 집계해 모델을 비교하는 중입니다'],
  4:['모델 성능을 평가 데이터로 검증하는 중입니다','SHAP으로 주요 피처 기여도를 분석하는 중입니다','오류 사례와 개선점을 정리하는 중입니다','핵심 인사이트를 도출하는 중입니다'],
  5:['분석 결과를 종합하는 중입니다','리포트 본문을 합성하는 중입니다','시각화 자료를 생성하는 중입니다','산출물 파일을 만드는 중입니다']
};
function _liveHintRows(c){
  var hs=STAGE_LIVE_HINTS[c]||[];
  return hs.map(function(h,i){
    return '<div class="twrow" style="margin-top:'+(i===0?28:10)+'px;font-size:22px;line-height:1.55;color:#5b6b80;opacity:0;visibility:hidden;transition:opacity .3s ease"><span style="opacity:.4;margin-right:10px">•</span>'+twSpan(h,'live-hint-'+c+'-'+i)+'</div>';
  }).join('');
}
function _stageHasLive(c, sp){
  sp=sp||{};
  if(c===1) return !!((sp.eda_insights&&sp.eda_insights.length)||(sp.methodology_candidates&&sp.methodology_candidates.length));
  if(c===2) return !!((sp.g3_insights&&sp.g3_insights.length)||sp.g3_rationale||(Array.isArray(sp.g3_leakage_risks)&&sp.g3_leakage_risks.length)||sp.fe_after_count!=null);
  if(c===3) return !!((sp.g4_model_insights&&sp.g4_model_insights.length)||(sp.g4_hpo_insights&&sp.g4_hpo_insights.length)||(sp.g4_train_insights&&sp.g4_train_insights.length));
  if(c===4) return !!((sp.g5_eval_insights&&sp.g5_eval_insights.length)||(sp.g5_shap_insights&&sp.g5_shap_insights.length)||(sp.g5_final_insights&&sp.g5_final_insights.length));
  if(c===5) return !!(sp.g6_output_insights&&sp.g6_output_insights.length);
  return false;
}
function modalInsightArea(d){
  // 모달 표시 후 5초 경과 전에는 콘텐츠 숨김 (호출처가 cur 별 placeholder 노출).
  // 5초 경과 후 데이터 있으면 즉시 작성, 데이터 늦으면 도착한 render 주기에 자동 작성.
  if(!_modalContentReady()) return '';
  // 1단계 (G1, cur=0): 에이전트가 무엇을 왜 확인하는지 차례대로 보여 준다
  if(cur===0){
    var _g1=modalTopicArea(d);
    if(_g1) return _g1;
    var _r=[]; var _sp=(d&&d.stage_partial)||{};
    if((_sp.diagnosis_steps||[]).length){
      _sp.diagnosis_steps.forEach(function(s,i){
        if(s.thought) _r.push(_labelRow(s.finished?'✅ 결론':s.step?'💭 '+s.step:'🤖 판단', s.thought, {fs:22, mt:16, twk:'g1-th-'+i}));
        if((s.actions||[]).length) _r.push(_labelRow('　🔧', diagActions(s), {fs:20, mt:6, twk:'g1-ac-'+i}));
      });
      return _stageBox('🔎','에이전트가 조사하고 있습니다', _r);
    }
    _r.push(_labelRow('▶ 현재 작업', _sp.g1_status || loadMsg(), {fs:22, mt:8, twk:'g1-status'}));
    if(d.category&&d.category!=='pending') _r.push(_labelRow('카테고리', d.category, {bold:true, mt:14}));
    if(d.target_column) _r.push(_labelRow('타깃', d.target_column, {bold:true, mt:8}));
    var _h1=_liveHintRows(0); if(_h1) _r.push(_h1);
    return _stageBox('🔎','데이터 진단', _r);
  }
  const dp=(d&&d.data_profile)||{};
  // 2단계 (G2 — EDA·방법론 분석)
  // 사용자 요구: "1단계처럼 실시간 분석 내용이 들어가야". 상태 메시지(▶ ...) 위주에서
  // 백엔드 eda_agent 가 publish 하는 stage_partial.eda_insights (결측·상관·클래스·skew 자연어 분석 4종)
  // + methodology_candidates[].rationale (각 방법론의 3줄 글머리 설명) 을 본격 노출.
  if(cur===1){
    const r=[];
    // === 기본 정보 (좁은 간격) ===
    if(dp.rows&&dp.cols) r.push(_labelRow('데이터 크기', dp.rows.toLocaleString()+'행 × '+dp.cols+'컬럼', {mt:8,bold:true}));
    if(d.category&&d.category!=='pending') r.push(_labelRow('카테고리', d.category, {bold:true, mt:8}));
    if(d.target_column) r.push(_labelRow('타깃', d.target_column, {bold:true, mt:8}));
    if(dp.target_dtype) r.push(_labelRow('타깃 자료형', dp.target_dtype, {mt:8}));
    if(dp.class_distribution&&typeof dp.class_distribution==='object'){
      const cd=dp.class_distribution, ks=Object.keys(cd).slice(0,4);
      if(ks.length) r.push(_labelRow('클래스 분포', ks.map(function(k){return k+': '+fmtNum(cd[k]);}).join(', '), {mt:8}));
    }
    const sp=(d&&d.stage_partial)||{};
    // EDA 현재 상태(✨ 2차 분석 업그레이드 멘트 포함)를 인사이트 위에 항상 표시.
    //   구버그: eda_insights(템플릿) 채워지면 eda_status 가 숨겨져 '✨…업그레이드하는 중…' 멘트가 영영 안 떴음.
    //   G3(g3_status 무조건 상단 표시)와 동일 패턴으로 통일.
    if(sp.eda_status) r.push(_labelRow('▶ 현재 작업', sp.eda_status, {fs:22, mt:8, twk:'eda-status'}));
    // === EDA 인사이트 — prefix("결측 분석:", "상관관계:" 등) 별 그룹화 ===
    // 사용자 요구: 같은 주제끼리 묶고 다른 주제로 넘어갈 때 한 칸 띄움.
    //   섹션 헤더(굵게) + 들여쓴 불릿 항목 구조. 글 내용 자체는 변경 없음 (배치만 가독성 개선).
    if(Array.isArray(sp.eda_insights)&&sp.eda_insights.length){
      var _groups={}; var _order=[];
      sp.eda_insights.forEach(function(ins){
        var s=String(ins);
        var ci=s.indexOf(':');
        var prefix, val;
        if(ci>0 && ci<30){ prefix=s.slice(0,ci).trim(); val=s.slice(ci+1).trim(); }
        else { prefix='EDA 인사이트'; val=s; }
        if(!_groups[prefix]){ _groups[prefix]=[]; _order.push(prefix); }
        _groups[prefix].push(val);
      });
      var _emoji={'결측 분석':'📭','상관관계':'🔗','클래스 분포':'⚖️','분포 비대칭':'🌀','EDA 인사이트':'🔍'};
      var _firstGrp=true;
      _order.forEach(function(prefix){
        var em=_emoji[prefix]||'🔍';
        // 섹션 헤더 (굵게, 큰 spacer로 이전 그룹과 분리)
        r.push('<div class="twrow" style="margin-top:'+(_firstGrp?36:28)+'px;font-size:24px;font-weight:700;color:#1f3e5c;opacity:0;visibility:hidden;transition:opacity .3s ease">'
          +em+' '+twSpan(prefix,'eda-hdr-'+prefix)
          +'</div>');
        _firstGrp=false;
        // 그룹 항목 (불릿 + 들여쓰기, 좁은 간격)
        _groups[prefix].forEach(function(val,j){
          r.push('<div class="twrow" style="margin-top:8px;font-size:22px;line-height:1.55;padding-left:24px;opacity:0;visibility:hidden;transition:opacity .3s ease">'
            +'<span style="opacity:.45;margin-right:10px;font-weight:700">•</span>'
            +twSpan(val,'eda-'+prefix+'-'+j)
            +'</div>');
        });
      });
    }
    // === 진행 상태 — eda_status(업그레이드 멘트 포함)는 위 '▶ 현재 작업' 배너로 이동(중복 표시 방지) ===
    if(sp.eda_charts_count!=null) r.push(_labelRow('▶ 차트 생성', sp.eda_charts_count+'종', {bold:true, mt:14}));
    // === 방법론 후보 — 섹션 헤더 + 들여쓴 불릿 구조로 통일 ===
    if(Array.isArray(sp.methodology_candidates)&&sp.methodology_candidates.length){
      r.push('<div class="twrow" style="margin-top:40px;font-size:24px;font-weight:700;color:#1f3e5c;opacity:0;visibility:hidden;transition:opacity .3s ease">'
        +'🧪 '+twSpan('방법론 후보','meth-hdr')
        +'</div>');
      sp.methodology_candidates.forEach(function(c,i){
        var titleLine=(c.id||(i+1))+'. '+(c.title||'')+(c.score!=null?' (점수: '+c.score+')':'');
        // 후보 제목 (불릿 + 굵게)
        r.push('<div class="twrow" style="margin-top:'+(i===0?12:20)+'px;font-size:22px;line-height:1.55;padding-left:24px;opacity:0;visibility:hidden;transition:opacity .3s ease">'
          +'<span style="opacity:.45;margin-right:10px;font-weight:700">•</span>'
          +'<b>'+twSpan(titleLine,'meth-title-'+i)+'</b>'
          +'</div>');
        // 후보 설명 (한 단계 더 들여쓰기)
        if(c.rationale){
          r.push('<div class="twrow" style="margin-top:4px;font-size:22px;line-height:1.55;padding-left:48px;color:#475569;opacity:0;visibility:hidden;transition:opacity .3s ease">'
            +'<span style="opacity:.55;margin-right:8px">└</span>'
            +twSpan(String(c.rationale),'meth-rat-'+i)
            +'</div>');
        }
      });
    } else if(sp.methodology_status){
      r.push(_labelRow('▶ 방법론', sp.methodology_status, {fs:22, mt:14}));
    }
    if(d.eda_summary) r.push(_labelRow('EDA 요약', typeof d.eda_summary==='string'?d.eda_summary:JSON.stringify(d.eda_summary).slice(0,200), {fs:22, mt:18}));
    if(!_stageHasLive(1, sp)) r.push(_liveHintRows(1));
    return _stageBox('📊','EDA · 방법론 분석', r);
  }
  // 3단계 (G3 — 전처리·피처 분석)
  // G2 패턴(섹션 헤더 + 들여쓴 불릿) 으로 통일. 글 내용 동일, 배치만 가독성 개선.
  // 🌱 파생 피처 생성 라이브 피드 추가 (backend feature_engineer 가 publish 하는 fe_* 필드).
  if(cur===2){
    const r=[];
    const sp=(d&&d.stage_partial)||{};
    // === ▶ 라이브 진행 상태 (G2 와 동일 — 5초 게이트 통과 시 즉시 보이도록 무조건 1줄 보장) ===
    // backend g3_status 가 있으면 그걸, 없으면 일반 안내. state 필드 미도착 시에도 빈 placeholder 회피.
    if(sp.g3_status){
      r.push(_labelRow('▶ 현재 작업', sp.g3_status, {fs:22, mt:8, twk:'g3-status'}));
    } else {
      r.push(_labelRow('▶ 진행 상태', '전처리·피처 엔지니어링 분석을 진행하고 있습니다…', {fs:22, mt:8, twk:'g3-fallback'}));
    }
    // === 기본 정보 ===
    if(d.category&&d.category!=='pending') r.push(_labelRow('카테고리', d.category, {mt:14, bold:true}));
    if(d.chosen_recipe&&d.chosen_recipe.title) r.push(_labelRow('선택한 방법론', d.chosen_recipe.title, {bold:true, mt:8}));
    if(d.user_intent) r.push(_labelRow('분석 의도', String(d.user_intent).slice(0,200), {fs:22, mt:8}));
    // === 🔬 전처리 인사이트 — prefix("결측 처리:", "스케일링:", "인코딩:" 등) 별 그룹화 ===
    // G2 의 eda_insights 와 완전 동일 패턴 (공용 헬퍼 _modalGroupedInsights 사용).
    if(Array.isArray(sp.g3_insights)&&sp.g3_insights.length){
      var _g3emoji={'결측 처리':'📭','스케일링':'⚖️','인코딩':'🏷️','이상치 처리':'🚨','분포 변환':'📈','파생 피처':'🌿','구간화':'📊','컬럼 제거':'🗑️','행 제거':'🗑️','전처리':'🔧'};
      r.push(_modalGroupedInsights(sp.g3_insights, _g3emoji, 'g3-ins', 36));
    }
    // === 💭 LLM 전체 근거 (preprocessing_strategist 한 줄 요약) ===
    if(sp.g3_rationale){
      r.push(_modalSection('💭','전처리 전략 근거', [sp.g3_rationale], {mt:28, twk:'g3-rat'}));
    }
    // === ⚠️ Leakage 위험 ===
    if(Array.isArray(sp.g3_leakage_risks)&&sp.g3_leakage_risks.length){
      r.push(_modalSection('⚠️','Leakage 위험', sp.g3_leakage_risks, {mt:28, twk:'g3-leak'}));
    }
    // === 🧹 전처리 전략 (state 필드 — gate 도착 시) ===
    if(d.preprocessing_strategy){
      r.push(_modalSection('🧹','전처리 전략 (state)', _toBullets(d.preprocessing_strategy, 240), {mt:28, twk:'g3-prep'}));
    }
    // === 🔧 피처 엔지니어링 (LLM rationale) ===
    if(d.feature_engineering){
      r.push(_modalSection('🔧','피처 엔지니어링', _toBullets(d.feature_engineering, 240), {mt:28, twk:'g3-feat'}));
    }
    // === 🌱 파생 피처 생성 — backend feature_engineer 가 실제 적용한 변환 결과 ===
    // before/after 컬럼 수, 적용된 변환 목록, 신규 컬럼 예시 노출.
    if(sp.fe_after_count!=null){
      const fitems=[];
      // 컬럼 수 변화 한 줄
      if(sp.fe_before_count!=null){
        const _newN=Math.max(0, sp.fe_after_count - sp.fe_before_count);
        fitems.push('원본 '+sp.fe_before_count+'개 → '+sp.fe_after_count+'개 컬럼 (신규 '+_newN+'개)');
      } else {
        fitems.push('최종 '+sp.fe_after_count+'개 컬럼');
      }
      // 적용된 변환
      if(Array.isArray(sp.fe_applied_steps) && sp.fe_applied_steps.length){
        fitems.push('적용된 변환: '+sp.fe_applied_steps.join(' · '));
      }
      // 신규 컬럼 예시 (최대 8개)
      if(Array.isArray(sp.fe_new_columns) && sp.fe_new_columns.length){
        const _show=sp.fe_new_columns.slice(0,8);
        const _more=sp.fe_new_columns.length>8 ? (' 외 '+(sp.fe_new_columns.length-8)+'개') : '';
        fitems.push('신규 컬럼 예시: '+_show.join(', ')+_more);
      }
      r.push(_modalSection('🌱','파생 피처 생성', fitems, {mt:28, twk:'g3-deriv'}));
    } else if(sp.g3_phase==='feature_engineer_start' && sp.fe_before_count!=null){
      // 진행 중 라이브 메시지 (handler 실행 중)
      r.push(_modalSection('🌱','파생 피처 생성', ['원본 '+sp.fe_before_count+'개 컬럼에 변환 적용 중…'], {mt:28, twk:'g3-deriv'}));
    }
    if(!_stageHasLive(2, sp)) r.push(_liveHintRows(2));
    return _stageBox('🧪','전처리 · 피처 분석', r);
  }
  // 4단계 (G4 — 모델 학습)
  // G2 패턴(섹션 헤더 + 들여쓴 불릿). agent 가 끝나는 순서대로 필드 채워짐:
  //   model_selection → candidate_models / hyperparameter_tuner → best_params /
  //   training_executor → best_model / metrics_aggregator → metrics
  if(cur===3){
    const r=[];
    const sp=(d&&d.stage_partial)||{};
    // === ▶ 라이브 진행 상태 (G2 와 동일 — 무조건 1줄 보장) ===
    if(sp.g4_status){
      r.push(_labelRow('▶ 현재 작업', sp.g4_status, {fs:22, mt:8, twk:'g4-status'}));
    } else {
      r.push(_labelRow('▶ 진행 상태', '모델 선택·하이퍼파라미터 튜닝·학습을 진행하고 있습니다…', {fs:22, mt:8, twk:'g4-fallback'}));
    }
    // === 기본 정보 ===
    if(d.chosen_recipe&&d.chosen_recipe.title) r.push(_labelRow('방법론', d.chosen_recipe.title, {mt:14, bold:true}));
    // === 🤖 모델 선정 인사이트 (backend 자연어 publish) ===
    if(Array.isArray(sp.g4_model_insights)&&sp.g4_model_insights.length){
      var _g4mEmoji={'모델 후보 1':'🥇','모델 후보 2':'🥈','모델 후보 3':'🥉','선정 근거':'💭','베이스라인':'📏'};
      r.push(_modalGroupedInsights(sp.g4_model_insights, _g4mEmoji, 'g4-ms', 36));
    }
    // === ⚙️ 하이퍼파라미터 튜닝 인사이트 (모델별 best_params) ===
    if(Array.isArray(sp.g4_hpo_insights)&&sp.g4_hpo_insights.length){
      var _g4hEmoji={'튜닝 결과':'⚙️'};
      r.push(_modalGroupedInsights(sp.g4_hpo_insights, _g4hEmoji, 'g4-hpo', 28));
    }
    // === 🏋️ 학습 결과 인사이트 (모델별 메트릭) ===
    if(Array.isArray(sp.g4_train_insights)&&sp.g4_train_insights.length){
      var _g4tEmoji={'학습 결과':'🏋️'};
      r.push(_modalGroupedInsights(sp.g4_train_insights, _g4tEmoji, 'g4-train', 28));
    }
    // === 🎯 후보 모델 (state 필드 — gate 도착 시 표시) ===
    if(d.candidate_models&&Array.isArray(d.candidate_models)&&d.candidate_models.length){
      r.push(_modalSection('🎯','후보 모델 (state)', d.candidate_models.slice(0,10), {mt:28, twk:'g4-cand'}));
    }
    // === ⚙️ 최적 하이퍼파라미터 (모델별) ===
    if(d.best_params&&typeof d.best_params==='object'&&Object.keys(d.best_params).length){
      const bpItems=[];
      Object.keys(d.best_params).forEach(function(mn){
        const p=d.best_params[mn];
        const pStr=(p!=null&&typeof p==='object')?JSON.stringify(p):String(p==null?'':p);
        bpItems.push(mn+' → '+pStr.slice(0,200));
      });
      r.push(_modalSection('⚙️','최적 하이퍼파라미터', bpItems, {mt:28, twk:'g4-hp'}));
    }
    // === 🏆 최적 모델 ===
    if(d.best_model&&d.best_model.model_name){
      r.push(_labelRow('🏆 최적 모델', d.best_model.model_name, {bold:true, mt:32, fs:24}));
    }
    // === 📊 학습 메트릭 ===
    if(d.best_model&&d.best_model.metrics&&typeof d.best_model.metrics==='object'){
      const m=d.best_model.metrics, ks=Object.keys(m).slice(0,6);
      if(ks.length){
        r.push(_modalSection('📊','학습 메트릭', ks.map(function(k){return k+': '+fmtNum(m[k]);}), {mt:14, twk:'g4-met'}));
      }
    }
    if(!_stageHasLive(3, sp)) r.push(_liveHintRows(3));
    return _stageBox('🏋️','모델 학습', r);
  }
  // 5단계 (G5 — 평가·인사이트)
  // G2 패턴(섹션 헤더 + 들여쓴 불릿). agent 끝나는 순서:
  //   fine_tune → best_model 갱신 / eval_agent → eval_result / explainability / insight → insights
  if(cur===4){
    const r=[];
    const sp=(d&&d.stage_partial)||{};
    // === ▶ 라이브 진행 상태 (G2 와 동일 — 무조건 1줄 보장) ===
    if(sp.g5_status){
      r.push(_labelRow('▶ 현재 작업', sp.g5_status, {fs:22, mt:8, twk:'g5-status'}));
    } else {
      r.push(_labelRow('▶ 진행 상태', '모델 파인튜닝·평가·설명·인사이트를 생성하고 있습니다…', {fs:22, mt:8, twk:'g5-fallback'}));
    }
    // === 기본 정보 ===
    if(d.best_model&&d.best_model.model_name) r.push(_labelRow('대상 모델', d.best_model.model_name, {mt:14, bold:true}));
    // === 📊 평가 인사이트 (backend 자연어 publish) ===
    if(Array.isArray(sp.g5_eval_insights)&&sp.g5_eval_insights.length){
      var _g5eEmoji={'평가 결과':'📊','평가 메트릭':'📈','적응형 임계':'🎯','임계 기준':'🎯','평가 요약':'💡','임계치 미달':'⚠️'};
      r.push(_modalGroupedInsights(sp.g5_eval_insights, _g5eEmoji, 'g5-ev', 36));
    }
    // === 🔍 SHAP 인사이트 (상위 피처) ===
    if(Array.isArray(sp.g5_shap_insights)&&sp.g5_shap_insights.length){
      var _g5sEmoji={'SHAP 상위 피처':'🔍','SHAP 계산 실패':'⚠️'};
      r.push(_modalGroupedInsights(sp.g5_shap_insights, _g5sEmoji, 'g5-shap', 28));
    }
    // === 📝 최종 인사이트 (LLM 한국어 3~5문장 분리) ===
    if(Array.isArray(sp.g5_final_insights)&&sp.g5_final_insights.length){
      var _g5fEmoji={'인사이트':'📝'};
      r.push(_modalGroupedInsights(sp.g5_final_insights, _g5fEmoji, 'g5-final', 28));
    }
    // === 📊 평가 메트릭 (적응형 임계값 비교 표시: "지표: 값 (임계 thr ✓/✗)") ===
    if(d.eval_result&&d.eval_result.metrics&&typeof d.eval_result.metrics==='object'){
      const m=d.eval_result.metrics, ks=Object.keys(m).slice(0,6);
      const _thr=(d.eval_result.thresholds&&typeof d.eval_result.thresholds==='object')?d.eval_result.thresholds:{};
      if(ks.length){
        r.push(_modalSection('📊','평가 메트릭', ks.map(function(k){
          var _line=k+': '+fmtNum(m[k]);
          if(_thr[k]!=null){
            // 임계 metric 은 전부 higher-better (val_f1/val_roc_auc/val_r2 등)
            var _pass=(Number(m[k])>=Number(_thr[k]));
            _line+=' (임계 '+fmtNum(_thr[k])+' '+(_pass?'✓':'✗')+')';
          }
          return _line;
        }), {mt:32, twk:'g5-met'}));
      }
    }
    // === 🎯 적응형 임계 기준 (데이터·카테고리에 따라 동적 산출 — 고정값 아님) ===
    if(d.eval_result&&d.eval_result.threshold_basis){
      r.push(_modalSection('🎯','임계 기준 (데이터·카테고리 적응형)', _toBullets(d.eval_result.threshold_basis, 220), {mt:20, twk:'g5-thr'}));
    }
    // === 💡 평가 요약 ===
    if(d.eval_result&&d.eval_result.rationale){
      r.push(_modalSection('💡','평가 요약', _toBullets(d.eval_result.rationale, 300), {mt:28, twk:'g5-ra'}));
    }
    // === 🔍 설명가능성 ===
    if(d.explainability){
      r.push(_modalSection('🔍','설명가능성', _toBullets(d.explainability, 300), {mt:28, twk:'g5-exp'}));
    }
    // === 📝 인사이트 ===
    if(d.insights&&typeof d.insights==='string'&&d.insights.length>20){
      r.push(_modalSection('📝','인사이트', _toBullets(d.insights, 500), {mt:28, twk:'g5-ins'}));
    }
    if(!_stageHasLive(4, sp)) r.push(_liveHintRows(4));
    return _stageBox('📈','평가 · 인사이트', r);
  }
  // 6단계 (G6 — 리포트·산출물)
  // G2 패턴(섹션 헤더 + 들여쓴 불릿). agent 끝나는 순서:
  //   report_composer → output_paths 누적 / self_learning_dispatch → 마무리
  if(cur===5){
    const r=[];
    const sp=(d&&d.stage_partial)||{};
    const OL={'OUT-01':'PPT'};
    // === ▶ 라이브 진행 상태 (G2 와 동일 — 무조건 1줄 보장) ===
    if(sp.g6_status){
      r.push(_labelRow('▶ 현재 작업', sp.g6_status, {fs:22, mt:8, twk:'g6-status'}));
    } else {
      r.push(_labelRow('▶ 진행 상태', '리포트 합성 및 학습 결과 저장을 진행하고 있습니다…', {fs:22, mt:8, twk:'g6-fallback'}));
    }
    // === 📦 산출물 생성 인사이트 (backend 자연어 publish — 산출물별 ✓/✗) ===
    if(Array.isArray(sp.g6_output_insights)&&sp.g6_output_insights.length){
      var _g6Emoji={'산출물 생성':'📦','종합':'🎯'};
      r.push(_modalGroupedInsights(sp.g6_output_insights, _g6Emoji, 'g6-out', 28));
    }
    // === 🎁 요청 산출물 ===
    if(d.requested_outputs&&Array.isArray(d.requested_outputs)&&d.requested_outputs.length){
      r.push(_modalSection('🎁','요청 산출물', d.requested_outputs.map(function(o){return OL[o]||o;}), {mt:28, twk:'g6-req'}));
    }
    // === ✅ 생성 완료 ===
    if(d.output_paths&&typeof d.output_paths==='object'){
      const ks=Object.keys(d.output_paths);
      if(ks.length){
        r.push(_modalSection('✅','생성 완료', ks.map(function(o){return OL[o]||o;}), {mt:28, twk:'g6-done'}));
      }
    }
    // === 📝 포함될 인사이트 ===
    if(d.insights&&typeof d.insights==='string'&&d.insights.length>20){
      r.push(_modalSection('📝','포함될 인사이트', _toBullets(d.insights, 400), {mt:28, twk:'g6-ins'}));
    }
    if(!_stageHasLive(5, sp)) r.push(_liveHintRows(5));
    return _stageBox('📦','리포트 · 산출물', r);
  }
  return '';
}
// 모달 내부 컨텐츠 — 큰 타이틀 + modalInsightArea + 단계별 안내. 진행바는 카드 본문에 그대로 두고 모달에서 제외(사용자 요구).
function modalHtml(){
  // 단계별 안내 — 단계 N 화면에서 진행 누르면 그 자리에서 단계 N 분석 진행 (cur 그대로 유지).
  //   cur=0 (1단계 업로드)  → G1 분석 → 다음: 분석 방향 카드
  //   cur=1 (2단계 분석방향) → G2 분석 → 다음: 방법론 카드
  //   cur=2 (3단계 방법론)   → G3 분석 → 다음: 모델 전략 카드
  //   cur=3 (4단계 모델전략) → G4 분석 → 다음: 최적 모델 카드
  //   cur=4 (5단계 모델선택) → G5 분석 → 다음: 산출물 카드
  //   cur=5 (6단계 산출물)   → G6 분석 → 다음: 최종 결과
  // insightHtml → #modal-insight (render 에서 직접 갱신, 모래시계 리셋 방지)
  // pending/hourglass → #modal-pending-wrap (render 에서 1회 초기화 후 span 만 갱신)
  const stepNum=cur+1;
  let body='';
  if(errMsg) body+='<div class="err">⚠ '+esc(errMsg)+'</div>';
  // modal 헤더 동기화.
  //   cur=0 (G1→G2 팝업, 주제 나오기 전) = G1 인라인 헤더와 동일 (단일 표현)
  //   cur=2 (G2→G3 팝업) = cur=2 loading 헤더와 동기화 (카테고리별)
  //   그 외 cur (1/3/4/5) = 기존 'N단계 분석 중'
  if(cur===0){
    body+='<div class="modal-title">데이터를 진단하는 중입니다</div>';
    body+='<div class="modal-en">G1 — Data Diagnosis</div>';
    body+='<div class="desc" style="text-align:center;font-size:20px;color:#6b7c95;margin:14px 0 0;line-height:1.5">분석할 수 있는 자료인지 표 구조·열의 뜻·품질·정답이 새는 열을 확인합니다. 확인이 필요한 것이 있으면 질문으로 보여 드립니다.</div>';
  } else {
    // 단계별 동기화 수정. cur(화면 N단계)의 "분석 중"은 G(cur+1) 작업이므로
    //   loading[cur+1] 헤더를 쓴다(cur=1→G2 EDA, 2→G3 전처리, 3→G4 학습, 4→G5 평가, 5→G6 산출물).
    //   이전엔 cur=1·2 를 모두 loading[2](EDA)로 묶고 cur=3~5 는 제네릭 폴백이라 3단계부터 한 칸씩 어긋났다.
    var _mc=(GATE_HEADER_BY_CATEGORY.loading&&GATE_HEADER_BY_CATEGORY.loading[cur+1])||{};
    var _mb=_mc[gateData.category]||_mc._default;
    if(_mb){
      body+='<div class="modal-title">'+_mb.h2+'</div>';
      body+='<div class="modal-en">'+_mb.en+'</div>';
      body+='<div class="desc" style="text-align:center;font-size:20px;color:#6b7c95;margin:14px 0 0;line-height:1.5">'+_mb.desc+'</div>';
    } else {
      body+='<div class="modal-title">'+stepNum+'단계 분석 중</div>';
      body+='<div class="modal-en">Stage '+stepNum+' analysis in progress…</div>';
    }
  }
  return body;
}
// G5 baseline 미달 선택 팝업(화면 중앙 오버레이 #baselineChoiceOverlay 내부 카드).
//   학습한 진짜 모델이 기준선(Dummy)을 못 이긴 경우(첫 통과에서 판정, 자동 재시도 없음),
//   두 갈래(계속/처음으로)를 빨강 강조로 제시. updateBaselineChoice() 가 표시·숨김 제어.
function updateBaselineChoice(){
  const el=document.getElementById('baselineChoiceOverlay');
  if(!el) return;
  const atG5=((curGate()==='G5')||(cur===4));
  const active=atG5 && !!(gateData&&gateData.baseline_not_beaten) && !_g5ContinueChosen
    && !!jobId && !isFailed() && !isCompleted();
  if(!active){ if(el.style.display!=='none') el.style.display='none'; el._sig=null; return; }
  const props=((gateData&&gateData.proposals)||[]).filter(function(p){return !p.is_custom;});
  const sig=props.slice(0,2).map(function(p){return p.title;}).join('|');
  if(el._sig!==sig){ el._sig=sig; el.innerHTML=baselineChoicePopup(props); }
  el.style.display='flex';
}
function baselineChoicePopup(llmProps){
  const names=(llmProps||[]).filter(function(p){return !p.is_custom;}).slice(0,2)
    .map(function(p){return p.title;}).filter(function(s){return !!s;});
  const nameTxt=names.length?names.map(esc).join(', '):'상위 모델';
  return '<div style="background:#fff5f5;border:2px solid #e23b3b;border-radius:20px;padding:34px 40px;max-width:720px;width:100%;box-shadow:0 28px 70px rgba(0,0,0,.45);animation:cmIn .3s ease">'
    +'<div style="font-size:25px;font-weight:800;color:#c62828;margin-bottom:14px">⚠ 모델이 기준선(Dummy)을 못 이겼습니다</div>'
    +'<div style="font-size:18px;color:#3a4a5e;line-height:1.65;margin-bottom:22px">학습한 모델들이 단순 기준선(Dummy)조차 넘지 못했습니다. 데이터 신호가 약하거나 타깃·피처 설정의 재검토가 필요할 수 있습니다. 어떻게 진행할까요?</div>'
    +'<div style="display:flex;gap:16px;flex-wrap:wrap">'
    +'<button onclick="_g5ContinueChosen=true;try{render();}catch(e){}" style="flex:1;min-width:260px;background:#1f3e5c;color:#fff;border:none;border-radius:14px;padding:20px 24px;font-size:19px;font-weight:700;cursor:pointer;text-align:left">계속 진행 ▶'
    +'<div style="font-size:14px;font-weight:500;opacity:.85;margin-top:7px">더미 제외 상위 2개 모델('+nameTxt+') 중에서 선택</div></button>'
    +'<button onclick="goToStart()" style="flex:1;min-width:260px;background:#fff;color:#c62828;border:2px solid #e23b3b;border-radius:14px;padding:20px 24px;font-size:19px;font-weight:700;cursor:pointer;text-align:left">처음으로 돌아가기 ↺'
    +'<div style="font-size:14px;font-weight:500;opacity:.85;margin-top:7px">작업을 끝내고 시작 화면에서 새로 시작</div></button>'
    +'</div></div>';
}
function contentGate(){
  const tg='G'+(cur+1);           // 사용자가 보고 싶은 게이트 (cur 기준). cur=1→G2 ... cur=5→G6
  const ag=curGate();             // 백엔드 현재 게이트
  // 모달 활성 시 카드 본문은 헤더만. 모달이 분석 내용을 보여주므로 중복 제거.
  if(inModalLoading()) return gateHeader(tg);
  // 방금 제출한 게이트이고 다음 게이트 미도착(분석 중) → 캐시 proposals 재표시 방지
  // G3 진행 시 G3 선택카드로 regress 하는 버그 fix.
  //   resume 재실행 중 backend 가 stale 이전 게이트 'G2' 를 publish 하면 ag='G2'.
  //   cur=2(tg='G3') 에선 ag='G2'<'G3' 라 기존 `!ag` 가드를 못 타고 d=gateCache['G3'] → G3 카드 regress.
  //   제출한 게이트(tg)로 분석 중인데 ag 가 그와 같거나(stale republish) 더 낮은 stale 게이트면 카드 대신 로딩 표시.
  // 도메인(프록시) 한정 '선택화면 되돌아옴' 버그 핵심 수정: '<' → '<='.
  //   증상: 도메인(localhost 아님)에서 2·3·4단계 옵션 제출 후 분석 도중 같은 단계 옵션 카드로 회귀.
  //   원인: 백엔드가 다음 단계 분석 중 '방금 제출한 게이트(tg)'를 stale 로 잠깐 republish(ag===tg).
  //     이때 analyzing()=false → analyzeStart=null → _modalGateReady(41%/6s) 미충족 → inModalLoading=false
  //     → 이 카드 분기로 떨어진다. localhost 는 그 창이 짧아 거의 안 걸리지만, 프록시 지연이 큰 도메인
  //     에선 2.5초 폴링이 그 창에 걸려 재현. 기존 '<' 는 ag===tg(동일 게이트 stale)를 못 잡아 G(tg) 카드 재노출.
  //   수정: 제출한 게이트(tg)와 같거나 낮은 stale 게이트면 카드 대신 로딩(다음 게이트 G(tg+1) 도착 시 전진).
  //   안전성: 가드는 lastSubmittedGate===tg 일 때만 — 즉 '이미 제출한' 게이트에만 적용. 처음 도착(미제출)
  //     단계는 lastSubmittedGate!==tg 라 카드 정상 표시. 다음 게이트(ag>tg) 도착 시 가드 해제되어 전진.
  var _agStaleLow = !ag || (/^G[2-6]$/.test(ag) && parseInt(ag.slice(1),10) <= parseInt(tg.slice(1),10));
  if(lastSubmittedGate===tg && _agStaleLow){ return gateHeader(tg)+loadingBlock(); }
  // 실시간: ag===tg면 gateData, 뒤로가기 등 이전 단계: 캐시 사용
  // stale: resume 직후 analyzing() 미확인 구간은 이전 gate_data 무시
  const _staleRun=!!(lastSubmittedGate&&!_sawAnalyzingAfterSubmit);
  let d=_staleRun?{}:((ag===tg)?gateData:_gateBack(tg));
  const g=tg;
  // G2 주제 단계에서 transient gateData(gate 빈값)로 topic_proposals 가
  //   사라져 모달이 깜빡이며 없어지는 것을 방지: 캐시에 보존된 topic_proposals 로 폴백.
  if(g==='G2' && g2SubStage==='topic' && !(d.topic_proposals||[]).length){
    var _c2=gateCache['G2'];
    if(_c2 && (_c2.topic_proposals||[]).length) d=_c2;
  }
  const props=(d.proposals)||[];
  // G2 Sub-1 (주제 선정 팝업).
  // g2SubStage='topic' + topic_proposals 도착했을 때만 팝업 모달 표시.
  // topic_proposals 없으면 (백그라운드 prefetch 미완료) → G1 모달 / 로딩 유지.
  if(g==='G2' && g2SubStage==='topic' && (d.topic_proposals||[]).length){
    // 팝업 표시 즉시 5개 분석 방향 백그라운드 선생성 1회 발사(추천부터).
    _g2FirePrefetch(d);
    // cur 변경 시 topicDismissed 자동 해제 (modalDismissed 와 동일 패턴).
    if(topicDismissed && _topicDismissedCur!==cur){ topicDismissed=false; }
    // 사용자가 ✕ 로 팝업 닫음 — 본문에 "다시 열기" 버튼만 표시. 주제 선택은 필수이므로 진행 불가 안내.
    if(topicDismissed && _topicDismissedCur===cur){
      return gateHeader(g)
        +'<div style="background:#f0f4fa;border:1px solid #d6e0ed;border-radius:14px;padding:22px 26px;margin-bottom:16px;display:flex;justify-content:space-between;align-items:center;gap:18px;flex-wrap:wrap">'
        +'<div style="font-size:18px;color:#1f3e5c"><b>🎯 주제 선정 팝업이 닫혔습니다.</b><br><span style="font-size:15px;color:#6b7c95">다음 단계 진행을 위해 주제를 선택해야 합니다.</span></div>'
        +'<button class="topicbtn" onclick="reopenTopicPopup()">주제 선정 다시 열기 ▶</button>'
        +'</div>';
    }
    // 본인 명시 "팝업에는 무조건 주제만". gateHeader 제외.
    return g2TopicCards(d);
  }
  // G1 단축 Z' — G2 에서 proposals 없을 때 (gate_direction 진행 중)
  // "주제 선정" 영역 먼저 표시 + 분석 방향 영역엔 spinner.
  if(g==='G2' && !props.length && d.g2_pending){
    // 팝업(inModalLoading)이 활성일 때는 팝업에서만 표시 — 인라인 중복 제거.
    // G1 도메인 박스(g2TopicArea) 는 단계 2 인라인에 노출 금지 — 사용자 명시 요구.
    if(inModalLoading()) return gateHeader(g)+loadingBlock();
    return gateHeader(g)
      +'<div style="background:#fffbeb;border:1px solid #fde68a;border-radius:8px;padding:14px 16px;margin-bottom:10px">'
      +'<div style="font-size:18px;font-weight:600;color:#92400e;margin-bottom:6px">🔄 분석 방향 카드 생성 중…</div>'
      +'<div style="font-size:18px;opacity:.8">잠시만 기다려 주세요. 곧 추천 카드가 표시됩니다.</div>'
      +'</div>'
      +loadingBlock();
  }
  if(!props.length){ return gateHeader(g)+loadingBlock(); }
  // filter out backend-injected custom placeholder — customCard is added separately below
  const llmProps=props.filter(function(p){ return !p.is_custom; });
  if(!llmProps.length){ return gateHeader(g)+loadingBlock(); }
  // G5 baseline 미달 선택은 화면 중앙 오버레이(#baselineChoiceOverlay)로
  //   표시(updateBaselineChoice). 여기 본문은 G5 카드를 그대로 깔아두고 오버레이가 그 위를 덮는다.
  let recId=llmProps.reduce(function(a,b){ return (b.score||0)>(a.score||0)?b:a; }, llmProps[0]).id;
  if(selId===null || selGate!==g){ selId=recId; selGate=g; }
  let cards=llmProps.map(function(p,i){ return propCard(p,i,recId); }).join('');
  if(g==='G2'||g==='G3'||g==='G4'||g==='G5') cards+=customCard(llmProps.length);
  let pop='';
  if(animatedGate!==g){ pop=' popin'; animatedGate=g; if(g==='G6') g5Checked={}; setTimeout(function(){ try{ window.scrollTo({top:0,behavior:'smooth'}); }catch(e){} }, 30); }
  // G2 인라인에서도 G1 도메인 박스(g2TopicArea) 제거 — 단계별 콘텐츠 분리 요구.
  // G6 (산출물 선택) 화면은 산출물 카드만 표시 — 최적 모델·평가 결과 박스 숨김
  return gateHeader(g)+'<div class="opts'+pop+'">'+cards+'</div>';
}
function rcard(title, inner){ return '<div class="rcard"><h4>'+title+'</h4>'+inner+'</div>'; }
function contentResult(){
  const g=gateData; let panels='';
  if(g.eda_summary) panels+=rcard('데이터 요약 (EDA)','<p class="rtext">'+esc(g.eda_summary)+'</p>');
  if(g.best_model && typeof g.best_model==='object'){
    const m=g.best_model; let h='<div class="kpi">';
    if(m.model_name) h+='<div class="it"><div class="v">'+esc(m.model_name)+'</div><div class="l">최적 모델</div></div>';
    if(m.metrics && typeof m.metrics==='object'){ const mk=Object.keys(m.metrics)[0]; if(mk) h+='<div class="it"><div class="v">'+esc(fmtNum(m.metrics[mk]))+'</div><div class="l">'+esc(mk)+'</div></div>'; }
    h+='</div>'; panels+=rcard('최적 모델', h);
  }
  if(g.eval_result && typeof g.eval_result==='object'){
    const ev=g.eval_result; let h='';
    if(ev.rationale) h+='<p class="rtext">'+esc(ev.rationale)+'</p>';
    if(ev.metrics && typeof ev.metrics==='object'){ const ks=Object.keys(ev.metrics).slice(0,3); h+='<div class="kpi" style="margin-top:10px">'+ks.map(function(k){return '<div class="it"><div class="v">'+esc(fmtNum(ev.metrics[k]))+'</div><div class="l">'+esc(k)+'</div></div>';}).join('')+'</div>'; }
    if(h) panels+=rcard('평가 결과', h);
  }
  if(g.insights) panels+=rcard('인사이트','<p class="rtext">'+esc(g.insights)+'</p>');
  const reqOuts=g.requested_outputs||[];
  const OL={'OUT-01':'PPT 프레젠테이션'};
  const outputPaths=g.output_paths||{};
  const dlKeys=Object.keys(outputPaths);
  if(reqOuts.length||dlKeys.length){
    const allOuts=reqOuts.length?reqOuts:dlKeys;
    const EXT={'OUT-01':'pptx'};
    const ICON={'OUT-01':'📊'};
    const dlHtml=allOuts.map(function(o){
      if(outputPaths[o]){
        const url=API+'/pipeline/download/'+jobId+'/'+encodeURIComponent(o);
        // download 파일명에 점(.)+확장자를 명시. 이전엔 'ada_pptx'(확장자 없음)라
        //   동일출처 다운로드가 실패 응답(JSON)을 받으면 브라우저가 ada_pptx.json 으로 저장하던 버그.
        return '<a href="'+esc(url)+'" download="ada.'+esc(EXT[o]||'bin')+'" class="dlbtn">'+esc(ICON[o]||'📦')+' '+esc(OL[o]||o)+'<span style="font-size:13px;opacity:.75;margin-left:4px">다운로드</span></a>';
      }
      return '<span class="dlbtn unavail">'+esc(ICON[o]||'📦')+' '+esc(OL[o]||o)+'<span style="font-size:13px;opacity:.75;margin-left:4px">생성 실패</span></span>';
    }).join('');
    panels='<div class="rcard" style="grid-column:1/-1"><h4>📥 산출물 다운로드</h4><div style="display:flex;flex-wrap:wrap;margin-top:8px">'+dlHtml+'</div></div>'+panels;
  }
  if(!panels) panels='<div class="rcard"><p class="rtext">결과를 불러오는 중…</p></div>';
  return '<div class="res"><div class="ahdr"><h2>분석 완료 🎉</h2></div><p class="desc">데이터를 분석한 결과입니다.</p><div class="grid2">'+panels+'</div></div>';
}
function content(i){
  if(i===0){
    // G1 단계가 두 가지 상태를 가진다.
    //   (a) jobId 없음 → 파일 선택·의도 입력 화면(기존)
    //   (b) jobId 있음 + 분석 중 → 데이터 파악 진행 화면(15단계 백엔드 작업).
    //       이 화면을 끝까지 보여주다 G2 proposals 도착 시 poll() 이 cur=1 로 전환.
    // 정지 후 prev 로 G1 복귀(_suppressG1Advance) 시엔 분석 화면이 아니라
    //   업로드 첫 화면(드롭존)을 띄운다. 사용자가 다른 파일·의도로 새로 분석할 수 있게.
    //   (라이브 G1 분석 중에는 _suppressG1Advance=false 라 기존 분석 화면 유지.)
    const _dg=shownDiagnosis();
    if(_dg) return diagnosisScreen(_dg);
    if(jobId && !_suppressG1Advance){
      // 모달 활성 시 카드 본문은 헤더만 (모달이 partial domain·loadingBlock 모두 표시).
      if(inModalLoading()){
        return '<div class="ahdr" style="opacity:.55"><h2>데이터를 진단하는 중입니다</h2>'
          +'<div class="en">G1 — Data Diagnosis</div></div>';
      }
      // 모달이 뜨기 전이거나 닫은 상태
      return '<div class="ahdr"><h2>데이터를 진단하는 중입니다</h2>'
        +'<div class="en">G1 — Data Diagnosis</div></div>'
        +'<p class="desc">분석할 수 있는 자료인지 표 구조·열의 뜻·품질·정답이 새는 열을 확인합니다.</p>'
        +loadingBlock();
    }
    const has=!!selectedFile;
    const t=has?('선택됨: '+esc(selectedFile.name)):'파일을 끌어다 놓거나 선택';
    // 사전 분석 UI (사용자 자연 연장).
    let prefetchUi='';
    if(has && prefetchPreview){
      let pvHtml='';
      pvHtml+='<div style="margin-top:8px;font-size:23px;opacity:.85">컬럼 <b>'+prefetchPreview.cols+'개</b>';
      if(prefetchPreview.columns && prefetchPreview.columns.length){
        pvHtml+=' &nbsp;·&nbsp; '+prefetchPreview.columns.slice(0,6).map(esc).join(', ');
        if(prefetchPreview.cols>6) pvHtml+=' …';
      }
      pvHtml+='</div>';
      let resultHtml='';
      if(prefetchResult && prefetchResult.category){
        resultHtml+='<div style="margin-top:10px;display:flex;flex-wrap:wrap;gap:8px;font-size:23px">';
        resultHtml+='<span style="background:#dcfce7;color:#15803d;padding:5px 12px;border-radius:4px"><b>추정 카테고리</b> '+esc(prefetchResult.category)+'</span>';
        if(prefetchResult.target_column){
          resultHtml+='<span style="background:#dbeafe;color:#1d4ed8;padding:5px 12px;border-radius:4px"><b>추정 타겟</b> '+esc(prefetchResult.target_column)+'</span>';
        }
        resultHtml+='</div>';
        if(prefetchResult.auto_intent && !intentText.trim()){
          resultHtml+='<div style="margin-top:8px;font-size:18px;color:#6b7280">💡 자동 추천 의도: <i>'+esc(prefetchResult.auto_intent)+'</i> &nbsp;<span style="opacity:.7">(의도란에 자유롭게 수정해 입력하세요)</span></div>';
        }
      } else if(prefetchSig){
        resultHtml='<div style="margin-top:8px;font-size:18px;color:#10b981">🟢 사전 분석 중… (의도를 입력하시는 동안 진행됩니다)</div>';
      }
      prefetchUi='<div style="background:#f0fdf4;border-left:4px solid #10b981;padding:14px 18px;margin:10px 0;border-radius:6px">'
        +'<div style="font-weight:700;color:#065f46;font-size:23px">📊 파일 사전 분석</div>'
        +pvHtml+resultHtml+'</div>';
    }
    return '<div class="ahdr"><h2>데이터 업로드</h2></div><p class="desc">파일을 올리면 분석할 수 있는 자료인지 먼저 진단합니다.</p>'
      +'<div class="dz'+(has?' has':'')+'" id="dz"><svg class="ic" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><path d="M7 18a4 4 0 0 1-.5-7.97A6 6 0 0 1 18 8.5a3.5 3.5 0 0 1 .5 6.96"/><path d="M12 19v-7"/><path d="m9 14 3-3 3 3"/></svg>'
      +'<div style="flex:1"><div class="t" id="dzt">'+t+'</div><div class="s">CSV · TSV · XLSX · XLS · JSON · PARQUET · ZIP</div></div>'
      +'<button class="browse" id="browseBtn">찾아보기</button></div>'
      +'<input type="file" id="fileInput" style="display:none" accept=".csv,.tsv,.txt,.xlsx,.xls,.json,.parquet,.zip">'
      +prefetchUi
      +'<textarea class="intent" id="intentInput" placeholder="💬 분석 의도 — 예) 타이타닉 승객의 생존 여부를 예측하고 싶어요"></textarea>';
  }
  if(i>=1 && i<=5) return diagNotice()+contentGate();
  return contentResult();
}
function primaryLabel(){
  if(busy){ const _bSec = busyStartedAt ? Math.floor((Date.now()-busyStartedAt)/1000) : 0; return '… 처리 중 ('+_bSec+'초)'; }
  if(paused) return '▶ 재시작';
  if(cur===0 && jobId){
    const _dg=shownDiagnosis();
    if(!_dg) return '진단 중';
    if(diagNoAi(_dg) && (_dg.verdict||{}).level!=='reject') return '다시 진단 ▸';
    if(diagUnanswered(_dg).length) return '질문에 답하기 ▸';
    if(!diagReady(_dg) && (_dg.verdict||{}).level==='hold') return '답 바꾸기 ▸';   // 답은 다 했지만 그 답으로는 넘어갈 수 없다
    return !diagChanged() && !!waitingDiagnosis() && /^(pass|caution)$/.test((_dg.verdict||{}).level) ? '진행 ▸' : '다시 판정 ▸';
  }
  if(cur===0) return '⬆ 업로드';
  if(cur===LAST) return '📥 완료';
  // 정지(navUnlocked) 눌림 중에는 어느 단계든 '재진행' 표기.
  //   누르면 그 단계를 현재 선택 카드로 재실행(doResume). cur<frontier(지난 단계)도 동일.
  if(cur>=1 && cur<=5 && (navUnlocked || cur<frontier)) return '🔄 재진행 ▸';
  return '진행 ▸';
}
// 자동 리루프(5단계) 진행 배너 갱신. stage_partial.rollback_active 기반.
//   우하단 고정 — 메인 모달 본문에 간섭하지 않고 1·2·3차 롤백 단계·사유를 빨강 강조로 안내한다.
function updateRollbackBanner(){
  const el=document.getElementById('rollbackBanner');
  if(!el) return;
  const sp=(gateData&&gateData.stage_partial)||{};
  const active=!!sp.rollback_active && !!jobId && !isFailed() && !isCompleted();
  if(!active){ el.style.display='none'; el._sig=null; return; }
  const tier=+sp.rollback_tier||0;
  const max=+sp.rollback_max||3;
  const desc=sp.rollback_desc||(tier+'차 롤백');
  const reason=sp.rollback_reason||'평가 임계 성능 미달';
  const etaSec=+sp.rollback_eta_sec||0;
  const etaTxt=etaSec>=60?('약 '+Math.round(etaSec/60)+'분'):(etaSec>0?('약 '+etaSec+'초'):'잠시');
  const stageLabel='5단계 · 평가(임계 성능 목표)';
  const sig=tier+'|'+max+'|'+desc+'|'+reason+'|'+etaSec;
  if(el._sig===sig){ el.style.display='block'; return; }  // 내용 동일 → 재렌더 생략(깜빡임 방지)
  el._sig=sig;
  let dots='';
  for(let i=1;i<=max;i++){
    const on=i<=tier;
    dots+='<span style="font-size:12px;font-weight:700;padding:3px 10px;border-radius:999px;'+(on?'background:#e23b3b;color:#fff':'background:#f1dada;color:#c08a8a')+'">'+i+'차</span>';
  }
  el.innerHTML='<div style="font-size:16px;font-weight:800;color:#c62828;margin-bottom:4px">⚠ 자동 재시도(롤백) 진행 중</div>'
    +'<div style="font-size:12px;font-weight:700;color:#9a5a5a;margin-bottom:9px">'+esc(stageLabel)+'</div>'
    +'<div style="display:flex;gap:7px;margin-bottom:10px">'+dots+'</div>'
    +'<div style="font-size:15px;font-weight:700;color:#1f3e5c;margin-bottom:5px">'+esc(desc)+'</div>'
    +'<div style="font-size:13px;color:#9a5a5a;margin-bottom:5px">사유: '+esc(reason)+'</div>'
    +'<div style="font-size:13px;color:#9a5a5a;margin-bottom:8px">예상 추가 시간: <b>'+etaTxt+'</b></div>'
    +'<div style="font-size:12px;color:#8a98ad;line-height:1.45">조건을 만족할 때까지 자동으로 보강·재학습합니다. 화면은 그대로 두셔도 됩니다(현재 단계 유지).</div>';
  el.style.display='block';
}
function render(){
  // 모든 textarea/input 포커스 보존 (polling render 시 포커스·커서 잃지 않게)
  // 주제 팝업 textarea (topiccust-ta), 분석 방향 직접 입력 (cust), G1 의도 입력 (intentInput) 등
  const _activeEl = document.activeElement;
  const _activeId = (_activeEl && _activeEl.id) || null;
  const _activeTag = (_activeEl && _activeEl.tagName) || null;
  let _selStart = 0, _selEnd = 0;
  try{
    if(_activeEl && _activeEl.selectionStart !== undefined){
      _selStart = _activeEl.selectionStart;
      _selEnd = _activeEl.selectionEnd;
    }
  }catch(e){}
  const sc=document.getElementById('steps');
  // 완료표시·진행바는 단조증가 prog(=max(frontier,maxReached)) 기준으로 그린다.
  //   backend 가 다음 단계 분석 초기에 stale 이전 게이트를 잠깐 publish 하면 computeFrontier 가
  //   frontier 를 낮춰(예: 4단계(G4) 분석 시작 시 G2 publish → frontier=1) 이미 완료된 3단계 ✓ 가
  //   풀려 원래 상태로 되돌아가던 버그를 수정. maxReached 는 절대 내려가지 않아 완료 단계가 유지된다.
  let prog=Math.max(frontier,maxReached);
  // 완료 신호가 와도 본문이 완료페이지(cur=LAST)로 전진하기 전(G6 산출물
  //   생성·타이핑 hold 중)에는 마지막 7단계를 미리 done 처리하지 않는다.
  //   (computeFrontier 가 isCompleted 시 frontier=LAST 로 점프 → 6단계 진행 중인데 7단계가
  //    완료로 표시돼 "6단계 건너뛰고 7단계로 넘어간 것처럼" 보이던 버그.)
  if(isCompleted() && cur<LAST) prog=Math.min(prog, cur);
  const fillPct=(prog/(N-1))*100;
  let html='<div class="line"></div><div class="fill" style="width:calc((100% - 68px) * '+(fillPct/100)+')"></div>';
  steps.forEach(function(s,i){
    let cls, inner;
    if(i===cur){ cls='active'; inner=(i<prog?'✓':(i+1)); }
    else if(i<=prog){ cls='done'; inner='✓'; }
    else { cls='pending'; inner=(i+1); }
    if(i<=maxReached && i!==cur) cls+=' reachable';
    html+='<div class="step '+cls+'" data-i="'+i+'"><div class="dot">'+inner+'</div><div class="lab"><div class="nm">'+s.label+'</div><div class="sub">'+s.sub+'</div></div></div>';
  });
  sc.innerHTML=html;
  sc.querySelectorAll('.step.reachable').forEach(function(el){ el.onclick=function(){ var _ni=+el.dataset.i; if(_ni===5 && cur!==5) g5Checked={}; cur=_ni; if(cur<frontier) follow=false; paused=false; render(); }; });

  // 1~7 모든 단계 공통: 본문은 변화 있을 때만 innerHTML 교체 (SVG 애니메이션 리셋 방지).
  // 진행바는 500ms 마다 변하므로 별도 pb-area div 에 독립 갱신.
  var _nc=(errMsg?('<div class="err">⚠ '+esc(errMsg)+'</div>'):'')+content(cur);
  var _ce=document.getElementById('content');
  if(_ce._last!==_nc){_ce._last=_nc;_ce.innerHTML=_nc;}
  document.getElementById('pb-area').innerHTML=progressBar();
  try{ updateRollbackBanner(); }catch(e){}
  try{ updateBaselineChoice(); }catch(e){}
  updateAsk();
  // loadMsg·agentLabel 은 DOM 파괴 없이 직접 갱신 (innerHTML 리셋 방지 → SVG 애니메이션 유지)
  var _lmEl=document.getElementById('lmsg');
  if(_lmEl) _lmEl.textContent=loadMsg()+'…';
  var _laEl=document.getElementById('lagent');
  if(_laEl){var _agl2=_curAgentLabel();if(_agl2&&!(lastSubmittedGate&&!_sawAnalyzingAfterSubmit)){_laEl.innerHTML='현재 작업: <b>'+esc(_agl2)+'</b>';}else{_laEl.textContent='';}}
  // 상단 'prog-meta'(현재 단계·진행률 문구) 제거(사용자 요구). 관련 DOM 갱신도 삭제.
  const stt=document.getElementById('status');
  if(paused){ stt.textContent='⏸ 일시정지됨'; stt.className='status paused'; }
  else if(isFailed()){ stt.textContent='⛔ 실패'; stt.className='status failed'; }
  else if(isCompleted() && cur>=LAST){ stt.textContent='✓ 완료'; stt.className='status done'; }
  else if(isCompleted()){ stt.textContent='산출물 마무리 중'; stt.className='status'; }
  else if(atDiagnosis()){ stt.textContent='확인 대기'; stt.className='status'; }
  else if(jobId){ stt.textContent='진행 중'; stt.className='status'; }
  else { stt.textContent='대기'; stt.className='status'; }
  if(cur===0){
    const fi=document.getElementById('fileInput'), dz=document.getElementById('dz'),
          br=document.getElementById('browseBtn'), it=document.getElementById('intentInput');
    if(br&&fi) br.onclick=function(e){ e.stopPropagation(); fi.click(); };
    if(dz&&fi) dz.onclick=function(){ fi.click(); };
    // 파일 선택 즉시 client 파싱 + prefetch.
    if(fi) fi.onchange=function(){ if(fi.files[0]){ selectedFile=fi.files[0]; render(); startPrefetch(fi.files[0]); } };
    if(dz){ dz.ondragover=function(e){ e.preventDefault(); }; dz.ondrop=function(e){ e.preventDefault(); if(e.dataTransfer.files[0]){ selectedFile=e.dataTransfer.files[0]; render(); startPrefetch(e.dataTransfer.files[0]); } }; }
    if(it){
      it.value=intentText;
      it.oninput=function(){
        intentText=it.value;
        // auto_intent 추천 표시는 사용자가 직접 입력 시작하면 더 이상 안내 안 함
        if(prefetchResult && prefetchResult.auto_intent && it.value.trim()){ prefetchResult.auto_intent=null; }
      };
    }
  }
  if(cur>=1 && cur<=5){
    // 산출물 재진행 버그 핵심 수정.
    //   기존 isG5=curGate()==='G6' 는 '7단계 완료 후 6단계로 되돌아온' 경우 curGate()=null
    //   (완료 시 gate 제거)이라 false 가 되어, 산출물 카드 클릭이 g5Checked 에 반영되지 않고
    //   selId 만 바뀌었다. 그 결과 doResume 이 stale 한 '첫 선택' g5Checked 를 그대로 보내
    //   재진행해도 처음 고른 산출물이 계속 생성됐다. 6단계(cur===5)에선 항상 멀티선택 토글로 동작.
    const isG5=(cur===5)||(curGate()==='G6');
    document.querySelectorAll('.opt').forEach(function(el){ el.onclick=function(){
      const pid=el.dataset.pid;
      if(isG5){ g5Checked[+pid]=!g5Checked[+pid]; render(); }
      else { selId=(pid==='custom')?'custom':(+pid); render(); }
    }; });
    const tc=document.getElementById('cust');
    if(tc){ tc.value=customText; tc.onclick=function(e){ e.stopPropagation(); };
      tc.onfocus=function(){ selId='custom'; document.querySelectorAll('.opt').forEach(function(el){ el.classList.toggle('sel', el.dataset.pid==='custom'); }); };
      tc.oninput=function(){ customText=tc.value; }; }
  }
  // 주제 팝업 표준 라디오 onchange 핸들러
  document.querySelectorAll('input[type=radio][name=topicchoice]').forEach(function(r){
    r.onchange=function(){
      if(r.value==='custom'){ selectedTopic={custom:topicCustomText}; }
      else { selectedTopic={id:+r.value}; }
      saveState(); render();
    };
  });
  var tta=document.getElementById('topiccust-ta');
  if(tta){
    tta.value=topicCustomText;
    tta.onfocus=function(){
      var r=document.querySelector('input[type=radio][value=custom]');
      if(r) r.checked=true;
      selectedTopic={custom:topicCustomText};
      saveState();
    };
    tta.oninput=function(){
      topicCustomText=tta.value;
      if(selectedTopic && selectedTopic.custom!==undefined){
        selectedTopic.custom=topicCustomText;
        var b=document.getElementById('topicSubmitBtn'); if(b) b.disabled=!topicCustomText.trim();
      }
    };
  }
  var sb=document.getElementById('topicSubmitBtn');
  if(sb){
    sb.onclick=async function(){
      if(sb.disabled) return;
      // 뒤로가기로 G2 주제 화면에 돌아온 경우 gateData 가 비어있을 수 있어
      //   캐시(gateCache['G2'])를 폴백으로 써 주제 후보를 항상 확보(라이브 땐 gateData 우선).
      var d=(gateData&&(gateData.topic_proposals||[]).length)?gateData:(gateCache['G2']||gateData);
      var tps=(d&&d.topic_proposals)||[];
      var topicText='';
      if(selectedTopic.custom!==undefined){ topicText=topicCustomText.trim(); }
      else { var t=tps.find(function(x){return x.id===selectedTopic.id;}); topicText=(t&&t.title)||''; }
      if(!topicText){ return; }
      g2DirectionsBusy=true; g2DirectionsStartedAt=Date.now(); render();
      try{
        var _resp=await api('/pipeline/gate/G2/directions/'+jobId,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({topic:topicText})});
        window._g2_selectedTopicText=topicText;
        g2DirectionsReady=true;
        g2SubStage='direction';
        // 재생성된 분석 방향을 캐시에 즉시 반영. 뒤로가기(폴링 정지) 상태에서도
        //   새 방향 카드가 곧바로 보인다. (폴링 재시작은 백엔드 상위 단계로 끌려가므로 하지 않음.)
        if(_resp && (_resp.proposals||[]).length){
          var _g2c=gateCache['G2']||{}; _g2c.gate='G2'; _g2c.proposals=_resp.proposals; gateCache['G2']=_g2c;
        }
        saveState();
      }catch(e){ errMsg='분석 방향 생성 실패 — '+e.message; }
      finally{ g2DirectionsBusy=false; g2DirectionsStartedAt=null; render(); }
    };
  }

  // 활성 textarea/input 포커스 + 커서 위치 복원 (render 후)
  // generic: id 있는 모든 textarea/input 에 적용
  if(_activeId && (_activeTag === 'TEXTAREA' || _activeTag === 'INPUT')){
    const _newEl = document.getElementById(_activeId);
    if(_newEl && _newEl !== _activeEl){
      try{ _newEl.focus(); }catch(e){}
      try{ _newEl.setSelectionRange(_selStart, _selEnd); }catch(e){}
    }
  }

  const prev=document.getElementById('prevBtn'), next=document.getElementById('nextBtn'),
        stop=document.getElementById('stopBtn'), prim=document.getElementById('primaryBtn');
  prev.innerHTML=(cur===0)?'← 시작 화면':'← 이전 단계';
  // 정지 토글 기반 네비게이션 게이트. 1~6단계(cur=0~5)에서 정지(navUnlocked)가
  //   눌려 있어야만 이전/다음 단계 활성. 기본은 잠금(비활성). 정지 버튼은 진행 옆에 항상 노출.
  stop.style.display='inline-flex';
  stop.classList.toggle('engaged', navUnlocked);
  // '처음(시작화면)으로' 버튼도 정지(navUnlocked) 연동: 기본 비활성, 정지 누르면 활성+흰색 채움.
  var home=document.getElementById('homeBtn');
  if(home){ home.disabled=!navUnlocked; home.classList.toggle('engaged', navUnlocked); }
  if(cur>=0 && cur<=5){
    prev.disabled=!navUnlocked;
    next.disabled=!navUnlocked || (cur>=maxReached);
  }else{
    prev.disabled=false;                 // 7단계(완료) — 기존 동작 유지
    next.disabled=(cur>=maxReached);
  }
  const _tg='G'+(cur+1);  // 새 컨벤션: cur 인덱스 → 백엔드 게이트 코드
  const _cd=gateCache[_tg]||{};
  const _llmCount=function(d){ return (d.proposals||[]).filter(function(p){return !p.is_custom;}).length; };
  const atCurrentGate=(cur===frontier)&&!!curGate()&&_llmCount(gateData)>0;
  const atPastGate=(cur<frontier)&&cur>=1&&cur<=5&&_llmCount(_cd)>0;
  // 실패 후 이전 단계로 돌아온 경우: curGate()=null 이어도 캐시 proposals 있으면 진행 허용
  const atFailedRetry=isFailed()&&cur>=1&&cur<=5&&(_llmCount(_cd)>0||_llmCount(gateData)>0);
  // '카드는 보이는데 진행 버튼이 안 켜짐' fix (도메인 느린 LLM 구간).
  //   느린 Ollama 로 백엔드가 잠깐 stale·낮은 게이트(또는 null)를 publish 하면 frontier 가 cur 과
  //   어긋나, contentGate 는 캐시 proposals 로 G3 카드를 그리는데 atCurrentGate(cur===frontier)·
  //   atPastGate(cur<frontier)는 둘 다 false 가 되어 버튼만 죽었다. → contentGate 와 '동일한
  //   데이터 선택(_dispD)' 으로 화면에 실제 선택 카드가 떠 있으면(모달 비활성 + 비-custom proposals)
  //   진행 버튼도 활성화한다. busy·paused·cur=0/LAST·_submitAnalyzing 는 아래에서 먼저 잡으므로
  //   로딩·제출 중 오활성 위험은 없다(=카드 보임 ⟺ 버튼 활성 불변식).
  const _staleRunBtn=!!(lastSubmittedGate&&!_sawAnalyzingAfterSubmit);
  const _dispD=_staleRunBtn?{}:((curGate()===_tg)?gateData:_gateBack(_tg));
  const atDisplayedGate=cur>=1&&cur<=5&&!inModalLoading()&&_llmCount(_dispD)>0;
  const atGate=atCurrentGate||atPastGate||atFailedRetry||atDisplayedGate;
  const g5ok=curGate()!=='G6'||Object.keys(g5Checked).some(function(k){return g5Checked[k];});
  // 진행(resume) 직후 분석이 도는 동안 진행 버튼 잠금.
  //   doResume() 가 resume 성공 후 busy=false 로 풀기 때문에, 분석 중(제출 후~다음 게이트 도착 전)
  //   에 stale gate_data 로 atGate=true 가 되어 진행 버튼이 다시 활성화되던 버그.
  //   contentGate 가 loadingBlock(분석 중)을 띄우는 조건과 동일 신호로 버튼도 잠가 일관성 확보.
  //   (예: 2단계 분석방향 제출 → EDA 분석 중에도 '진행 ▶' 가 활성으로 남던 문제.)
  const _agBtn=curGate();
  const _agStaleLowBtn=!_agBtn || (/^G[2-6]$/.test(_agBtn) && parseInt(_agBtn.slice(1),10) < parseInt(_tg.slice(1),10));
  const _submitAnalyzing=(lastSubmittedGate===_tg) && _agStaleLowBtn;
  prim.innerHTML=primaryLabel();
  prim.classList.toggle('resume', paused);
  if(busy) prim.disabled=true;
  else if(paused) prim.disabled=false;
  else if(cur===0){ const _dg=shownDiagnosis(); prim.disabled=_dg?!(diagReady(_dg)||(_dg.verdict||{}).level==='hold'):(!selectedFile || !!jobId); }
  else if(cur===LAST) prim.disabled=true;
  else if(_submitAnalyzing) prim.disabled=true;
  else prim.disabled=!atGate||!g5ok;
  // 모달 토글 로직 재구성: 콘텐츠 갱신과 시각 표시 분리.
  //   _active = _modalShouldBeActive() : backend 분석 진행 중 + 모달 단계 = 콘텐츠 백그라운드 갱신 계속
  //   _show   = inModalLoading()       : 실제 화면에 모달 visible 여부 (modalDismissed 시 false)
  //   사용자 요구: "모달 ✕ 닫아도 글 작성은 계속 진행. 다시 열면 그동안 작성된 글이 그대로 보임."
  const _modalOv=document.getElementById('modalOverlay');
  if(_modalOv){
    const _active = _modalShouldBeActive();
    const _show   = inModalLoading();
    if(_active){
      // ── [A] 콘텐츠 백그라운드 갱신 — modalDismissed 여도 무조건 진행 ──
      // 5초 게이트 기준점 (cur 변경 시 재셋)
      if(_modalOpenedAt==null || _modalOpenedCur!==cur){
        _modalOpenedAt=Date.now();
        _modalOpenedCur=cur;
        setTimeout(function(){ if(_modalShouldBeActive()) try{render();}catch(_e){} }, MODAL_CONTENT_DELAY_MS+50);
      }
      // 콘텐츠 생성([1]~[5])을 try 로 감싼다. 고열수(예: 738열) 데이터 등에서 한 호출이
      //   예외를 던지면 아래 [B] 시각 표시 토글까지 건너뛰어 '진행률은 도는데 모달이 안 뜨는' 버그가 났다.
      //   예외가 나도 모달은 띄우고(아래 [B]), 다음 render 주기에 콘텐츠를 재시도한다.
      try{
      // [1] 제목 영역
      var _mh=modalHtml(); var _mb=document.getElementById('modal-body');
      if(_mb._last!==_mh){_mb._last=_mh;_mb.innerHTML=_mh;}
      // [2] 진행바
      var _pbEl=document.getElementById('modal-pb');
      if(_pbEl) _pbEl.innerHTML=progressBar(true);  // 모달 내부 진행바는 isGateLoading 무관 항상 표시(사라짐 버그 fix)
      // [3] insight 영역 — modalInsightArea 가 모달 콘텐츠 생성. modalDismissed 와 무관하게 새 데이터 도착 시 갱신.
      var _miEl=document.getElementById('modal-insight');
      if(_miEl){var _MPH={0:'🔎 자료를 조사하는 중입니다…',1:'📊 EDA · 방법론 후보를 분석하는 중입니다…',2:'🧪 전처리 · 피처 엔지니어링 전략을 수립하는 중입니다…',3:'🏋️ 모델 선택 · 학습 · 하이퍼파라미터 튜닝을 진행하는 중입니다…',4:'📈 모델 평가 · 설명 · 인사이트를 생성하는 중입니다…',5:'📦 리포트 · 산출물을 합성하는 중입니다…'};var _miStale=!!(lastSubmittedGate&&!_sawAnalyzingAfterSubmit);var _iHtml=modalInsightArea(_miStale?{}:gateData)||(_MPH[cur]?'<div class="modal-placeholder">'+_MPH[cur]+'</div>':'');if(_miEl._last!==_iHtml){var _msc=document.getElementById('modal-scroll');var _mst=_msc?_msc.scrollTop:0;_miEl._last=_iHtml;_miEl.innerHTML=_iHtml;if(_msc)_msc.scrollTop=_mst;_twTick();}}
      // [3.5] 타자기 엔진 — modalDismissed 여도 setInterval 계속 도는 핵심.
      //   _twTick 가 span.tw[data-tw] 들을 95ms 마다 1글자씩 채움. 모달 숨겨져 있어도 DOM 은 살아있어 글자 누적.
      //   사용자가 다시 열면 그동안 그려진 글자가 그대로 보임.
      _twStart();
      // [4] 모래시계 pending 블록
      var _mpEl=document.getElementById('modal-pending-wrap');
      if(_mpEl&&!_mpEl._init){_mpEl._init=true;_mpEl.innerHTML='<div class="modal-pending"><div class="t">'+HOURGLASS_HTML+'<span id="mlmsg"></span></div><div class="s" id="msubinfo"></div></div>';}
      // [5] 동적 텍스트
      var _mlEl=document.getElementById('mlmsg');if(_mlEl)_mlEl.textContent=loadMsg()+'…';
      var _msiEl=document.getElementById('msubinfo');
      if(_msiEl){var _ml2=_curAgentLabel();var _sd={0:'자료를 읽고 조사해 분석할 수 있는지 판정하고 있습니다.',1:'EDA 분석 + 방법론 후보를 산출하고 있습니다.',2:'전처리·피처 엔지니어링 전략을 수립하고 있습니다.',3:'모델 선택·하이퍼파라미터 튜닝·학습을 진행하고 있습니다.',4:'파인튜닝·평가·설명·인사이트를 생성하고 있습니다.',5:'리포트를 합성하고 학습 결과를 저장하고 있습니다.'};var _sn={0:'진단 결과',1:'방법론',2:'모델 전략',3:'최적 모델',4:'산출물',5:'최종 결과'};var _d2=_sd[cur]||'다음 단계를 준비하고 있습니다.';var _n2=_sn[cur]||'다음 단계';_msiEl.innerHTML=_ml2?(_d2+' &nbsp;·&nbsp; 현재 작업: <b>'+esc(_ml2)+'</b> &nbsp;·&nbsp; 곧 <b>'+esc(_n2)+'</b> 카드가 표시됩니다.'):(_d2+' &nbsp;·&nbsp; 곧 <b>'+esc(_n2)+'</b> 카드가 표시됩니다.');}
      }catch(_meErr){ try{ console.error('modal content render failed', _meErr); }catch(_e2){} }
    }
    // ── [B] 시각 표시 토글 — _show 만 보고 결정. modalDismissed=true 면 _show=false → 숨김 ──
    if(_show){
      _modalOv.style.display='flex';
    } else {
      _modalOv.style.display='none';
      // 자연 닫힘 (사용자 dismiss 아님 + 더 이상 active 아님) 시 _modalOpenedAt 만 리셋.
      // 버그픽스: _twState/_twAllDoneAt 를 여기서 지우면 _typingHoldComplete()=false 로 되돌아가
      //   → inModalLoading()=true 재반전 → 모달 재표시 → 재타자 → 완료 → reset → 무한루프 → cur 전진 불가.
      //   _twState/_twAllDoneAt 는 _typingHoldComplete() 가 자체 관리. 여기선 건드리지 않음.
      //   다음 단계 모달이 열릴 때 새 span 키 등장 → _twAllDone()=false → _twAllDoneAt 자동 리셋.
      if(!_active && !modalDismissed){
        _modalOpenedAt=null; _modalOpenedCur=-1;
      }
    }
  }
  // "분석 모달 다시 열기" floating 버튼 토글.
  //   조건: ① modalDismissed=true (사용자가 ✕ 로 닫음) AND ② 같은 cur 안에 있음 AND ③ 모달이 원래 떠야 하는 상태
  //   ③ = jobId 있음 + 실패·완료 아님 + 41% 도달 + cur=0~5 + 다음 게이트 proposals 미도착
  const _reBtn=document.getElementById('reopenModalBtn');
  if(_reBtn){
    let _shouldShow=false;
    if(modalDismissed && _modalDismissedCur===cur && jobId && !isFailed() && !isCompleted() && cur>=0 && cur<=5 && _modalGateReady()){
      if(cur===0){
        // G1: G2 proposals 미도착 (또는 도착했지만 타자기 미완료)이면 모달이 원래 떠야 함
        const _g2p=(gateData.proposals||[]).filter(function(p){return !p.is_custom;}).length;
        _shouldShow = !(_g2p && _typingHoldComplete());
      } else {
        // cur=1~5: submittedHere 이고 다음 게이트 proposals 미도착
        const _cg='G'+(cur+1), _ng='G'+(cur+2);
        if(lastSubmittedGate===_cg){
          const _ag=curGate();
          const _d=(_ag===_ng)?gateData:(gateCache[_ng]||{});
          const _np=(_d.proposals||[]).filter(function(p){return !p.is_custom;}).length;
          _shouldShow = !(_np && _typingHoldComplete());
        }
      }
    }
    _reBtn.style.display = _shouldShow ? 'inline-flex' : 'none';
  }
}
document.getElementById('prevBtn').onclick=function(){
  if(cur===0){
    // G1 에서 이전 = 랜딩 오버레이 표시 (iframe sandbox 로 부모 navigate 불가 → 자체 오버레이)
    clearState();
    var ov=document.getElementById('landingOverlay');
    if(ov){ ov.style.display='flex'; }
    return;
  }
  // G2 는 2단 화면(주제 선정 → 분석 방향). 뒤로가기는 하위 화면부터 역순으로.
  //   분석 방향 카드에서 prev → 같은 G2 의 주제 선정 화면으로(cur 유지). 주제 선정에서 한 번 더 prev →
  //   아래 cur>0 분기로 G1 업로드 화면. 주제를 다시 고를 수 있게 g2DirectionsReady 도 리셋.
  if(cur===1 && g2SubStage==='direction'){
    // 주제 화면 복귀 시 topicDismissed 리셋. 같은 cur(=1)에서 서브스테이지만
    //   바뀌므로 cur 변경 기반 자동 리셋(2452)이 안 걸려, 이전에 닫힌 상태가 남아 주제 팝업
    //   대신 '주제 선정 팝업이 닫혔습니다' 폴백이 뜨던 버그 수정.
    g2SubStage='topic'; g2DirectionsReady=false; topicDismissed=false; paused=false; follow=false; render();
    return;
  }
  if(cur>0){
    const goTo=cur-1;
    if(goTo===0) _suppressG1Advance=true;  // G1 화면에서 자동 G2 전환 억제
    if(goTo===1) g2SubStage='direction';   // G3→G2 복귀 시 분석 방향 카드부터 노출
    // 7단계(완료)→6단계 복귀 시 산출물 멀티선택 상태 초기화.
    //   stale 한 '첫 선택'이 남아 있으면 새로 고른 산출물과 섞이거나(둘 다 생성),
    //   isG5 미동작 시 첫 선택만 재전송되던 버그의 잔존 경로를 차단(새 선택만 깨끗이 전송).
    if(goTo===5) g5Checked={};
    // 이전 단계로 가도 앞 단계 진행 결과(캐시·frontier·maxReached) 보존.
    //   다시 next 로 돌아와 이어서 진행할 수 있게. 하위 단계 폐기는 '재진행(doResume)' 누르는 순간에만 수행.
    // paused 해제: 지난 단계 옵션 카드를 볼 땐 일시정지 상태가 아니라 선택 가능 상태.
    cur=goTo; follow=false; paused=false; render();
  }
};
document.getElementById('nextBtn').onclick=function(){
  _suppressG1Advance=false;
  // G2 2단 화면: 주제 선정 → 분석 방향 으로 한 칸 전진(cur 유지). prev 와 대칭.
  if(cur===1 && g2SubStage==='topic'){ g2SubStage='direction'; render(); return; }
  if(cur<maxReached){ cur++; if(cur>=frontier) follow=true; render(); }
};
document.getElementById('stopBtn').onclick=function(){
  navUnlocked=!navUnlocked;
  // 분석 진행(로딩) 중 정지 → 화면 일시정지(폴링·타자기 정지, 진행 표시 고정).
  //   게이트(카드 선택) 화면에선 기존처럼 네비게이션 토글만. 다시 누르면 해제(재시작).
  var loading=analyzing()||!!lastSubmittedGate;
  if(navUnlocked && loading){
    paused=true; _pauseStart=Date.now();
    if(pollTimer){ clearTimeout(pollTimer); pollTimer=null; } polling=false;
  } else if(!navUnlocked && paused){
    _resumeFromPause();
  }
  render();
};
document.getElementById('primaryBtn').onclick=function(){
  if(busy) return;
  // [resume-always-doResume] — '재진행' 버튼은 정지(paused) 상태여도 항상 doResume 로 보낸다.
  //   doResume 가 _shownPct=0·_barFlowPct=0·하위단계 폐기까지 수행 → 재진행은 언제나 0% 부터 재분석.
  //   이전엔 paused 면 _resumeFromPause(직전 진행률 그대로 이어하기)로 가로채, 정지 시점 진행률(예 95%)
  //   이 모달에 그대로 이어지던 버그(=재진행인데 95% 로 시작). 정지 후 '같은 진행률 이어하기' 는 정지
  //   버튼(stopBtn) 재토글이 담당하므로 기능 손실 없음. (doResume 1242줄에서 paused·_pauseStart 도 해제)
  // 누르는 즉시 비활성화(시각 피드백). 2단계+ 는 doResume 가 busy=true 직후
  //   무거운 render(모달·카드·타자기 빌드)를 같은 task 에서 동기 실행해 브라우저 repaint 가 막혀
  //   비활성화가 몇 초 늦게 보였다(1단계는 render 가 가벼워 즉시). → 여기서 동기로 먼저 비활성화하고
  //   실제 작업은 setTimeout(0) 으로 한 틱 미뤄 브라우저가 비활성화를 먼저 그리게 한다.
  this.disabled=true;
  if(cur===0){ const _dg=shownDiagnosis(); if(_dg){ setTimeout(diagReady(_dg)?doResume:askShow, 0); return; } _suppressG1Advance=false; setTimeout(doUpload, 0); return; }
  if(cur>=1 && cur<=5){ setTimeout(doResume, 0); return; }
};
// ── F5 복원: localStorage 에 저장된 jobId 있으면 현재 단계 유지, API 폴링 재개 ──
// _FRESH_START=true 면 시작 버튼으로 진입 → 상태 초기화 후 업로드 화면
(function(){
  if(_FRESH_START){
    // 시작 버튼: 이전 데이터·해시 제거, ?flow=1 은 유지 (F5 시 플로우 화면 유지)
    try{ window.parent.history.replaceState({}, '', window.parent.location.pathname+'?flow=1'); }catch(e){}
    try{ window.parent.localStorage.removeItem(_SK); }catch(e){}
    try{ window.parent.localStorage.removeItem(_SK+'_gc'); }catch(e){}
    render(); return;
  }
  var raw=_stateRead();
  try{
    var s=JSON.parse(raw||'null');
    if(s && s.jobId){
      jobId=s.jobId; fileId=s.fileId||null;
      cur=(typeof s.cur==='number')?s.cur:1; _diagSentRound=s.diagSent||0; diagAnswers=s.diagAnswers||{};
      maxReached=s.maxReached||cur; frontier=cur;
      // G2 Sub-1 (주제 팝업) 상태 복원
      if(s.g2SubStage) g2SubStage=s.g2SubStage;
      if(s.selectedTopic) selectedTopic=s.selectedTopic;
      if(typeof s.topicCustomText==='string') topicCustomText=s.topicCustomText;
      if(s.g2DirectionsReady) g2DirectionsReady=s.g2DirectionsReady;
      // gateCache 복원: F5 후 이전 단계 옵션 카드(정지/완료 상태)가 로딩 대신 뜨도록.
      try{ var _gcRaw=window.parent.localStorage.getItem(_SK+'_gc'); if(_gcRaw){ var _gcObj=JSON.parse(_gcRaw); if(_gcObj&&typeof _gcObj==='object') gateCache=_gcObj; } }catch(e){}
      render();  // 폴링 완료 전에 로딩 상태 즉시 렌더링
      startPolling(); return;
    }
  }catch(e){}
  render();
})();
</script></body></html>
"""


def _flow_screen() -> None:
    """확정 디자인 임베드(가운데 정렬 + 스크롤) + API 직접 연동."""
    st.markdown(
        """
        <style>
        /* 외부 배경을 랜딩 오버레이 색과 통일 — 97vh 틈새 어두운 띠 방지 */
        [data-testid="stAppViewContainer"] { background: #dbe7f6; }
        [data-testid="stHeader"] { display: none; }
        .block-container { max-width: 100% !important; padding: 0 !important; margin: 0 !important; }
        [data-testid="stMain"] .block-container { padding: 0 !important; margin: 0 !important; }
        [data-testid="stIFrame"] iframe, .block-container iframe {
            width: 100% !important; height: 100vh !important; border: 0; display: block;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
    # 시작 버튼으로 진입 시 _FRESH_START=true 주입 → IIFE가 localStorage 초기화
    fresh = bool(st.session_state.pop("_fresh_start", False))
    flow_html = _FLOW_HTML.replace("__NONCE__", _FLOW_NONCE)
    # 로그인 유지 — '처음으로' reload 시 재인증에 쓸 토큰·역할 주입 (goToStart 가 쿼리로 실어 보냄).
    import json as _json

    def _js_str(v: str) -> str:  # JS 문자열 안에 안전하게 넣기
        return _json.dumps(v)[1:-1].replace("</", "<\\/")

    flow_html = flow_html.replace("__AUTH_TOKEN__", _js_str(st.session_state.get("auth_token", "")))
    flow_html = flow_html.replace("__AUTH_ROLE__", _js_str(st.session_state.get("auth_role", "analyst")))
    if fresh:
        flow_html = flow_html.replace(
            "var _FRESH_START=false;// __FRESH_START_INJECT__",
            "var _FRESH_START=true;// __FRESH_START_INJECT__",
        )
    components.html(flow_html, height=900, scrolling=True)


def _render_agent_board() -> None:
    """랜딩 우측 상단 '에이전트 소개' 아이콘(?board=1) → 26개 에이전트 협력 현황판 모달."""
    from pathlib import Path

    # ?board=0 닫기도 전체 reload 라 새 세션이 되어 로그인이 풀린다 → 토큰을 쿼리로 실어
    # 라우팅(if token)이 세션을 복원하게 한다(콘솔 열기/닫기와 동일). 미로그인이면 빈 문자열.
    from urllib.parse import quote as _q

    _btok = st.session_state.get("auth_token", "")
    _bqs = f"&amp;token={_q(_btok, safe='')}" if _btok else ""
    st.markdown(
        """
        <style>
        [data-testid="stAppViewContainer"]{background:#070a1f;}
        [data-testid="stHeader"]{display:none;}
        [data-testid="stMain"] .block-container{max-width:100% !important;padding:1.1rem 1rem 0 !important;}
        .ada-board-close{position:fixed;top:18px;right:74px;z-index:99999;display:inline-flex;align-items:center;gap:6px;
          background:rgba(150,170,235,.14);color:#dbe3ff;border:1px solid rgba(150,170,235,.32);
          padding:8px 15px;border-radius:999px;font:700 .82rem 'Pretendard','Inter',sans-serif;text-decoration:none;}
        .ada-board-close:hover{background:rgba(150,170,235,.24);}
        </style>
        <a href="?board=0" target="_self" class="ada-board-close">✕ 닫기</a>
        """.replace('href="?board=0"', f'href="?board=0{_bqs}"'),
        unsafe_allow_html=True,
    )
    _base = Path(__file__).parent

    def _rdf(_n: str) -> str:
        try:
            return (_base / _n).read_text(encoding="utf-8")
        except Exception:  # noqa: BLE001
            return ""

    components.html(_rdf("agent_flow.html"), height=510, scrolling=False)
    st.markdown(_rdf("agent_intro.html"), unsafe_allow_html=True)
    components.html(_rdf("agent_board.html"), height=1080, scrolling=False)
    st.markdown(_rdf("agent_engines.html"), unsafe_allow_html=True)
    components.html(_rdf("agent_engines_flow.html"), height=715, scrolling=False)


def _verify_token(token: str) -> dict | None:
    """JWT 를 API /auth/me 로 검증 → 사용자 정보(dict) 또는 None.

    frontend 컨테이너에서 api 컨테이너로 직접 묻는다(ADA_API_INTERNAL_URL, 기본 http://api:8000).
    """
    import json as _json
    import urllib.error
    import urllib.request

    if not token or len(token) > 4096:
        return None
    base = os.environ.get("ADA_API_INTERNAL_URL", "http://api:8000").rstrip("/")
    req = urllib.request.Request(base + "/auth/me", headers={"Authorization": f"Bearer {token}"})
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:  # noqa: S310 — 내부 고정 주소
            data = _json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, ValueError, OSError):
        return None
    if not isinstance(data, dict) or not data.get("is_active", True):
        return None
    return data


def _admin_screen() -> None:
    """관리자 전용 데이터 현황 — admin 역할만 진입(라우팅에서 재확인)."""
    from pathlib import Path

    _token = st.session_state.get("auth_token", "")
    st.markdown(
        "<style>[data-testid='stAppViewContainer']{background:#0e1525;}[data-testid='stHeader']{display:none;}[data-testid='stMain'] .block-container{max-width:100% !important;padding:0 !important;}[data-testid='stIFrame'] iframe{width:100% !important;}</style>",
        unsafe_allow_html=True,
    )
    try:
        _h = (Path(__file__).parent / "admin_dashboard.html").read_text(encoding="utf-8")
    except Exception:  # noqa: BLE001
        _h = "<p style='color:#fff'>admin_dashboard.html 누락</p>"
    # 토큰은 JS 문자열 안에 들어간다 → JSON 이스케이프 후 바깥 따옴표만 떼어 넣고 '</' 를 끊는다.
    import json as _json

    _safe_tok = _json.dumps(_token)[1:-1].replace("</", "<\\/")
    components.html(_h.replace("__TOKEN__", _safe_tok), height=950, scrolling=True)


def _profile_widget() -> str:
    """우측 상단 공통 프로필 메뉴 HTML.

    부모(Streamlit) 문서 레벨 position:fixed → 랜딩·에이전트 소개·운영 콘솔·분석 단계(전부 풀스크린
    iframe) 위에 공통 오버레이된다(보드 닫기 버튼이 동일 방식으로 iframe 위에 뜨는 것으로 검증됨).
    드롭다운은 :focus-within/:hover 순수 CSS — 네비게이션이 없어 열고 닫아도 진행상태가 유지된다.
    로그아웃만 ?logout=1 로 부모를 이동시켜 어디서든 시작화면(로그인 전)으로 전환한다.
    """
    import html as _htmlmod

    email = st.session_state.get("auth_email") or ""
    role = st.session_state.get("auth_role", "analyst")
    role_label = {"admin": "관리자", "analyst": "분석가"}.get(role, role)
    initial = (email[:1] or "👤").upper()
    em = _htmlmod.escape(email or "로그인됨")
    ini = _htmlmod.escape(initial)
    rl = _htmlmod.escape(role_label)
    # 운영 콘솔(?admin=1)일 때만 '나가기'를 계정 아이콘 왼쪽에 노출. 부모 레벨이라 <a href> 로
    # 로그인 유지(?token=)한 채 랜딩 복귀 — iframe 샌드박스 우회 불필요.
    from urllib.parse import quote as _q

    _exit_btn = ""
    if st.query_params.get("admin") == "1":
        _token = st.session_state.get("auth_token", "")
        _ehref = "?token=" + _q(_token, safe="")
        _exit_btn = (
            f"<a class='ada-prof-exit' href='{_ehref}' target='_self' title='운영 콘솔 나가기'>✕&nbsp;나가기</a>"
        )
    return (
        "<style>"
        ".ada-prof{position:fixed;top:13px;right:20px;z-index:2147483646;"
        "display:flex;align-items:center;gap:10px;"
        "font-family:'Pretendard','Inter',-apple-system,sans-serif;}"
        ".ada-prof-exit{display:inline-flex;align-items:center;background:rgba(150,170,235,.16);"
        "color:#dbe3ff;border:1px solid rgba(150,170,235,.34);padding:8px 15px;border-radius:999px;"
        "font-weight:700;font-size:.8rem;text-decoration:none;cursor:pointer;white-space:nowrap;}"
        ".ada-prof-exit:hover{background:rgba(150,170,235,.26);}"
        ".ada-prof-av{width:42px;height:42px;border-radius:50%;background:linear-gradient(135deg,#2f6fed,#1f3e5c);"
        "color:#fff;font-weight:800;font-size:1.02rem;display:flex;align-items:center;justify-content:center;"
        "cursor:pointer;box-shadow:0 6px 18px rgba(31,62,92,.34);border:2px solid #fff;outline:none;user-select:none;}"
        ".ada-prof-av:hover{filter:brightness(1.07);}"
        ".ada-prof-acct{position:relative;display:flex;align-items:center;}"  # 아바타+메뉴 그룹 = hover 트리거 범위(나가기 제외)
        ".ada-prof-acct::after{content:'';position:absolute;top:40px;right:0;width:42px;height:14px;}"  # hover 다리(틈 메움)
        ".ada-prof-menu{display:none;position:absolute;right:0;top:50px;min-width:240px;background:#fff;"
        "border:1px solid #e3e9f2;border-radius:16px;box-shadow:0 18px 48px rgba(20,35,60,.24);padding:15px;}"
        ".ada-prof-acct:hover .ada-prof-menu,.ada-prof-acct:focus-within .ada-prof-menu{display:block;}"
        ".ada-prof-hd{display:flex;align-items:center;gap:11px;padding-bottom:12px;border-bottom:1px solid #eef2f8;}"
        ".ada-prof-hd .av2{width:40px;height:40px;border-radius:50%;flex:0 0 auto;color:#fff;font-weight:800;"
        "background:linear-gradient(135deg,#2f6fed,#1f3e5c);display:flex;align-items:center;justify-content:center;}"
        ".ada-prof-em{font-size:.85rem;font-weight:700;color:#16263c;word-break:break-all;line-height:1.32;}"
        ".ada-prof-role{display:inline-block;margin-top:4px;font-size:.69rem;font-weight:700;color:#1d5fd6;"
        "background:#eaf1ff;border-radius:999px;padding:2px 9px;}"
        ".ada-prof-lo{display:flex;align-items:center;justify-content:center;gap:7px;margin-top:13px;width:100%;"
        "box-sizing:border-box;background:#fff0f0;color:#d23b3b;border:1px solid #f3c9c9;border-radius:11px;"
        "padding:10px 0;font-size:.86rem;font-weight:700;text-decoration:none;cursor:pointer;}"
        ".ada-prof-lo:hover{background:#ffe3e3;}"
        "</style>"
        "<div class='ada-prof'>"
        f"{_exit_btn}"
        "<div class='ada-prof-acct'>"
        f"<div class='ada-prof-av' tabindex='0' title='내 계정'>{ini}</div>"
        "<div class='ada-prof-menu'>"
        "<div class='ada-prof-hd'>"
        f"<div class='av2'>{ini}</div>"
        f"<div><div class='ada-prof-em'>{em}</div>"
        f"<span class='ada-prof-role'>{rl} 권한</span></div>"
        "</div>"
        "<a class='ada-prof-lo' href='?logout=1' target='_self'>⎋ &nbsp;로그아웃</a>"
        "</div>"
        "</div>"
        "</div>"
    )


# ===========================================================================
# 인증 — 구글 OAuth 로그인 팝업
# ===========================================================================
@st.experimental_dialog("ADA 시작하기")
def _login_dialog() -> None:
    """'시작하기' 클릭 시 뜨는 로그인 팝업.

    구글 OAuth 는 전체 페이지가 구글 동의화면으로 이동해야 하므로(보안 표준),
    팝업 안에서는 '구글로 로그인' 버튼만 제공하고 클릭 시 브라우저(top-level)를
    백엔드 /auth/google 로 보낸다. API 주소 규칙은 본 파일 상단 JS(API) 와 동일:
    로컬=http://localhost:8000, 운영=https://<host>/api.
    구글 로그인은 '처음이면 가입, 있으면 로그인' 이 한 흐름이라 버튼 하나로 충분하다.
    """
    st.markdown(
        "<div style='text-align:center;padding:2px 0 0;'>"
        "<div style='font-size:1.04rem;font-weight:700;color:#15273d;'>로그인하고 시작하기</div>"
        "<div style='color:#6b7787;font-size:.85rem;margin-top:7px;line-height:1.55;'>"
        "구글 계정으로 로그인하면 <b>자동으로 가입</b>됩니다.<br>"
        "비밀번호는 따로 만들 필요가 없어요.</div></div>",
        unsafe_allow_html=True,
    )
    # 구글 로그인 버튼 — 같은 탭(현재 창)에서 전체 페이지 이동.
    #   ⚠️ st.link_button 은 항상 target="_blank"(새 탭)으로만 열린다. Streamlit 내장 동작이며
    #      같은 탭으로 바꾸는 파라미터가 없다(공식 이슈 #7464·#4332). 그래서 로그인 클릭 시
    #      새 창이 떴다 — 사용자 요구: 새 창 말고 현재 화면이 그대로 전환되어야 함.
    #   ✅ 같은 탭 전환을 위해 link_button 대신 HTML 앵커(target="_self")로 교체. 이 파일의 다른
    #      내비게이션(?board·?admin·닫기)도 모두 동일한 _self 앵커 패턴을 쓴다. 클릭하면 현재 탭이
    #      그대로 /auth/google → 구글 동의화면 → /?token= 으로 전환된다(top-level 전체 페이지
    #      이동이라 iframe/팝업 제약도 없다). 외형은 기존 primary 버튼(#FF4B4B)과 동일하게 유지.
    #   링크 URL 은 .env 의 GOOGLE_REDIRECT_URI 에서 base 를 추출(로컬 기준):
    #     로컬 http://localhost:8000/auth/google/callback     → http://localhost:8000/auth/google
    import os

    _redirect = os.environ.get("GOOGLE_REDIRECT_URI", "http://localhost:8000/auth/google/callback")
    _login_url = _redirect.rsplit("/auth/google/callback", 1)[0] + "/auth/google"
    st.markdown(
        f"<a href='{_login_url}' target='_self' "
        "style='display:flex;align-items:center;justify-content:center;gap:8px;"
        "width:100%;box-sizing:border-box;background:#FF4B4B;color:#ffffff;"
        "padding:0.55rem 0.75rem;border-radius:0.5rem;font-weight:600;font-size:1rem;"
        "line-height:1.6;text-decoration:none;box-shadow:0 6px 18px rgba(255,75,75,.25);'>"
        "🔵&nbsp; Google 계정으로 로그인 / 회원가입</a>",
        unsafe_allow_html=True,
    )
    st.caption("🔒 로그인 시 접속 기록(시각·IP)이 안전하게 저장됩니다. 비밀번호는 저장하지 않습니다.")
    if st.button("취소", use_container_width=True):
        st.session_state.pop("_show_login", None)
        st.rerun()


# ===========================================================================
# 라우팅 — 랜딩 → 플로우
# ===========================================================================
# F5 새로고침 시 URL 쿼리 파라미터로 flow 상태 복원
# ── 처음으로 버튼 — 전체 세션 초기화 후 랜딩 복귀 ──
if st.query_params.get("reset") == "1":
    # 하위호환(혹시 남은 ?reset=1 URL). st.rerun() 제거:
    #   reload 직후 rerun 은 'SessionInfo before initialized' 에러를 유발한다.
    #   세션·쿼리만 정리하면 그대로 진행되어 studio_started 없음 → 아래에서 랜딩이 렌더된다.
    for k in list(st.session_state.keys()):
        del st.session_state[k]
    st.query_params.clear()

# ── 구글 OAuth 콜백 복귀·화면 이동 시 토큰 처리 ──
#   백엔드 콜백이 {FRONTEND_URL}/?token=<JWT> 로 돌려보내고, 화면 이동 링크도 ?token= 을 싣는다.
#   토큰은 반드시 API(/auth/me)로 검증한다. 권한(role)·이메일은 서버 응답 값만 쓰고
#   쿼리의 role=·email= 은 무시한다(위조 role=admin 으로 운영 콘솔이 열리던 문제 차단).
#   검증에 실패하면 세션·브라우저 보관 토큰을 모두 비운다(보관 토큰 재주입 무한 새로고침 방지).
#   ※ 여기서 st.rerun() 은 호출하지 않는다(reload 직후 rerun 시 'SessionInfo before initialized' 위험).
if st.query_params.get("token"):
    _me = _verify_token(st.query_params.get("token", ""))
    if _me:
        st.session_state["auth_token"] = st.query_params.get("token")
        st.session_state["auth_role"] = _me.get("role", "analyst")
        st.session_state["auth_email"] = _me.get("email", "")
        # 로그인 직후 1단계 직행 대신 랜딩 유지. '분석 시작하기' 버튼으로 진입.
        st.session_state.pop("_show_login", None)
        st.session_state.pop("_auth_error", None)
    else:
        for _k in ("auth_token", "auth_role", "auth_email", "studio_started", "_fresh_start"):
            st.session_state.pop(_k, None)
        st.session_state["_just_logged_out"] = True
        # flow=1 이 남으면 랜딩 분기(보관 토큰 비우기)를 건너뛰고 플로우 화면이 보관 토큰을 다시 넣어
        # 새로고침이 반복된다. 검증 실패 때는 flow 도 지워 랜딩으로 보낸다.
        try:
            del st.query_params["flow"]
        except Exception:  # noqa: BLE001
            pass
    for _k in ("token", "role", "email"):
        try:
            del st.query_params[_k]
        except Exception:  # noqa: BLE001
            pass

# ── 로그아웃 (프로필 메뉴 → ?logout=1) — 어디서든 시작화면(로그인 전)으로 전환 ──
#   세션 인증/진행상태를 모두 비우고 _just_logged_out 를 세운다(랜딩에서 localStorage 보관 토큰·
#   플로우 상태까지 비워 자동 재로그인/복원을 막는다). 쿼리를 비워 깨끗한 랜딩 URL 로 떨어진다.
if st.query_params.get("logout") == "1":
    for _k in ("auth_token", "auth_role", "auth_email", "studio_started", "_fresh_start"):
        st.session_state.pop(_k, None)
    st.session_state["_just_logged_out"] = True
    st.query_params.clear()

# 로그인 실패로 돌아온 경우 — 에러 코드만 세션에 보관(랜딩에서 표시)
if st.query_params.get("auth_error"):
    st.session_state["_auth_error"] = st.query_params.get("auth_error")
    try:
        del st.query_params["auth_error"]
    except Exception:  # noqa: BLE001
        pass

if st.query_params.get("flow") == "1":
    st.session_state["studio_started"] = True

# ── 우측 상단 공통 프로필 메뉴 — 로그인 상태에서 모든 화면(랜딩/보드/콘솔/플로우)에 오버레이 ──
#   부모 문서 레벨 render → 아래 분기(랜딩/플로우)보다 먼저 그려져 모든 화면 위에 공통 표시.
if st.session_state.get("auth_token"):
    st.markdown(_profile_widget(), unsafe_allow_html=True)

if not st.session_state.get("studio_started"):
    # ── 로그인 유지(localStorage) — bare F5/강력새로고침에도 세션 복원 ──
    #   session_state 는 reload 시 사라진다. 내부 화면(콘솔/플로우)은 URL 에 토큰을 실어 복원하지만
    #   랜딩은 복원 소스가 없어 F5 하면 로그아웃됐다. → JWT 를 localStorage 에 보관해 두고, 토큰 없는
    #   로그아웃 상태로 로드되면 한 번 ?token= 으로 재주입(reload)해 라우팅이 세션을 복원하게 한다.
    #   로그아웃 직후엔(_just_logged_out) 복원 대신 localStorage 를 비워 재로그인 루프를 막는다.
    import json as _json

    if st.session_state.pop("_just_logged_out", False):
        components.html(
            "<script>try{var ls=window.parent.localStorage;"
            "ls.removeItem('ada_auth_v1');ls.removeItem('ada_flow_v1');ls.removeItem('ada_flow_v1_gc');"
            "}catch(e){}</script>",
            height=0,
        )
    elif not st.session_state.get("_auth_error"):
        _lt = _json.dumps(st.session_state.get("auth_token", ""))
        _lr = _json.dumps(st.session_state.get("auth_role", "analyst"))
        _le = _json.dumps(st.session_state.get("auth_email", ""))
        components.html(
            "<script>(function(){try{"
            "var K='ada_auth_v1',ls=window.parent.localStorage,loc=window.parent.location;"
            "var TOK=" + _lt + ",ROLE=" + _lr + ",EMAIL=" + _le + ";"
            "if(TOK){ls.setItem(K,JSON.stringify({t:TOK,r:ROLE,e:EMAIL}));}"
            "else if(loc.search.indexOf('token=')===-1){"
            "var raw=ls.getItem(K);if(raw){var a=JSON.parse(raw);"
            "if(a&&a.t){var p=new URLSearchParams(loc.search);"
            "p.set('token',a.t);if(a.r)p.set('role',a.r);if(a.e)p.set('email',a.e);"
            "window.parent.history.replaceState({}, '', loc.pathname+'?'+p.toString()+loc.hash);"
            "window.parent.location.reload();}}}"
            "}catch(e){}})();</script>",
            height=0,
        )
    # '에이전트 소개'(우측 상단 아이콘) 클릭 → ?board=1 시 현황판 모달
    if st.query_params.get("board") == "1":
        _render_agent_board()
        st.stop()
    if st.query_params.get("admin") == "1" and st.session_state.get("auth_role") == "admin":
        _admin_screen()
        st.stop()
    # ── 스플래시(랜딩) ── (화면 세로 중앙 정렬, 히어로 이미지·폴백 공통)
    # F5 복원은 saveState() 가 URL 해시(#ada=…)에 상태를 기록하고,
    # F5 후 ?flow=1 이 URL 에 남아 Python 이 자동으로 플로우 화면을 보여주는 방식으로 처리.
    # (height=0 redirect iframe 제거 → Streamlit iframe 경고 감소)
    # 스플릿 대시보드 랜딩 (밝은 배경 · 모노크롬 A · 좌 텍스트 / 우 분석 대시보드).
    st.markdown(
        """
        <style>
        [data-testid="stAppViewContainer"]{background:#f4f6fa;}
        [data-testid="stHeader"]{background:transparent;pointer-events:none;}
        .block-container{min-height:calc(100vh - 4rem);max-width:1060px;
            display:flex;flex-direction:column;justify-content:center;}
        /* st.columns(vertical_alignment=) 는 1.36+ 전용. 1.35 호환 위해 CSS 로 세로 중앙 정렬. */
        [data-testid="stHorizontalBlock"]{align-items:center;}
        div.stButton > button{background:#2f6fed;color:#ffffff;border:none;border-radius:11px;
            font-weight:600;font-size:1.02rem;padding:.72rem 0;width:100%;
            box-shadow:0 12px 28px rgba(47,111,237,.28);transition:transform .12s,background .15s;}
        div.stButton > button:hover{background:#1f5fd8;transform:translateY(-1px);}
        </style>
        """,
        unsafe_allow_html=True,
    )
    _L, _R = st.columns([1.05, 0.95], gap="large")
    with _L:
        st.markdown(
            """
            <div style="text-align:left;">
              <div style="display:flex;align-items:center;gap:13px;flex-wrap:wrap;">
                <svg width="40" height="40" viewBox="0 0 48 48" fill="none">
                  <path d="M10 38 L24 10 L38 38" stroke="#15273d" stroke-width="2.6" stroke-linejoin="round" stroke-linecap="round"/>
                  <path d="M16.5 30 L31.5 30" stroke="#15273d" stroke-width="2.6" stroke-linecap="round"/>
                </svg>
                <span style="font-size:1.7rem;font-weight:700;color:#15273d;">ada <span style="color:#2f6fed;">studio</span></span>
                <span style="background:#e8f1fe;color:#1d5fd6;font-size:.8rem;font-weight:600;letter-spacing:.06em;padding:5px 14px;border-radius:999px;">AI 데이터 분석 에이전트</span>
              </div>
              <div style="color:#64718a;font-size:1rem;margin-top:22px;line-height:1.6;">정제되지 않고 막막한, 알지도 못하는 복잡한 데이터도,<br>여러 팀원이 몇 주, 몇 달씩 붙잡히던 분석도,<br>산더미 같던 PPT 보고서 작업도 —</div>
              <div style="color:#2f6fed;font-size:1.2rem;font-weight:700;margin-top:18px;">이제, 끝났습니다!</div>
              <div style="font-size:2.45rem;font-weight:800;color:#15273d;line-height:1.24;margin-top:6px;">3명이,<br>3주 걸릴 프로젝트를,<br><span style="color:#2f6fed;">30분</span> 만에.</div>
              <div style="color:#6b7787;font-size:1.04rem;margin-top:14px;">몇 번의 선택이면, 원본 데이터가 <span style="color:#2f6fed;font-weight:700;">&ldquo;전문가 인사이트&rdquo;</span>로 바뀝니다.</div>
              <div style="color:#9aa6b5;font-size:.78rem;margin-top:12px;">(소요 시간은 데이터 규모에 따라 달라질 수 있습니다.)</div>
              <div style="height:20px;"></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with _R:
        # '에이전트 소개'(?board=1) 진입도 전체 reload 라 로그인이 풀린다 → 토큰 실어 유지(닫기와 짝).
        from urllib.parse import quote as _q

        _btok = st.session_state.get("auth_token", "")
        _bqs = f"&amp;token={_q(_btok, safe='')}" if _btok else ""
        st.markdown(
            """
            <div style="background:#ffffff;border:1px solid #e6ebf3;border-radius:18px;padding:22px;box-shadow:0 18px 44px rgba(31,55,99,.10);position:relative;">
              <a href="?board=1" target="_self" style="position:absolute;top:-106px;right:0;display:inline-flex;align-items:center;gap:7px;background:linear-gradient(180deg,#eaf1ff,#dbe7fb);color:#1d5fd6;border:1px solid #c4d6f5;padding:8px 15px;border-radius:999px;font-weight:700;font-size:.84rem;text-decoration:none;box-shadow:0 8px 22px rgba(47,111,237,.18);">✦ 에이전트 소개</a>
              <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:18px;">
                <span style="font-size:.95rem;font-weight:600;color:#15273d;">분석 리포트(예시)</span>
                <span style="background:#e3f7ef;color:#0f9d6a;font-size:.74rem;font-weight:600;padding:3px 11px;border-radius:999px;">● 완료</span>
              </div>
              <div style="display:flex;align-items:flex-end;gap:9px;height:104px;margin-bottom:18px;">
                <div style="flex:1;height:38%;background:#bcd5f7;border-radius:5px;"></div>
                <div style="flex:1;height:60%;background:#7faaf0;border-radius:5px;"></div>
                <div style="flex:1;height:46%;background:#bcd5f7;border-radius:5px;"></div>
                <div style="flex:1;height:78%;background:#4f8aec;border-radius:5px;"></div>
                <div style="flex:1;height:96%;background:#2f6fed;border-radius:5px;"></div>
              </div>
              <div style="display:flex;gap:10px;">
                <div style="flex:1;background:#e8f1fe;border-radius:11px;padding:12px 13px;">
                  <div style="color:#1d5fd6;font-size:1.5rem;font-weight:800;">94%</div>
                  <div style="color:#5a7596;font-size:.76rem;margin-top:2px;">예측 정확도</div>
                </div>
                <div style="flex:1;background:#efeafb;border-radius:11px;padding:12px 13px;">
                  <div style="color:#6d49c4;font-size:1.5rem;font-weight:800;">28</div>
                  <div style="color:#6a5e86;font-size:.76rem;margin-top:2px;">핵심 피처</div>
                </div>
              </div>
            </div>
            """.replace('href="?board=1"', f'href="?board=1{_bqs}"'),
            unsafe_allow_html=True,
        )
    # ── '분석 시작하기' + '운영 콘솔' 을 같은 flex 행에 배치 → 두 버튼 세로 중앙을 일직선 정렬 (align-y) ──
    _logged_in = bool(st.session_state.get("auth_token"))
    _start_col, _console_col = st.columns([1.05, 0.95], gap="large")
    with _start_col:
        if st.button(
            "분석 시작하기" if _logged_in else "지금 시작하기 / 로그인", type="primary", use_container_width=True
        ):
            # 로그인 안 했으면 먼저 로그인 팝업, 했으면 분석 스튜디오로.
            if _logged_in:
                st.session_state["studio_started"] = True
                st.session_state["_fresh_start"] = True
                st.query_params["flow"] = "1"
                st.rerun()
            else:
                st.session_state["_show_login"] = True
                st.rerun()
        _hint = "지금 바로 분석을 시작해 보세요" if _logged_in else "로그인을 하셔야 분석을 할 수 있습니다"
        st.markdown(
            f"<div style='text-align:center;color:#9aa6b5;font-size:.82rem;margin-top:-6px;'>({_hint})</div>",
            unsafe_allow_html=True,
        )
    with _console_col:
        if st.session_state.get("auth_token") and st.session_state.get("auth_role") == "admin":
            # 운영 콘솔 버튼을 '분석 시작하기' 버튼과 같은 수평선에 정렬.
            #   stHorizontalBlock 의 align-items:center 는 두 컬럼의 '세로 중앙'을 맞춘다.
            #   좌측 컬럼은 (버튼 + 힌트 1줄), 우측은 콘솔 버튼만이라 중앙선이 어긋난다.
            #   → 좌측 힌트와 동일 높이의 투명 한 줄을 우측에도 깔면, 두 버튼의 세로 중앙이
            #     같은 선에 온다(버튼·콘솔 자체 높이와 무관하게 정렬됨).
            # ?admin=1 은 전체 페이지 reload 라 Streamlit 이 새 세션을 만들어 auth_token/role 이
            # 사라진다 → 게이트(auth_role=='admin')가 풀려 랜딩으로 튕긴다(로그인 풀림 버그).
            # 해결: OAuth 콜백과 동일하게 token·role 을 쿼리로 실어 보낸다. 라우팅의 `if token`
            # 블록이 즉시 세션에 재주입하고 URL 에서 token/role 을 제거(노출 최소화)하므로,
            # 로그인이 유지된 채 운영 콘솔이 열린다(닫기 링크도 dashboard 에서 동일 처리).
            from urllib.parse import quote as _q

            _atok = _q(st.session_state.get("auth_token", ""), safe="")
            st.markdown(
                f'<div style="display:flex;justify-content:flex-end;align-items:center;min-height:44px;position:relative;top:-8px;">'
                f'<a href="?admin=1&amp;token={_atok}" target="_self" style="display:inline-flex;align-items:center;gap:7px;background:#1f3e5c;color:#fff;padding:10px 18px;border-radius:999px;font-weight:700;font-size:.84rem;text-decoration:none;box-shadow:0 8px 20px rgba(31,62,92,.3);">운영 콘솔</a></div>'
                "<div style='text-align:center;color:transparent;font-size:.82rem;margin-top:-6px;'>&nbsp;</div>",
                unsafe_allow_html=True,
            )

    # ── 로그인 실패 알림 + 팝업 트리거 ──
    if st.session_state.get("_auth_error"):
        _err = st.session_state.get("_auth_error")
        _msg = {
            "google_oauth_failed": "구글 로그인에 실패했어요. 다시 시도해 주세요.",
            "no_userinfo": "구글에서 계정 정보를 받지 못했어요. 다시 시도해 주세요.",
            "email_not_verified": "이메일이 확인되지 않은 구글 계정이에요.",
            "account_inactive": "비활성화된 계정입니다. 관리자에게 문의하세요.",
        }.get(_err, "로그인 중 문제가 발생했어요. 다시 시도해 주세요.")
        st.error(_msg)
    if st.session_state.get("_show_login"):
        _login_dialog()
else:
    # ── 로그인 사용자 표시 + 로그아웃 (사이드바) ──
    if st.session_state.get("auth_token"):
        with st.sidebar:
            _who = _html_escape(st.session_state.get("auth_email") or "로그인됨")
            _role = _html_escape(st.session_state.get("auth_role", "analyst"))
            st.markdown(
                f"<div style='font-size:.84rem;color:#5a7596;'>👤 <b>{_who}</b><br>"
                f"<span style='font-size:.76rem;color:#9aa6b5;'>"
                f"{_role} 권한</span></div>",
                unsafe_allow_html=True,
            )
            if st.button("로그아웃", use_container_width=True):
                for _k in ("auth_token", "auth_role", "auth_email", "studio_started", "_fresh_start"):
                    st.session_state.pop(_k, None)
                # 로그아웃 직후 랜딩에서 localStorage 보관 토큰을 비워 자동 재로그인 루프 차단
                st.session_state["_just_logged_out"] = True
                st.query_params.clear()
                st.rerun()
    _flow_screen()
# ── 구글 OAuth 로그인 팝업·게이트 끝 ──
