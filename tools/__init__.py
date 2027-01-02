"""tools — ADA v2 공통 유틸리티.

서브 모듈:
    tools.file_store        로컬 폴더 파일 저장소 (업로드·차트·모델·산출물)
    tools.file_bundle       여러 파일을 한 묶음으로 올리기
    tools.table_reader      올린 파일을 표로 읽기
    tools.table_finder      파일 안에서 분석할 표를 찾고 모양 바로잡기
    tools.table_combine     나뉜 표를 쌓거나 잇기
    tools.person_notes      분석하는 동안 사람이 적은 글
    tools.saved_ai_answers  한 번 들은 AI 의 답을 남겨 두 번 묻지 않기

한 에이전트만 쓰는 도구는 그 에이전트 폴더에 둔다 (예: agents/data_diagnosis/read_once.py).
"""
