"""agents.data_diagnosis — 1단계 데이터 진단 에이전트와 그 전용 부품.

- data_diagnosis_agent : 에이전트 본체 (조사·판정·통과의 흐름)
- investigation_prompt : AI 에게 주는 목표, 답의 모양, 기본 검진 요약
- diagnosis_tools : 이 에이전트만 쓰는 도구와 화면에 보일 도구 이름
- own_decisions : 애매한 것을 AI 가 먼저 정하기 (정할 수 없는 것만 사람에게 넘긴다)
- person_answers : 사람의 답 합치기
- ai_report : AI 의 조사 결과 정리
- saved_diagnosis : 진단 결과를 저장하고 꺼내기
- progress_display : 정하고 조사하는 과정을 화면에 띄우기

계산과 판정 기준은 ``pipelines.tabular_ml.diagnosis`` 에 있다. 밖에서는 에이전트를 본체 파일에서 바로 가져다 쓴다.
"""
