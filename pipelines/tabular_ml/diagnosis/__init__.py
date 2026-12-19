"""pipelines.tabular_ml.diagnosis — 1단계 데이터 진단의 계산과 판정 기준 (LLM 없음).

- column_checks : 열의 실제 자료형·역할·품질
- row_checks : 한 행의 뜻에 관한 검사 (대상 반복·복제·합계 행·격자·시간 순서)
- analysis_type_checks : 열 하나를 맞히는 문제가 아닌 자료 가려내기 (생존 분석·추천·군집·긴 글·시계열)
- leak_checks : 정답이 새어 들어간 열 찾기 (옮겨 적은 값·나중에 적는 값·계산식)
- target_checks : 타깃 후보 점검 (건수·점수·신호)
- target_meaning : 타깃 값의 뜻을 사람에게 묻고, 답대로 값을 바꾸는 규칙
- diagnosis_report : 찾은 것·사람에게 물을 것·멈출 이유를 모으는 기록지
- diagnose_table : 표 하나를 8단계로 검사하고, 사람의 답을 모아 통과·주의·보류·거절을 정한다
- apply_confirmed_plan : 확정된 해석을 표에 적용한다 (모든 분석 단계가 같은 표를 쓰게 한다)
- measure_data_signals : 자료의 신호(불균형·상관·식별자 의심·타깃 관련도)를 잰다
- classify_data_archetype : 잰 신호로 자료 유형을 나누고 유형별 권장 결정을 담는다
- data_profile_and_card : 통과한 표의 요약(data_profile)과 데이터 카드(data_card)를 만든다

조사는 ``agents.data_diagnosis_agent`` 의 에이전트가 이 함수들을 도구로 써서 하고, 판정 기준은 여기 코드에 고정한다.
"""
