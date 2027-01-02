"""pipelines.tabular_ml.diagnosis — 1단계 데이터 진단의 계산과 판정 기준 (LLM 없음).

전체 흐름
- diagnose_table : 표 하나를 8단계로 검사하고, AI 와 사람의 답을 모아 통과·주의·보류·거절을 정한다
- working_table : 진단하는 동안의 표 — 답을 적용할 때마다 열의 사실을 다시 읽는다
- apply_confirmed_plan : 확정된 해석(plan)을 표에 적용한다 (진단과 모든 분석 단계가 같은 표를 쓰게 한다)
- diagnosis_report : 찾은 것·정해야 할 것·멈출 이유를 모으는 기록지
- diagnosis_format : 진단 결과와 plan 에 담기는 열쇠의 뜻
- column_names : 사람이 알려 준 열의 뜻. 이름으로 짐작하는 곳은 모두 이것을 거친다 (열 이름은 바꾸지 않는다)

계산 (``*_checks`` — 찾은 사실만 돌려준다)
- column_checks : 열의 실제 자료형·역할·품질
- value_checks : 무응답 표시·있을 수 없는 값·섞인 단위·잘라 적은 최댓값
- date_checks : 빈 값 대신 적은 날짜·앞날·뒤집힌 날짜·숫자로 적은 날짜
- copy_checks : 똑같거나 조금만 다른 행, 내용이 같은 열
- row_checks : 대상 반복·이름 없는 합계 행·격자·합친 칸
- hidden_entity_checks : 번호 없이 되풀이되는 대상
- time_checks : 시간 기록인지, 같은 때를 두 번 적었는지, 행이 시간 순서인지
- drift_checks : 시간이 지나며 모양이 크게 달라진 열
- leak_checks : 정답이 새어 들어간 열 (옮겨 적은 값·나중에 적는 값·계산식·둘이 합쳐 정하는 열)
- target_checks : 예측할 열 후보 점검 (건수·점수·신호)
- analysis_type_checks : 열 하나를 맞히는 문제가 아닌 자료 (생존 분석·추천·군집·긴 글·시계열)

질문 (``*_questions`` — 찾은 것을 알리고 물은 뒤 답의 효과를 plan 에 적는다. 답은 AI 가 먼저, 못 정하면 사람)
- table_questions : 어느 표인지, 분석 목적, 합계 행, 합친 칸, 복사된 행, 모은 방식
- reading_questions : 파일을 맞게 읽었는지 (첫 줄·나란히 놓인 표·쉼표·빈칸)
- reading_notes : 파일을 읽으며 알게 된 것
- meaning_questions : 이름만으로는 무슨 값인지 알 수 없는 열의 뜻
- column_questions : 섞인 단위 글자, 숫자인지 번호인지, 열의 품질, AI 가 물은 것
- value_questions : 이상한 값
- row_unit_questions : 한 행의 뜻
- target_questions, target_meaning : 예측할 열과 그 값의 뜻
- leak_questions : 정답이 새는 열 (조사가 끝나면 target_questions 가 나중에 적는 열이 있는지 언제나 묻는다)

진단 뒤의 요약
- data_description : 자료 설명서(무슨 자료이고 열마다 무슨 뜻인지)와 다음 단계로 넘기는 1단계 기록을 만든다
- facts_from_diagnosis : 1단계가 확정한 사실을 뒤에서 쓰게 꺼낸다
- measure_data_signals : 자료의 신호(불균형·상관·식별자·타깃 관련도)를 잰다
- classify_data_archetype : 잰 신호로 자료 유형을 나누고 유형별 권장 결정을 담는다
- data_profile_and_card : 통과한 표의 요약(data_profile)과 데이터 카드(data_card)를 만든다

진단의 차례와 사람·AI 에게 묻는 일은 ``agents.data_diagnosis`` 가 맡아 이 함수들을 부르고,
판정 기준은 여기 코드에 고정한다.
"""
