"""agents.data_diagnosis — 1단계 데이터 진단 에이전트와 그 전용 부품.

정해진 진단 절차(``pipelines.tabular_ml.diagnosis.substep_list`` 의 세부 단계)를 차례로 밟는다.

흐름
- data_diagnosis_agent : 에이전트 본체 (시작하고 잇기, AI 에게 묻는 방법)
- diagnosis_session : 서비스에서 사람의 답 하나마다 이어 가기
- substep_runner : 세부 단계를 차례로 돌리고 멈출 곳에서 멈추기
- substep_work : 세부 단계 하나가 일하는 자리 (묻기·적기·앞 기록 읽기)
- next_stage_handover : 2단계로 넘기기와 진행 상황 알리기

세부 단계가 하는 일
- substep_tasks : 세부 단계와 하는 일을 짝지은 표
- file_checks · table_choice : 파일과 표
- meaning_checks · column_meanings : 무슨 자료이고 열마다 무슨 뜻인지
- value_and_blank_checks · odd_value_checks : 값·빈칸·이상한 값
- target_confirmation · topic_choice : 맞힐 값과 분석 주제

AI 에게 묻고 듣기
- table_prompts : 묻는 글의 공통 부분
- read_once : 표 설명을 두 번 읽히지 않기
- numbered_answers : 번호로 적은 답 읽기
- ai_report : 알아낸 뜻을 판정과 다음 단계가 읽는 모양으로 옮기기
- time_plan : 쓴 시간 적기
- plain_question_text · substep_text : 쉬운 말과 글 다듬기

저장
- saved_diagnosis : 진단 결과를 꺼내기
- used_code : 지금 프로그램의 지문

계산과 판정 기준은 ``pipelines.tabular_ml.diagnosis`` 에 있다. 밖에서는 에이전트를 본체 파일에서 바로 가져다 쓴다.
"""
