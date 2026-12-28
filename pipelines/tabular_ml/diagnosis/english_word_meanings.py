"""열 이름에 흔한 영어 낱말이 한국어 뜻에서 어떤 말로 나오는지 — 이름과 짐작한 뜻이 같은 값을 말하는지 맞춰 본다.

'peak_name = 참가자 성명' 은 봉우리(peak)라는 말이 뜻에 없다. 이런 짐작은 이름이 뒷받침하지 않으므로 사람에게 묻는다.
옮긴 말은 넉넉하게 적는다 — 여기 없는 말로 옮겼다고 틀린 것은 아니고, 그때는 묻기만 한다.
여기에 없는 낱말은 맞춰 볼 수 없다(None). 낱말은 분야를 가리지 않고 표의 제목에 흔히 쓰는 말이다.
"""

from __future__ import annotations

_TEXT = """
accident=사고 account=계좌|계정|거래처|회계 accuracy=정확 active=활성|활동|유효|이용
activity=활동|행동|업무 address=주소 admission=입원|입학|입장|승인 admit=입원|입학|입장|허가
advance=선급|사전|진행 age=나이|연령|세|살|지난|경과|된|연수|연차 agency=기관|대행|대리|소속
agent=대리|담당|설계사|중개|상담 air=공기|대기|항공 airline=항공 airport=공항
alcohol=알코올|알콜|음주|술|도수 altitude=고도|높이|해발 amount=금액|양|액|량|수량|비용 anger=분노|화
angle=각 animal=동물|가축|개체 annual=연|년 answer=답|응답 anxiety=불안
apartment=아파트|호실|세대 application=신청|지원|적용|앱|응용|용도 appointment=예약|약속
approval=승인|허가|결재 area=면적|넓이|구역|지역|영역 arrival=도착|입고|내원 article=기사|글|물품|품목
artist=작가|가수|예술|아티스트|화가 attack=공격|발작|습격 attempt=시도 attendance=출석|참석|관중|관객|출근
author=저자|작가|글쓴 average=평균 award=상|수여|낙찰 baby=아기|아이|신생아|영아
balance=잔액|잔고|균형|평형 ball=공|볼 bank=은행 base=기본|기준|기저|바탕|베이스|기지
baseline=기준|기저|초기|처음 bath=욕실|목욕 bathroom=욕실|화장실 battery=배터리|전지
bed=침대|병상|침상|베드 bedroom=침실|방 before=전|이전 bike=자전거|바이크|오토바이
bill=청구|요금|계산|고지|법안|지폐 bird=새|조류 birth=출생|생년|생일|태어|출산|분만 blood=혈|피
boat=배|보트|선박 body=몸|신체|체|차체|본문 book=책|도서|장부|예약 booking=예약 born=태어|출생|생년
bottom=바닥|아래|하단|하부|밑 branch=지점|가지|분점|지사 brand=브랜드|상표 building=건물|빌딩 bus=버스
business=사업|업무|기업|비즈니스|영업|상업 cabin=객실|선실|좌석 calories=열량|칼로리
campaign=캠페인|홍보|행사 cancer=암 candidate=후보|지원 capacity=용량|정원|수용|능력 car=차
carbon=탄소 card=카드 care=돌봄|요양|간호|케어|관리|치료|진료|보육 carrier=항공|통신|운송|운반|보균
category=분류|범주|종류|카테고리|구분 cause=원인|이유|사유 center=센터|중심|가운데
certificate=증명|인증|자격 change=변화|변경|증감|변동 channel=채널|경로|유입
child=아이|자녀|아동|어린이|소아 children=아이|자녀|아동|어린이 cholesterol=콜레스테롤 churn=이탈|해지|탈퇴|떠난|떠나
citizen=시민|국민 citizenship=국적|시민권 city=도시|시 class=등급|반|학급|계급|분류|좌석|종류|클래스
clinic=병원|의원|진료|클리닉 coal=석탄 coffee=커피 college=대학 color=색 colour=색
comment=의견|댓글|설명|비고|코멘트 comments=의견|댓글|설명|비고|코멘트 community=지역|공동체|커뮤니티|주민
company=회사|기업|업체 computer=컴퓨터 concentration=농도 condition=상태|조건|질환
consumption=소비|사용량|섭취|소모 contact=연락|접촉 contract=계약 contracts=계약
cooling=냉각|냉방 copper=구리|동 cost=비용|원가|가격|금액|요금|대금 count=수|개|횟|건|회
country=나라|국가|국적 county=카운티|군|지역|구역|행정 course=과목|강의|과정|수업|코스
cover=덮|커버|보장|표지|피복|운량|량 credit=신용|대출|학점|크레딧|외상 crime=범죄 crop=작물|농작물
customer=고객|손님 cycle=주기|순환|사이클|회차 daily=일|하루|매일 damage=피해|손상|파손|손해
date=날|일자|일|시점|때 day=일|날|하루 days=일|날|기간 dead=사망|죽|폐사 death=사망|죽|폐사
deaths=사망|죽|폐사 debt=부채|빚|채무 decision=결정|판정|판단 degree=학위|도|정도 delay=지연|늦|연착
delivery=배송|배달|출산|분만|납품 delta=변화|차이|증감|차 demand=수요|요구 dentist=치과
department=부서|학과|진료과|부문 departure=출발 dependents=부양 depth=깊이|심도
description=설명|내용|묘사|서술 destination=목적지|도착|행선지 device=기기|장치|단말 diabetes=당뇨
diagnosis=진단|병명 diameter=지름|직경 died=사망|죽 diet=식단|식이|먹이|사료 difference=차
direction=방향 discharge=퇴원|방류|방전|배출|유량 discount=할인 disease=질병|질환|병
distance=거리 district=구역|지역|구|학군|지구 doctor=의사|의료 dose=용량|투여|투약|양
drive=구동|운전|주행|드라이브 driver=운전|기사|드라이버 drug=약 dry=건조|마른 duration=시간|기간|동안|길이
early=초기|일찍|조기 earnings=소득|수입|수익|임금 economy=경제 education=교육|학력 effect=효과|영향
egg=알|계란|달걀 elapsed=경과|걸린 elevation=고도|해발|높이 email=이메일|메일 emergency=응급|비상|긴급
emission=배출 employee=직원|사원|종업원|근로 employees=직원|사원|종업원|근로|인원 employer=고용|회사
employment=고용|취업|근무|재직|직업 end=끝|종료|마지막|만료 energy=에너지|전력|열량 engine=엔진|기관|배기
entry=입장|진입|입력|가입|등록|참가 episode=회|에피소드|차수 equipment=장비|설비 error=오류|오차
ethnicity=민족|인종 event=사건|행사|이벤트|사고 exam=시험|검사 exercise=운동 expense=비용|지출
expenses=비용|지출 experience=경력|경험 exports=수출 exposure=노출 eye=눈|안
failure=고장|실패|부전 family=가족|가구|가정|과 fare=요금|운임 farm=농장|농가 father=아버지|부
female=여 fence=울타리|담 fertility=출산|비옥|생식 fertilizer=비료 fever=열
field=분야|밭|필드|현장|경기장|전공 fish=물고기|생선|어류|어종 flight=항공|비행 floor=층|바닥
flow=유량|흐름|유속 food=음식|식품|식비|먹이 foot=발 football=축구|미식 foreign=외국|해외|수입
forest=숲|산림 fraud=사기|부정|이상 frequency=빈도|주파수|횟수|주기 fruit=과일|열매|과실 fuel=연료
funding=자금|투자|지원 game=게임|경기 garage=차고|주차 gas=가스|기체|휘발유 gender=성
glucose=혈당|포도당|글루코스 goal=골|득점|목표 goals=골|득점|목표 grade=등급|학년|성적|점수
grain=곡물|낱알|입자 gravity=비중|중력 gross=총 group=그룹|집단|군|조|묶음|분류
growth=성장|증가|생장|자란 guest=투숙|손님|고객|게스트 guests=투숙|손님|고객|인원|게스트 head=머리|두부|수두
health=건강|보건|의료 heart=심장|심박|심 heat=열|난방 heating=난방|가열 height=키|신장|높이|고도
high=고|최고|높 highway=고속|도로 hire=입사|채용|고용 hired=고용|채용|입사
history=이력|과거|병력|기록|내역 holiday=휴일|공휴|명절|휴가 home=집|가정|홈|주택|요양|재택|자택|본국|발급|거주
horsepower=마력 hospital=병원|의료 hotel=호텔|숙소 hour=시 hours=시간|시 house=집|주택|가옥|하우스
household=가구|세대|가정 housing=주택|주거|주 humidity=습도 hunting=사냥 husband=남편|배우자
illness=질병|질환|병 income=소득|수입 index=지수|색인|번호|순번|지표 industry=산업|업종|업계
infant=영아|유아|신생아 inflation=물가|인플레 injured=부상|다친|상해 injury=부상|상해|손상
insulin=인슐린 insurance=보험 interest=이자|금리|이율|관심|흥미 internet=인터넷 inventory=재고
iron=철 island=섬|도 item=품목|상품|항목|물품|문항 job=직업|일자리|직무|직종|작업 judge=판사|심사
labor=노동|노무 lake=호수 land=땅|토지|대지|육지|착륙 language=언어|국어 latitude=위도 leaf=잎
leather=가죽 legal=법 length=길이|기간 lesson=수업|강의 level=수준|단계|등급|층|레벨|농도|수위|정도
license=면허|허가|자격|번호판 life=수명|생명|생활|삶 light=빛|조명|조도|광|밝 line=선|줄|라인|노선|호선
literacy=문해|식자|읽 loan=대출|융자|대여 local=지역|현지|국내 location=위치|장소|지역|소재|곳
longitude=경도 loss=손실|손해|감소|패 lost=잃|분실|손실|패 low=저|최저|낮 lung=폐
machine=기계|장비|기기|설비|머신 maintenance=유지|정비|보수 major=전공|주요 male=남
manager=관리|매니저|감독|담당 manufacturer=제조|메이커 margin=마진|차이|이익|여백|표차 marital=결혼|혼인
market=시장|마켓 marriage=결혼|혼인|혼 married=결혼|기혼|혼인 material=재료|소재|자재|재질|물질
math=수학 mathematics=수학 meal=식사|끼 medical=의료|의학|진료 medication=약
member=회원|구성원|참가|가입|대원|멤버 membership=회원|가입|멤버십 men=남 mental=정신
merchant=가맹|판매|상점 message=메시지|문자 method=방법|방식|수단 middle=중간|가운데
mileage=주행|마일|연비 military=군 milk=우유|유량|착유|젖 minute=분 minutes=분|시간
model=모델|기종|모형 moisture=수분|습도|함수 money=돈|금액|화폐 month=월|달|개월 monthly=월|매달|달
mortality=사망|치사 mother=어머니|엄마|모 motor=모터|전동 movie=영화 name=이름|명|성명|칭
nation=나라|국가 nationality=국적 neck=목 neighborhood=동네|지역|이웃|근린 night=밤|야간|박|숙박
nights=박|밤|숙박 noise=소음|잡음 note=메모|비고|참고|노트 notes=메모|비고|참고|노트 nurse=간호
occupancy=점유|재실|입주|투숙 occupation=직업|직종 office=사무|지점|진료소|관직|직 oil=기름|오일|유
online=온라인|인터넷 opening=개점|개봉|개장|시작|개막|공석 operator=운영|작업|운전|조작|통신
order=주문|순서|차수|발주 organization=기관|조직|단체 origin=출발|원산|출신|기원|산지
outdoor=실외|야외|옥외 output=출력|생산|산출 overall=전체|종합|전반|총 owner=소유|주인
ownership=소유|보유 oxygen=산소 package=포장|패키지|소포 page=쪽|페이지 pages=쪽|페이지
pain=통증|아픔 parent=부모|보호자|모|상위 park=공원|구장 parking=주차 participant=참가|참여|피험
party=정당|당|일행|파티 passenger=승객|탑승 passengers=승객|탑승|인원 password=비밀번호|암호
patient=환자 pay=급여|임금|지불|결제|보수 payment=결제|지불|납부|상환|지급
peak=봉우리|최고|정점|산|첨두|피크|정상 pension=연금 percent=퍼센트|비율|율|률|%|함량|농도|습도|도
percentage=퍼센트|비율|율|률|% performance=성과|성능|공연|실적|성적 period=기간|시기|교시|주기|기
person=사람|인물|개인|인|자 phone=전화|휴대|폰 photo=사진 physician=의사|의료 picture=사진|그림
pilot=조종|시범 place=장소|곳|위치|순위|등수 plan=요금|계획|플랜|상품 planting=파종|심|재식
plants=식물|개체|포기|공장 player=선수|플레이어 police=경찰 policy=보험|정책|증권|계약 pollution=오염
pool=수영장|풀 poor=빈곤|가난|나쁜 population=인구|모집단|개체 port=항구|항|포트
position=위치|직위|직책|포지션|순위|자리 postal=우편 potassium=칼륨 poverty=빈곤
power=전력|출력|동력|힘|마력|파워 practice=연습|실습|관행|진료 precipitation=강수|강우 pregnancy=임신
pregnant=임신 premium=보험료|할증|프리미엄 pressure=압|기압 previous=이전|과거|지난|직전|앞|기존|전
price=가격|가|요금|값|금액|단가 prior=이전|과거|사전|앞|기존|전 prison=교도|수감|감옥
private=사립|개인|민간|사적|사설|비공개 probability=확률 product=제품|상품|품목 production=생산|제작
profit=이익|수익|이윤 program=프로그램|과정 project=프로젝트|사업|과제
promotion=승진|판촉|행사|프로모션|할인 property=부동산|재산|건물|물건|주택 protein=단백
province=도|주|지방|지역|성 public=공립|공공|대중|공적 pulse=맥박 purchase=구매|구입|매입
purpose=목적|용도 quality=품질|질|등급 quantity=수량|양|개수 quarter=분기 question=질문|문항|문제
race=인종|경주|경기|레이스 radius=반지름|반경 railroad=철도 rain=비|강수|강우 rainfall=강수|강우|비
random=무작위|임의|랜덤 rate=율|률|비|요금|속도|박|금리|평가|평점|수 rating=평점|평가|등급|점수|별점
reaction=반응 reading=읽|독해|독서|측정|검침|판독 reason=이유|사유|원인 received=받|수신|수령|접수
recovery=회복|회수 referral=의뢰|추천|소개|회송 region=지역|지방|권역 relationship=관계
religion=종교 rent=임대|월세|임차|집세 repair=수리|정비|보수 repairs=수리|정비|보수
residence=거주|주거|사는 response=응답|반응|회신 restaurant=식당|음식점|레스토랑 result=결과|성적
retail=소매 return=반품|반환|수익|회신|귀환 returned=반품|반환|돌아|반납 revenue=매출|수익|수입
review=리뷰|후기|검토|평가 reviews=리뷰|후기|평가 risk=위험|리스크 river=강|하천 road=도로|길
role=역할|직무|역|직책 roof=지붕|옥상 room=방|객실|병실|호실|실 rooms=방|객실|실 roots=뿌리
round=회|차|라운드|회전 route=노선|경로 runtime=상영|실행|시간 safety=안전
salary=급여|연봉|월급|임금|봉급 sale=판매|매각|매매|세일 sales=매출|판매 salinity=염
sample=표본|시료|샘플 satisfaction=만족 savings=저축|절감|절약|예금 scale=척도|규모|저울
school=학교|교육 schooling=교육|학력|학업 score=점수|성적|득점|평점 sea=바다|해 season=계절|시즌|철
seat=좌석|자리 seats=좌석|의석|자리 seed=종자|씨|파종|시드 seller=판매 senior=고령|노인|경로|선임|상급
sensor=센서|감지 sentence=형|문장|선고 service=서비스|봉사|복무|근속|정비 severity=심각|중증|정도|심도
sex=성 shape=모양|형태 share=비율|몫|점유|지분|비중|공유 shelter=보호소|쉼터|대피 shipping=배송|운송|선적
shop=가게|상점|매장 shot=슛|발사|주사|샷 siblings=형제|자매 site=장소|사이트|현장|부지|부위|지점|위치
size=크기|규모|면적|인원|사이즈|수 skill=기술|숙련|능력 skin=피부 sleep=수면|잠 smoker=흡연|담배
smoking=흡연|담배 snow=눈|적설|강설 soil=흙|토양|토 source=출처|경로|유입|원천|공급 space=공간|우주|간격
spacing=간격|거리 species=종 speed=속도|속력|풍속 sport=운동|스포츠|종목 sports=운동|스포츠
spouse=배우자|부부|남편|아내 staff=직원|인력|교직원|스태프 stage=단계|병기|기|무대 start=시작|출발|개시|초
state=주|상태|국가|지역 station=역|측정소|정류|관측|방송국 status=상태|여부|현황|신분|지위 stem=줄기
stock=재고|주식|주가 storage=저장|보관|창고 store=매장|점포|가게|상점 story=층|이야기|기사
street=거리|도로|길|주소 student=학생 students=학생 subject=과목|대상|피험|피실험|실험|주제|참가
success=성공 sugar=당|설탕 supplier=공급|납품|협력 supply=공급 support=지원|지지|부양|상담
surface=표면|면적|노면|지면 surgery=수술 survey=조사|설문|만족 survival=생존 survived=생존|살아
sweetness=당도|단맛 system=시스템|체계|계통 tax=세 taxes=세 teacher=교사|선생|교원 team=팀|구단
temperature=온도|기온|체온|수온 tenure=재직|근속|가입|이용|종신|기간|거주 test=시험|검사|테스트
thickness=두께 ticket=표|티켓|승차|항공|승선 time=시간|시각|때|시점|시기|기록|회차
title=제목|직함|호칭|직위|직책|명 tobacco=담배 tool=도구|공구 top=상위|최고|상단|위 total=총|합|전체|누적
tourism=관광 town=도시|읍|마을|시|지역|동네 traffic=교통|통행 train=열차|기차|훈련|학습
training=훈련|교육|학습|연수 transaction=거래|결제 transport=교통|운송|수송 travel=여행|이동|출장|통행
treatment=치료|처리|처치|실험 tree=나무|수목 trees=나무|수목 trial=시험|시행|임상|재판|실험
trip=운행|여행|통행|이동 truck=트럭|화물 tumor=종양 type=종류|유형|타입|형태|구분|방식|형 unemployed=실업
unemployment=실업 union=노조|노동조합|조합 unit=단위|호|부서|세대|단가 units=수량|개수|단위|세대|판매
university=대학 user=사용자|이용자|회원|유저 utility=공과|공공|유틸|효용 value=값|가치|금액|가액|수치
variety=품종|종류 vehicle=차 velocity=속도|유속 victim=피해|희생|환자 village=마을|동네
violence=폭력 visibility=가시 vision=시력|시각 visit=방문|내원|진료|들른|들르 visits=방문|내원|횟수|들른
voltage=전압 volume=부피|양|량|용적|음량|권|체적 vote=표|투표|득표 voted=투표|표 votes=표|투표|득표
wage=임금|급여|시급 wages=임금|급여 waist=허리 wait=대기|기다 waiting=대기|기다 walk=걷|도보|보행
wall=벽 war=전쟁 warranty=보증 water=물|수|급수|상수 wealth=재산|부|자산 weather=날씨|기상
week=주|요일 weekday=요일|평일 weekend=주말 weekly=주|매주 weight=무게|중량|체중|몸무게|가중
wheat=밀|소맥 width=너비|폭|넓이 wife=아내|부인|배우자 wind=바람|풍 window=창
winner=승자|우승|이긴|당선 women=여 wood=나무|목재 work=근무|직장|업무|노동|작업|일|경력
worker=근로|노동|작업|직원 working=근무|취업|작업|일 year=연|년|해 years=년|연|해|기간|경력
yield=수확|수율|생산|산출|수익 zone=구역|지역|존|구간|시간대
"""

_MEANINGS: dict[str, tuple[str, ...]] = {
    word: tuple(said.split("|")) for word, _, said in (item.partition("=") for item in _TEXT.split())
}


def words_for(word: str) -> tuple[str, ...] | None:
    """그 영어 낱말을 한국어로 옮길 때 쓰는 말들. 모르는 낱말이면 None."""
    word = word.lower()
    if word in _MEANINGS:
        return _MEANINGS[word]
    for end, add in (("s", ""), ("es", ""), ("ies", "y"), ("ing", ""), ("ing", "e"), ("ed", ""), ("ed", "e")):
        if word.endswith(end) and (stem := word[: -len(end)] + add) in _MEANINGS and len(stem) >= 4:
            return _MEANINGS[stem]
    return None


def left_out(words: list[str], meaning: str) -> tuple[list[str], int]:
    """(뜻에 나오지 않은 낱말, 뜻에서 찾은 낱말 수). 옮길 말을 모르는 낱말은 어느 쪽에도 넣지 않는다."""
    said = meaning.replace(" ", "")
    known = [(w, hints) for w in dict.fromkeys(w.lower() for w in words) if (hints := words_for(w))]
    missing = [w for w, hints in known if not any(h in said for h in hints)]
    return missing, len(known) - len(missing)
