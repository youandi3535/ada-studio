"""열 이름에 흔한 영어 낱말이 한국어 뜻에서 어떤 말로 나오는지 — 이름과 짐작한 뜻이 같은 값을 말하는지 맞춰 본다.

'peak_name = 참가자 성명' 은 봉우리(peak)라는 말이 뜻에 없다. 이런 짐작은 이름이 뒷받침하지 않으므로 사람에게 묻는다.
옮긴 말은 넉넉하게 적는다 — 여기 없는 말로 옮겼다고 틀린 것은 아니고, 그때는 묻기만 한다.
여기에 없는 낱말은 맞춰 볼 수 없다(None). 낱말은 분야를 가리지 않고 표의 제목에 흔히 쓰는 말이다.
"""

from __future__ import annotations

_TEXT = """
absence=결석|결근|부재|없 academic=학업|학술|학사|학문 accident=사고 account=계좌|계정|거래처|회계 accuracy=정확
active=활성|활동|유효|이용 activity=활동|행동|업무 address=주소 admission=입원|입학|입장|승인
admit=입원|입학|입장|허가 adult=성인|어른 advance=선급|사전|진행 age=나이|연령|세|살|지난|경과|된|연수|연차
agency=기관|대행|대리|소속 agent=대리|담당|설계사|중개|상담 agreement=계약|합의|동의|약정|일치 air=공기|대기|항공
airline=항공 airport=공항 alcohol=알코올|알콜|음주|술|도수 allergy=알레르기|알러지 allowance=수당|허용|용돈
almond=아몬드 altitude=고도|높이|해발 aluminum=알루미늄 amount=금액|양|액|량|수량|비용 anger=분노|화 angle=각
animal=동물|가축|개체 ankle=발목 annual=연|년 answer=답|응답 antenna=안테나|더듬이 anxiety=불안
apartment=아파트|호실|세대 apple=사과 application=신청|지원|적용|앱|응용|용도 appointment=예약|약속
approval=승인|허가|결재 approve=승인|허가|결재 area=면적|넓이|구역|지역|영역 army=군|육군 arrival=도착|입고|내원
arrive=도착|입고 article=기사|글|물품|품목 artist=작가|가수|예술|아티스트|화가 ash=재|회분|애시 asset=자산
assignment=과제|배정|할당 asthma=천식 attack=공격|발작|습격 attempt=시도 attendance=출석|참석|관중|관객|출근
aunt=이모|고모|숙모 author=저자|작가|글쓴 autumn=가을 available=가용|가능|이용|유효|재고|잔여 average=평균
award=상|수여|낙찰 baby=아기|아이|신생아|영아 bacteria=세균|균|박테리아 bag=가방|봉지|포대|백|수하물 bake=굽|베이킹
bakery=빵|베이커리|제과 baking=굽|베이킹|제빵 balance=잔액|잔고|균형|평형 ball=공|볼 bank=은행 barley=보리
barrel=배럴|통|총열 base=기본|기준|기저|바탕|베이스|기지 baseline=기준|기저|초기|처음 basement=지하 basketball=농구
bath=욕실|목욕 bathroom=욕실|화장실 battery=배터리|전지 beach=해변|해안|바닷가|해수욕 bear=곰 beard=수염
bearing=베어링|축받이 bed=침대|병상|침상|베드 bedroom=침실|방 bedrooms=침실|방 bee=벌 beef=소고기|쇠고기|육우
beer=맥주 beetle=딱정벌레 before=전|이전 begin=시작 behavior=행동|태도|행위 belt=벨트|띠|허리띠 beverage=음료
bicycle=자전거 bike=자전거|바이크|오토바이 bill=청구|요금|계산|고지|법안|지폐 bird=새|조류
birth=출생|생년|생일|태어|출산|분만 birthday=생일|생년 blood=혈|피 bmi=체질량|비만 boat=배|보트|선박
body=몸|신체|체|차체|본문 boiler=보일러 bond=채권|결합 bone=뼈|골 bonus=상여|보너스|성과급|가산 book=책|도서|장부|예약
booking=예약 border=국경|경계 born=태어|출생|생년 bottle=병 bottom=바닥|아래|하단|하부|밑 boy=남|소년 brain=뇌
brake=브레이크|제동 branch=지점|가지|분점|지사 brand=브랜드|상표 bread=빵|제빵 breakfast=아침|조식 brick=벽돌
bridge=다리|교량|교 bright=밝|명 broken=고장|부러|파손|깨 budget=예산 building=건물|빌딩 burn=화상|연소|타 bus=버스
business=사업|업무|기업|비즈니스|영업|상업 butter=버터 butterfly=나비 buyer=구매|매수|바이어 cabbage=양배추|배추
cabin=객실|선실|좌석 cable=케이블|전선 calcium=칼슘 calendar=달력|일정 calf=송아지|종아리 call=통화|전화|호출|콜
calls=통화|전화|호출|콜 calorie=열량|칼로리 calories=열량|칼로리 campaign=캠페인|홍보|행사 cancel=취소|해지
canceled=취소|해지 cancellation=취소|해지 cancelled=취소|해지 cancer=암 candidate=후보|지원 candy=사탕|캔디
capacity=용량|정원|수용|능력 car=차 carbohydrate=탄수화물 carbon=탄소 card=카드 cardholder=카드|소지|회원
care=돌봄|요양|간호|케어|관리|치료|진료|보육 career=경력|진로|직업 cargo=화물 carpet=카펫|양탄자
carrier=항공|통신|운송|운반|보균 carrot=당근 cart=장바구니|카트|수레 case=사건|건|환자|사례|케이스 cash=현금
casualty=사상|인명|피해 category=분류|범주|종류|카테고리|구분 cats=고양이 cattle=소|가축 cause=원인|이유|사유
ceiling=천장|상한 cement=시멘트 center=센터|중심|가운데 ceramic=세라믹|도자 cereal=시리얼|곡물
certificate=증명|인증|자격 chair=의자|의장|좌장 change=변화|변경|증감|변동 channel=채널|경로|유입
charge=요금|충전|청구|비용|전하 check=점검|확인|검사|수표 cheese=치즈 chemical=화학|약품 cherry=체리|벚 chest=가슴|흉
chicken=닭|치킨 child=아이|자녀|아동|어린이|소아 children=아이|자녀|아동|어린이 chlorine=염소 chocolate=초콜릿
cholesterol=콜레스테롤 church=교회 churn=이탈|해지|탈퇴|떠난|떠나 cinema=영화|극장 citizen=시민|국민
citizenship=국적|시민권 citrus=감귤|귤 city=도시|시 claim=보험금|보상|청구|클레임|신고
class=등급|반|학급|계급|분류|좌석|종류|클래스 classroom=교실|학급 clay=점토|진흙 clean=청결|깨끗|청소|세척
cleaning=청소|세척|청결 clerk=점원|사무|직원 click=클릭 clicked=클릭 climate=기후|기상 clinic=병원|의원|진료|클리닉
clinical=임상 close=종가|마감|폐점|닫 clothes=옷|의류|의복 clothing=옷|의류|의복 cloud=구름|운량|클라우드
cloudiness=운량|구름|흐린 cloudy=흐림|흐린|구름 club=클럽|동아리|구단|동호|모임 coal=석탄 coast=해안|연안
code=코드|번호|구분|분류 coffee=커피 coin=동전|코인|주화 cold=추|차가|감기|냉|저온|한랭 college=대학 collision=충돌
color=색 colour=색 comfort=편안|안락|쾌적 comment=의견|댓글|설명|비고|코멘트 comments=의견|댓글|설명|비고|코멘트
commercial=상업|상용 commission=수수료|위원 community=지역|공동체|커뮤니티|주민 commute=통근|출근|통학|출퇴근
compact=소형|조밀|다짐 company=회사|기업|업체 compare=비교 comparison=비교 complaint=불만|민원|항의|신고|호소
complete=완료|완성|완전 completed=완료|완성|수료|이수 completion=완료|완성|수료|준공 component=부품|성분|구성|요소
compression=압축 compressor=압축|컴프레서 computer=컴퓨터 concentration=농도 concert=공연|콘서트|연주
concrete=콘크리트 condition=상태|조건|질환 conductivity=전도|전기전도 confidence=신뢰|자신|확신 connection=연결|접속
consent=동의 construction=건설|공사|건축|시공 consumer=소비자|고객 consumption=소비|사용량|섭취|소모 contact=연락|접촉
container=컨테이너|용기 content=함량|내용|콘텐츠 continent=대륙 contract=계약 contractor=계약|도급|시공|업체|협력
contracts=계약 cook=요리|조리 cooking=요리|조리 cooling=냉각|냉방 copper=구리|동 corn=옥수수 corner=모서리|코너|모퉁이
corporate=기업|법인|회사 correct=정답|맞|올바|정확 corrosion=부식 cost=비용|원가|가격|금액|요금|대금 cotton=면|목화
cough=기침 count=수|개|횟|건|회 country=나라|국가|국적 county=카운티|군|지역|구역|행정 coupon=쿠폰|할인|이표
courier=배송|택배|운송 course=과목|강의|과정|수업|코스 cousin=사촌 cover=덮|커버|보장|표지|피복|운량|량
cow=소|젖소|암소 cows=소|젖소 crab=게 crash=충돌|사고|추락 credit=신용|대출|학점|크레딧|외상 crew=승무|선원|인원|팀|조
crime=범죄 crop=작물|농작물 crowded=혼잡|붐 cucumber=오이 cultivation=재배|경작 culture=문화|배양 cup=컵|잔
currency=통화|화폐|외화 current=현재|전류|지금|유동 customer=고객|손님 cycle=주기|순환|사이클|회차 daily=일|하루|매일
dairy=낙농|유제품|젖소|우유 dam=댐 damage=피해|손상|파손|손해 dance=춤|무용|댄스 danger=위험 dark=어두|암|진한
data=데이터|자료 date=날|일자|일|시점|때 day=일|날|하루 days=일|날|기간 dead=사망|죽|폐사 deadline=마감|기한
death=사망|죽|폐사 deaths=사망|죽|폐사 debt=부채|빚|채무 decision=결정|판정|판단 deductible=공제|자기부담 deep=깊|심
deer=사슴 defect=결함|불량|하자 defective=결함|불량|하자 degree=학위|도|정도 delay=지연|늦|연착
delivery=배송|배달|출산|분만|납품 delta=변화|차이|증감|차 demand=수요|요구 density=밀도 dental=치과|치아 dentist=치과
department=부서|학과|진료과|부문 departure=출발 dependents=부양 deposit=예금|보증금|예치|입금|적금|퇴적
depth=깊이|심도 description=설명|내용|묘사|서술 desert=사막 destination=목적지|도착|행선지 detail=상세|세부|내역
detection=탐지|검출|감지 developer=개발 device=기기|장치|단말 diabetes=당뇨 diagnosis=진단|병명 diameter=지름|직경
died=사망|죽 diesel=디젤|경유 diet=식단|식이|먹이|사료 difference=차 difficulty=난이도|어려 digital=디지털
dinner=저녁|석식|만찬 direction=방향 disability=장애 disaster=재해|재난 discharge=퇴원|방류|방전|배출|유량
discount=할인 disease=질병|질환|병 display=표시|화면|디스플레이|진열 disposal=폐기|처분|처리 distance=거리
district=구역|지역|구|학군|지구 divorce=이혼 doctor=의사|의료 dog=개|강아지|견 dogs=개|강아지|견
domestic=국내|가정|내수|자국 donation=기부|후원|헌혈|기증 door=문|도어 dose=용량|투여|투약|양 dough=반죽
downtime=중단|정지|비가동|멈|고장 downtown=도심|시내|중심가|번화가 drink=음료|음주|술|마시|마신
drinking=음주|술|마시|음용 drive=구동|운전|주행|드라이브 driver=운전|기사|드라이버 drought=가뭄 drug=약 dry=건조|마른
drying=건조|말리 duck=오리 duration=시간|기간|동안|길이 dust=먼지|분진 eagle=독수리 early=초기|일찍|조기
earnings=소득|수입|수익|임금 earth=지구|흙|토 earthquake=지진 east=동 easting=동쪽|동향|좌표 economy=경제 editor=편집
education=교육|학력 effect=효과|영향 efficiency=효율|능률 egg=알|계란|달걀 elapsed=경과|걸린 elderly=노인|고령|어르신
election=선거 electric=전기|전력 electrical=전기|전력 electricity=전기|전력 electronic=전자 elephant=코끼리
elevation=고도|해발|높이 elevator=승강기|엘리베이터 email=이메일|메일 emergency=응급|비상|긴급 emission=배출
employed=고용|취업|재직 employee=직원|사원|종업원|근로 employees=직원|사원|종업원|근로|인원 employer=고용|회사
employment=고용|취업|근무|재직|직업 empty=빈|공|비어 end=끝|종료|마지막|만료 energy=에너지|전력|열량
engine=엔진|기관|배기 engineer=기술|엔지니어|기사 enrolled=등록|재학|가입|입학 enrollment=등록|재학|가입|입학
enter=입장|진입|입력 entertainment=오락|엔터|연예|유흥 entry=입장|진입|입력|가입|등록|참가 environment=환경
epidemic=유행|전염|감염 episode=회|에피소드|차수 equipment=장비|설비 error=오류|오차 estimate=추정|견적|추산|예상
estimated=추정|견적|추산|예상 ethnicity=민족|인종 evaporation=증발 evening=저녁|야간 event=사건|행사|이벤트|사고
evidence=증거|근거 exam=시험|검사 excellent=우수|훌륭|탁월 exchange=교환|환율|거래소 exercise=운동
exit=퇴장|출구|퇴소|종료 expense=비용|지출 expenses=비용|지출 experience=경력|경험 expiration=만료|만기|유효
expiry=만료|만기|유효|유통 export=수출 exports=수출 exposure=노출 extension=연장|확장|내선 extent=범위|정도|규모
external=외부 extra=추가|여분|초과|부가 eye=눈|안 fabric=원단|직물|섬유|천 facility=시설|설비 factory=공장
fail=실패|불합격|고장|탈락 failed=실패|불합격|고장|탈락 failure=고장|실패|부전 family=가족|가구|가정|과 fare=요금|운임
farm=농장|농가 farmer=농부|농민|농가|농업 farmers=농부|농민|농가 farming=농업|영농|농사|재배 fast=빠|단식|고속|신속
fat=지방|비만|체지방 father=아버지|부 fatigue=피로 federal=연방 fee=요금|수수료|비용|회비|금액
feed=사료|먹이|급이|공급 feedback=의견|피드백|평가 feet=피트|발 female=여 fence=울타리|담 ferry=여객선|페리|배|도선
fertility=출산|비옥|생식 fertilizer=비료 festival=축제|페스티벌 fever=열 fiber=섬유
field=분야|밭|필드|현장|경기장|전공 film=영화|필름 finance=금융|재무|재정 financial=금융|재무|재정 fine=벌금|과태|미세
finger=손가락|지문 finish=종료|완료|마감|결승 fire=화재|불|소방 fish=물고기|생선|어류|어종 fishing=낚시|어업|조업
fitness=체력|건강|운동|헬스 flag=여부|표시|플래그 flavor=맛|향|풍미 flight=항공|비행 flood=홍수|침수|범람
floor=층|바닥 flour=밀가루|분말|가루 flow=유량|흐름|유속 flower=꽃|화훼 fluid=유체|액체|수액 fly=파리|비행|플라이
folder=폴더 food=음식|식품|식비|먹이 foot=발 football=축구|미식 forecast=예보|예측|전망 foreign=외국|해외|수입
forest=숲|산림 form=형태|양식|서식|폼 fox=여우 fracture=골절|파괴|균열 frame=프레임|틀|뼈대 fraud=사기|부정|이상
freezer=냉동 freight=화물|운임 frequency=빈도|주파수|횟수|주기 fresh=신선|생 friday=금요일 friend=친구 frog=개구리
front=앞|전면|정면 frost=서리 frozen=냉동|얼 fruit=과일|열매|과실 fuel=연료 funding=자금|투자|지원
furnace=용광로|난로|노|화로|가마 furniture=가구 future=미래|향후|장래 gain=이득|증가|이익|증|획득 game=게임|경기
garage=차고|주차 garden=정원|텃밭|마당 garlic=마늘 gas=가스|기체|휘발유 gasoline=휘발유|가솔린 gate=문|탑승|게이트
gdp=국내총생산|총생산 gear=기어|장비|단 gender=성 genre=장르 gift=선물|증여|기부 girl=여|소녀 glacier=빙하
glass=유리|잔 glucose=혈당|포도당|글루코스 glue=접착|풀 goal=골|득점|목표 goals=골|득점|목표 goat=염소 gold=금|골드
golf=골프 goods=상품|물품|재화|화물 goose=거위 government=정부|공공 gps=위치|위성 grade=등급|학년|성적|점수
graduate=졸업|대학원 graduation=졸업 grain=곡물|낱알|입자 grape=포도 grass=풀|잔디|초지 gravel=자갈 gravity=비중|중력
greenhouse=온실|비닐하우스 grocery=식료|식품|장보기 gross=총 group=그룹|집단|군|조|묶음|분류
growth=성장|증가|생장|자란 guest=투숙|손님|고객|게스트 guests=투숙|손님|고객|인원|게스트 habit=습관 hail=우박
hair=머리|모발|털 hand=손 handicap=장애|핸디캡 happiness=행복 harbor=항구|항만 hardness=경도|굳기|강도 harvest=수확
harvested=수확 hat=모자 hazard=위험|유해 head=머리|두부|수두 headache=두통 health=건강|보건|의료
hearing=청력|청각|청문|심리 heart=심장|심박|심 heat=열|난방 heating=난방|가열 heavy=무거|중|심한|과다
height=키|신장|높이|고도 helmet=헬멧|안전모 herd=떼|무리|우군 high=고|최고|높 highway=고속|도로 hire=입사|채용|고용
hired=고용|채용|입사 history=이력|과거|병력|기록|내역 hobby=취미 hockey=하키 holiday=휴일|공휴|명절|휴가
home=집|가정|홈|주택|요양|재택|자택|본국|발급|거주 honey=꿀 horse=말|경주마|마필 horsepower=마력 hospital=병원|의료
hot=뜨거|더운|온|고온 hotel=호텔|숙소 hour=시 hours=시간|시 house=집|주택|가옥|하우스 household=가구|세대|가정
housing=주택|주거|주 human=사람|인간|인체|인적 humidity=습도 hunger=배고|공복|기아 hunting=사냥
hurricane=허리케인|태풍 husband=남편|배우자 hygiene=위생 ice=얼음|빙|아이스 idea=아이디어|생각 identity=신원|정체
illness=질병|질환|병 image=이미지|사진|영상|그림 immigration=이민|이주 immune=면역 impact=영향|충격|충돌
implant=임플란트|이식|삽입 import=수입 imported=수입 incident=사건|사고 incidents=사건|사고 income=소득|수입
increase=증가|인상|상승 index=지수|색인|번호|순번|지표 individual=개인|개체|개별 indoor=실내 industry=산업|업종|업계
infant=영아|유아|신생아 infection=감염 inflation=물가|인플레 information=정보 ingredient=재료|성분|원료
initial=초기|최초|처음|시작 injured=부상|다친|상해 injury=부상|상해|손상 insect=곤충|벌레|해충 inside=안|내부|실내
inspection=검사|점검|검수 inspector=검사|점검|감독 installation=설치 installed=설치 institute=기관|연구소|대학
institution=기관|시설 instruction=지시|교육|수업|안내 instrument=기기|악기|계기|도구 insulin=인슐린 insurance=보험
insured=보험|피보험|가입 intelligence=지능 intensity=강도|세기 interest=이자|금리|이율|관심|흥미 internal=내부
international=국제|해외 internet=인터넷 intersection=교차로|교차 interview=면접|인터뷰|면담 inventory=재고
investment=투자 investor=투자 invoice=송장|청구|계산서 iron=철 irrigation=관개|관수|물 island=섬|도
issue=문제|이슈|문의|발행 item=품목|상품|항목|물품|문항 jail=교도|구치|수감|감옥|구속 job=직업|일자리|직무|직종|작업
joint=관절|이음|공동|접합 journey=여정|여행|이동 judge=판사|심사 juice=주스|즙 junior=주니어|후배|초급|하급
key=키|열쇠|번호|식별 kidney=신장|콩팥 kitchen=부엌|주방 knee=무릎 label=라벨|표시|분류|이름 labor=노동|노무 lake=호수
lamb=양|새끼양 lamp=램프|등|조명 land=땅|토지|대지|육지|착륙 lane=차선|차로|레인 language=언어|국어 laptop=노트북
large=큰|대형|대 laser=레이저 last=마지막|최근|지난|직전|최종 latency=지연|대기 latitude=위도 laundry=세탁|빨래 law=법
lawyer=변호 lead=준비|선행|잠재|리드|납 leaf=잎 leakage=누수|누출|누설 learning=학습 lease=임대|임차|리스 leather=가죽
leave=휴가|떠나|출발|퇴사 left=왼|좌|남은|잔여|떠난 legal=법 leisure=여가|레저 lemon=레몬 length=길이|기간 lens=렌즈
lesson=수업|강의 letter=편지|글자|문자|서신 lettuce=상추|양상추 level=수준|단계|등급|층|레벨|농도|수위|정도
library=도서관|도서 license=면허|허가|자격|번호판 life=수명|생명|생활|삶 lifetime=수명|생애|평생
light=빛|조명|조도|광|밝 lightning=번개|낙뢰|벼락 lime=라임|석회 limit=한도|제한|상한|한계 line=선|줄|라인|노선|호선
liquid=액체|유동 list=목록|정가|리스트 literacy=문해|식자|읽 liver=간 livestock=가축|축산 load=부하|적재|하중|짐
loaf=빵|덩어리 loan=대출|융자|대여 loans=대출 lobby=로비 local=지역|현지|국내 location=위치|장소|지역|소재|곳
log=로그|기록|통나무 login=로그인|접속 longitude=경도 loss=손실|손해|감소|패 lost=잃|분실|손실|패
lot=로트|부지|묶음|대지 low=저|최저|낮 loyalty=충성|로열티|단골 lumber=목재|제재 lunch=점심|중식|급식
lunches=점심|중식|급식 lung=폐 machine=기계|장비|기기|설비|머신 magazine=잡지 magnesium=마그네슘
magnitude=규모|크기|진도 maintenance=유지|정비|보수 maize=옥수수 major=전공|주요 male=남 mammal=포유 man=남|사람
manager=관리|매니저|감독|담당 mango=망고 manual=수동|설명서|손 manufacturer=제조|메이커 map=지도 marathon=마라톤
marathons=마라톤 margin=마진|차이|이익|여백|표차 marine=해양|해상|바다 marital=결혼|혼인 market=시장|마켓
marketing=마케팅|홍보|판촉 marriage=결혼|혼인|혼 married=결혼|기혼|혼인 mass=질량|무게|체중 match=경기|일치|매칭
material=재료|소재|자재|재질|물질 math=수학 mathematics=수학 max=최대|최고|상한 maximum=최대|최고|상한 meal=식사|끼
mean=평균 measurement=측정|계측|치수 meat=고기|육류|육 median=중앙값|중위 medical=의료|의학|진료 medication=약
medicine=약|의약|의학 meeting=회의|모임|미팅|만남 member=회원|구성원|참가|가입|대원|멤버 membership=회원|가입|멤버십
memory=기억|메모리 men=남 mental=정신 menu=메뉴|식단|차림 merchant=가맹|판매|상점 message=메시지|문자 metal=금속
method=방법|방식|수단 metro=지하철|도시|수도권|광역 middle=중간|가운데 migration=이주|이동 mileage=주행|마일|연비
miles=마일|거리 military=군 milk=우유|유량|착유|젖 mill=제분|방앗간|공장|제재|압연 min=최소|최저|분|하한
mineral=광물|미네랄|무기질 minimum=최소|최저|하한 mining=채굴|광업|채광 minute=분 minutes=분|시간 missile=미사일
missing=결측|누락|실종|없 mixing=혼합|반죽|배합|섞 mobile=휴대|모바일|이동 model=모델|기종|모형
moisture=수분|습도|함수 monday=월요일 money=돈|금액|화폐 month=월|달|개월 monthly=월|매달|달 mood=기분|정서 moon=달
morning=아침|오전 mortality=사망|치사 mortgage=담보|주택|모기지|저당 mosquito=모기 mother=어머니|엄마|모
motor=모터|전동 motorcycle=오토바이|이륜 mountain=산 mouse=쥐|마우스|생쥐 mouth=입|구강 movement=움직임|이동|동작
movie=영화 mud=진흙|머드 muscle=근육|근 museum=박물관|미술관 mushroom=버섯 music=음악 name=이름|명|성명|칭
nation=나라|국가 national=국가|국립|전국|국내 nationality=국적 nature=자연|성질|성격 neck=목
neighborhood=동네|지역|이웃|근린 net=순|그물 network=네트워크|망|통신|방송 new=새|신규|신|최신 news=뉴스|소식|보도
newspaper=신문 nickel=니켈 night=밤|야간|박|숙박 nights=박|밤|숙박 nitrogen=질소 noise=소음|잡음
normal=정상|보통|평년|일반 north=북 northing=북쪽|북향|좌표 nose=코 note=메모|비고|참고|노트 notes=메모|비고|참고|노트
novel=소설|신규 number=수|번호|개|횟 numbers=수|번호|개|횟 nurse=간호 nut=견과|너트 nutrition=영양 oak=참나무|오크
observation=관측|관찰 observations=관측|관찰 obstacle=장애물 occupancy=점유|재실|입주|투숙 occupation=직업|직종
ocean=바다|해양|대양 odor=냄새|악취|향 offer=제안|제공|할인|혜택 office=사무|지점|진료소|관직|직
officer=경찰|담당|임원|장교|공무 oil=기름|오일|유 olive=올리브 onion=양파 online=온라인|인터넷
open=시가|개장|열|개점|시작 opening=개점|개봉|개장|시작|개막|공석 opera=오페라 operating=운영|영업|가동|작동
operation=운영|수술|작업|가동 operator=운영|작업|운전|조작|통신 opinion=의견|견해 orange=오렌지|주황|귤 orchard=과수원
order=주문|순서|차수|발주 organic=유기 organization=기관|조직|단체 orientation=방향|성향
origin=출발|원산|출신|기원|산지 outcome=결과 outdoor=실외|야외|옥외 output=출력|생산|산출 outside=밖|외부|바깥
oven=오븐 overall=전체|종합|전반|총 overtime=초과|연장|야근|잔업 owner=소유|주인 ownership=소유|보유 oxygen=산소
oyster=굴 package=포장|패키지|소포 page=쪽|페이지 pages=쪽|페이지 paid=지급|납부|결제|유급|유료|낸|지불 pain=통증|아픔
paint=페인트|도장|도료|그림 painting=그림|회화|도장 pair=쌍|켤레|짝 pants=바지 paper=종이|논문|신문|용지
parcel=소포|택배|필지 parent=부모|보호자|모|상위 park=공원|구장 parking=주차 participant=참가|참여|피험
partner=배우자|협력|파트너|동반|제휴 party=정당|당|일행|파티 passenger=승객|탑승 passengers=승객|탑승|인원
password=비밀번호|암호 past=과거|이전|지난 path=경로|길 patient=환자 patrol=순찰 pay=급여|임금|지불|결제|보수
payment=결제|지불|납부|상환|지급 pea=완두 peach=복숭아 peak=봉우리|최고|정점|산|첨두|피크|정상 peanut=땅콩 pear=배
pedestrian=보행 penalty=벌금|페널티|위약|벌칙|벌 penguin=펭귄 pension=연금 people=사람|인원|명|인구
percent=퍼센트|비율|율|률|%|함량|농도|습도|도 percentage=퍼센트|비율|율|률|% performance=성과|성능|공연|실적|성적
period=기간|시기|교시|주기|기 permeability=투과|투수 permit=허가|면허 person=사람|인물|개인|인|자 pest=해충|병해충
pesticide=농약|살충 pet=반려|애완|동물 pharmacy=약국|약 phone=전화|휴대|폰 phosphorus=인 photo=사진 photograph=사진
physical=신체|물리|체력|육체 physician=의사|의료 picture=사진|그림 pig=돼지 pigeon=비둘기 pigs=돼지 pilot=조종|시범
pine=소나무|솔 pipe=파이프|관|배관 pizza=피자 place=장소|곳|위치|순위|등수 plan=요금|계획|플랜|상품 planned=계획|예정
plant=공장|식물|발전|작물|개체 planting=파종|심|재식 plants=식물|개체|포기|공장 plastic=플라스틱
platform=플랫폼|승강장 player=선수|플레이어 pneumonia=폐렴 pocket=주머니|포켓 poison=독 police=경찰
policy=보험|정책|증권|계약 political=정치|정당 pollution=오염 pond=연못|저수|양식 pool=수영장|풀 poor=빈곤|가난|나쁜
population=인구|모집단|개체 pork=돼지고기|돈육 porosity=공극|다공 port=항구|항|포트
position=위치|직위|직책|포지션|순위|자리 positive=양성|긍정|양 postal=우편 postcode=우편 potassium=칼륨 potato=감자
potatoes=감자 poultry=가금|닭 poverty=빈곤 powder=분말|가루 power=전력|출력|동력|힘|마력|파워
practice=연습|실습|관행|진료 precipitation=강수|강우 predicted=예측|예상 prediction=예측 pregnancy=임신 pregnant=임신
premium=보험료|할증|프리미엄 preparation=준비|조리 prescription=처방 president=대통령|회장|사장 pressure=압|기압
previous=이전|과거|지난|직전|앞|기존|전 price=가격|가|요금|값|금액|단가 primary=주|초등|일차|1차|기본
printing=인쇄|출력|프린트 prior=이전|과거|사전|앞|기존|전 priority=우선 prison=교도|수감|감옥
private=사립|개인|민간|사적|사설|비공개 prize=상|상금 probability=확률 problem=문제 process=공정|과정|처리|절차
processing=처리|가공 product=제품|상품|품목 production=생산|제작 profession=직업|직종 professional=전문|직업|프로
professor=교수 profit=이익|수익|이윤 program=프로그램|과정 progress=진행|진척|경과|진도 project=프로젝트|사업|과제
promised=약속|예정 promotion=승진|판촉|행사|프로모션|할인 proofing=발효 property=부동산|재산|건물|물건|주택
prophet=예언 protection=보호|방호 protein=단백 provider=제공|공급|사업자|기관|업체 province=도|주|지방|지역|성
public=공립|공공|대중|공적 publication=출판|발행|간행|게재 publisher=출판|발행|배급 pulse=맥박 pump=펌프|양수
pumpkin=호박 purchase=구매|구입|매입 purity=순도 purpose=목적|용도 quality=품질|질|등급 quantity=수량|양|개수
quarter=분기 question=질문|문항|문제 queue=대기|줄 quick=빠|신속 rabbit=토끼 race=인종|경주|경기|레이스
radiation=방사|복사|일사 radio=라디오|무선 radius=반지름|반경 railroad=철도 railway=철도 rain=비|강수|강우
rainfall=강수|강우|비 ranch=목장 random=무작위|임의|랜덤 range=범위|거리|사거리|구간 rank=순위|등수|계급|직급|순번
ranking=순위|등수|랭킹 rate=율|률|비|요금|속도|박|금리|평가|평점|수 rating=평점|평가|등급|점수|별점
ratio=비율|비|율|률 reaction=반응 reading=읽|독해|독서|측정|검침|판독 rear=뒤|후면|후방 reason=이유|사유|원인
receipt=영수|수령|접수 received=받|수신|수령|접수 recipe=조리법|레시피|배합 record=기록|이력 recovery=회복|회수
recruitment=채용|모집 recycling=재활용 reference=참고|기준|참조 referral=의뢰|추천|소개|회송 refund=환불|환급
refunded=환불|환급 region=지역|지방|권역 registered=등록 registration=등록 relationship=관계 relative=상대|친척
release=출시|발매|방출|개봉|석방 religion=종교 remaining=남은|잔여|잔 remote=원격|재택|먼 renewal=갱신|재계약|연장
rent=임대|월세|임차|집세 rental=임대|대여|렌트|임차 repair=수리|정비|보수 repairs=수리|정비|보수 repeat=반복|재
replacement=교체|대체 report=보고|신고|리포트 reported=보고|신고 reputation=평판|명성 request=요청|신청
requested=요청|신청 required=필요|필수|요구 research=연구|조사 reservation=예약 reservoir=저수|댐
residence=거주|주거|사는 resident=거주|주민|입주 residential=주거|주택|거주|가정 residents=거주|주민|입주
resolution=해결|해상도|결의|처리 resource=자원|자료 respiratory=호흡 response=응답|반응|회신 responsibility=책임|담당
rest=휴식|안정|나머지|쉬 restaurant=식당|음식점|레스토랑 result=결과|성적 retail=소매 retailer=소매|판매
retention=유지|보유|잔류 retirement=은퇴|퇴직 return=반품|반환|수익|회신|귀환 returned=반품|반환|돌아|반납
revenue=매출|수익|수입 review=리뷰|후기|검토|평가 reviews=리뷰|후기|평가 reward=보상|포상|적립 rib=갈비|늑골
rice=쌀|벼|밥 rider=승객|라이더|기수|탑승|이용 right=오른|우|권리 ripe=익|숙성|성숙 ripeness=익은|숙도|성숙|숙성
risk=위험|리스크 river=강|하천 road=도로|길 robot=로봇 rock=암석|바위|돌|락 role=역할|직무|역|직책 roof=지붕|옥상
room=방|객실|병실|호실|실 rooms=방|객실|실 root=뿌리|근 roots=뿌리 rose=장미 round=회|차|라운드|회전 route=노선|경로
rubber=고무 run=실행|달리|가동|운행|득점|주행 running=달리|가동|러닝|주행|운영 runtime=상영|실행|시간
rural=농촌|시골|읍면|지방 rust=녹 safety=안전 salad=샐러드 salary=급여|연봉|월급|임금|봉급 sale=판매|매각|매매|세일
sales=매출|판매 salinity=염 salmon=연어 salt=소금|염 sample=표본|시료|샘플 satisfaction=만족 saturation=포화
saturday=토요일 sausage=소시지 savings=저축|절감|절약|예금 scale=척도|규모|저울 schedule=일정|예정|계획|스케줄
scheduled=일정|예정|계획 scholarship=장학 school=학교|교육 schooling=교육|학력|학업 science=과학
score=점수|성적|득점|평점 sea=바다|해 seafood=해산물|수산 seal=밀봉|인장|물개 search=검색|탐색|수색
season=계절|시즌|철 seasonal=계절 seat=좌석|자리 seating=좌석|착석 seats=좌석|의석|자리 second=초|둘째|두
secondary=중등|이차|2차|부 seconds=초|시간 section=구역|부분|절|단면|구간|반|섹션 sector=부문|분야|업종|섹터|구역
security=보안|안전|증권|경비 sediment=침전|퇴적 seed=종자|씨|파종|시드 seedling=묘목|모종|묘
segment=세그먼트|구간|분류|집단|고객 seller=판매 semester=학기 senior=고령|노인|경로|선임|상급 sensitivity=민감|감도
sensor=센서|감지 sentence=형|문장|선고 separation=분리|이별|퇴사|간격 sequence=순서|서열|차례|순번
service=서비스|봉사|복무|근속|정비 session=세션|회기|접속|회차|상담 sessions=세션|회기|접속|회차|상담
severe=심각|중증|심한 severity=심각|중증|정도|심도 sewage=하수|오수 sex=성 shallow=얕|천 shape=모양|형태
share=비율|몫|점유|지분|비중|공유 shark=상어 sheep=양 shell=껍질|껍데기|조개|패각 shelter=보호소|쉼터|대피
ship=배|선박 shipment=배송|출하|선적|운송 shipped=배송|출하|발송 shipping=배송|운송|선적 shirt=셔츠 shoe=신발|구두
shoes=신발|구두 shop=가게|상점|매장 shopping=쇼핑|구매|장보기 shore=해안|물가|연안 short=짧|단기|부족|숏
shot=슛|발사|주사|샷 shoulder=어깨 shower=샤워|소나기 shrimp=새우 siblings=형제|자매 sick=아픈|병|질병
side=측면|옆|쪽|변 signal=신호 silk=비단|실크|명주 silver=은 similar=유사|비슷 single=단일|독신|미혼|싱글|하나
sister=자매|언니|누나|여동생 site=장소|사이트|현장|부지|부위|지점|위치 size=크기|규모|면적|인원|사이즈|수 skiing=스키
skill=기술|숙련|능력 skin=피부 sku=상품|품목 skull=두개골|머리뼈 sleep=수면|잠 slide=슬라이드|활주
slot=시간대|칸|자리|슬롯 small=작|소형|소 smart=스마트|똑똑 smoke=흡연|연기|담배 smoker=흡연|담배 smoking=흡연|담배
smoothness=매끄|평활 snack=간식|과자 snake=뱀 snow=눈|적설|강설 soccer=축구 social=사회|소셜 sodium=나트륨
software=소프트웨어 soil=흙|토양|토 solar=태양 sold=판매|팔린 solid=고체|고형 song=노래|곡 sound=소리|음향|음
soup=국|수프|탕 source=출처|경로|유입|원천|공급 south=남 soybean=콩|대두 space=공간|우주|간격 spacing=간격|거리
spare=예비|여분 specialist=전문 species=종 speech=연설|말|언어|음성 speed=속도|속력|풍속 spend=지출|소비|쓴|사용|금액
spending=지출|소비 spicy=매운|맵 sport=운동|스포츠|종목 sports=운동|스포츠 spouse=배우자|부부|남편|아내
spring=봄|샘|스프링 squad=팀|선수단|분대 stadium=경기장|구장 staff=직원|인력|교직원|스태프 stage=단계|병기|기|무대
stairs=계단 star=별|스타 start=시작|출발|개시|초 state=주|상태|국가|지역 station=역|측정소|정류|관측|방송국
status=상태|여부|현황|신분|지위 steam=증기|스팀 steel=강|철강|철 stem=줄기 step=단계|걸음|계단 steps=단계|걸음
sterile=무균|불임|멸균 stiffness=강성|뻣뻣|경직 stock=재고|주식|주가 stomach=위|배 stone=돌|석|결석
stop=정지|정류|정차|중단 stops=정지|정류|정차|중단 storage=저장|보관|창고 store=매장|점포|가게|상점 storey=층
storm=폭풍|태풍 story=층|이야기|기사 strategy=전략 straw=짚|빨대 strawberry=딸기 street=거리|도로|길|주소
strength=강도|힘|세기|근력 stress=스트레스|응력 structure=구조 student=학생 students=학생 study=연구|공부|학습
style=스타일|양식|유형|종류 subject=과목|대상|피험|피실험|실험|주제|참가 submission=제출 submitted=제출
subscription=구독|가입|정기 suburb=교외|근교 subway=지하철 success=성공 successful=성공 sugar=당|설탕 suicide=자살
sulfur=황 summer=여름 sun=해|태양 sunday=일요일 sunlight=햇빛|일조|일광 sunshine=일조|햇빛 supermarket=마트|슈퍼
supplement=보충|보조|영양 supplier=공급|납품|협력 supply=공급 support=지원|지지|부양|상담 surface=표면|면적|노면|지면
surgeon=외과|집도|의사 surgery=수술 survey=조사|설문|만족 survival=생존 survived=생존|살아 sweet=단|달콤
sweetness=당도|단맛 swimming=수영 switch=스위치|전환|개폐 symbol=기호|상징|종목 symptom=증상|증세 symptoms=증상|증세
system=시스템|체계|계통 tail=꼬리 talent=재능|인재 tank=탱크|수조|저장조|통 target=목표|대상|타겟 tariff=요금|관세
task=작업|과제|업무 taste=맛|미각 tax=세 taxes=세 taxi=택시 tea=차 teacher=교사|선생|교원 team=팀|구단 technical=기술
technology=기술 telephone=전화 television=텔레비전|티브이|방송 temp=온도|기온|체온|수온|임시
temperature=온도|기온|체온|수온 tenant=세입|임차|입주 tennis=테니스 tension=장력|긴장|인장
tenure=재직|근속|가입|이용|종신|기간|거주 term=기간|학기|만기|용어 terminal=터미널|단말|말단 terrain=지형
test=시험|검사|테스트 textile=섬유|직물 texture=질감|조직|식감|토성 theater=극장|공연장|영화관 theft=도난|절도
therapy=치료|요법 thermal=열 thickness=두께 thigh=허벅지|대퇴 throat=목|인후 throughput=처리량|생산량 thumb=엄지
thursday=목요일 ticket=표|티켓|승차|항공|승선 tide=조수|조석|물때 timber=목재 time=시간|시각|때|시점|시기|기록|회차
tip=팁|봉사료 tire=타이어 tissue=조직|휴지 title=제목|직함|호칭|직위|직책|명 tobacco=담배 today=오늘|당일
toilet=화장실|변기 tomato=토마토 ton=톤|무게|중량 tongue=혀 tool=도구|공구 tooth=치아|이빨 top=상위|최고|상단|위
tornado=토네이도|회오리 torque=토크|회전력|회전 total=총|합|전체|누적 tourism=관광 tourist=관광|여행 tower=탑|타워
town=도시|읍|마을|시|지역|동네 toxic=독성|유독 toy=장난감|완구 track=트랙|선로|추적|곡 tractor=트랙터
traffic=교통|통행 trailer=트레일러|예고 train=열차|기차|훈련|학습 trainer=트레이너|코치|훈련|조련
training=훈련|교육|학습|연수 tram=전차|트램 transaction=거래|결제 transfer=환승|이체|이송|전입|편입|이전|송금|전학
transit=환승|교통|운송|통과 transmission=변속|전송|전파|송전 transport=교통|운송|수송 travel=여행|이동|출장|통행
tray=트레이|쟁반|판 treatment=치료|처리|처치|실험 tree=나무|수목 trees=나무|수목 trial=시험|시행|임상|재판|실험
tribe=부족 trip=운행|여행|통행|이동 tropical=열대 trout=송어 truck=트럭|화물 tuesday=화요일 tuition=등록금|학비|수업료
tumor=종양 tunnel=터널 turbidity=탁도|혼탁 turbine=터빈 turkey=칠면조|터키|튀르키예 turtle=거북
type=종류|유형|타입|형태|구분|방식|형 umbrella=우산 uncle=삼촌 unemployed=실업 unemployment=실업
uniform=교복|유니폼|제복 union=노조|노동조합|조합 unique=고유|유일 unit=단위|호|부서|세대|단가
units=수량|개수|단위|세대|판매 university=대학 update=갱신|수정|업데이트 updated=갱신|수정|업데이트
upper=위|상부|상한|상단 urban=도시|도심 urgent=긴급|응급 urine=소변|요 url=주소|링크 usage=사용|이용
use=사용|용도|이용 used=사용|중고|이용 user=사용자|이용자|회원|유저 utility=공과|공공|유틸|효용 vacancy=공실|빈|공석
vacation=휴가|방학 vaccinated=백신|접종 vaccine=백신|예방접종|접종 vacuum=진공|청소 valley=계곡|골짜기
value=값|가치|금액|가액|수치 valve=밸브|판막 van=승합|밴 vapor=증기|수증기 variety=품종|종류 vegetable=채소|야채
vegetables=채소|야채 vegetation=식생|초목 vehicle=차 velocity=속도|유속 vendor=공급|판매|업체|거래처|납품
version=버전|판 vertical=수직|세로 vessel=선박|혈관|배|용기 veteran=참전|제대|베테랑|퇴역 vibration=진동
victim=피해|희생|환자 video=영상|동영상|비디오 viewer=시청 viewers=시청 views=조회 village=마을|동네
vineyard=포도밭|포도원 violence=폭력 virus=바이러스 viscosity=점도|점성 visibility=가시 vision=시력|시각
visit=방문|내원|진료|들른|들르 visitor=방문 visitors=방문 visits=방문|내원|횟수|들른 vitamin=비타민
voice=음성|목소리|통화 volcano=화산 volleyball=배구 voltage=전압 volume=부피|양|량|용적|음량|권|체적
volunteer=봉사|자원 vote=표|투표|득표 voted=투표|표 voter=유권자|투표 votes=표|투표|득표 wage=임금|급여|시급
wages=임금|급여 waist=허리 wait=대기|기다 waiting=대기|기다 walk=걷|도보|보행 wall=벽 war=전쟁 warehouse=창고|물류
warning=경고|주의|경보 warranty=보증 washing=세탁|세척 waste=폐기|쓰레기|낭비 wastewater=폐수|하수
water=물|수|급수|상수 wealth=재산|부|자산 weather=날씨|기상 web=웹 website=웹|사이트|홈페이지 wedding=결혼|예식
wednesday=수요일 week=주|요일 weekday=요일|평일 weekend=주말 weekly=주|매주 weight=무게|중량|체중|몸무게|가중
welding=용접 welfare=복지 west=서 whale=고래 wheat=밀|소맥 wheel=바퀴|휠 wheels=바퀴|휠 wholesale=도매
widow=과부|미망인|사별 width=너비|폭|넓이 wife=아내|부인|배우자 wildlife=야생 wind=바람|풍 window=창 wine=와인|포도주
winner=승자|우승|이긴|당선 winter=겨울 wireless=무선 wolf=늑대 woman=여 women=여 wood=나무|목재 wool=양모|울
word=단어|낱말|말 words=단어|낱말 work=근무|직장|업무|노동|작업|일|경력 worker=근로|노동|작업|직원
workforce=인력|노동|근로|직원 working=근무|취업|작업|일 workout=운동 workshop=작업장|워크숍|공방 world=세계
worm=벌레|기생충|지렁이 wound=상처|부상|창상 wrist=손목 yard=마당|야드 year=연|년|해 yearly=연|매년|해
years=년|연|해|기간|경력 yeast=효모|이스트 yield=수확|수율|생산|산출|수익 zinc=아연 zip=우편 zipcode=우편
zone=구역|지역|존|구간|시간대
"""

_MEANINGS: dict[str, tuple[str, ...]] = {
    word: tuple(said.split("|")) for word, _, said in (item.partition("=") for item in _TEXT.split())
}


def get_korean_words(word: str) -> tuple[str, ...] | None:
    """그 영어 낱말을 한국어로 옮길 때 쓰는 말들. 모르는 낱말이면 None."""
    word = word.lower()
    if word in _MEANINGS:
        return _MEANINGS[word]
    for end, add in (("s", ""), ("es", ""), ("ies", "y"), ("ing", ""), ("ing", "e"), ("ed", ""), ("ed", "e")):
        if word.endswith(end) and (stem := word[: -len(end)] + add) in _MEANINGS and len(stem) >= 4:
            return _MEANINGS[stem]
    return None


def find_left_out_words(words: list[str], meaning: str) -> tuple[list[str], int]:
    """(뜻에 나오지 않은 낱말, 뜻에서 찾은 낱말 수). 옮길 말을 모르는 낱말은 어느 쪽에도 넣지 않는다."""
    said = meaning.replace(" ", "")
    known = [(w, hints) for w in dict.fromkeys(w.lower() for w in words) if (hints := get_korean_words(w))]
    missing = [w for w, hints in known if not any(h in said for h in hints)]
    return missing, len(known) - len(missing)
