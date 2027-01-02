"""열 이름만 보고 누구나 뜻을 알 수 있는지 — 아니면 짐작한 뜻을 사람에게 확인받는다.

'애매한 이름'을 찾지 않고 '분명한 이름'을 찾는다. 이름의 모든 조각이 누구나 아는 낱말일 때만 분명하다고 본다.
그래야 아래 목록에 없는 말(veh · cap · int · occ)이 나왔을 때 조용히 지나가지 않고 묻게 된다.
낱말은 분야를 가리지 않고 표의 제목에 흔히 쓰는 말이다. 두 가지로 읽히는 줄임말은 넣지 않는다.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable

from tools.english_word_meanings import find_left_out_words, get_korean_words

_WORDS = frozenset(
    """
    a able absence academic accept access accident account accuracy acid action active activity actual address
    admission adult advance adverse after age agency agent agreement air airline airport alcohol all allergy
    allowance almond altitude aluminum amount an and anger angle animal ankle annual answer antenna anxiety
    apartment app apparel apple application appointment approval approve apron area armor army arrival arrive
    article artist ash asset assignment asthma at atmosphere attack attempt attendance attitude attraction auction
    audience aunt author autumn available average award baby back background bacon bacteria bad bag bake bakery
    balance ball ballot bandwidth bank bar barley barn barrel barrier base basement basket basketball bath bathroom
    battery beach beam bean bear beard bearing beauty bed bedroom beef beer beetle before begin behavior bell belt
    bench benefit berry best beverage bicycle bike bill bird birth birthday biscuit bitter black blanket blast blend
    blind blizzard block blood blue bmi board boat body boiler bolt bond bone bonus book booking boot border born
    bottle bottom bowl box boy brain brake branch brand brass bread breakfast brew brick bride bridge bright broken
    bronze browser bucket budget bug build builder building bulb bull burn burned bus business butter button buy
    buyer by cabbage cabin cable cactus cake calcium calendar calf call calorie camel camera camp campaign canal
    cancel cancellation cancer candidate candle candy canyon capacity capital car carbohydrate carbon card cardboard
    cardholder care career cargo carpet carrier carrot cart case cash casualty cat catalog category cattle cave
    ceiling celery cell cement center central ceramic cereal ceremony certificate chain chair change channel chapter
    charge charity cheap check cheese chef chemical cherry chest chicken child children chin chip chlorine chocolate
    choice cholesterol church churn churned cinema circle circuit citizen citrus city claim class classroom clay
    clean clear clerk click client cliff climate clinic clinical clock clone close closed cloth clothing cloud
    cloudy club clutch coach coal coarse coast coat cocoa coconut code coffee coin cold collar college collision
    colony color colour column combustion comfort comment commercial commission committee community commute compact
    company compare comparison complaint complete completion component compost compound compression compressor
    computer concert concrete condition conductivity conductor cone confidence congress connection consent
    construction consumer consumption contact container content contest continent contract contractor control
    convenience conversion cook cookie cooking cooling copper copy cord core corn corner corporate correct corridor
    corrosion cosmetic cost cotton cough council count counter country county coupon courier course court cousin
    cover cow cpu crab crane crash cream creative credit crew cricket crime crop cross crowd crowded cruise crush
    crystal cube cucumber cultivation cup currency current curve cushion custom customer cutter cutting cycle
    cylinder daily dairy dam damage dance danger dark data date day days dead deadline deal death debt decision deck
    deductible deep deer defect defective degree delay delivery demand density dental dentist department departure
    dependents deposit depth description desert design desk dessert destination detail detection detergent developer
    device diabetes diagnosis diagram diameter diamond died diesel diet difference difficulty digit digital
    dimension dinner direct direction dirt disability disaster discharge discount disease dish dispatch display
    disposal distance district diversity divorce dock doctor document dog dolphin domain domestic donation donor
    door dose dough down download downtime downtown draft drain drama drawer drawing dress drilling drink drive
    driver drop drought drug dry drying duck duct duration dust dye eagle early earning earth earthquake east
    economy editor education effect efficiency egg elbow elderly election electric electrical electricity electrode
    electronic elephant elevation elevator email embassy emergency emission employee employment empty end energy
    engagement engine engineer enrolled enrollment entertainment entry envelope environment enzyme epidemic episode
    equipment erosion error escalator essay estimate ethnicity evaporation evening event evidence exam excavation
    excellent exchange exercise exit expense experience expiration expiry export exposure expression extension
    exterior external extra eye fabric face facility factor factory fail failed failure family fan fare farm farmer
    farming fashion fast fat father fatigue fault feather feature federal fee feed feedback feet female fence ferry
    fertility fertilizer festival fever fiber fiction field file film filter final finance fine finger fire first
    fish fishing fitness fitting flag flat flavor fleet flexible flight flood flooded floor flooring flour flow
    flower fluid fly foam fog folder follower font food foot football for forecast foreign foreman forest fork form
    format formation formula fossil foundation fountain fox fracture fragrance frame fraud free freeze freezer
    freight frequency fresh friction friend frog from front frost frozen fruit fuel full function fund funding
    fungus furnace furniture fuse future gain galaxy gallery gallon game garage garden garlic gas gasoline gate gdp
    gear gender general genre geography gift girl glacier glass glove glucose glue goal goat gold golf good goods
    goose government gps grade graduate graduation grain grape grass gravel gravity green greenhouse grill grip
    grocery gross ground group growth guard guest guide guitar gum gym habit had hail hair hall hammer hand handicap
    handle handling happiness harbor hardness hardware harvest has hat have hazard head headache headline health
    hearing heart heat heater heating heavy hedge height helmet help herb herd heritage high hill hinge hire history
    hit hobby hockey holiday home homepage honey hood hook horizontal horse horsepower hose hospital host hot hotel
    hour hours house household housing hull human humidity hunger hunting hurricane husband hygiene ice idea
    identity illness image immigration immune impact implant import in incident inclination income increase index
    indicator individual indoor industry infant infection inflation information infrastructure ingredient initial
    injury ink inn input insect insertion inside inspection installation instance institute instruction instrument
    insulation insulin insurance insured intake intelligence intensity intensive interaction interest interior
    internal international internet intersection interview invention inventory investment invited invoice iron
    irrigation is island issue item jacket jail jam jar jaw jet jewelry job join joint journey judge juice jump
    jungle junior jury kernel kettle keyboard kick kidney kit kitchen knee knife knot label labor ladder lake lamb
    lamp land landing landscape lane language laptop large laser last lat late latency latex latitude launch laundry
    law lawn lawyer layer layout lead leader leaf leak leakage learning lease least leather leave left legal leisure
    lemon length lens lentil lesson letter lettuce level liability library license life lifetime lift light
    lightning like lime limit line linear link lip liquid list listing liter literacy live liver lng load loaf loan
    lobby lobster local location lock log login logistics lon long longitude loss lost lot loud lounge low loyalty
    lubricant luggage lumber lunch lung machine magazine magnesium magnetic magnitude mail main maintenance maize
    major make male mall mammal man manager mango manual manufacturer map marathon marble margin marine marital
    maritime mark market marketing marriage married mask mass master match material math mathematics mattress
    maximum meadow meal mean measure measurement meat mechanic mechanical median medical medicine medium meeting
    melon melting member membership memory men mental menu merchandise merchant message metal method metro middle
    migration mile mileage military milk mill miner mineral minimum mining minister mint minute minutes mirror
    missile mission mix mixer mixing mixture mobile mode model moisture mold molecule money monitor monkey monster
    month monthly months mood moon morning mortality mortgage mosquito moss most mother motion motor motorcycle
    mountain mouse mouth move movie mud multiple muscle museum mushroom music mustard nail name nation national
    nationality nature navy near neck needle neighborhood nerve nest net network neuron neutral new news newspaper
    nickel night nightlife nitrogen noise nominee none noodle normal north nose not note notebook novel nozzle
    nuclear number nurse nut nutrition oak oats object observation obstacle occupancy occupation ocean odor of offer
    office officer oil old olive on onion online open opera operating operation operator opinion opt option or
    orange orchard orchestra order organ organic organization orientation origin other outcome outdoor outlet output
    outside oven overall overtime own owner ownership oxide oxygen oyster pace package packaging packet paddle page
    paid pain paint pair palace palm panel pants paper paperless parcel parent parish park parking parliament part
    participant particle partner party pass passage passenger passport password past pasta paste pastry patch path
    patient patrol pattern pavement pay payment pea peach peak peanut pear pearl pedal pedestrian penalty pencil
    penguin pension people pepper per percent percentage performance perfume perimeter period permeability permit
    person personal pest pesticide pet pharmacy phase philosophy phone phosphorus photo photograph physical picture
    pie piece pig pigeon pillow pilot pine pink pipe pit pitch pizza place plan plane planet plant planting plaster
    plastic plate platform play player playlist pleasure plot plug plumbing pneumonia pocket poem poetry point
    poison pole police policy polish political pollution pond pool poor population pork porosity port portion
    portrait position positive post postcode pot potassium potato potential pottery poultry pound powder power
    practice precipitation prediction prefecture pregnancy pregnant premium prepaid preparation prescription
    presence present preservation president pressure previous price priest primary prince princess print printer
    printing prior priority prison private prize probability probe problem procedure process processing processor
    product production profession profit program progress project promised promotion proof proofing property prophet
    protection protein protest provider province psychology public publication publisher pulse pump pumpkin puppet
    purchase purity purple purpose puzzle quality quantity quarter question queue quick rabbit race racing rack
    racket radar radiation radio radius rail railway rain rainfall ranch random range rank ranking rate rating ratio
    raw reach reaction reading ready real rear reason rebound receipt received recency recipe record recovery
    recruitment rectangle recycling red reef reference referral reflection refrigerator refugee refund region
    registered registration related relationship relative relief religion remaining remote renewal renovation rent
    rental repair repeat replacement reply report reptile reputation request required research reservation reservoir
    residence resident residential resin resistance resolution resort resource respiratory response responsibility
    rest restaurant restoration result retail retailer retention retirement return returned revenue review reward
    rib ribbon rice ride rider rifle right ring ripe ripeness risk ritual river road robot rock rocket role roll
    roller roman roof room rooms root rope rose rotation rough round route row rubber rug ruler run running rural
    rust sack sacred safety salad salary sale sales salinity salmon salt same sample sand satisfaction saturation
    sauce sauna sausage saving savings scale scan scenario scent schedule scholar scholarship school science score
    scratch screen screw script sculpture sea seafood seal search season seasonal seat seating second secondary
    seconds section sector security sediment seed seedling segment selection seller selling semester senate senior
    sensor sentence sentiment separate separation sequence serial series service session settlement severity sewage
    sewing sex shade shadow shaft shallow shape share shark shear sheep sheet shelf shell shelter shield shift ship
    shipment shipping shirt shoe shooting shop shopping shore short shoulder shower shrimp shutter siblings sick
    side sign signal silent silica silk silo silver similar simulation since singer single sink site size skiing
    skill skin skirt sku skull slab slate sleep sleeve slice slide slope slot slow small smart smoker smoking smooth
    snack snake snow soap soccer social socket sodium sofa soft software soil solar sold solid solution solvent song
    sound soup source south soy soybean space spare spatial speaker special species spectrum speech speed spend
    spending sperm spice spider spin spindle spine spiral spirit spoon sport spot spouse spray spread spring squad
    square squash stable stadium staff stage stainless stair stamp standard star start state station statistics
    status stay steam steel steep stem step sterile stiffness stitch stock stomach stone stop storage store storey
    storm story stove strategy straw strawberry stream streaming street strength stress strike string strip stroke
    structure student studied study style subject submission subscription substrate suburb subway success successful
    sugar suicide suit suite sulfur sum summer sun sunlight sunshine supermarket supplement supplier supply support
    surface surgeon surgery surplus surrounding survey survival survived suspension sweat sweater sweet swim
    swimming switch syllable symbol symptom system table tablet tail tailor talent tank target tariff task taste tax
    taxi tea teacher team tear technical technology telephone telescope television temp temperature temple tenant
    tennis tensile tension tent tenure term terminal terrace terrain territory terror test text textile texture the
    theater theatre theft therapy thermal thermostat thickness thigh thing third thread throat throughput throw
    thumb thunder ticket tide tile timber time times tip tire tissue title to toast tobacco today toe together
    toilet tomato ton tone tongue tool tooth top tornado torque total touch tour tourist tower town toxic toy track
    tractor trade traffic trail trailer train trainer training tram transaction transfer transit transmission
    transport trash travel tray tread treatment tree trench trial triangle tribe trip tropical trousers trout truck
    trunk trust tube tuition tumor tuna tunnel turbidity turbine turkey turn turnover turtle twin type umbrella
    uncle unemployed unemployment uniform union unique unit universe university unloading up update upload upper
    urban urgent urine url usability usage use used user utility vacancy vacation vaccine vacuum valley value valve
    van vapor variety vat vector vegetable vegetation vehicle vein velocity vendor venture venue verdict version
    vertical vessel veteran vibration victim video view viewed village vinegar vineyard vintage violation violence
    violin virus viscosity visibility vision visit visitor visits vitality vitamin vocabulary vocational voice
    volcano volleyball voltage volume volunteer vote voyage wage waist wait waiter waiting walk wall wallet war
    warehouse warning warranty wash washing waste wastewater watch water watt wave wax way wealth weapon wear
    weather weaving web website wedding weed week weekend weekly weeks weight welding welfare west wet whale wheat
    wheel whisky white wholesale widow width wife wifi wilderness wildlife wind window wine wing winter wire
    wireless with without wolf woman women wood wool word work worker workforce working workout workshop world worm
    worth wound wrap wrist write wrong yard year yearly years yeast yellow yes yield yoga yogurt young zebra zero
    zinc zip zipcode zone
    """.split()
)
# 누구나 한 가지로 읽는 한글 낱말 — 이름이 이 낱말만으로 이어져 있으면('운행층수') AI 가 말을 바꿔 풀었어도 분명하다.
# 두 가지로 읽히는 말(소가 · 구력 · 배 · 정도)과 줄임말(평잔)은 넣지 않는다
_HANGUL_WORDS = frozenset(
    """
    가격 가구 가로 가맹점 가속도 가입 가족 간격 감소 강도 강사 강수 강수량 강우량 개봉 개수 객실 거래
    거래량 거리 거주지 건물 건축 검사 결과 결근 결석 결제 결혼 경기 경력 경사 경험 계약 계절 고객
    고객수 고도 고장 공급 공급가 공급량 공기 공사 공실 공정 공휴일 과목 관객 관객수 관광객 관리비 광고
    광고비 교사 교육 교체 교통 교통비 구급차 구매 구역 국가 국어 권장 규모 균열 근무 근무지 근속 금리
    급여 기간 기계 기관 기록 기사 기술 기업 기온 기준 기차 길이 난방 날씨 날짜 남녀 납기 납부 냉방
    넓이 노선 농도 농약 높이 누적 누적강수량 누전 단가 단계 담당 당일 대기 대상 대여 대출 대출금 도로
    도시 도착 독서 등급 등록 등록금 라운드 매입 매장 매출 매출액 면적 면접 모델 목적 목적지 몸무게 무게
    문의 물량 물류 물품 미세먼지 반납 반품 발전량 발행 방문 방문객 방문자 방문자수 방향 배달 배송 배송비
    버스 번호 범위 병원 보관 보증금 보험 보험료 복도 부가세 부상 부서 부품 분기 분류 불량 불량률 비거리
    비료 비용 비율 사건 사고 사망 사용 사용량 사원 산업 상담 상태 상품 색상 생산 생산량 생활 서비스
    석차 선수 설비 설치 성별 성장 성적 세금 세대 세대수 세로 센서 소득 소비 소비량 소음 속도 손님 손해
    수강 수강료 수량 수면 수분 수수료 수술 수온 수요 수익 수입 수출 수학 수확 수확량 순위 습도 승객
    승객수 승차 시각 시간 시간대 시공 시급 시설 시스템 시작 시험 식당 식사 신고 신용 신장 신청 신체
    실내 실외 실적 아파트 안전 압력 야간 약국 약품 업무 업종 업체 연간 연도 연령 연료 연면적 연봉 연비
    연수입 연습 영상 영어 예금 예약 예정 오류 오전 오차 오후 온도 외래환자 외부 요금 요일 용도 용량
    용적 우편 운동 운영 운전 운전자 운행 원가 원인 월급 월세 위치 유량 유속 유형 은행 음료 음식 응급
    응답 의사 이름 이수 이용 이용객 이용료 이용자 이용자수 이율 이익 이자 인구 인구수 인원 인원수 일교차
    일사량 일조량 일조시간 일평균 임금 임대 임대료 입원 입장 입학 자격 자녀 자녀수 자동차 자본 작업
    작업자 잔고 잔량 잔액 장비 장소 재고 재고량 재료 재방문 재직 재질 저녁 적설량 적재 적재량 전공 전기
    전년 전력 전력량 전압 전용 전용면적 전월 전일 전체 전화 점검 점수 점심 점포 접수 정거장 정류장 정비
    정산 정원 정지 정확도 제조 제조사 제품 조도 조회 조회수 종류 종업원 종점 좌석 좌석수 주간 주거 주문
    주문량 주문수 주차 주차장 주택 주행 주행거리 준공 중량 증가 지각 지급 지수 지역 지연 지점 지하
    지하철 직급 직업 직원 직원수 직종 진단 진동 진료 진료비 질병 차량 참가 참석 참여 채널 처리 청구
    체온 체중 총액 총점 최고 최근 최대 최소 최저 추가 출근 출력 출발 출산 출생 출석 출장 출하 출하량
    충전 취소 층수 치료 침대 커피 컬러 키 탑승 토양 통근 통행 통행량 통화 퇴근 퇴원 투숙 투자 투표
    판매 판매가 판매량 평가 평균 평일 평점 폐기 폐점 포인트 포장 폭 품목 품종 품질 풍량 풍속 풍향 하루
    하자 학교 학급 학기 학년 학생 학생수 학습 학원 학점 할인 할인율 합격 항공 해지 행사 현재 혈당 혈압
    협력사 호텔 화물 화재 환불 환율 환자 환자수 활동 회사 회원 회원수 횟수 효율 휴가 휴무 휴일 흡연
    흡연량
    """.split()
)
_JOINS = frozenset("총 수 율 률 량 여부 건수 금액 일자".split())  # 낱말 앞뒤에 붙는 말
# 붙는 말도 무엇을 잰 값인지 말한다 — 뜻에 이런 말이 하나도 없으면 다른 값이다(입고금액 = '입고된 수량')
_JOIN_SAYS = {
    **dict.fromkeys(("금액", "액"), "금액 돈 원 액 비용 요금 가격 값 대금 비".split()),
    **dict.fromkeys(("율", "률", "비율"), "율 률 비 퍼센트 % 비중 확률 정도".split()),
    **dict.fromkeys(("수", "건수", "개수", "횟수"), "수 개 건 횟 명 인원 번 회 몇 양".split()),
    **dict.fromkeys(("일", "일자"), "일 날 때 시점".split()),
    "시간": "시간 시각 분 초 동안 기간 때 걸린".split(),
    "명": "명 이름 인원 사람".split(),
}
# 이름 맨 뒤에 붙는 단위. 앞에 오면 다른 말이다(sec_deposit = 보증금, ft_employee = 정규직). 한 글자(c · m · t)와
# hr(시간 · 심박 · 인사)은 뒤에 와도 여러 뜻이라 넣지 않는다
_UNITS = frozenset(
    "kg mg km cm mm m2 m3 ha ml gb mb kb kw kwh mj krw usd eur won pct sec min hrs yr yrs lb lbs ft sq sqft mph kph "
    "bpm".split()
)
_HANGUL_UNITS = frozenset("원 천원 만원 억원 명 개 건 회 점 세 일 시간 분 초 개월 년 퍼센트".split())  # '금액_원'
# 한 글자 등 여러 뜻인 단위도, 바로 앞의 말이 무엇을 잰 값인지 다 말해 주면 단위로만 읽힌다(temperature_c · 풍속_ms)
_LATIN_UNITS = frozenset(
    "c f k m g t l h s d v w a ms hz db hr ppm ppb hpa kpa mpa psi bar lux lx rpm nm um cc dl mv ma".split()
)
_MEASURED = frozenset(
    "temperature humidity distance length height width depth thickness diameter radius altitude elevation weight mass "
    "volume speed velocity pressure voltage power energy area duration frequency noise torque".split()
)
_ANYWHERE = frozenset("id no num avg max min pct yn".split())
# 이어 주기만 하는 말 — 뜻에 나오지 않아도 된다
_GLUE = frozenset("a an and at by for from had has have in is of on or per the to was were with".split())
_PART = re.compile(r"[A-Z]?[a-z]+|[A-Z]+(?![a-z])|[가-힣]+|\d+[A-Za-z]+|\d+|[A-Za-z]+")
_HANGUL = re.compile(r"[가-힣]+")
# 뒤에 붙어 무엇의 값인지는 바꾸지 않는 말 — 뜻에 그대로 나오지 않아도 된다
_ENDINGS = re.compile(r"(?<=[가-힣]{2})(?:여부|번호|건수|횟수|개수|금액|일자|시간|비율|[수일액율률명])$")
# 한 낱말만으로는 무엇의 값인지 말하지 않거나 두 가지로 읽히는 이름(discharge = 퇴원 · 방전 · 방류량)
_VAGUE = frozenset(
    "status state result type class category flag code value score level grade group label target outcome rank stage "
    "mark index number count total rate ratio source line date time period amount quantity volume balance lead current "
    "charge term interest discharge stock plant temp lot second fine yield bond pool tip default position return "
    "exposure issue order response cell capital conversion operation application case party premium culture spring "
    "head drive change record match block channel load pitch stroke seal spot draft slot frame gear tone slide lane "
    "scan strike spread shaft app ton lat lon long mean mass net gas van fan ash log sku run lot gate "
    "start end begin finish entry exit enter leave open close opening use used event trial test treatment condition "
    "reaction reading sample base baseline body bottom degree cover season round race set goal support service care "
    "contact bill card channel course cycle delay difference direction effect failure feed field flow form history key "
    "light loss lost margin match model note notes operator origin output page part party pass performance place power "
    "practice process property recovery reason release role root scale sentence share shape shot story subject success "
    "surface system term track training transaction transport trip union unit vote walk watch work working zone "
    "activity advance attempt appointment attack before decision delta demand episode error extent method limit "
    "call check checks duration".split()
)
# 다른 낱말과 이어져도 두 가지로 읽히는 말
# (discharge_date = 퇴원일 · 방류일, plant_code = 공장 · 식물, cat_no = 분류 · 고양이)
_TWO_WAYS = frozenset("discharge charge plant cat".split())
# 소리가 같은 다른 말이 있는 한글 낱말(신장 = 키 · 콩팥, 대기 = 기다림 · 공기). 이름이 이 말뿐이면 뜻을 확인받고,
# 다른 말과 이어진 이름에서는 이 말이 뜻에 나왔다는 것만으로 분명하다고 보지 않는다
_SAME_SOUND = frozenset(
    "신장 부상 의사 수입 대기 전기 이자 기관 고도 사고 지각 수분 이수 공사 경사 기사 전력 시공 공정 인도 조도".split()
)
# 서로 갈음해도 같은 값을 말하는 낱말
_SAME_THING = tuple(
    frozenset(g.split())
    for g in (
        "시각 시간",
        "비용 요금 금액",
        "횟수 건수 개수",
        "나이 연령",
        "체중 몸무게",
        "무게 중량",
        "날짜 일자",
        "직원 사원",
    )
)
# 한 낱말만으로는 무엇의 값인지 말하지 않는 한글 이름 — 영어의 _VAGUE 와 같다
_VAGUE_HANGUL = frozenset(
    "상태 등급 유형 점수 결과 비율 기간 지수 번호 기준 단계 대상 종류 구분 분류 코드 값 평균 전체".split()
)


def find_one_letter_apart(names: Iterable[str]) -> dict[str, list[str]]:
    """{열: 그 열을 가르는 글자들} — costC · costS · costH 처럼 한 글자만 다르고 나머지가 같은 열.

    무엇을 가르는지가 그 글자에만 있는데, 글자만으로는 자동차인지 콘로 호수인지 알 수 없다. 축(x · y · z)과
    섭씨 · 화씨는 뺀다.
    """
    groups: dict[tuple[str, str], dict[str, str]] = {}
    for name in names:
        for m in _PART.finditer(name):
            rest = name[: m.start()], name[m.end() :]
            letter = m.group()
            if re.fullmatch("[A-Za-z]", letter) and _PART.search("".join(rest)):
                groups.setdefault(rest, {})[name] = letter
    out: dict[str, list[str]] = {}
    for group in groups.values():
        letters = {x.lower() for x in group.values()}
        if len(letters) > 1 and not any(letters <= plain for plain in (set("xyz"), set("cf"))):
            out.update({name: list(group.values()) for name in group})
    return out


def is_ambiguous_name(name: str) -> bool:
    """이름 하나가 여러 뜻으로 읽히는지(신장 · 상태 · status). 짐작이 그럴듯해도 사람에게 묻는다."""
    parts = [p.lower() for p in _PART.findall(name) if not p.isdigit()]
    alone = parts[0] if len(parts) == 1 else ""
    many = _SAME_SOUND | _VAGUE_HANGUL | _VAGUE
    return not {alone, alone.removesuffix("s")}.isdisjoint(many) or not _TWO_WAYS.isdisjoint(parts)


def _is_known_word(word: str) -> bool:
    """누구나 아는 낱말인지. 흔한 꼬리(s · ed · ing)를 뗀 모양도 본다."""
    word = word.lower()
    if word in _WORDS:
        return True
    stems = [word[: -len(end)] + add for end in ("s", "es", "ed", "ing")
             for add in (("",) if end == "s" else ("", "e")) if word.endswith(end)]  # fmt: skip
    return any(len(stem) >= 4 and stem in _WORDS for stem in stems)


def name_tells(name: str, meaning: str) -> bool:
    """이름이 그 뜻을 분명히 말해 주는지.

    영어는 모든 조각이 흔한 낱말이고, 그 낱말을 옮긴 말이 뜻에 나올 때(peak_name = '참가자 성명' 은 아니다).
    한글은 이름이 뜻에 거의 그대로 있거나, 흔한 낱말만으로 이어진 이름이면서 그 낱말이 모두 뜻에 나올 때 — 빠진 말이
    있으면(풍속 = '보험료') 이름과 짐작이 서로 다른 말을 하는 것일 수 있다.
    """
    bare = re.sub(r"\([^)]*\)", " ", name)  # '역거리(m)' 의 단위
    words = [w for w in re.split(r"[\W_]+", bare) if w]
    while len(words) > 1 and (words[-1].lower() in _UNITS | _HANGUL_UNITS or words[-1].isdigit()):
        words.pop()
    while len(words) > 1 and words[-1].lower() in _LATIN_UNITS and _is_measuring_word(words[-2]):
        words.pop()
    words = [w for w in words if w.lower() not in _ANYWHERE]
    parts = [p for w in words for p in _PART.findall(w)]
    english = [p for p in parts if not p.isdigit() and not _HANGUL.fullmatch(p)]
    hangul = [p for p in parts if _HANGUL.fullmatch(p)]
    if not english and not hangul:
        return False
    alone = english[0].lower() if len(english) == 1 and not hangul else ""
    if not all(map(_is_known_word, english)) or alone and not _VAGUE.isdisjoint({alone, alone.removesuffix("s")}):
        return False
    if not _TWO_WAYS.isdisjoint(p.lower() for p in english):
        return False
    if len(hangul) == 1 and not english and hangul[0] in _SAME_SOUND | _VAGUE_HANGUL:
        return False
    said = re.sub(r"\s+", "", meaning)
    missing, found = find_left_out_words(english, said)
    # 옮길 말을 모르는 낱말은 맞춰 볼 수 없다 — 흔한 낱말이라는 것만으로 짐작이 맞다고 보지 않는다(spine = '등 부분')
    blind = {w for p in english if (w := p.lower()) not in _GLUE and get_korean_words(w) is None}
    missing = [*missing, *sorted(blind)]
    # 짧은 이름은 낱말이 모두, 긴 이름은 반 넘게 뜻에 나와야 한다(옮기며 한두 낱말을 줄이는 일은 흔하다)
    if missing and (len(missing) + found <= 2 or found <= len(missing)):
        return False
    return all(_is_said_in(p, said) or _is_spelled_out(p, said) for p in hangul)


def is_shortened_from(name: str, full: str) -> bool:
    """줄임말의 첫 조각이 원래 말에서 글자를 차례로 뽑은 것인지(TL ← Traglast, LKR 은 Lager 가 아니다)."""
    plain = unicodedata.normalize("NFKD", full.lower().replace("ß", "ss"))
    letters = "".join(ch for ch in plain if ch.isalpha() and not unicodedata.combining(ch))
    wide = re.sub("([aou])\u0308", r"\1e", plain)  # ü 를 ue 로 풀어 줄이기도 한다
    wide = "".join(ch for ch in wide if ch.isalpha() and not unicodedata.combining(ch))
    first = next((w.lower() for w in re.split(r"[\W_\d]+", name) if w), "")

    def is_inside_text(text: str) -> bool:
        rest = iter(text)
        return bool(text) and text[0] == first[0] and all(ch in rest for ch in first)

    return bool(first) and (is_inside_text(letters) or is_inside_text(wide))


def _is_measuring_word(word: str) -> bool:
    """뒤에 단위가 올 만한 말인지 — 한글로 적은 이름이거나, 재는 것을 뜻하는 영어 낱말."""
    return bool(_HANGUL.fullmatch(word)) or word.lower() in _MEASURED


def _join_fits(join: str, meaning: str) -> bool:
    """붙는 말(금액 · 률 · 수)이 말하는 것과 뜻이 말하는 것이 같은 종류의 값인지."""
    return join not in _JOIN_SAYS or any(w in meaning for w in _JOIN_SAYS[join])


def _remove_word(meaning: str, word: str) -> str:
    return meaning.replace(word, "") if word else meaning


def _is_spelled_out(word: str, said: str) -> bool:
    """한글 이름이 누구나 아는 낱말만으로 남김없이 나뉘고, 그 낱말이 모두 뜻에 나오는지.

    하나라도 빠지면 이름과 짐작이 다른 값을 말하는 것일 수 있다(배송비용 = '배송에 걸린 날 수'). 붙는 말(수 · 총)은
    맞춰 보지 않고, 층수·승객수는 붙는 말을 뗀 층·승객으로도 본다. 같은 말(나이 · 연령)은 서로 갈음한다.
    """

    def is_said(part: str) -> bool:
        same = next((g for g in _SAME_THING if part in g), ())
        if any(w in said for w in (part, *same)):
            return True
        return (
            part[-1] in _JOINS
            and len(part) > 1
            and part[:-1] in said
            and _join_fits(part[-1], _remove_word(said, part[:-1]))
        )

    reach = {0: False}  # 여기까지 나뉘었다 → 뜻에 나온 낱말이 있나
    for i in range(len(word)):
        if i not in reach:
            continue
        for j in range(i + 1, min(len(word), i + 7) + 1):
            part = word[i:j]
            if part in _HANGUL_WORDS and is_said(part):
                reach[j] = True
            elif part in _JOINS and _join_fits(part, _remove_word(said, word[:i])):
                reach[j] = reach.get(j, False) or reach[i]
    return reach.get(len(word), False)


def _is_said_in(word: str, meaning: str) -> bool:
    """한글 이름이 뜻에 그대로 나오는지. 머리글자만 흩어져 있으면(평잔 → 평균 잔액) 줄임말을 풀어 본 짐작이다."""
    if word in meaning:
        return True
    ending = _ENDINGS.search(word)
    # 앞말에 든 글자(회원의 '원', 수술의 '수')를 붙는 말의 짝으로 보지 않게 앞말은 지우고 맞춰 본다
    if ending and not _join_fits(ending[0], _remove_word(meaning, word[: ending.start()])):
        return False
    word = _ENDINGS.sub("", word)
    if len(word) < 2:
        return word in meaning
    pairs = [i for i in range(len(word) - 1) if word[i : i + 2] in meaning]
    covered = {k for i in pairs for k in (i, i + 1)}
    # 겹치지 않은 글자가 뜻에 아예 없으면 다른 말이다(출고수량 = '입고 수량')
    return len(covered) > len(word) / 2 and all(word[k] in meaning for k in range(len(word)) if k not in covered)
