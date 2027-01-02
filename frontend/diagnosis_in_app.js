// 1단계 화면(diagnosis_screen.js)을 앱에 잇는다.
// app.py 의 화면 코드 안에 들어가 전역 변수(jobId·cur·gateData 등)를 함께 쓴다.
//   ① 지금 보일 화면 값을 고르고, 사람의 행동을 서버로 보낸다(diag*)
//   ② 10초 뒤: 두 가지만 적어 달라는 팝업. 적는 동안에도 분석은 계속된다(notes*)
//   ③ 2단계 위에 1단계 요약과 '학습에서 뺄 열'을 보인다(diagNotice)

// ── ① 1단계 화면 ──────────────────────────────────────────────
// last: 마지막으로 보인 화면 값. sent: 방금 보낸 행동.
// stale: 보낼 때 남아 있던 진행 화면(새 소식이 올 때까지 쓰지 않는다)
let walk=null;
function diagReset(){
  walk={last:null, sent:null, stale:'', leave:{}, asking:false, hint:'', hintUntil:0};
  DiagnosisScreen.clear();
}
diagReset();
function diagSay(text){
  walk.hint=text;
  walk.hintUntil=Date.now()+12000;
}
function putOnce(el, html){   // 달라졌을 때만 바꾼다
  if(!el || el._last===html) return;
  el._last=html;
  el.innerHTML=html;
}

// 지금 답을 기다리는 진단. 방금 보낸 답의 결과가 아직 안 왔으면(회차가 그대로면) null.
function waitingDiagnosis(){
  const d=gateData.diagnosis;
  return (gateData.gate==='G1' && d && (d.round||0)>_diagSentRound) ? d : null;
}
function atDiagnosis(){ return !!(jobId && !isFailed() && waitingDiagnosis()); }
// 화면에 그릴 진단 — 기다리는 것, 또는 뒤 단계에서 1단계로 되돌아왔을 때의 마지막 결과.
function shownDiagnosis(){
  if(!jobId) return null;
  return waitingDiagnosis() || (_suppressG1Advance ? stageOneReport() : null);
}
// 주제까지 정해져 1단계를 지났다 — 방금 보낸 것의 결과일 때만(회차로 안다)
function diagPassed(){
  const d=gateData.diagnosis;
  return !!(cur===0 && jobId && !_suppressG1Advance && d && d.passed!=null
    && (d.round||0)>_diagSentRound && gateData.gate!=='G1');
}
function leaveDiagnosis(){
  lastSubmittedGate=null;
  _sawAnalyzingAfterSubmit=false;
  cur=1;
  maxReached=Math.max(maxReached,1);
  frontier=Math.max(frontier,1);
  follow=true;
  g2SubStage=(gateData.diagnosis||{}).topic?'direction':'topic';
}
function diagForward(){
  _suppressG1Advance=false;
  cur=1;
  follow=true;
  render();
  if(!polling) startPolling();
}
function diagBack(){
  _suppressG1Advance=true;
  cur=0;
  follow=false;
  paused=false;
  render();
}

function firstOpenStep(view){ return view.steps.findIndex(function(s){ return s.status!=='done'; }); }
// 보낸 행동을 서버가 적용하는 동안 — 다시 볼 단계부터 비워 둔다
function applyingView(view, action){
  const back={redo:action.step, fix:'meaning'}[action.do];
  const from=back?view.steps.findIndex(function(s){ return s.id===back; }):firstOpenStep(view);
  const steps=view.steps.map(function(s,i){
    return from<0||i<from ? s : Object.assign({}, s, {status:i===from?'now':'todo'});
  });
  // 앞 단계로 돌아가면 최종 확인을 기다리는 때가 아니다
  const review=back?Object.assign({}, view.review, {waiting:false}):view.review;
  return Object.assign({}, view, {
    steps:steps, review:review, asks:[], stopped:'', no_answer:false, notice:'', finished:false,
    busy:{say:'보내신 것을 적용하고 있어요.', sec:0},
  });
}
function failedView(view){
  const at=firstOpenStep(view);
  const steps=view.steps.map(function(s,i){ return i===at ? Object.assign({}, s, {status:'stop'}) : s; });
  return Object.assign({}, view, {
    steps:steps, review:Object.assign({}, view.review, {waiting:false}), asks:[], busy:null, stopped:diagFailure(),
    no_answer:true, may_go_without:false,
  });
}
function diagFailure(){
  const why=String(status.error||gateData.pipeline_error||'').slice(0,300)||'알 수 없음';
  return '분석을 마치지 못했습니다. 지금까지 한 것은 그대로 있어, 멈춘 자리부터 이어서 할 수 있습니다. 이유: '+why;
}
function diagView(){
  const d=shownDiagnosis(), live=((gateData||{}).stage_partial||{}).diagnosis_view;
  if(d){
    walk.sent=null;
    if(d.view) walk.last=d.view;
    return d.view||null;
  }
  if(live && live!==walk.last && viewKey(live)!==walk.stale){
    walk.last=live;
    walk.sent=null;
  }
  if(!walk.last) return null;
  if(isFailed()) return failedView(walk.last);
  return walk.sent ? applyingView(walk.last, walk.sent) : walk.last;
}
// 분석하는 동안에는 답을 고칠 수 없다
function diagMay(){ return !busy && !!(shownDiagnosis() || isFailed()); }
async function diagSend(action){
  // AI 가 아니라 프로그램이 멈춘 것이다 — 그 자리부터 잇는다
  if(isFailed() && action.do==='again') action={do:'continue', at:action.at};
  const stale=viewKey(((gateData||{}).stage_partial||{}).diagnosis_view);
  if(!await doResume(action)) throw new Error(errMsg.replace(/HTTP \d+ /,''));
  walk.stale=stale;
  walk.sent=action;
  render();
}
// 확인은 진단하는 쪽과 따로 저장돼 아무 때나 바뀐다. 새 화면 값인지 견줄 때는 뺀다
function viewKey(view){ return JSON.stringify(Object.assign({}, view, {review:null})); }
function postJson(path, body){
  return api(path, {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(body)});
}
async function diagMark(check){   // 단계 하나의 확인. 분석하는 동안에도 보낸다
  let review;
  try{ review=await postJson('/pipeline/checks/'+jobId, check); }
  catch(e){ throw new Error(String(e.message).replace(/^HTTP \d+ /,'')); }
  if(walk.last) walk.last.review=review;
  return review;
}
// 못 보낸 까닭은 doResume 이 화면에 적는다
function diagContinue(){ diagSend({do:'continue', at:Date.now()}).catch(function(){}); }
// 아래쪽 큰 단추 — 질문의 답은 화면 안에서 보내므로, 그 밖에 할 일이 있을 때만 눌린다
function diagPrimary(){
  if(isFailed()) return {label:'이어서 하기 ▸', run:diagContinue};
  const d=shownDiagnosis(), view=(d||{}).view;
  if(!d) return {label:'진단 중', run:null};
  if(!waitingDiagnosis()) return {label:'진행 ▸', run:diagForward};
  if(!view) return {label:'다시 진단 ▸', run:diagContinue};   // 화면이 바뀌기 전에 시작한 작업
  if(view.stopped && !view.no_answer) return {label:'📁 다른 파일 올리기', run:resetAll};
  return {label:view.stopped?'위에서 다시 시도해 주세요':'위 질문에 답해 주세요', run:null};
}
function diagAsk(on){
  walk.asking=on;
  updateDiagnosis();
}
async function diagQuit(){   // 서버가 하던 일까지 멈춘다
  const job=jobId;
  walk.asking=false;
  try{ await api('/pipeline/cancel/'+job,{method:'POST'}); }
  catch(e){
    diagSay('그만두지 못했어요. 잠시 뒤 다시 눌러 주세요.');
    updateDiagnosis();
    return;
  }
  if(job!==jobId) return;
  resetAll();
  errMsg='분석을 그만두었습니다. 다른 파일을 올리거나 같은 파일로 다시 시작할 수 있어요.';
  render();
}
function diagFootText(view){
  const d=shownDiagnosis();
  if(paused) return '잠깐 멈췄어요. 분석은 뒤에서 계속되고 있어요.';
  if(Date.now()<walk.hintUntil && walk.hint) return walk.hint;
  if(isFailed()) return view&&firstOpenStep(view)>=0 ? '멈춘 자리부터 이어서 할 수 있어요.' : diagFailure();
  if(d && !d.view) return '예전 화면으로 진단한 작업이라 지나온 단계를 보여 드릴 수 없습니다.';
  if(d && !waitingDiagnosis()) return '지나온 1단계입니다. 답을 고치면 그 단계부터 다시 보고, 2단계부터 새로 합니다.';
  if(d) return '답을 기다리고 있어요. 창을 닫았다가 나중에 다시 와도 이어집니다.';
  return view ? '분석은 계속되고 있어요.' : '파일을 받았어요. 표를 열고 있어요.';
}
function diagFoot(view){
  const d=shownDiagnosis(), past=d&&!waitingDiagnosis();
  const quit=walk.asking
    ?'정말 그만둘까요? <button onclick="diagQuit()">네, 그만두기</button> '
      +'<button onclick="diagAsk(false)">계속하기</button>'
    :'<button onclick="diagAsk(true)">그만두기</button>';
  return '<div class="now-doing" role="status"><i class="'+(d||isFailed()||paused?'still':'')+'"></i>'
    +'<span>'+esc(diagFootText(view))+'</span><div>'+(past?'':(isFailed()?'':notesButton())+quit)+'</div></div>';
}
function updateDiagnosis(){
  const el=document.getElementById('stage1');
  document.querySelector('.shell').classList.toggle('wide', !!el);   // 세 칸이 나란히 들어가게 1단계에서만 넓힌다
  if(!el){
    FinalCheck.hide();
    return;
  }
  DiagnosisScreen.open(el, {send:diagSend, mark:diagMark, may:diagMay, covered:function(){ return notes.open; }});
  const view=diagView();
  if(view) DiagnosisScreen.show(view);
  putOnce(document.getElementById('stage1Foot'), diagFoot(view));
}

// ── ② 두 가지만 적어 주세요 ───────────────────────────────────
// 적던 글은 이 브라우저에만 둔다(주소에는 싣지 않는다). 새로 고침해도 남는다.
const NOTES_AFTER_MS=10000, NOTES_KEY='ada_notes_v1';
// 고르지 않아도 된다 — 가정을 적고 진행한다
const NOTES_PICK=[
  ['when','언제 예측하나요?',[
    ['before','결과가 생기기 전에 미리'],['at_record','기록이 들어오는 그때 바로'],['explain','예측보다 원인 설명'],
  ]],
  ['horizon','얼마나 앞을 예측하나요?',[
    ['now','지금 상태'],['days','며칠 안'],['months','몇 달 안'],['year','1년 넘게'],
  ]],
  ['success','어떤 결과면 성공인가요?',[
    ['catch','놓치지 않기'],['precise','헛짚지 않기'],['balanced','고르게 맞히기'],['explain','영향 요인 알기'],
  ]],
];
const NOTES_ASK=[
  ['about','어떤 데이터인가요?','예) 우리 회사 통신사 고객 자료예요. 한 줄이 고객 한 명이에요.'],
  ['goal','이 데이터로 무엇을 알고 싶나요?','예) 어떤 고객이 해지할지 미리 알고 싶어요.'],
];
let notes=null;
function notesReset(job){
  notesClose();
  notes={
    job:job||null, due:Date.now()+NOTES_AFTER_MS, about:'', goal:'', pick:{}, none:{}, asked:false, open:false,
    busy:false, sent:0, told:0,
  };
}
notesReset(null);
function notesSave(){ try{ window.parent.localStorage.setItem(NOTES_KEY, JSON.stringify(notes)); }catch(e){} }
function notesRestore(){
  try{
    const s=JSON.parse(window.parent.localStorage.getItem(NOTES_KEY)||'null');
    if(s && s.job===jobId){
      notes=Object.assign(notes,s,{open:false,busy:false});
      if(s.open) notes.asked=false;
    } else notes.job=jobId;
  }catch(e){ notes.job=jobId; }
}
function notesButton(){
  if(notes.open || notes.job!==jobId || !notes.asked) return '';
  return '<button onclick="notesShow()">'
    +(notes.about||notes.goal?'✏️ 적은 것 고치기':'✏️ 이 데이터에 대해 알려 주기')+'</button>';
}
function notesReady(){ return NOTES_ASK.every(function(q){ return notes.none[q[0]] || notes[q[0]].trim(); }); }
function notesPage(){
  const title='분석하는 동안 몇 가지만 알려 주세요';
  const asks=NOTES_ASK.map(function(q){
    return '<div class="q"><div class="hd"><label for="note-'+q[0]+'">'+q[1]+'</label>'
      +'<button class="none" data-q="'+q[0]+'">없음</button></div>'
      +'<textarea id="note-'+q[0]+'" maxlength="500" placeholder="'+attrEsc(q[2])+'"></textarea></div>';
  }).join('');
  const picks=NOTES_PICK.map(function(q){
    const options=q[2].map(function(o){
      return '<button class="none" data-pick="'+q[0]+'" data-v="'+o[0]+'">'+esc(o[1])+'</button>';
    }).join(' ');
    return '<div class="q"><div class="hd"><label>'+q[1]
      +' <small style="font-weight:400">(골라도, 건너뛰어도 돼요)</small></label></div>'
      +'<div role="group">'+options+'</div></div>';
  }).join('');
  return '<div class="win" role="dialog" aria-modal="true" aria-label="'+title+'" tabindex="-1"><h2>'+title+'</h2>'
    +'<p class="lead">한 줄만 적어도 훨씬 정확해져요. 편하게 적어 주세요.</p>'
    +'<div class="bad" id="notesErr" role="alert"></div>'+asks+picks
    +'<div class="feet"><button class="later" onclick="notesLater()">나중에 적기</button>'
    +'<button class="go" id="notesGo" onclick="notesSend()">확인</button></div>'
    +'<div class="now-doing"><i></i><span id="notesLive"></span></div></div>';
}
function notesPress(button, on){
  button.classList.toggle('on',on);
  button.setAttribute('aria-pressed',on);
}
// 적은 것과 고른 것을 단추와 칸에 나타낸다
function notesDraw(el){
  NOTES_ASK.forEach(function(q){
    const off=!!notes.none[q[0]];
    document.getElementById('note-'+q[0]).disabled=off;
    notesPress(el.querySelector('[data-q="'+q[0]+'"]'), off);
  });
  el.querySelectorAll('[data-pick]').forEach(function(b){
    notesPress(b, notes.pick[b.dataset.pick]===b.dataset.v);
  });
  document.getElementById('notesGo').disabled=notes.busy||!notesReady();
}
function notesListen(el){
  const keep=function(){
    notesDraw(el);
    notesSave();
  };
  el.querySelectorAll('[data-pick]').forEach(function(b){
    b.onclick=function(){
      const k=b.dataset.pick;
      notes.pick[k]=notes.pick[k]===b.dataset.v?'':b.dataset.v;
      keep();
    };
  });
  NOTES_ASK.forEach(function(q){
    const t=document.getElementById('note-'+q[0]);
    t.value=notes[q[0]];
    t.oninput=function(){
      notes[q[0]]=t.value;
      keep();
    };
    el.querySelector('[data-q="'+q[0]+'"]').onclick=function(){
      notes.none[q[0]]=!notes.none[q[0]];
      keep();
      if(!notes.none[q[0]]) t.focus();
    };
  });
}
function notesShow(){
  notes.asked=true;
  notes.open=true;
  notesSave();
  let el=document.getElementById('notesPop');
  if(!el){
    el=document.createElement('div');
    el.id='notesPop';
    el.className='notes-pop';
    document.body.appendChild(el);
  }
  el.innerHTML=notesPage();
  el.classList.add('on');
  notesListen(el);
  notesDraw(el);
  notesTick();
  const first=el.querySelector('textarea:not([disabled])');
  if(first) first.focus();
  render();
}
function notesClose(){
  const el=document.getElementById('notesPop');
  if(!el || !el.classList.contains('on')) return;
  el.classList.remove('on');
  el.innerHTML='';
}
function notesLater(){
  notes.open=false;
  notesSave();
  notesClose();
  render();
  const back=document.querySelector('#stage1Foot button');
  if(back) back.focus({preventScroll:true});   // 초점을 팝업을 다시 여는 단추로 돌려준다
}
async function notesSend(){
  if(notes.busy||!notesReady()) return;
  const pick=notes.pick, job=jobId, go=document.getElementById('notesGo'), err=document.getElementById('notesErr');
  const body={
    about:notes.none.about?'':notes.about.trim(), goal:notes.none.goal?'':notes.goal.trim(),
    when:pick.when||'', horizon:pick.horizon||'', success:pick.success||'',
  };
  notes.busy=true;
  go.disabled=true;
  go.textContent='보내는 중…';
  err.textContent='';
  try{
    const r=await postJson('/pipeline/context/'+job, body);
    if(job!==jobId) return;
    const has=!!(body.about||body.goal||body.when||body.horizon||body.success);
    notes.sent=has?r.version:0;
    notes.busy=false;
    diagSay(has?'고마워요! 알려 주신 내용에 맞춰 살펴볼게요.'
      :'네, 자료만 보고 살펴볼게요. 앞에서 알려 주신 것이 있으면 그대로 참고해요.');
    notesLater();
  }catch(e){
    if(job!==jobId) return;
    notes.busy=false;
    go.textContent='확인';
    go.disabled=false;
    err.textContent='적어 주신 글을 보내지 못했어요. 글은 그대로 있으니 다시 눌러 주세요.';
  }
}
// 팝업을 띄우거나 닫고, 늦게 적은 글을 전한다. 0.5초마다 본다
function notesTick(){
  if(!jobId){
    if(notes.job) notesReset(null);
    return;
  }
  if(notes.job!==jobId) return;
  const d=waitingDiagnosis(), over=isFailed()||cur!==0||_suppressG1Advance;
  if(notes.open){
    if(over){
      notesLater();
      return;
    }
    const line=document.getElementById('notesLive'), doing=((walk.last||{}).busy||{}).say;
    const text=d?'답을 기다리고 있어요. 적어 주시면 바로 반영할게요.':'분석은 계속되고 있어요'+(doing?' · '+doing:'');
    if(line&&line.textContent!==text) line.textContent=text;
  } else {
    // 질문에 답하거나 최종 확인을 하는 중에는 가리지 않는다
    const free=!d && !over && !paused && !busy && !document.querySelector('dialog[open]');
    if(!notes.asked && free && Date.now()>=notes.due) notesShow();
  }
  // 답을 기다리는 동안 보낸 글 — 그 글로 달라질 단계부터 다시 보게 한다. 한 번만 보낸다
  const late=notes.sent>(((d||{}).notes||{}).version||0) && notes.told!==notes.sent;
  if(d && d.view && !notes.open && !busy && !isFailed() && late){
    notes.told=notes.sent;
    notesSave();
    diagContinue();
  }
}
// 팝업이 열려 있으면 Esc 로 닫고, Tab 이 팝업 밖으로 나가지 않게 한다
document.addEventListener('keydown', function(e){
  const el=document.querySelector('.notes-pop.on');
  if(!el) return;
  if(e.key==='Escape'){
    e.preventDefault();
    notesLater();
    return;
  }
  if(e.key!=='Tab') return;
  const f=Array.from(el.querySelectorAll('button:not([disabled]),textarea:not([disabled])'));
  const first=f[0], end=f[f.length-1], now=document.activeElement;
  if(!first) return;
  if(!el.contains(now) || (e.shiftKey && (now===first || now.classList.contains('win')))){
    e.preventDefault();
    (e.shiftKey?end:first).focus();
  } else if(!e.shiftKey && now===end){
    e.preventDefault();
    first.focus();
  }
});
setInterval(function(){
  try{ notesTick(); }catch(e){ console.error('stage 1 notes', e); }
}, 500);

// ── ③ 2단계 위의 1단계 요약 ───────────────────────────────────
function stageOneReport(){ return gateData.diagnosis||(gateCache.G1||{}).diagnosis||null; }
const WRITTEN_WHEN={
  after:'결과가 나온 뒤에 적히는 값', before:'결과보다 먼저 적히는 값', unknown:'언제 적히는지 확인하지 못함',
};
// 결과를 이미 알려 주는 것으로 보이는 열과, 지금 '뺀다'로 표시했는지. 앞서 정한 것이 있으면 그것을 따른다
function telltaleColumns(){
  const plan=(stageOneReport()||{}).plan||{}, look=plan.look_into||{}, when=plan.look_when||{};
  return Object.keys(look).map(function(c){
    const before=plan.leave_out ? plan.leave_out.indexOf(c)>=0 : when[c]==='after';
    return {
      name:c, why:look[c], when:WRITTEN_WHEN[when[c]]||WRITTEN_WHEN.unknown,
      out:c in walk.leave ? walk.leave[c] : before,
    };
  });
}
function diagLeave(i, on){
  walk.leave[telltaleColumns()[i].name]=on;
  render();
}
function leaveList(columns){
  if(!columns.length) return '';
  return '<fieldset><legend>결과를 이미 알려 주는 것으로 보이는 열입니다. 체크한 열은 학습에서 뺍니다.</legend>'
    +columns.map(function(c,i){
      return '<label><input type="checkbox"'+(c.out?' checked':'')+' onchange="diagLeave('+i+',this.checked)">'
        +'<span><b>'+esc(c.name)+'</b> '+esc(c.why)+' ('+c.when+')</span></label>';
    }).join('')+'</fieldset>';
}
function diagNotice(){
  const d=stageOneReport();
  if(cur!==1 || !d || d.passed==null) return '';
  const title=(d.topic||{}).title, target=(d.target||{}).name;
  const care=(d.findings||[]).filter(function(f){ return f.level==='strong'; });
  const careText=care.slice(0,2).map(function(f){ return esc(f.text); }).join(' ');
  return '<div class="dgauto"><span>'+(title?'분석 주제 <b>'+esc(title)+'</b><br>':'')
    +'1단계 데이터 진단 <b>'+esc((d.verdict||{}).label||'통과')+'</b>'
    +(target?' · 예측할 값 <b>'+esc(target)+'</b>':'')
    +(care.length?'<br>조심해서 볼 점: '+careText+(care.length>2?' 외 '+(care.length-2)+'개':''):'')
    +'</span><button onclick="diagBack()">보기 · 바꾸기</button>'+leaveList(telltaleColumns())+'</div>';
}
