// 1단계 데이터 진단 화면. app.py 의 화면 코드 안에 그대로 들어가 전역 변수(jobId·cur·gateData 등)를 함께 쓴다.
//   ① 분석하는 동안: 그래프·표 하나와 멘트로 된 '장면'을 차례로 보인다(live*)
//   ② 10초 뒤: 두 가지만 적어 달라는 팝업. 적는 동안에도 분석은 계속된다(notes*)
//   ③ 끝나면: 결과와 모든 열의 설명, 그리고 분석 주제를 고르는 팝업(topic*)
// 숫자와 멘트는 모두 서버가 계산해 보낸 것이다. 여기서는 그리기만 한다.

// ── ① 장면 ────────────────────────────────────────────────────
const RAIL=['파일 열기','크기와 구성','상태 훑기','열의 뜻 파악','맞힐 값','판정'];   // live_scenes.RAIL 과 같은 순서
const SCENE_MS=6500, HURRY_MS=4000;   // 장면 하나를 읽을 시간. 밀린 장면이 많으면 조금 빨리 넘긴다
const FACE='<div class="face" aria-hidden="true"><svg width="25" height="25" viewBox="0 0 26 26" fill="none" stroke="#9fe6c4" stroke-width="2.4" stroke-linecap="round"><circle cx="11" cy="11" r="7"/><path d="M16.5 16.5 22 22"/></svg></div>';
const STATE_CHIP={sure:['c1','✓ 확인됨'],guess:['c2','△ 추정'],unknown:['c3','? 모름']};
const KIND_KO={number:'숫자',category:'글자',text:'긴 글',date:'날짜',empty:'빈 열'};
let live=null;
function liveReset(){ live={job:jobId, list:[], seen:{}, now:null, since:0, past:null, cards:{}, hint:'', hintUntil:0, restored:false, mark:'', heard:Date.now(), asking:false}; }
liveReset();
function liveSay(text){ live.hint=text; live.hintUntil=Date.now()+12000; }
function livePast(id){ live.past=id; updateLive(); const b=document.querySelector('#live .bub'); if(b) b.scrollIntoView({block:'nearest'}); }
function liveBack(){ live.past=null; updateLive(); }

function commas(n){ return Number(n||0).toLocaleString(); }
function wide(share){ return (Math.max(0,Math.min(1,share||0))*78).toFixed(1)+'%'; }
const SURE_BY={person:'✓ 알려 주신 뜻',notes:'✓ 알려 주신 뜻',name:'✓ 이름으로 파악'};   // 무엇을 보고 확인했는지까지 적는다
function chipHtml(state, basis, bulk){ if(bulk&&state==='sure') return '<span class="chip c2">△ 한꺼번에 넘긴 뜻</span>'; const k=STATE_CHIP[state]||STATE_CHIP.unknown; return '<span class="chip '+k[0]+'">'+(state==='sure'&&SURE_BY[basis]||k[1])+'</span>'; }
function tilesHtml(tiles){ return (tiles||[]).length?'<div class="tiles">'+tiles.map(function(t){ return '<div class="tile"><b>'+esc(t.value)+'</b><span>'+esc(t.label)+'</span></div>'; }).join('')+'</div>':''; }
function barsHtml(bars){
  return (bars||[]).map(function(b){ return '<div class="row'+(b.hot?' hot':'')+'" title="'+attrEsc(b.name+': '+b.text)+'"><span>'+esc(b.name)+'</span><div class="tr"><i style="width:'+wide(b.share)+'"></i>'+esc(b.text)+'</div></div>'; }).join('');
}
function histHtml(d){
  const n=d.counts||[], most=Math.max.apply(null,n.concat([1])), hot=d.hot||[]; if(!n.length) return '';
  const far=hot.reduce(function(a,i){ return a+n[i]; },0), top=n.indexOf(most), label=hot.length?hot[hot.length-1]:-1;
  const ends=d.ends||[], say='값이 '+(ends[0]||'')+'부터 '+(ends[ends.length-1]||'')+'까지 퍼진 모양. 가장 높은 칸에 '+commas(most)+'개'+(far?', 멀리 떨어진 값 '+commas(far)+'개':'');
  return '<div class="hist" role="img" aria-label="'+attrEsc(say)+'">'+n.map(function(v,i){
    const e=d.edges, tip=(e&&e[i+1]!=null?e[i]+' ~ '+e[i+1]+': ':'')+commas(v)+'개';
    return '<div class="'+(hot.indexOf(i)>=0?'hot':'')+'" style="height:'+(v?Math.max(v/most*88,2.5):0).toFixed(1)+'%" title="'+attrEsc(tip)+'">'
      +(i===label&&far?'<span>'+commas(far)+'개</span>':i===top&&Math.abs(top-label)>3||i===top&&label<0?'<span>'+commas(v)+'개</span>':'')+'</div>';
  }).join('')+'</div><div class="ax">'+(d.ends||[]).map(function(x){ return '<span>'+esc(x)+'</span>'; }).join('')+'</div>';
}
function splitHtml(parts){
  if(parts.length>2) return barsHtml(parts.map(function(p){ return {name:p.label, share:p.share, text:commas(p.count)+'개 ('+Math.round(p.share*100)+'%)'}; }));
  const text=function(p){ return esc(p.label)+': '+commas(p.count)+'개'; };
  return '<div class="split">'+parts.map(function(p){ return '<div style="width:'+(p.share*100).toFixed(1)+'%" title="'+attrEsc(p.label+' '+commas(p.count)+'개')+'">'+(p.share>.22?text(p):'')+'</div>'; }).join('')+'</div>'
    +'<p class="key">'+parts.map(function(p){ return text(p)+' ('+(p.share*100).toFixed(p.share<.01?2:0)+'%)'; }).join(' · ')+'</p>';
}
const DRAW={
  table:function(d){
    return '<h3>처음 '+d.rows.length+'줄</h3><div class="scroll"><table class="peek"><tr>'+d.columns.map(function(c){ return '<th>'+esc(c)+'</th>'; }).join('')+'</tr>'
      +d.rows.map(function(r){ return '<tr>'+r.map(function(v){ return v==null?'<td class="empty">빈칸</td>':v==='●●●●'?'<td class="mask">●●●●</td>':'<td>'+esc(v)+'</td>'; }).join('')+'</tr>'; }).join('')+'</table></div>'
      +(d.foot?'<p class="key">'+esc(d.foot)+'</p>':'');
  },
  size:function(d){
    return tilesHtml(d.tiles)+'<h3>열마다 들어 있는 것</h3><div class="strip">'+d.columns.map(function(c){ return '<div class="k-'+esc(c.kind)+'" title="'+attrEsc(c.name+' — '+(KIND_KO[c.kind]||''))+'">'+esc(c.name)+'</div>'; }).join('')+'</div>'
      +'<p class="key">'+d.counts.map(function(c){ return '<i class="k-'+esc(c.kind)+'"></i>'+esc(c.label)+' '+commas(c.count)+'개'; }).join('')+(d.more?' · 그 밖에 '+commas(d.more)+'개 열이 더 있어요':'')+'</p>';
  },
  bars:function(d){ return '<h3>'+esc(d.heading)+'</h3>'+barsHtml(d.bars)+(d.foot?'<p class="key">'+esc(d.foot)+'</p>':''); },
  tiles:function(d){ return tilesHtml(d.tiles); },
  histogram:function(d){
    const more=(d.bars||[]).length>1?'<h4>튀는 값이 많은 열</h4>'+barsHtml(d.bars):'';
    return '<h3>'+esc(d.heading)+'</h3>'+histHtml(d)+more+tilesHtml(d.tiles);
  },
  cards:function(d, before){
    return '<div class="cols" tabindex="0" aria-label="열마다 파악한 뜻">'+d.cards.map(function(c){
      if(c.state==='wait') return '<div class="col wait"><b>'+esc(c.name)+'</b><p>알아보는 중…</p></div>';
      const fresh=before && before[c.name]!==c.state+c.meaning;
      return '<div class="col'+(fresh?' on':'')+'"><b>'+esc(c.name)+'</b>'+chipHtml(c.state,c.basis)+'<p>'+esc(c.meaning||'뜻을 알 수 없어요')+(c.unit?' ('+esc(c.unit)+')':'')+'</p></div>';
    }).join('')+'</div>'+(d.more?'<p class="key">그 밖에 '+commas(d.more)+'개 열은 끝난 뒤 표로 모두 보여 드려요.</p>':'');
  },
  target:function(d){
    return '<h3>'+esc(d.heading||'')+'</h3>'+(d.split?splitHtml(d.split):histHtml(d))
      +((d.strong||[]).length?'<h4>이 값과 관계가 깊은 열</h4>'+barsHtml(d.strong):'')
      +((d.late||[]).length?'<div class="box"><b>빼고 볼 열: '+d.late.map(esc).join(', ')+'</b>결과가 나온 뒤에 적히는 값이라, 정답을 미리 알려 줄 수 있어요.</div>':'');
  },
  look:function(d){
    return (d.heading?'<h3>'+esc(d.heading)+'</h3>':'')+(d.bars?barsHtml(d.bars):d.counts?histHtml(d):'')+(d.foot?'<p class="key">'+esc(d.foot)+'</p>':'');
  },
  decisions:function(d){
    return d.items.map(function(x){ return '<div class="pick">'+esc(x.title)+'<div class="a">→ '+esc(x.answer)+'</div>'+(x.why?'<div class="w">'+esc(x.why)+'</div>':'')+'</div>'; }).join('')+(d.more?'<p class="key">그 밖에 '+commas(d.more)+'개</p>':'');
  },
  verdict:function(d){
    const c=d.counts||{}, t=d.target, lines=[d.what, d.row?'한 줄이 '+d.row:'', commas(d.rows)+'행, '+commas(d.cols)+'열', t?'맞힐 값: '+t.name+(t.meaning?' ('+t.meaning+')':''):'', d.ready==='unfit'&&!d.what?'':'열의 뜻: '+(c.told?'알려 주신 것 '+c.told+'개, ':'')+'이름으로 파악 '+(c.named||0)+'개, 추정 '+(c.guess||0)+'개, 모름 '+(c.unknown||0)+'개'].concat(d.facts||[]).filter(Boolean);
    const stop=d.ready==='ask'||d.ready==='known'||d.ready==='unfit', list=stop?d.reasons:d.explore;
    return '<div class="verdict v-'+esc(d.ready)+'">'+esc(d.label)+'</div><div class="two"><div class="box"><b>이런 데이터예요</b>'+lines.map(esc).join('<br>')+'</div>'
      +'<div class="box"><b>'+(d.ready==='unfit'?'분석할 수 없는 이유':d.ready==='known'?'예측할 수 없는 이유와 바꾸는 방법':stop?'확인이 필요한 이유':'2단계에서 깊이 볼 것')+'</b>'+(!stop&&(d.watch||[]).length?'<p style="margin:0 0 6px">⚠️ '+d.watch.map(esc).join('<br>⚠️ ')+'</p>':'')+((list||[]).length?'<ol>'+list.map(function(x){ return '<li>'+esc(x)+'</li>'; }).join('')+'</ol>':(d.watch||[]).length?'':'특별히 걱정되는 곳은 없어요.')
      +(!stop&&(d.fix||[]).length?'<p class="key">고칠 것 '+d.fix.length+'가지는 3단계에서 다뤄요.</p>':'')+'</div></div>';
  }
};
function sceneHtml(s, before){
  const draw=DRAW[s.kind]; let body='';
  try{ body=draw?draw(s.data||{}, before):''; }catch(e){ body=''; }   // 그림 하나가 잘못돼도 멘트는 보인다
  return '<div class="say">'+FACE+'<div class="bub">'+esc(s.title)+(s.note?'<small>'+esc(s.note)+'</small>':'')+'</div></div><div class="vis">'+body+'</div>';
}
function railHtml(at, done, skip){
  return RAIL.map(function(x,i){ const c=(skip||[]).indexOf(i)>=0?'':done||i<at?'done':i===at?'now':''; return '<div class="'+c+'"'+(c==='now'?' aria-current="step"':'')+'><i></i>'+x+'</div>'; }).join('');
}
function liveStep(){   // 다음 장면으로 — 아직 보지 않았거나 내용이 바뀐 장면을 차례대로
  const got=(((gateData||{}).stage_partial||{}).diagnosis_scenes||[]).filter(function(s){ return s.id!=='verdict'; });
  if(got.length) live.list=got;
  if(live.restored){ live.restored=false; live.list.slice(0,-1).forEach(function(s){ live.seen[s.id]=JSON.stringify(s); }); }   // 새로 고침한 뒤에는 처음부터 다시 틀지 않는다
  const now=live.list.find(function(s){ return s.id===live.now; });
  if(now) live.seen[now.id]=JSON.stringify(now);
  const fresh=live.list.filter(function(s){ return live.seen[s.id]!==JSON.stringify(s); });
  if(!fresh.length){ if(!now && live.list.length) live.now=live.list[live.list.length-1].id; return; }
  if(now && Date.now()-live.since<(fresh.length>2?HURRY_MS:SCENE_MS)) return;
  live.now=fresh[0].id; live.since=Date.now(); live.cards={}; live.seen[live.now]=JSON.stringify(fresh[0]);
}
function liveAsk(on){ live.asking=on; updateLive(); }
async function liveQuit(){   // 서버가 하던 일까지 멈춘다
  const job=jobId; live.asking=false;
  try{ await api('/pipeline/cancel/'+job,{method:'POST'}); }
  catch(e){ live.hint='그만두지 못했어요. 잠시 뒤 다시 눌러 주세요.'; live.hintUntil=Date.now()+6000; updateLive(); return; }
  if(job!==jobId) return;
  resetAll(); errMsg='분석을 그만두었습니다. 다른 파일을 올리거나 같은 파일로 다시 시작할 수 있어요.'; render();
}
function put(el, html){ if(el && el._last!==html){ el._last=html; el.innerHTML=html; return true; } return false; }
function updateLive(){
  if(live.job!==jobId) liveReset();
  const box=document.getElementById('live'); if(!box) return;
  if(!box.firstChild) box.innerHTML='<div class="rail"></div><div class="scene"></div><div class="now-doing"><i></i><span></span><div></div></div><div class="past"></div><div class="ear" role="status"></div>';
  box.classList.toggle('held', !!paused);
  if(!paused && !live.past && !notes.open) liveStep();   // 팝업에 가려진 동안에는 장면을 넘기지 않는다
  const kid=box.children, s=live.list.find(function(x){ return x.id===(live.past||live.now); }), latest=live.list.find(function(x){ return x.id===live.now; });
  put(kid[0], railHtml(latest?latest.at:0));
  if(!s) put(kid[1], '<div class="say">'+FACE+'<div class="bub">파일을 받았어요. 표를 열고 있어요.<small>잠시만 기다려 주세요.</small></div></div>');
  else {
    const same=kid[1]._id===s.id, html=sceneHtml(s, same&&s.kind==='cards'?live.cards:null);
    if(kid[1]._src!==JSON.stringify(s)){
      const old=kid[1].querySelector('.cols'), top=old?old.scrollTop:0;
      kid[1]._src=JSON.stringify(s); kid[1]._id=s.id; kid[1]._last=html; kid[1].className='scene'+(same?' still':''); kid[1].innerHTML=html;
      const now=kid[1].querySelector('.cols'); if(now&&same) now.scrollTop=top;
      if(s.kind==='cards') s.data.cards.forEach(function(c){ if(c.state!=='wait') live.cards[c.name]=c.state+c.meaning; });
    }
  }
  const doing=((gateData||{}).stage_partial||{}).diagnosis_doing||(latest||{}).doing||'표를 여는 중', sec=analyzeStart?(Date.now()-analyzeStart)/1000:0;
  const mark=doing+JSON.stringify(live.list.map(function(x){ return [x.id,x.note]; })); if(live.mark!==mark){ live.mark=mark; live.heard=Date.now(); }
  const still=(Date.now()-live.heard)/1000;
  const quiet=still>150?' · '+fmtTime(still)+'째 새 소식이 없어요. 멈춘 것 같으면 그만두고 다시 올려 주세요.':still>60?' · 이번 일은 조금 오래 걸리고 있어요':'';
  const hint=Date.now()<live.hintUntil?live.hint:'';
  // 초가 바뀔 때 단추까지 새로 만들면 누르던 것과 초점이 사라진다 — 글자와 단추를 따로 바꾼다
  put(kid[2].children[1], esc(paused?'잠깐 멈췄어요. 분석은 뒤에서 계속되고 있어요.':hint?hint:'분석은 계속되고 있어요 · 지금 '+doing+(sec>=1?' · '+fmtTime(sec):'')+quiet)); put(kid[2].children[2], live.asking?'정말 그만둘까요? <button onclick="liveQuit()">네, 그만두기</button> <button onclick="liveAsk(false)">계속 분석하기</button>':notesButton(null)+' <button onclick="liveAsk(true)">그만두기</button>');
  put(kid[4], esc(hint||(s?s.title+' '+(s.note||''):'')));   // 화면을 읽어 주는 프로그램에는 멘트만 알린다
  const at=document.activeElement, held=kid[3].contains(at)?at.textContent:null;
  const old=live.list.filter(function(x){ return live.seen[x.id] && (!s||x.id!==s.id) && x.id!==live.now; }).reverse();
  put(kid[3], (live.past?'<button class="back" onclick="liveBack()">지금 보는 장면으로 돌아가기 ▸</button>':'')
    +old.map(function(x){ return '<button onclick="livePast(&quot;'+attrEsc(x.id)+'&quot;)">✓ '+esc(x.title)+'</button>'; }).join('')) && held && Array.from(kid[3].children).forEach(function(b){ if(b.textContent===held) b.focus({preventScroll:true}); });
}

// ── 결과 ──────────────────────────────────────────────────────
function diagnosisScreen(d){
  const v=d.verdict||{}, ag=d.agent||{}, about=d.description||null, scenes=d.scenes||[], end=scenes.find(function(s){ return s.id==='verdict'; }), waiting=!!waitingDiagnosis();
  const reject=v.level==='reject';
  const skipped=!about?[0,1,2,3,4]:(reject&&!d.understood)||(diagNoAi(d)&&!about.target)?[3,4]:[];   // 일찍 거절하거나 AI 가 끊기면 하지 않은 일은 빈 칸으로 둔다
  let h='<div class="lv"><div class="rail">'+railHtml(RAIL.length-1, v.level!=='hold', skipped)+'</div>';
  const aiNote=reject&&diagNoAi(d)?'':DIAG_AI[ag.cut?'cut':ag.status];
  if(aiNote) h+='<div class="note">'+aiNote+'</div>';
  if(end) h+='<div class="still">'+sceneHtml(end)+'</div>';
  else h+='<div class="say">'+FACE+'<div class="bub">'+(reject?'아쉽지만 이 파일로는 분석할 수 없어요.':esc(v.label||'진단 결과'))+'<small>'+(v.reasons||[]).map(esc).join(' ')+'</small></div></div>';
  if(reject) h+=(v.problem_file?'<div class="note" style="margin-top:12px">문제가 있는 파일: <b>'+esc(v.problem_file)+'</b> — 이 파일을 고쳐 처음부터 다시 올려 주세요.</div>':'')+foundHtml(d,true)+'<button class="act" id="startOverBtn" style="margin:16px 0 0" onclick="resetAll()">📁 처음으로 돌아가 다른 파일 올리기</button>';
  else if((d.waiting_topic||d.passed!=null)&&diagChanged()) h+='<div class="topicbar"><span><b>바꾼 답이 있어요.</b><br>답을 먼저 반영한 뒤에 주제를 고를 수 있어요.</span><button class="act" onclick="'+(diagUnanswered(d).length?'askShow()">질문에 답하기':'doResume()">다시 판정')+' ▸</button></div>';
  else if(d.waiting_topic&&waiting) h+='<div class="topicbar"><span><b>이제 분석 주제를 정할 차례예요.</b><br>고른 주제에 맞춰 2단계부터 끝까지 분석하고, 보고서 제목으로도 써요.</span><button class="act" onclick="topicShow()">주제 고르기 ▸</button></div>';
  else if((d.topic||{}).title) h+='<div class="topicbar"><span>분석 주제<br><b>'+esc(d.topic.title)+'</b></span>'+(d.passed!=null&&(d.topics||[]).length?'<button class="act line" onclick="topicShow()">주제 바꾸기</button>':'')+(!waiting?'<button class="act" style="margin-left:0" onclick="diagForward()">2단계로 돌아가기 ▸</button>':'')+'</div>';
  const n=d.notes||{}, told=[n.about?'어떤 데이터: '+n.about:'', n.goal?'알고 싶은 것: '+n.goal:''].filter(Boolean);
  if(!reject&&(told.length||waiting)) h+='<div class="now-doing" style="margin-top:12px"><span>'+(told.length?'<b>알려 주신 내용</b> '+told.map(esc).join(' / '):'이 데이터에 대해 아는 것을 적어 주시면 열의 뜻을 더 정확히 파악해요.')+'</span>'+(waiting?notesButton(d):'')+'</div>';
  if(about && !reject) h+=columnsHtml(about.columns);
  if(!reject) h+=decidedHtml(d)+foundHtml(d,false);
  if((d.step_log||[]).length) h+=stepsHtml(d.step_log);
  if(d.ledger&&!reject) h+=ledgerHtml(d.ledger);
  if((d.assumptions||[]).length) h+=diagFold('assume','확인하지 못해 가정한 것 '+d.assumptions.length+'개','<ul class="found">'+d.assumptions.map(function(a){return '<li>'+esc(a)+'</li>';}).join('')+'</ul>');
  if((ag.steps||[]).length) h+=diagFold('steps','AI 가 조사한 과정 '+ag.steps.length+'차례','<ol class="found">'+ag.steps.map(function(s){return '<li>'+esc(s.thought||'')+(s.actions&&s.actions.length?'<div class="sub">🔧 '+esc(diagActions(s))+'</div>':'')+'</li>';}).join('')+'</ol>');
  const past=scenes.filter(function(s){ return s.id!=='verdict'; });
  if(past.length) h+=diagFold('scenes','지나온 장면 '+past.length+'개 다시 보기', diagOpen.scenes?past.map(function(s){ return '<div class="seen still">'+sceneHtml(s)+'</div>'; }).join(''):'');
  if(!reject) h+='<button class="plain" style="margin-top:18px" onclick="resetAll()">📁 다른 파일 올리기</button>';
  return h+'</div>';
}
// 고정 단계 — 어떤 표든 같은 순서로 본다. 막힌 곳이 어느 단계인지 바로 보이게 한다
const STEP_MARK={done:['✓','c1','끝'],waiting:['…','c2','답을 기다림'],held:['…','c2','멈춤 — 답이 필요함'],skipped:['!','c2','AI 가 보지 못함'],not_reached:['–','c2','앞에서 멈춰 보지 않음'],time_cut:['!','c2','시간 때문에 줄여 봄'],single_vote:['!','c2','AI 가 한 번만 봄'],assumed:['~','c2','가정으로 진행'],rejected:['✕','c4','여기서 막힘']}, STEP_BY={person:'사람',ai:'AI',default:'기본값'};
function stepsHtml(log){
  // 멈춘 것은 막힘·답 기다림·보류뿐이다. 가정이나 한 번만 본 단계는 끝까지 갔고, 살펴볼 곳일 뿐이다
  const first=log.find(function(x){ return ['rejected','waiting','held'].indexOf(x.status)>=0; }), look=log.filter(function(x){ return x.status!=='done'; }), blind=log.filter(function(x){ return x.status==='skipped'||x.status==='not_reached'; });
  const row=function(x){ const m=STEP_MARK[x.status]||STEP_MARK.done, by=(x.decided_by||[]).map(function(b){ return STEP_BY[b]||b; });
    return '<tr'+(x===first?' style="font-weight:700"':'')+'><td>'+esc(x.step_id)+'</td><td>'+esc(x.name)+(x.note?'<div class="sub">'+esc(x.note)+'</div>':'')+'</td><td><span class="chip '+m[1]+'">'+m[0]+' '+m[2]+'</span></td><td>'+(by.length?esc(by.join('·'))+'가 정함':'')+(x.ai_calls?'<div class="sub">AI '+x.ai_calls+'번 · 약 '+Math.round(x.elapsed_sec)+'초</div>':'')+'</td></tr>'; };
  const head=first?'단계별 진단 — '+esc(first.step_id)+' '+esc(first.name)+'에서 멈춤':blind.length?'단계별 진단 — 보지 못한 단계 '+blind.length+'개':'단계별 진단 — '+log.length+'단계 모두 끝'+(look.length?' · 살펴볼 단계 '+look.length+'개':'');
  return diagFold('stepl', head, '<div class="scroll"><table><tr><th>단계</th><th>무엇을 보나</th><th>상태</th><th>누가</th></tr>'+log.map(row).join('')+'</table></div>');
}
// 점검 장부 — 모든 열 × 모든 점검 항목의 판정. 문제·확인 못 한 칸을 앞에, AI 만 본 칸은 한 묶음으로
const LEDGER_BY={calc:'계산',calc_candidate:'계산(의심)',ai:'AI',ai_scan:'AI 훑어봄',person:'사람',person_bulk:'사람(한꺼번에)',assumed:'가정',not_checked:'확인 못 함',time_cut:'시간 때문에 못 봄'};
function ledgerHtml(lg){
  const cells=lg.cells||[], lab=(lg.summary||{}).labels||{}, OPEN=['ai','ai_scan','not_checked','time_cut','assumed'];
  const bad=cells.filter(function(c){ return c.v==='issue'; }), unk=cells.filter(function(c){ return c.v==='unknown'&&OPEN.indexOf(c.by)<0; });
  const aiOnly=cells.filter(function(c){ return c.v!=='na'&&OPEN.indexOf(c.by)>=0; }), okN=cells.filter(function(c){ return c.v==='ok'&&OPEN.indexOf(c.by)<0; }).length;
  const row=function(c,chip){ return '<tr><td>'+esc(lab[c.p]||c.p)+'</td><td>'+(c.col==null?'표 전체':'<b>'+esc(c.col)+'</b>')+'</td><td>'+chip+'</td><td>'+esc(LEDGER_BY[c.by]||c.by)+(c.why?'<div class="sub">'+esc(c.why)+'</div>':'')+'</td></tr>'; };
  const table=function(list,chip){ return '<div class="scroll"><table><tr><th>점검 항목</th><th>열</th><th>판정</th><th>누가 · 근거</th></tr>'+list.map(function(c){ return row(c,chip(c)); }).join('')+'</table></div>'; };
  const head='점검 장부 — '+commas(cells.length)+'칸 · 문제 '+bad.length+' · 판단 못 함 '+unk.length+' · 문제없음 '+commas(okN)+' · AI만 본 칸 '+aiOnly.length;
  let inner=(bad.length||unk.length)?table(bad.concat(unk),function(c){ return c.v==='issue'?'<span class="chip c4">문제</span>':'<span class="chip c2">판단 못 함</span>'; }):'<div class="sub">계산으로 확인한 칸에서 문제를 찾지 못했어요.</div>';
  if(aiOnly.length) inner+=diagFold('ledgerai','AI만 보았거나 아직 확인하지 못한 칸 '+aiOnly.length+'개 — 사람이 확인하지 않았어요', table(aiOnly,function(c){ return '<span class="chip c2">'+esc(c.v==='ok'?'AI: 문제없음':c.v==='issue'?'AI: 문제':'확인 못 함')+'</span>'; }));
  return diagFold('ledger', head, inner);
}
const SHOW_COLUMNS=40;
function columnsHtml(cols){
  const USE={target:'맞힐 값',input:'예측에 씀',left_out:'뺌',undecided:'아직 정하지 않음'}, all=diagOpen.columns||cols.length<=SHOW_COLUMNS;
  const codes=function(c){ const k=Object.keys(c.codes||{}).slice(0,8); return k.length?'<div class="sub">'+k.map(function(x){ return esc(x)+' = '+esc(c.codes[x]); }).join(', ')+'</div>':''; };
  return '<h3 style="margin-top:24px">모든 열의 뜻 '+commas(cols.length)+'개</h3><div class="scroll"><table><tr><th>열</th><th>뜻</th><th>확실한 정도</th><th>종류</th><th>빈칸</th><th>쓰임</th></tr>'
    +(all?cols:cols.slice(0,SHOW_COLUMNS)).map(function(c){
      return '<tr><td><b>'+esc(c.name)+'</b></td><td>'+(esc(c.meaning)||'<span class="empty">알 수 없음</span>')+(c.unit?' ('+esc(c.unit)+')':'')+codes(c)+(c.state!=='sure'&&c.why?'<div class="sub">'+esc(c.why)+'</div>':'')+'</td><td>'+chipHtml(c.state,c.basis,c.bulk)+'</td><td>'+esc(KIND_KO[c.kind]||c.kind)+'</td><td>'+Math.round(100*(c.missing||0))+'%</td><td>'
        +(c.pii?'<span class="chip c4">개인정보</span>':c.late?'<span class="chip c4">결과 뒤에 적힘</span>':esc(USE[c.use]||''))+'</td></tr>'; }).join('')+'</table></div>'
    +(all?'':'<button class="plain" onclick="diagToggle(&quot;columns&quot;)">나머지 '+commas(cols.length-SHOW_COLUMNS)+'개 열도 보기</button>');
}
function decidedHtml(d){
  const qs=d.questions||[], left=diagUnanswered(d).length, open=function(q){ return q.blocking&&!diagHas(diagPicked(q,d)); }, mine=function(q){ return q.by==='person'||diagAnswers[q.id]!=null; };
  const row=function(q){ const a=diagAnswerText(q,d); return '<div class="pick">'+esc(q.title)+'<div class="a">→ '+(a==null?'아직 답하지 않음':esc(a))+'</div>'+(q.ai_why&&!mine(q)?'<div class="w">'+esc(q.ai_why)+'</div>':'')+'</div>'; };
  const groups=[['답이 필요한 것',qs.filter(open)],['직접 답한 것',qs.filter(function(q){ return !open(q)&&mine(q); })],['AI 가 스스로 정한 것',qs.filter(function(q){ return !open(q)&&!mine(q)&&q.by==='ai'; })]];
  let h=groups.map(function(g,i){ if(!g[1].length) return ''; const inner=g[1].map(row).join('');
    return i===0?'<h3 style="margin-top:24px">'+g[0]+' '+g[1].length+'개</h3>'+inner:diagFold('asked'+i, g[0]+' '+g[1].length+'개', inner); }).join('');
  if(qs.length) h+='<button class="plain" id="askAgainBtn" onclick="askShow()">'+(left?'질문 '+left+'개에 답하기':'정한 것 바꾸기')+'</button>';
  return h;
}
function foundHtml(d, withFix){
  const order={reject:0,hold:1,strong:2,caution:3}, fs=d.findings||[], row=function(f){ return '<li>'+esc(f.text)+(withFix&&f.fix?'<div class="sub">→ '+esc(f.fix)+'</div>':'')+'</li>'; };
  const big=fs.filter(function(f){ return order[f.level]!=null; }).sort(function(a,b){ return order[a.level]-order[b.level]; }), small=fs.filter(function(f){ return f.level==='info'; });
  return (big.length?(withFix?'<h3 style="margin-top:20px">찾은 문제</h3><ul class="found">'+big.map(row).join('')+'</ul>':diagFold('found','눈여겨볼 점 '+big.length+'개','<ul class="found">'+big.map(row).join('')+'</ul>')):'')
    +(small.length?diagFold('info','참고 사항 '+small.length+'개','<ul class="found">'+small.map(row).join('')+'</ul>'):'');
}

// ── 팝업 공통 ─────────────────────────────────────────────────
function popup(id, wide, title, html){
  let el=document.getElementById(id);
  if(!el){ el=document.createElement('div'); el.id=id; el.className='lv-pop'; document.body.appendChild(el); }
  el.innerHTML='<div class="win'+(wide?' wide':'')+'" role="dialog" aria-modal="true" aria-label="'+attrEsc(title)+'" tabindex="-1"><h2>'+esc(title)+'</h2>'+html+'</div>';
  if(!el.classList.contains('on')) el._from=document.activeElement;
  el.classList.add('on'); return el;
}
function popupClose(id){
  const el=document.getElementById(id); if(!el||!el.classList.contains('on')) return;
  const from=el._from, call=from&&from.getAttribute&&from.getAttribute('onclick'); el.classList.remove('on'); el.innerHTML='';
  setTimeout(function(){   // 초점을 팝업을 부른 단추로 돌려준다. 저절로 뜬 팝업이면 멘트로 보낸다
    if(document.querySelector('.lv-pop.on')||document.activeElement!==document.body) return;
    const back=(call&&Array.from(document.querySelectorAll('.lv button')).find(function(b){ return b.getAttribute('onclick')===call; }))||document.querySelector('.lv .bub');
    if(back){ if(back.tagName!=='BUTTON') back.tabIndex=-1; back.focus({preventScroll:true}); }
  }, 60);
}
document.addEventListener('keydown', function(e){
  const el=document.querySelector('.lv-pop.on'); if(!el) return;
  if(e.key==='Escape'){ e.preventDefault(); if(el.id==='notesPop') notesLater(); else topicLater(); return; }
  if(e.key!=='Tab') return;
  const f=Array.from(el.querySelectorAll('button:not([disabled]),textarea:not([disabled])')), first=f[0], end=f[f.length-1], now=document.activeElement; if(!first) return;
  if(!el.contains(now) || (e.shiftKey && (now===first || now.classList.contains('win')))){ e.preventDefault(); (e.shiftKey?end:first).focus(); }
  else if(!e.shiftKey && now===end){ e.preventDefault(); first.focus(); }
});

// ── ② 두 가지만 적어 주세요 ───────────────────────────────────
// 적던 글은 이 브라우저에만 둔다(주소에는 싣지 않는다). 새로 고침해도 남는다.
const NOTES_AFTER_MS=10000, NOTES_KEY='ada_notes_v1';
const NOTES_PICK=[['when','언제 예측하나요?',[['before','결과가 생기기 전에 미리'],['at_record','기록이 들어오는 그때 바로'],['explain','예측보다 원인 설명']]],
  ['horizon','얼마나 앞을 예측하나요?',[['now','지금 상태'],['days','며칠 안'],['months','몇 달 안'],['year','1년 넘게']]],
  ['success','어떤 결과면 성공인가요?',[['catch','놓치지 않기'],['precise','헛짚지 않기'],['balanced','고르게 맞히기'],['explain','영향 요인 알기']]]];   // 고르지 않아도 된다 — 가정을 적고 진행
const NOTES_ASK=[['about','어떤 데이터인가요?','예) 우리 회사 통신사 고객 자료예요. 한 줄이 고객 한 명이에요.'],['goal','이 데이터로 무엇을 알고 싶나요?','예) 어떤 고객이 해지할지 미리 알고 싶어요.']];
let notes=null;
// title: 직접 적던 주제. locked: 주제까지 보냈다 — 다음 확인을 기다릴 때까지 글을 더 받지 않는다. applying: 늦게 보낸 글을 반영해 달라고 보내는 중
function notesReset(job){ popupClose('notesPop'); notes={job:job||null, due:Date.now()+NOTES_AFTER_MS, about:'', goal:'', pick:{}, none:{}, asked:false, open:false, busy:false, sent:0, has:false, again:0, fails:0, retry:0, applying:false, locked:false, title:''}; }
notesReset(null);
function notesSave(){ try{ window.parent.localStorage.setItem(NOTES_KEY, JSON.stringify(notes)); }catch(e){} }
function notesRestore(){
  try{ const s=JSON.parse(window.parent.localStorage.getItem(NOTES_KEY)||'null'); if(s&&s.job===jobId){ const was=s.open; notes=Object.assign(notes,s,{open:false,busy:false,applying:false,retry:0}); if(was) notes.asked=false; } else notes.job=jobId; }catch(e){ notes.job=jobId; }
  if(!notes.due) notes.due=Date.now();
}
// 보낸 글이 아직 진단에 반영되지 않았나
function notesLate(d){ return !!(d && notes.job===jobId && notes.has && notes.sent>((d.notes||{}).version||0) && notes.again!==notes.sent && (d.verdict||{}).level!=='reject'); }
function notesButton(d){ return notes.open||(notes.locked&&!d)||!jobId||notes.job!==jobId||(!d&&!notes.asked)?'':'<button onclick="notesShow()">'+(notes.about||notes.goal?'✏️ 적은 것 고치기':'✏️ 이 데이터에 대해 알려 주기')+'</button>'; }
function notesReady(){ return NOTES_ASK.every(function(q){ return notes.none[q[0]] || notes[q[0]].trim(); }); }
function notesShow(){
  notes.asked=true; notes.open=true; notesSave();
  const el=popup('notesPop', false, '분석하는 동안 몇 가지만 알려 주세요', '<p class="lead">한 줄만 적어도 훨씬 정확해져요. 편하게 적어 주세요.</p><div class="bad" id="notesErr" role="alert"></div>'
    +NOTES_ASK.map(function(q){ return '<div class="q"><div class="hd"><label for="note-'+q[0]+'">'+q[1]+'</label><button class="none" data-q="'+q[0]+'">없음</button></div><textarea id="note-'+q[0]+'" maxlength="500" placeholder="'+attrEsc(q[2])+'"></textarea></div>'; }).join('')
    +NOTES_PICK.map(function(q){ return '<div class="q"><div class="hd"><label>'+q[1]+' <small style="font-weight:400">(골라도, 건너뛰어도 돼요)</small></label></div><div class="picks" role="group">'+q[2].map(function(o){ return '<button class="none" data-pick="'+q[0]+'" data-v="'+o[0]+'">'+esc(o[1])+'</button>'; }).join(' ')+'</div></div>'; }).join('')
    +'<div class="feet"><button class="later" onclick="notesLater()">나중에 적기</button><button class="go" id="notesGo" onclick="notesSend()">확인</button></div><div class="now-doing"><i></i><span id="notesLive"></span></div>');
  const draw=function(){
    NOTES_ASK.forEach(function(q){ const off=!!notes.none[q[0]], b=el.querySelector('[data-q="'+q[0]+'"]'), t=document.getElementById('note-'+q[0]); t.disabled=off; b.classList.toggle('on',off); b.setAttribute('aria-pressed',off); });
    notes.pick=notes.pick||{};
    el.querySelectorAll('[data-pick]').forEach(function(b){ const on=notes.pick[b.dataset.pick]===b.dataset.v; b.classList.toggle('on',on); b.setAttribute('aria-pressed',on); });
    document.getElementById('notesGo').disabled=notes.busy||!notesReady();
  };
  el.querySelectorAll('[data-pick]').forEach(function(b){ b.onclick=function(){ notes.pick=notes.pick||{}; const k=b.dataset.pick; notes.pick[k]=notes.pick[k]===b.dataset.v?'':b.dataset.v; draw(); notesSave(); }; });
  NOTES_ASK.forEach(function(q){
    const t=document.getElementById('note-'+q[0]); t.value=notes[q[0]];
    t.oninput=function(){ notes[q[0]]=t.value; draw(); notesSave(); };
    el.querySelector('[data-q="'+q[0]+'"]').onclick=function(){ notes.none[q[0]]=!notes.none[q[0]]; draw(); notesSave(); if(!notes.none[q[0]]) t.focus(); };
  });
  draw(); notesTick(); const first=el.querySelector('textarea:not([disabled])'); if(first) first.focus();
  render();
}
function notesLater(){ notes.open=false; notesSave(); popupClose('notesPop'); render(); }
async function notesSend(){
  if(notes.busy||!notesReady()) return;
  const pick=notes.pick||{}, job=jobId, body={about:notes.none.about?'':notes.about.trim(), goal:notes.none.goal?'':notes.goal.trim(), when:pick.when||'', horizon:pick.horizon||'', success:pick.success||''}, go=document.getElementById('notesGo'), err=document.getElementById('notesErr');
  notes.busy=true; go.disabled=true; go.textContent='보내는 중…'; err.textContent='';
  try{
    const r=await api('/pipeline/context/'+job,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
    if(job!==jobId) return;
    notes.sent=r.version; notes.has=!!(body.about||body.goal||body.when||body.horizon||body.success); notes.busy=false; notesLater();
    liveSay(notes.has?'고마워요! 알려 주신 내용에 맞춰 다시 살펴볼게요.':'네, 자료만 보고 살펴볼게요. 앞에서 알려 주신 것이 있으면 그대로 참고해요.');
    render();
  }catch(e){ if(job!==jobId) return; notes.busy=false; go.textContent='확인'; go.disabled=false; err.textContent='적어 주신 글을 보내지 못했어요. 글은 그대로 있으니 다시 눌러 주세요.'; }
}
function notesTick(){
  if(!jobId){ if(notes.job) notesReset(null); return; }
  if(notes.job!==jobId) return;
  const d=waitingDiagnosis(), over=isFailed()||cur!==0||!!(d&&(d.verdict||{}).level==='reject');
  if(d&&notes.locked){ notes.locked=false; notesSave(); }
  if(notes.open){
    if(over){ notesLater(); return; }
    const line=document.getElementById('notesLive'), doing=((gateData||{}).stage_partial||{}).diagnosis_doing||'표를 여는 중';
    const text=d?'진단이 끝났어요. 적어 주시면 바로 반영할게요.':'분석은 계속되고 있어요 · 지금 '+doing;
    if(line&&line.textContent!==text) line.textContent=text;
  } else if(!notes.asked && !notes.locked && !paused && !busy && Date.now()>=notes.due){
    if(over||_suppressG1Advance||(d&&diagNoAi(d))){ notes.asked=true; notesSave(); }   // 거절됐거나 AI 가 끊겼다 — 적어도 쓸 곳이 없다
    else { const ask=document.getElementById('askOverlay'); if(!ask||ask.style.display==='none') notesShow(); }
  }
  if(notesLate(d) && !notes.open && !busy && !notes.applying && Date.now()>=notes.retry) notesApply();
}
async function notesApply(){   // 진단이 끝난 뒤에 보낸 글 — 그 글로 달라질 것만 다시 본다. 고르던 답도 함께 보낸다
  const job=jobId, sent=notes.sent; notes.applying=true; liveSay('알려 주신 내용에 맞춰 다시 살펴보고 있어요.');
  await doResume();
  if(job!==jobId) return;
  notes.applying=false;
  if(!errMsg){ notes.again=sent; notes.fails=0; }
  else if(++notes.fails<3){ notes.retry=Date.now()+5000; errMsg=''; }   // 잠깐의 연결 오류 — 조금 뒤 다시 보낸다
  else { notes.again=sent; notes.fails=0; errMsg='적어 주신 글을 아직 반영하지 못했어요. ‘적은 것 고치기’에서 확인을 다시 눌러 주세요.'; }
  notesSave(); render();
}

// ── ③ 분석 주제 ───────────────────────────────────────────────
const TOPIC_MAX=40;
let topic=null;
function topicReset(){ popupClose('topicPop'); topic={key:null, since:0, open:false, pick:null, text:'', send:null, domainOk:false}; }
topicReset();
function topicOf(){ if(notes.open||busy||cur!==0||!jobId) return null; const d=shownDiagnosis(); return d&&(d.topics||[]).length&&(d.waiting_topic||d.passed!=null)&&!notesLate(d)&&!notes.applying&&!diagChanged()?d:null; }   // 바꾼 답이 있으면 그것부터 반영한다
function topicTick(){
  const d=topicOf(); if(!d||topic.open||!d.waiting_topic||!waitingDiagnosis()) return;
  const key=jobId+':'+d.round;
  if(topic.key!==key){ topic.key=key; topic.since=Date.now(); topic.shown=false; topic.pick=null; topic.domainOk=false; }
  if(!topic.shown && Date.now()-topic.since>=(d.topic_problem?0:2500)) topicShow();   // 판정을 잠깐 읽은 뒤에 띄운다
}
function topicShow(){
  const d=topicOf(); if(!d) return;
  const bad=d.topic_problem, seen=(d.description||{}).what||'', dom=(d.description||{}).domain||'', sure=!!(d.description||{}).domain_confirmed; topic.open=true; topic.shown=true;   // 무슨 자료로 보았는지
  if(bad&&bad.own){ topic.text=bad.title; topic.pick=bad.choose?null:'own'; }   // 두 열 가운데 고를 때는 같은 글을 다시 보내지 않게 보기를 고르게 한다
  else if(!topic.text&&notes.job===jobId&&notes.title){ topic.text=notes.title; topic.pick='own'; }   // 새로 고치기 전에 적던 것
  const el=popup('topicPop', true, d.waiting_topic?'진단이 끝났어요. 분석 주제를 정해 주세요':'분석 주제를 바꿀까요?',
    '<p class="lead">고른 주제에 맞춰 2단계부터 끝까지 분석하고, 보고서 제목으로도 써요.</p><div class="bad" id="topicErr" role="alert">'+(bad?esc('‘'+bad.title+'’ — '+bad.why)+(bad.can_keep?'<button class="keep" onclick="topicSend(true)">그래도 이 제목으로 진행하기</button>':''):'')+'</div>'
    +(seen?'<div class="seen">AI 가 본 자료: <b>'+esc(seen)+'</b><button class="fix" onclick="topicFixAbout()">다르면 알려 주기</button></div>':'')   // 자료를 잘못 보았으면 여기서 바로잡는다
    +(dom&&!sure?'<div class="seen">AI 가 짐작한 분야: <b>'+esc(dom)+'</b><button class="fix" id="domainOk" aria-pressed="false" onclick="topicDomainOk()">분야가 맞아요</button><span class="hint">누르지 않으면 보고서에 분야를 쓰지 않아요</span></div>':'')   // 미리 고르지 않는다 — 사람이 직접 눌러야 확인
    +'<div class="halves"><div class="half"><h3>🤖 AI 추천</h3>'+d.topics.map(function(t,i){
      const c=((d.description||{}).columns||[]).find(function(c){ return c.name===t.target; })||{};
      return '<button class="tp" data-i="'+(i+1)+'"><b>'+(i+1)+'. '+esc(t.title)+(i===0?'<em>가장 추천</em>':'')+'</b><span>맞힐 값(타겟): '+esc(t.target)+(c.meaning?' ('+esc(c.meaning)+')':'')+'</span>'+(t.why?'<span>'+esc(t.why)+'</span>':'')+'</button>'; }).join('')
    +'</div><div class="half"><h3>✏️ 직접 입력</h3><div class="own"><textarea id="topicText" maxlength="'+TOPIC_MAX+'" aria-label="분석 주제 직접 입력" placeholder="예) 어떤 승객이 살아남았는지 알아보기"></textarea><div class="cnt"><span>보고서 제목으로 그대로 들어가요</span><span id="topicCnt"></span></div></div></div></div>'
    +'<div class="feet"><button class="later" onclick="topicLater()">'+(d.waiting_topic?'결과 먼저 보기':'닫기')+'</button><button class="go" id="topicGo" onclick="topicSend()">이 주제로 시작 ▸</button></div>');
  const text=document.getElementById('topicText'), own=el.querySelector('.own');
  const draw=function(){
    el.querySelectorAll('.tp').forEach(function(b){ const on=topic.pick===+b.dataset.i; b.classList.toggle('on',on); b.setAttribute('aria-pressed',on); });
    own.classList.toggle('on',topic.pick==='own'); document.getElementById('topicCnt').textContent=text.value.length+' / '+TOPIC_MAX;
    const ok=document.getElementById('domainOk'); if(ok){ ok.classList.toggle('on',topic.domainOk); ok.setAttribute('aria-pressed',topic.domainOk); ok.textContent=topic.domainOk?'분야 확인함 ✓':'분야가 맞아요'; }
    document.getElementById('topicGo').disabled=!!topic.send||!(topic.pick==='own'?topic.text.trim().length>1:topic.pick);
  };
  el.querySelectorAll('.tp').forEach(function(b){ b.onclick=function(){ topic.pick=+b.dataset.i; draw(); }; });
  text.value=topic.text; text.onfocus=function(){ topic.pick='own'; draw(); }; text.oninput=function(){ topic.text=text.value; topic.pick='own'; notes.title=text.value; notesSave(); draw(); };
  topic.draw=draw; draw(); el.querySelector('.win').focus();
}
function topicDomainOk(){ if(topic.send) return; topic.domainOk=!topic.domainOk; if(topic.draw) topic.draw(); }   // 다시 누르면 취소
function topicFixAbout(){ if(topic.send) return; topicLater(); notesShow(); }   // 알려 준 글로 다시 보고 주제를 새로 권한다
function topicLater(){ if(topic.send) return; topic.open=false; popupClose('topicPop'); render(); }
async function topicSend(keep){
  if(topic.send) return;
  const go=document.getElementById('topicGo'), err=document.getElementById('topicErr');
  topic.send=topic.pick==='own'||keep?{text:topic.text.trim(), keep:!!keep}:{pick:topic.pick};
  const dg=shownDiagnosis(), dom=((dg||{}).description||{}).domain||'';
  if(topic.domainOk&&dom) topic.send.domain_ok=dom;   // 확인한 분야 글 그대로 — 분야가 바뀌면 다시 확인받는다
  go.disabled=true; go.textContent='보내는 중…';
  await doResume();
  const failed=errMsg; topic.send=null;
  if(failed){ go.textContent='이 주제로 시작 ▸'; go.disabled=false; err.textContent=failed; errMsg=''; return; }
  notes.locked=true; notesSave(); topic.open=false; popupClose('topicPop'); liveSay('고른 주제에 맞춰 이어 가고 있어요.'); render();
}
setInterval(function(){ try{ updateLive(); notesTick(); topicTick(); }catch(e){ try{ console.error('stage 1 screen', e); }catch(_){} } }, 500);
