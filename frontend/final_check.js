/* 최종 확인 — 세부 단계마다 '문제없음 / 고칠 것 있음'을 받고, 모두 확인해야 주제로 넘어가게 한다.
   FinalCheck.open({act, mark, see, covered}) 한 번, 화면을 그릴 때마다 FinalCheck.draw(화면 값, 보고 있는 단계의 차례).
   act(행동): 진단하는 쪽에 시킨다. 결과는 다음 화면 값으로 온다. 보내지 못하면 까닭(Error)을 던진다. mark(확인): 확인 하나를 적고 새 확인 값을 돌려받는다.
   covered(): 다른 팝업에 글을 적는 중이면 참. 그동안은 팝업을 띄우지 않는다. see(차례): 그 단계를 화면에 연다. 그리는 자리: #s1-checks(위 띠), #s1-check(보고 있는 단계의 확인 칸). 팝업은 스스로 만든다.
   글을 쓰는 동안 칸이 다시 그려지면 한글 조합이 끊긴다. 그래서 달라졌을 때만 그리고, 쓰는 글은 그대로 둔다. */
const FinalCheck = (() => {
  const esc = s => String(s ?? '').replace(/[&<>"']/g, m => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[m]));
  const DONE = ['ok', 'fix', 'told'];
  const SAY = {
    ok: ['문제없음', 'good'], fix: ['고칠 것 적음', 'edit'], told: ['적은 말을 2·3단계에 전함', 'good'],
    none: ['아직 확인 안 함', 'bad'], empty: ['고칠 내용을 적어 주세요', 'bad'], changed: ['결과가 바뀜. 다시 확인', 'bad'],
  };
  let act, mark, see, covered, S = null, at = 0, ready = false;
  let notes = {}, picked = {}, timers = {}, drawn = {}, open = false, waited = false, rewriting = false, skipped = new Set(), sent = null, doing = '', error = '', line = Promise.resolve();

  const steps = () => Object.keys(S.review.steps);
  const step = id => S.steps.find(s => s.id === id);
  const finished = id => step(id).status === 'done';
  const stateOf = id => {
    const now = S.review.steps[id].state, pick = picked[id];
    if (!pick || pick === now || (pick === 'fix' && now === 'empty')) return now;
    return pick === 'fix' ? (noteOf(id).trim() ? 'fix' : 'empty') : 'ok';
  };
  const noteOf = id => notes[id] ?? S.review.steps[id].note;
  const isFix = id => ['fix', 'empty'].includes(stateOf(id));
  const unchecked = () => steps().filter(id => !DONE.includes(stateOf(id)));

  async function save(id, state) {
    clearTimeout(timers[id]);
    timers[id] = 0;
    picked[id] = state;
    if (state === 'fix') notes[id] = noteOf(id);
    draw(S, at);
    try {
      const sent = {step: id, state, note: state === 'fix' ? notes[id] : '', seen: S.review.seen[id]};
      line = line.catch(() => {}).then(() => mark(sent));  // 겹치지 않게 하나씩 보낸다
      S.review = await line;
      error = '';
    } catch (e) { error = e.message }
    delete picked[id];
    draw(S, at);
  }
  /* 시킨 일은 뒤에서 돈다. 화면 값이 새로 올 때까지 단추를 잠근다 */
  async function ask(action, words) {
    doing = words; sent = S.version; error = '';
    draw(S, at);
    for (const id of Object.keys(timers)) if (timers[id]) await save(id, 'fix');
    try {
      if (!error) { await act(action); return }
    } catch (e) { error = e.message }
    sent = null;
    draw(S, at);
  }
  const working = () => S.busy ? S.busy.say : sent === S.version && !S.stopped ? doing : '';

  const pair = (id, where) => `<button class="fcb ok ${['ok', 'told'].includes(stateOf(id)) ? 'on' : ''}" aria-pressed="${stateOf(id) === 'ok'}" data-fc="ok" data-id="${id}">문제없음</button>
    <button class="fcb fix ${isFix(id) ? 'on' : ''}" aria-pressed="${isFix(id)}" data-fc="fix" data-id="${id}" data-where="${where}">고칠 것 있음</button>`;
  const box = (id, where) => isFix(id) ? `<textarea class="fc-in" id="fc-${where}-${id}" data-note="${id}" maxlength="1000" aria-label="고칠 내용" placeholder="무엇을 어떻게 고칠지 적어 주세요. 예: '등급'은 회원 등급이 아니라 제품 등급입니다">${esc(noteOf(id))}</textarea><p class="fc-s">적으면 저절로 저장됩니다. 14개 확인이 끝나면 모아서 고칩니다.</p>` : '';
  const tag = id => { const [text, tone] = SAY[stateOf(id)]; return `<span class="fc-t ${tone}">${text}</span>` };
  /* 이미 있는 자리의 내용이 달라졌을 때만 바꾼다 */
  function put(place, html, key) {
    if (!place || (drawn[place.id] === key && place.childElementCount)) return;
    const f = document.activeElement, mine = place.contains(f) && f.dataset && f.dataset.note ? [f.id, f.selectionStart, f.selectionEnd] : null;
    const scroll = place.querySelector('.body'), y = scroll ? scroll.scrollTop : 0;
    place.innerHTML = html;
    drawn[place.id] = key;
    const now = place.querySelector('.body');
    if (now) now.scrollTop = y;
    const back = mine && document.getElementById(mine[0]);
    if (back) { back.focus(); back.setSelectionRange(mine[1], mine[2]) }
  }

  function strip() {
    const left = unchecked(), R = S.review, n = R.total - left.length, ready = left.filter(finished).length;
    const text = S.finished ? '모두 확인하고 주제를 정했습니다.' : S.stopped && realFixes().length ? '고친 뒤에 진단이 멈췄습니다. 고친 것을 거둘 수 있습니다.'
      : !left.length ? (toFix().length ? `고칠 것을 적은 단계가 ${toFix().length}개 있습니다.` : '모두 확인했습니다.')
      : R.waiting ? `아직 확인하지 않은 단계가 ${left.length}개 있습니다. 모두 확인해야 주제 선정으로 넘어갑니다.`
      : ready ? `끝난 단계 가운데 ${ready}개를 아직 확인하지 않았습니다. 지금 확인해 두셔도 됩니다.` 
      : n ? '끝난 단계는 모두 확인했습니다. 나머지는 끝나는 대로 확인해 주세요.' : '단계가 끝나는 대로 확인해 주세요. 지금 하셔도, 나중에 하셔도 됩니다.';
    const bad = !S.finished && (left.length > 0 && (R.waiting || ready > 0));
    const bar = steps().map((id, i) => `<button class="${finished(id) ? 'fc-' + SAY[stateOf(id)][1] : ''}" data-fc="see" data-id="${id}" ${finished(id) ? '' : 'disabled'} title="${i + 1}. ${esc(step(id).name)}: ${finished(id) ? SAY[stateOf(id)][0] : '진단 전'}" aria-label="${i + 1}번 ${esc(step(id).name)}">${i + 1}</button>`).join('');
    const asked = S.steps.findIndex(s => s.status === 'ask');
    const button = S.finished ? '' : asked >= 0 && asked !== at ? `<button class="fcb fix on r" data-fc="see" data-id="${S.steps[asked].id}">질문에 답하기</button>` : R.waiting || realFixes().length ? `<button class="fcb r" data-fc="open">${R.waiting ? '최종 확인 열기' : '고친 것 보기'}</button>` : '';
    return `<div class="fcs ${bad ? 'bad' : ''}" role="status"><span>확인 <b class="n">${n}/${R.total}</b></span><span class="bar">${bar}</span><span class="m">${text}</span>${button}</div>`;
  }
  const realFixes = () => S.review.fixes.filter(f => f.kind !== 'note');
  const toFix = () => steps().filter(id => stateOf(id) === 'fix');

  function stepBox(id) {
    const s = stateOf(id);
    return `<div class="fcx ${DONE.includes(s) ? '' : 'bad'}"><div class="h"><b>이 단계의 결과가 맞나요?</b>${pair(id, 'step')}${tag(id)}</div>${box(id, 'step')}${error ? `<p class="fc-t bad" role="alert">${esc(error)}</p>` : ''}</div>`;
  }
  const fixLine = (f, undo, busy) => `<div class="fcp ${f.why_not ? 'no' : skipped.has(f.about) && !undo ? 'off' : ''}"><p><b>${esc(f.title)}</b></p>${f.kind === 'note' ? `<div class="ba"><p>${esc(f.value)}</p>${undo ? `<button class="fcb" data-fc="undo" data-about="${esc(f.about)}" ${busy ? 'disabled' : ''}>전하지 않기</button>` : ''}</div>`
    : f.why_not ? `<p>${esc(f.after || f.value)}</p><p class="fc-t bad">고칠 수 없습니다: ${esc(f.why_not)}</p>`
    : `<div class="ba"><span>${esc(f.before || '모름')}</span>→<span class="to">${esc(f.after)}</span>${undo ? `<button class="fcb" data-fc="undo" data-about="${esc(f.about)}" ${busy ? 'disabled' : ''}>이 수정 취소</button>` : `<button class="fcb" data-fc="skip" data-about="${esc(f.about)}" aria-pressed="${skipped.has(f.about)}">${skipped.has(f.about) ? '다시 넣기' : '잘못 읽음, 빼기'}</button>`}</div>`}</div>`;

  function popup() {
    const R = S.review, left = unchecked(), n = R.total - left.length, busy = working(), plan = R.plan, real = plan.filter(f => f.kind !== 'note'), told = plan.filter(f => f.kind === 'note');
    const changed = steps().filter(id => stateOf(id) === 'changed').length, fixes = S.review.fixes, fixable = real.filter(f => !f.why_not && !skipped.has(f.about)).length;
    const reading = plan.length > 0 && !rewriting;
    let body, foot, lead;
    if (!R.waiting) {
      lead = '고친 것을 거두면 고치기 전의 답으로 다시 진단합니다.';
      body = fixes.map(f => fixLine(f, true, busy)).join('');
      foot = '';
    } else if (reading) {
      lead = '적으신 글을 이렇게 읽었습니다. 맞는지 봐 주세요. 아직 고치지 않았습니다.';
      body = real.map(f => fixLine(f)).join('') + `<h3>적으신 그대로 2·3단계에도 전합니다</h3>` + told.map(f => fixLine(f)).join('');
      foot = `<button class="fcb" data-fc="rewrite">다시 적기</button><button class="fcb go" data-fc="apply" ${busy ? 'disabled' : ''}>${esc(busy) || (fixable ? `맞습니다. ${fixable}개를 고칩니다` : '맞습니다. 적은 말만 전합니다')}</button>`;
    } else {
      lead = changed ? `결과가 바뀐 단계가 ${changed}개 있습니다. 다시 확인해 주세요.` : '단계마다 결과가 맞는지 골라 주세요. 단계 이름을 누르면 그 결과를 볼 수 있습니다.';
      body = steps().map((id, i) => `<div class="fcl"><div class="h"><span class="no fc-${SAY[stateOf(id)][1]}">${i + 1}</span><button class="nm" data-fc="see" data-id="${id}"><u>${esc(step(id).name)}</u><small>${tag(id)}</small></button>${pair(id, 'pop')}</div>${box(id, 'pop')}</div>`).join('')
        + (fixes.length ? `<h3>지금까지 고친 것과 2·3단계에 전하는 말</h3>${fixes.map(f => fixLine(f, true, busy)).join('')}` : '');
      const k = toFix().length;
      foot = left.length ? `<button class="fcb go bad" disabled>아직 ${left.length}개를 확인하지 않았습니다 (${n}/${R.total})</button>`
        : k ? `<button class="fcb go" data-fc="read" ${busy ? 'disabled' : ''}>${esc(busy) || `고칠 것 ${k}개 모아서 고치기`}</button>`
        : `<button class="fcb go" data-fc="pass" ${busy ? 'disabled' : ''}>${esc(busy) || '주제 선정으로 넘어가기'}</button>`;
    }
    return `<div class="in"><header><h2>최종 확인 ${n}/${R.total}</h2><p>${lead}</p></header><div class="body">${body}</div><footer>${error || S.notice && !busy ? `<span class="fc-t bad" role="alert">${esc(error || S.notice)}</span>` : ''}<button class="fcb" data-fc="close">닫고 결과 보기</button>${foot}</footer></div>`;
  }

  /* 상태가 같으면 다시 그리지 않는다. 쓰는 중인 글은 열쇠에 넣지 않는다 */
  const keyOf = (...more) => JSON.stringify([S.steps.map(s => s.status), S.review, steps().map(stateOf), S.stopped, S.notice, S.finished, working(), rewriting, [...skipped], error, ...more], (k, v) => k === 'note' || k === 'seen' ? undefined : v);
  function draw(state, index) {
    S = state; at = index;
    const top = document.getElementById('s1-checks');
    if (!S || !top) { hide(); return }
    if (S.review.waiting && !waited) open = true;  // 주제 앞의 단계가 모두 끝나면 한 번 저절로 연다
    if (waited && !S.review.waiting) {
      open = false;
      for (const id of Object.keys(notes)) if (S.review.steps[id].note === notes[id].trim()) delete notes[id];  // 저장되지 않은 글은 남긴다
    }
    waited = S.review.waiting;
    put(top, strip(), keyOf(at));
    const now = S.steps[at], shown = now && now.status === 'done' && S.review.steps[now.id] && !S.finished;
    put(document.getElementById('s1-check'), shown ? stepBox(now.id) : '<span></span>', keyOf(now && now.id));
    const pop = document.getElementById('s1-final');
    if (open && !covered() && (S.review.waiting || realFixes().length) && !S.finished) {
      put(pop, popup(), keyOf('pop'));
      if (!pop.open) pop.showModal();
    } else if (pop.open) pop.close();
  }

  /* 그릴 자리가 사라졌으면 팝업만 남아 다음 화면을 덮지 않게 한다 */
  function hide() {
    const pop = document.getElementById('s1-final');
    if (pop && pop.open) pop.close();
  }
  function press(e) {
    const b = e.target.closest && e.target.closest('[data-fc]');
    if (!b || b.disabled) return;
    const {fc, id, about, where} = b.dataset;
    if (fc === 'ok') save(id, 'ok');
    if (fc === 'fix') save(id, 'fix').then(() => { const t = document.getElementById(`fc-${where}-${id}`); if (t) t.focus() });
    if (fc === 'see') { open = false; see(S.steps.findIndex(s => s.id === id)) }
    if (fc === 'open' || fc === 'close') { open = fc === 'open'; error = ''; draw(S, at) }
    if (fc === 'rewrite') { rewriting = true; draw(S, at) }
    if (fc === 'read') { rewriting = false; skipped.clear(); ask({do: 'review'}, '적으신 글을 읽고 있습니다.') }
    if (fc === 'skip') { skipped.has(about) ? skipped.delete(about) : skipped.add(about); draw(S, at) }
    if (fc === 'apply') ask({do: 'apply', skip: [...skipped]}, '고치고 있습니다.');
    if (fc === 'pass') ask({do: 'pass'}, '주제로 넘어가고 있습니다.');
    if (fc === 'undo') ask({do: 'undo', about}, '거두고 있습니다.');
  }
  function write(e) {
    const id = e.target.dataset && e.target.dataset.note;
    if (!id) return;
    notes[id] = e.target.value;
    clearTimeout(timers[id]);
    timers[id] = setTimeout(() => save(id, 'fix'), 700);
  }
  function start(use) {
    ({act, mark, see, covered} = use);
    if (ready) return;
    ready = true;
    document.body.insertAdjacentHTML('beforeend', '<dialog class="s1 fcd" id="s1-final" aria-label="최종 확인"></dialog>');
    document.getElementById('s1-final').addEventListener('cancel', () => { open = false });  // Esc 로 닫은 것. 스스로 닫을 때 늦게 오는 close 로는 끄지 않는다
    document.addEventListener('click', press);
    document.addEventListener('input', write);
  }
  function clear() {
    Object.values(timers).forEach(clearTimeout);
    S = null; notes = {}; picked = {}; timers = {}; drawn = {}; open = waited = rewriting = false; skipped.clear(); sent = null; error = '';
    hide();
  }
  /* 왼쪽 단계 목록에 적을 말 */
  function label(state, id) {
    S = state;
    if (!S.review.steps[id] || !finished(id) || S.finished) return '';
    const [text, tone] = SAY[stateOf(id)];
    return `<small class="${tone}">${text}</small>`;
  }
  return {open: start, draw, label, hide, clear};
})();
