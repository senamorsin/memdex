'use strict';
const $ = id => document.getElementById(id);
const icon = id => '<svg aria-hidden="true"><use href="#'+id+'"/></svg>';
const digit = n => String(n).padStart(2, '0');
const selected = () => section.items[index];
const filled = m => Object.values(m.scores).filter(v => v !== null).length;
const count = () => section.items.filter(m => m.complete).length;
let section, code, index, opening, moving = false;
let timer, saving, dirty = false, conflict = false;
const tabs = {
  set(k,v) { try { sessionStorage.setItem(k, JSON.stringify(v)); } catch {} },
  get(k) { try { return JSON.parse(sessionStorage.getItem(k)); } catch { return null; } },
  del(k) { try { sessionStorage.removeItem(k); } catch {} },
};

async function request(path, options = {}) {
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), 9000);
  try {
    const reply = await fetch('/api/sections'+path, {...options, signal:controller.signal});
    if (!reply.ok) throw new Error(String(reply.status));
    return await reply.json();
  } finally { clearTimeout(timeout); }
}

// The faces distinguish the five sections without requiring a name.
function face(n) {
  const eyes = [
    '<path d="M29 34v6m22-6v6" stroke-width="6"/>',
    '<path d="M22 39q6-10 13 0m10 0q6-10 13 0"/>',
    '<circle cx="30" cy="36" r="5" fill="#fff"/><circle cx="50" cy="36" r="5" fill="#fff"/>',
    '<path d="m23 33 11 5-11 3m29-7v6"/>',
    '<path d="M17 33q3 27 20 9l2-7h4q9 23 19-2Z" fill="currentColor"/>'
  ];
  const mouths = ['M27 50Q39 65 54 49','M30 50q11 17 20 0Z','M37 53a4 5 0 1 0 8 0a4 5 0 1 0-8 0','M32 55q13 4 20-7','M33 53q8 6 16 0'];
  return '<svg class="face" viewBox="0 0 80 80" aria-hidden="true"><circle cx="40" cy="40" r="34"/>'+eyes[n-1]+'<path d="'+mouths[n-1]+'"/></svg>';
}
async function lobby() {
  $('lobbyError').textContent = '';
  $('refresh').hidden = true;
  try {
    const entries = await request('');
    if (section) return;
    $('members').replaceChildren(...entries.map(({number, done}) => {
      const btn = document.createElement('button');
      btn.className = 'member';
      btn.innerHTML = face(number)+'<span class="memberDetails"><strong>Участник '+number+
        '</strong><progress value="'+done+'" max="50"></progress><small>'+done+' из 50</small></span>'+icon('arrow');
      btn.onclick = () => ask(number);
      return btn;
    }));
  } catch {
    $('lobbyError').textContent = 'Не удалось загрузить разделы. Проверь подключение к Wi-Fi.';
    $('refresh').hidden = false;
  }
}
function ask(n, error='') {
  opening = n;
  $('entryTitle').textContent = 'Участник '+n;
  $('pin').value = '';
  $('pinError').textContent = error;
  if (!$('entry').open) $('entry').showModal();
  $('pin').focus();
}
async function enter(n, pin) {
  try {
    section = await request('/'+n, {headers:{'X-Participant-Code':pin}});
  } catch (e) {
    const message = {'403':'Код не подходит. Проверь номер раздела и код.', '429':'Слишком много попыток. Подожди минуту.'};
    ask(n, message[e.message] || 'Сервер недоступен. Проверь Wi-Fi и попробуй снова.');
    return;
  }
  code = pin;
  tabs.set('humorAccess',[n, pin]);
  $('entry').close();
  $('lobby').hidden = true;
  $('work').hidden = $('homeButton').hidden = $('status').hidden = false;
  $('mode').textContent = 'Участник '+n;
  const draft = tabs.get('humorDraft'+n);
  const position = section.items.findIndex(m => m.id === draft?.id);
  const pending = section.items.findIndex(m => !m.complete);
  const recent = tabs.get('humorPosition'+n);
  const start = position >= 0 ? position : section.items[recent] ? recent : Math.max(0, pending);
  if (position >= 0 && draft.version === section.items[position].version) {
    Object.assign(section.items[position], draft);
    render(position);
    edit();
  } else {
    tabs.del('humorDraft'+n);
    render(start);
    if (pending === -1) summary();
  }
}
$('enter').onsubmit = async ev => {
  ev.preventDefault();
  const button = $('enter').querySelector('button');
  button.disabled = true;
  await enter(opening, $('pin').value);
  button.disabled = false;
};
$('refresh').onclick = lobby;
async function home(event) {
  event?.preventDefault();
  if (moving || (section && !(await flush()))) return;
  tabs.del('humorAccess');
  location.replace('/');
}
$('brand').onclick = $('homeButton').onclick = home;
document.querySelectorAll('dialog').forEach(dialog => {
  dialog.querySelector('.close').onclick = () => dialog.close();
  dialog.addEventListener('click', e => { if (e.target === dialog) dialog.close(); });
});

function criterion(key, [name, question], item) {
  const box = document.createElement('fieldset');
  box.innerHTML = '<legend>'+name+'</legend><p id="q-'+key+'">'+question+
    '</p><details><summary>'+icon('comment')+'<span>Пояснить</span></summary>'+
    '<textarea rows="2" maxlength="1000" placeholder="Почему такая оценка?"></textarea></details>';
  box.setAttribute('aria-describedby', 'q-'+key);
  const scale = document.createElement('div');
  scale.className = 'scale';
  for (let i=0; i<=10; ++i) {
    const label = document.createElement('label');
    label.innerHTML = '<input type="radio" name="'+key+'" value="'+i+'"><span>'+i+'</span>';
    const radio = label.firstChild;
    radio.checked = item.scores[key] === i;
    radio.onchange = () => { item.scores[key] = i; edit(); };
    scale.append(label);
  }
  const details = box.querySelector('details');
  const note = details.querySelector('textarea');
  note.setAttribute('aria-label','Пояснение к оценке «'+name+'»');
  note.value = item.notes[key] || '';
  details.open = Boolean(note.value);
  const mark = () => {
    details.classList.toggle('hasNote', Boolean(note.value));
    details.querySelector('span').textContent = note.value ? 'Пояснение' : 'Пояснить';
  };
  mark();
  note.oninput = () => {
    if (note.value) item.notes[key] = note.value;
    else delete item.notes[key];
    mark();
    edit(450);
  };
  box.insertBefore(scale, details);
  return box;
}

function render(at) {
  index = at;
  const item = selected();
  tabs.set('humorPosition'+section.number, index);
  $('current').textContent = 'Мем '+digit(index+1)+' / 50';
  $('photo').alt = 'Мем '+(index+1);
  $('broken').hidden = true;
  $('photo').src = '/'+item.image;
  $('criteria').replaceChildren(...Object.entries(section.criteria).map(([k,v])=>criterion(k,v,item)));
  $('explanation').value = item.explanation;
  $('back').disabled = index === 0;
  $('message').hidden = true;
  $('status').textContent = item.version ? 'Сохранено' : 'Новая анкета';
  $('status').className = '';
  update();
  window.scrollTo(0,0);
}
function update() {
  const m = selected(), answered = filled(m);
  m.complete = answered === 8;
  $('counter').textContent = answered+' / 8';
  $('counter').classList.toggle('all', m.complete);
  $('total').textContent = count()+' из 50 готово';
  $('progress').value = count();
  $('skip').hidden = m.complete;
  $('next').disabled = !m.complete;
  $('next').querySelector('span').textContent = (count() === 50 || index === 49) ? 'К итогам' : 'Дальше';
}
function snapshot() {
  const {id, version, scores, notes, explanation} = selected();
  return {id, version, scores, notes, explanation};
}
function edit(delay=100) {
  dirty = true;
  tabs.set('humorDraft'+section.number, snapshot());
  update();
  if (conflict) return;
  $('status').textContent = 'Сохраняю…';
  clearTimeout(timer);
  timer = setTimeout(flush, delay);
}
$('explanation').oninput = () => { selected().explanation = $('explanation').value; edit(450); };
async function commit() {
  const item = selected();
  while (dirty) {
    const body = JSON.stringify(snapshot());
    try {
      const result = await request('/'+section.number+'/'+item.position, {
        method:'PUT', keepalive:true,
        headers:{'X-Participant-Code':code, 'Content-Type':'application/json'}, body
      });
      // Changes made while the previous revision was in flight are sent next.
      dirty = JSON.stringify(snapshot()) !== body;
      item.version = result.version;
      if (dirty) tabs.set('humorDraft'+section.number, snapshot());
    } catch (e) {
      conflict = e.message === '409';
      $('message').querySelector('span').textContent = conflict ?
        'Ответ изменён в другой вкладке. Скопируй свои правки и загрузи сохранённую версию.' :
        'Ответ пока не сохранён. Проверь Wi-Fi и повтори.';
      $('retry').textContent = conflict ? 'Загрузить' : 'Повторить';
      $('message').hidden = false;
      $('status').textContent = 'Не сохранено';
      $('status').className = 'error';
      return false;
    }
  }
  tabs.del('humorDraft'+section.number);
  $('message').hidden = true;
  $('status').textContent = 'Сохранено';
  $('status').className = 'ok';
  return true;
}
function flush() {
  clearTimeout(timer);
  if (conflict) return Promise.resolve(false);
  if (!saving && dirty) saving = commit().finally(() => { saving = null; });
  return saving || Promise.resolve(true);
}
$('retry').onclick = () => {
  if (!conflict) return flush();
  if (confirm('Загрузить ответ с сервера? Несохранённые изменения в этой вкладке будут потеряны.')) {
    dirty = false;
    tabs.del('humorDraft'+section.number);
    location.reload();
  }
};
window.addEventListener('online', flush);
document.addEventListener('visibilitychange', () => { if(document.hidden) flush(); });
window.addEventListener('pagehide', flush);
window.addEventListener('beforeunload', e => { if(dirty) { flush(); e.preventDefault(); e.returnValue = true; } });

async function move(to) {
  if (moving || to < 0) return;
  moving = true;
  try {
    if (!(await flush())) return;
    if (to >= section.items.length) summary();
    else render(to);
  } finally { moving = false; }
}
function summary() {
  const done = count(), complete = done === 50;
  $('summaryTitle').textContent = complete ? 'Все 50 мемов оценены!' : 'Готово '+done+' из 50';
  $('summaryText').textContent = complete ? 'Все 400 оценок сохранены. Можно закрыть страницу или проверить свои ответы.' :
    'Ответы сохранены. Можно вернуться к пропущенным мемам.';
  $('resume').textContent = complete ? 'Проверить ответы' : 'К пропущенным';
  $('resume').onclick = () => {
    $('summary').close();
    if (complete) picker();
    else move(section.items.findIndex(m => !m.complete));
  };
  $('summary').showModal();
}
function picker() {
  $('numbers').replaceChildren(...section.items.map((m,i) => {
    const b = document.createElement('button');
    b.textContent = i+1;
    b.className = m.complete ? 'all' : (filled(m) || m.explanation || Object.keys(m.notes).length) ? 'started' : '';
    b.setAttribute('aria-label','Мем '+(i+1)+', оценок '+filled(m)+' из 8');
    if(i===index) b.setAttribute('aria-current','true');
    b.onclick = () => { $('picker').close(); move(i); };
    return b;
  }));
  $('picker').showModal();
}
$('jump').onclick = picker;
$('next').onclick = () => move(count() === 50 ? 50 : index+1);
$('skip').onclick = () => move(index+1);
$('back').onclick = () => move(index-1);
$('photo').onerror = () => { $('broken').hidden = false; };
$('reloadImage').onclick = () => { $('broken').hidden = true; $('photo').src = '/'+selected().image; };
$('picture').onclick = $('peek').onclick = () => {
  $('zoom').querySelector('img').src = $('photo').src;
  $('zoom').showModal();
};
$('zoom').querySelector('img').onclick = () => $('zoom').close();

function start() {
  const match = location.hash.match(/^#([1-5])-([0-9]{6})$/);
  if (location.hash) history.replaceState(null,'','/');
  const access = match ? [Number(match[1]),match[2]] : tabs.get('humorAccess');
  lobby();
  if (access) enter(...access);
}
window.addEventListener('hashchange', () => { if (!dirty) location.reload(); });
start();
