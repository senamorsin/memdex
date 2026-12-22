'use strict';

const $ = id => document.getElementById(id);
const stages = ['idea', 'final', 'flux'];
const names = {idea: 'Идея', final: 'Готовый мем', flux: 'Фон FLUX'};
const questions = {
  idea: 'Передают ли сцена и подпись тему? Если важная деталь темы только угадывается, выберите «Частично».',
  final: 'Узнаётся ли тема в готовом меме? Учитывайте картинку и подпись. Оценивать юмор не нужно.',
  flux: 'Сверьте объекты, действие и их связь. Если важная деталь искажена, выберите «Частично». Если основное событие отсутствует — «Мимо».',
};
const thirdRoundQuestions = {
  idea: 'Сразу понятно, как сцена и подпись передают тему? Сможет ли небольшая модель FLUX показать это в одном кадре? Если для понимания нужны объяснения или несколько кадров, выберите «Частично».',
  final: 'Узнаются ли главный герой и суть запроса без домысливания? Оценивайте картинку вместе с подписью. Юмор оценивать не нужно.',
  flux: 'Сверьте героя, действие и обстановку с описанием сцены. Мелкие отличия допустимы. Учитывайте указанную профессию, но не требуйте конкретных аксессуаров, если их не упомянули.',
};
const buttons = [...document.querySelectorAll('[data-score]')];
const section = (id, show) => { $(id).hidden = !show; };
function node(tag, text, cls) {
  const item = document.createElement(tag);
  if (text !== undefined) item.textContent = text;
  if (cls) item.className = cls;
  return item;
}

let state, current, timer, saving = false, loading = false, imageReady = false;
const withChatGPT = () => state.round === 2 || state.round === 3;
const group = task => state.items.filter(x => x.task === task);
const answered = x => x.score !== null && x.score !== undefined;
const count = task => group(task).filter(answered).length;
const openStage = () => stages.find(task => count(task) < state.total);
const pending = () => group(openStage()).find(x => !answered(x));
const available = () => state.items.filter(x => stages.slice(0, stages.indexOf(x.task)).every(s => count(s) === state.total));

async function api(url, data) {
  const options = {cache: 'no-store', signal: AbortSignal.timeout(20000)};
  if (data !== undefined) {
    options.method = 'POST';
    options.headers = {'Content-Type': 'application/json'};
    options.body = JSON.stringify(data);
  }
  const response = await fetch('/api/' + url, options);
  if (!response.ok) throw new Error(String(response.status));
  const result = await response.json();
  if (data !== undefined && !result.ok) throw new Error('Rejected');
  return result;
}

function error(text = '') {
  $('error').textContent = text;
  section('error', Boolean(text));
}

function progress() {
  const total = state.total * stages.length;
  const credits = state.finished ? total : state.items.filter(answered).length;
  $('counter').textContent = credits + ' из ' + total + ' оценок';
  section('steps', !state.finished);
  if (state.finished) return;
  const active = current?.task || openStage();
  let unlocked = true;
  $('steps').replaceChildren(...stages.map((task, i) => {
    const n = count(task);
    const button = node('button');
    const bar = node('progress');
    bar.max = state.total;
    bar.value = n;
    const items = group(task);
    button.append(node('span', (i + 1) + '. ' + names[task]), node('small', n + ' / ' + state.total), bar);
    if (task === active) button.setAttribute('aria-current', 'step');
    button.disabled = !unlocked || !items.length;
    button.onclick = () => show(items.find(x => !answered(x)) || items[0]);
    unlocked = unlocked && n === state.total;
    return button;
  }));
}

function notice(title, description, {revise = false, finish = false, retry = false} = {}) {
  current = null;
  section('waiting', false);
  section('results', false);
  section('work', false);
  section('notice', true);
  $('noticeTitle').textContent = title;
  $('note').textContent = description;
  section('revise', revise);
  section('finish', finish);
  section('retry', retry);
}

function next() {
  if (state.finished) {
    current = null;
    progress();
    if (state.comparison) {
      section('notice', false);
      section('work', false);
      section('results', true);
      results(state.comparison);
      return;
    }
    const total = state.total * stages.length;
    if (withChatGPT()) {
      notice('Ваши ответы зафиксированы', 'ChatGPT завершает проверку. Готово ' + state.judged + ' из ' + total + ' оценок. Сравнение откроется автоматически.');
      $('waiting').max = total;
      $('waiting').value = state.judged;
      section('waiting', true);
    } else {
      notice('Ваши ответы сохранены', 'Модели ещё проверяют карточки. Готово ' + state.judged + ' из ' + total + '. Сравнение откроется автоматически.');
    }
  } else {
    const candidate = pending();
    if (candidate) return show(candidate);
    if (!openStage()) {
      const description = withChatGPT()
        ? 'Сейчас можно изменить ответы. После завершения они зафиксируются. Сравнение откроется, когда вы и ChatGPT закончите разметку.'
        : 'Пока можно изменить ответы. После завершения они зафиксируются, и вы увидите сравнение, когда модели закончат проверку.';
      notice('Все карточки оценены', description, {revise:true, finish:true});
      progress();
      return;
    }
    notice('Готовим следующие карточки', 'Сейчас готово изображений ' + state.ready + ' из ' + state.total + '. Карточки появятся автоматически. Вы можете закрыть страницу и продолжить позже.', {revise:available().some(answered)});
    progress();
  }
  timer = setTimeout(refresh, 6000);
}

async function refresh() {
  if (loading || saving) return;
  clearTimeout(timer);
  loading = true;
  try {
    state = await api('state');
    error();
    loading = false;
    section('round', withChatGPT());
    $('roundNumber').textContent = 'Раунд ' + (state.round || 1);
    $('session').textContent = state.finished && state.comparison ? 'Результаты разметки' : 'Слепая разметка';
    $('roundInfo').textContent = state.finished && state.comparison
      ? 'Разметка завершена. Все оценки зафиксированы.'
      : 'Вы и ChatGPT оцениваете карточки независимо.';
    $('finish').textContent = withChatGPT() ? 'Завершить и сравнить с ChatGPT' : 'Завершить и сравнить';
    document.title = $('session').textContent + (withChatGPT() ? ' · Раунд ' + state.round : '') + ' · Memdex';
    next();
  } catch {
    section('steps', false);
    notice('Не удалось загрузить данные', 'Проверьте доступность локального сервера. Повторим запрос через несколько секунд.', {retry:true});
    timer = setTimeout(refresh, 6000);
  } finally {
    loading = false;
  }
}

function updateButtons() {
  for (const button of buttons) {
    button.disabled = !imageReady || saving;
    button.setAttribute('aria-pressed', String(current?.score === Number(button.dataset.score)));
  }
}

function show(item) {
  if (!item || loading || saving) return;
  clearTimeout(timer);
  current = item;
  error();
  section('notice', false);
  section('work', true);
  progress();
  $('work').dataset.task = item.task;
  $('back').disabled = available().indexOf(item) < 1;
  $('resume').disabled = !answered(item);
  $('resume').textContent = openStage() ? 'Продолжить →' : 'К итогу →';
  $('jump').replaceChildren(...group(item.task).map((x, i) => {
    const label = (answered(x) ? '✓ ' : '') + (i + 1) + ' из ' + state.total;
    return new Option(label, x.id, false, x === item);
  }));
  $('subject').textContent = item.task === 'flux' ? 'Описание сцены' : 'Тема запроса';
  $('topic').textContent = item.task === 'flux' ? item.prompt : item.topic;
  $('criterion').textContent = (state.round === 3 ? thirdRoundQuestions : questions)[item.task];
  $('prompt').textContent = item.task === 'idea' ? item.prompt : '';
  $('caption').textContent = item.task === 'idea' ? item.caption : '';
  $('save').textContent = answered(item) ? 'Оценка сохранена. Можно изменить.' : 'Ответ сохранится сразу после выбора.';
  imageReady = item.task === 'idea';
  section('draft', imageReady);
  section('picture', !imageReady);
  const image = node('img');
  image.id = 'image';
  image.alt = item.task === 'final' ? 'Готовый мем' : 'Фон без подписи';
  $('image').replaceWith(image);
  updateButtons();
  if (!imageReady) {
    $('imageStatus').textContent = 'Загружаем картинку…';
    image.hidden = true;
    image.onload = () => {
      if ($('image') !== image) return;
      image.hidden = false;
      imageReady = true;
      $('imageStatus').textContent = '';
      updateButtons();
    };
    image.onerror = () => {
      if ($('image') !== image) return;
      const retry = node('button', 'Загрузить ещё раз', 'light');
      retry.onclick = () => show(item);
      $('imageStatus').replaceChildren(retry);
    };
    image.src = item.image;
  }
}

async function vote(score) {
  if (loading || saving || !current || !imageReady) return;
  saving = true;
  error();
  updateButtons();
  $('save').textContent = 'Сохраняем…';
  $('jump').disabled = true;
  try {
    await api('vote', {id:current.id, score});
    current.score = score;
    saving = false;
    next();
  } catch {
    saving = false;
    $('save').textContent = 'Выберите оценку ещё раз.';
    error('Не удалось подтвердить сохранение. Повторите выбор или обновите страницу.');
    updateButtons();
  } finally {
    $('jump').disabled = false;
  }
}

async function finish() {
  if (loading || saving || state.finished || openStage()) return;
  saving = true;
  $('finish').disabled = true;
  error();
  try {
    await api('finish', {});
  } catch {
    error('Не удалось завершить разметку. Повторите попытку или обновите страницу.');
    return;
  } finally {
    saving = false;
    $('finish').disabled = false;
  }
  await refresh();
}

const format = value => Number.isFinite(value) ? value.toLocaleString('ru-RU', {maximumFractionDigits:2}) : '—';
const percent = value => Number.isFinite(value) ? format(100 * value) + '%' : '—';

function summary(task, stats) {
  const card = node('div');
  const bar = node('progress');
  bar.max = 1;
  bar.value = stats.weighted || 0;
  const title = names[task] || 'Взвешенное совпадение';
  bar.setAttribute('aria-label', task === 'overall' ? title : 'Взвешенное совпадение · ' + title);
  card.append(node('strong', title), node('p', stats.model),
    node('b', percent(stats.weighted)), bar,
    node('p', 'Точно — ' + percent(stats.exact / stats.total) + ' (' + stats.exact + ' из ' + stats.total + ')'));
  if (task !== 'overall') {
    card.append(node('p', 'Разница в 1 балл — ' + stats.near), node('p', 'В 2 балла — ' + stats.opposite));
  }
  card.append(node('p', 'MAE — ' + format(stats.mae)),
    node('p', 'Каппа Коэна — ' + format(stats.kappa)),
    node('p', 'Взвешенная каппа — ' + format(stats.weighted_kappa)));
  if (stats.matrix) {
    const details = node('details');
    const table = node('table');
    const head = node('tr');
    head.append(...['Вы ↓  ИИ →',0,1,2].map(label => node('th', label)));
    table.append(head);
    stats.matrix.forEach((row, i) => {
      const tr = node('tr');
      tr.append(node('th', i), ...row.map((n,j) => node('td', n, i === j ? 'same' : Math.abs(i-j) === 1 ? 'near' : '')));
      table.append(tr);
    });
    details.append(node('summary', 'Матрица оценок'), table);
    card.append(details);
  }
  return card;
}

function results(comparison) {
  const paired = withChatGPT() && Boolean(comparison.qwen);
  const primary = comparison;
  const local = comparison.qwen;
  section('judges', paired);
  section('refreshScores', withChatGPT() && !paired);
  $('refreshScores').onclick = () => location.reload();
  if (paired) {
    for (const [id, label, data] of [['chatgpt','ChatGPT',primary], ['qwen','Qwen',local]]) {
      $(id).replaceChildren(node('span', label), node('strong', percent(data.overall.weighted)));
      $(id).onclick = () => select(id);
    }
  }
  let selected, judge;
  function select(id) {
    selected = id === 'qwen' ? local : primary;
    judge = id === 'qwen' ? 'Qwen' : withChatGPT() ? 'ChatGPT' : 'локальные модели';
    $('chatgpt').setAttribute('aria-pressed', String(id === 'chatgpt'));
    $('qwen').setAttribute('aria-pressed', String(id === 'qwen'));
    const overall = selected.overall;
    const weights = node('div', undefined, 'weights');
    weights.append(node('h2','Как считается совпадение'), node('p','Каждой паре оценок даём вес от 0 до 1. Средний вес переводим в проценты.'));
    for (const [weight,label,n] of [['1','Одинаковые баллы',overall.exact],
      ['0,5','Разница в 1 балл',overall.near],['0','Разница в 2 балла',overall.opposite]]) {
      const line = node('div');
      line.append(node('b',weight),node('span',label),node('strong',n + ' из ' + overall.total));
      weights.append(line);
    }
    $('agreement').replaceChildren(summary('overall',{...overall, model:'Вы и ' + judge}), weights);
    $('stats').replaceChildren(...stages.map(t => summary(t, selected[t])));
    list();
  }
  function list() {
    const expanded = new Set([...$('rows').querySelectorAll('details[open]')].map(el => el.dataset.topic));
    $('rows').replaceChildren();
    for (const row of selected.rows) {
      const diff = stages.filter(t => row[t].model !== row[t].human);
      if ($('different').checked && !diff.length) continue;
      const details = node('details');
      details.dataset.topic = row.topic;
      details.open = expanded.has(row.topic);
      const heading = node('summary', row.topic);
      heading.append(node('span', diff.length ? 'Расхождений — ' + diff.length : 'Все оценки совпали'));
      const pair = node('div', undefined, 'pair');
      for (const [url, label] of [[row.image,'Готовый мем'], [row.background,'Фон FLUX']]) {
        const figure = node('figure');
        const image = node('img');
        image.loading = 'lazy';
        image.alt = label;
        image.src = url;
        figure.append(image, node('figcaption', label));
        pair.append(figure);
      }
      details.append(heading, node('p', row.prompt), node('p', '«' + row.caption + '»'), pair);
      for (const task of stages) {
        const mark = row[task];
        const block = node('div', undefined, 'mark' + (diff.includes(task) ? ' mismatch' : ''));
        const label = withChatGPT() ? selected[task].model : 'модель';
        block.append(node('strong', names[task] + ' · вы ' + mark.human + ' · ' + label + ' ' + mark.model));
        if (mark.evidence) block.append(node('p', mark.evidence));
        details.append(block);
      }
      $('rows').append(details);
    }
    const shown = $('rows').children.length;
    $('shown').textContent = (withChatGPT() ? judge + ' · ' : '') +
      (shown ? 'Показано тем — ' + shown + ' из ' + selected.rows.length : 'Все оценки совпали.');
  }
  $('different').onchange = list;
  select(withChatGPT() ? 'chatgpt' : 'original');
}

for (const button of buttons) button.onclick = () => vote(Number(button.dataset.score));
$('jump').onchange = event => {
  event.target.blur();
  show(group(current.task).find(item => String(item.id) === event.target.value));
};
$('back').onclick = () => {
  const cards = available();
  show(cards[cards.indexOf(current) - 1]);
};
$('resume').onclick = () => { if (!saving && !loading) next(); };
$('revise').onclick = () => { if (!loading) show(available().find(answered)); };
$('finish').onclick = finish;
$('retry').onclick = refresh;
document.addEventListener('keydown', e => {
  if (!current || e.repeat || e.altKey || e.ctrlKey || e.metaKey || e.target.matches('select')) return;
  if (['0','1','2'].includes(e.key)) {
    e.preventDefault();
    vote(Number(e.key));
  } else if (e.key === 'ArrowLeft') {
    e.preventDefault();
    $('back').click();
  }
});
refresh();
