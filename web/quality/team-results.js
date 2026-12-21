'use strict'

const $ = selector => document.querySelector(selector)
const num = n => n.toLocaleString('ru-RU')
const percent = n => n == null ? '—' : n.toLocaleString('ru-RU', {style:'percent',maximumFractionDigits:1})
const metric = n => n == null ? '—' : n.toLocaleString('ru-RU', {minimumFractionDigits:3, maximumFractionDigits:3})
const names = {
  constant:'Всегда «нет»', v2:'Модель v2', mistral:'Изображение · Mistral',
  ocr_raw:'Исходный OCR', ocr_clean:'Очищенный OCR', combined_raw:'Mistral + исходный OCR', combined:'Mistral + очищенный OCR', svm:'SVM · изображение и очищенный OCR'
}

function progress(values) {
  const count = values.reduce((a,b) => a+b, 0)
  $('#count').textContent = 'Пройдено ' + num(count) + ' из 1 000'
  $('#people').replaceChildren(...values.map((n,i) => {
    const row = document.createElement('div')
    row.className = 'measure'
    const name = document.createElement('span')
    name.textContent = 'Участник ' + (i+1)
    const bar = document.createElement('progress')
    bar.setAttribute('aria-label', name.textContent)
    bar.max = 200
    bar.value = n
    const label = document.createElement('b')
    label.textContent = n + ' / 200'
    row.append(name, bar, label)
    return row
  }))
  $('#progress').hidden = false
  $('#summary').textContent = count === 1000
    ? 'Все анкеты пройдены. Ждём итогов расчёта. Страница обновится автоматически.'
    : 'Сравнение моделей появится, когда все пройдут анкеты и завершится расчёт. Прогресс обновляется каждые 10 секунд.'
}

function heading(row, text, scope='row') {
  const cell = document.createElement('th')
  cell.scope = scope
  cell.textContent = text
  row.append(cell)
}

function showAgreement({memes, unanimous, four_one, three_two, pairs, models}, total) {
  const all = models.find(row => !row.excluded.length)
  if (!all) return
  const people = [1,2,3,4,5]
  $('#sharedSample').textContent = 'Общих мемов — ' + num(memes) + '. Единогласных решений — ' +
    num(unanimous) + ', с перевесом 4 к 1 — ' + num(four_one) + ', с перевесом 3 к 2 — ' + num(three_two) + '.'
  const matrix = $('#pairMatrix')
  const header = matrix.tHead.insertRow()
  for (const id of ['№', ...people]) heading(header, id, 'col')
  for (const i of people) {
    const row = matrix.tBodies[0].insertRow()
    heading(row, i)
    for (const j of people) {
      const cell = row.insertCell()
      const value = i === j ? null : pairs.find(({pair}) => pair.includes(i) && pair.includes(j))?.agreement
      cell.textContent = percent(value)
      if (value != null) cell.style.backgroundColor = 'rgb(163 154 255 / ' + Math.max(0, 3 * (value - .4)) + ')'
    }
  }
  const labels = {match:'Совпадение ответов в парах', fleiss:'Каппа Флейса', v2:'ROC AUC v2', train:'ROC AUC после коррекции v2'}
  const controls = $('#omit .tabs')
  const toggles = people.map(id => {
    const button = document.createElement('button')
    button.textContent = id
    button.setAttribute('aria-label', 'Исключить участника ' + id)
    button.setAttribute('aria-pressed', 'false')
    button.onclick = () => {
      button.setAttribute('aria-pressed', button.getAttribute('aria-pressed') !== 'true')
      render()
    }
    return button
  })
  controls.replaceChildren(...toggles)
  function render() {
    const excluded = people.filter(i => toggles[i-1].getAttribute('aria-pressed') === 'true')
    const selected = models.find(row => row.excluded.length === excluded.length &&
      row.excluded.every(id => excluded.includes(id)))
    toggles.forEach((button,k) => { button.disabled = excluded.length === 2 && !excluded.includes(k+1) })
    for (const row of matrix.rows) {
      for (const cell of row.cells) {
        cell.classList.toggle('omitted', excluded.includes(row.rowIndex) || excluded.includes(cell.cellIndex))
      }
    }
    $('#without').textContent = excluded.length ? 'Без ' + excluded.join(' и ') : 'Выбор'
    const body = $('#subsetScores tbody')
    body.replaceChildren()
    for (const [key,label] of Object.entries(labels)) {
      const row = body.insertRow()
      heading(row, label)
      const format = key === 'match' ? percent : metric
      row.insertCell().textContent = format(all[key])
      row.insertCell().textContent = excluded.length && selected ? format(selected[key]) : '—'
    }
    const range = selected?.delta_ci95
    $('#trainInterval').textContent = excluded.length && range
      ? 'По сравнению с обучением на всех ответах ROC AUC изменилась на ' + metric(selected.train - all.train) +
        '. 95%-й интервал от ' + metric(range[0]) + ' до ' + metric(range[1]) +
        ' рассчитан для этого выбора, без поправки на перебор групп.'
      : 'Выберите номера участников для сравнения с полной группой.'
  }
  $('#subsetMethod').textContent = 'Первые три строки описывают выбранную группу на ' + num(memes) +
    ' общих мемах. Каппа Флейса равна нулю при случайном совпадении и единице при полном согласии. ' +
    'В последней строке модель училась корректировать прогноз v2 по картинке и тексту на ответах выбранной группы. ' +
    'Проверяли каждый раз на всех пятерых, всего ' + num(total) + ' мемов.'
  render()
  $('#agreement').hidden = false
}

function comparison({vlm, ranking}) {
  const {auc, delta_ci95:[lo, hi]} = vlm
  const labels = {v2:'Модель v2', zero:'Без примеров', strict:'4 + 4 примера', five:'5 + 5 примеров', mixed:'5 + 5 и v2'}
  $('#visionSample').textContent = 'Мемов в сравнении — ' + num(vlm.memes) + ', оценок — ' + num(vlm.votes) +
    '. Для всех вариантов исключили десять мемов, которые служили примерами для Qwen.'
  const best = Math.max(...Object.values(auc))
  $('#visionScores').replaceChildren(...Object.entries(labels).map(([key,label]) => {
    const item = document.createElement('div')
    const term = document.createElement('dt')
    const score = document.createElement('dd')
    term.textContent = label
    score.textContent = metric(auc[key])
    if (auc[key] === best) item.className = 'picked'
    item.append(term, score)
    return item
  }))
  const delta = auc.five - auc.v2
  $('#difference').textContent = 'Разница между Qwen (5 + 5) и v2 составила ' +
    (delta > 0 ? '+' : '') + metric(delta) + '. Парный 95%-й доверительный интервал от ' +
    metric(lo) + ' до ' + metric(hi) + '.' +
    (lo <= 0 && hi >= 0 ? ' Уверенно выделить победителя в этой паре пока нельзя.' : '')
  const {development, holdout} = ranking
  $('#rankingTest').textContent = 'Отдельно проверили ансамбль без Qwen. Число методов — ' + num(ranking.methods) +
    '. При подборе (n = ' + num(development.memes) + ') ROC AUC ансамбля составила ' +
    metric(development.blend) + ', у v2 — ' + metric(development.v2) + '. На отложенной выборке (n = ' +
    num(holdout.memes) + ') у ансамбля ' + metric(holdout.blend) + ', у v2 — ' + metric(holdout.v2) + '.'
  $('#comparison').hidden = false
}

function showWeights(weights, total) {
  $('#weightSample').textContent = 'Средняя ROC AUC по результатам ' + num(weights.repeats) +
    ' повторов пятикратной кросс-валидации. Если рассчитать веса по каппе на всех общих мемах, меняются оценки ' +
    num(weights.changed) + ' из ' + num(total) + ' мемов. При пороге 0,5 меняется ' + num(weights.flipped) + ' решений.'
  const body = $('#weights tbody')
  body.replaceChildren()
  const format = new Intl.NumberFormat('ru-RU', {minimumFractionDigits:4, maximumFractionDigits:4})
  const labels = {image:'Изображение', ridge_joint:'Изображение и текст', prior_joint:'Поправка к v2'}
  for (const [key,label] of Object.entries(labels)) {
    const row = body.insertRow()
    heading(row, label)
    for (const name of ['equal','agreement','kappa']) row.insertCell().textContent = format.format(weights[key][name])
  }
  $('#weights').hidden = false
  if (location.hash === '#weights') $('#weights').open = true
}

function report({completed_at, evaluation:e, cleaning:c, comparison:extra, agreement, weighting}) {
  const date = new Date(completed_at).toLocaleString('ru-RU', {dateStyle:'long', timeStyle:'short'})
  $('#summary').textContent = 'Результаты зафиксированы ' + date + '. Последующие правки в отчёт не входят.'
  $('#sample').textContent = 'Оценок юмора — ' + num(e.votes) + '. После объединения копий учтено ' + num(e.n) +
    ' оценок по ' + num(e.groups) + ' группам. Исключено противоречивых пар — ' + num(e.conflicts) +
    '. Доля «да» с учётом весов — ' + percent(e.rate) + '.'
  $('.tableWrap').hidden = !e.folds
  const body = $('.tableWrap tbody')
  body.replaceChildren()
  for (const [key,label] of Object.entries(names)) {
    const row = e.models[key]
    if (!row) continue
    const line = body.insertRow()
    heading(line, label)
    for (const value of [metric(row.auc),metric(row.ap),percent(row.balanced_accuracy),percent(row.accuracy)]) {
      line.insertCell().textContent = value
    }
  }
  $('#method').textContent = e.folds
    ? 'Для проверки использовали одинаковые разбиения. Число блоков — ' + e.folds +
      '. Все копии одного мема и ответы на него попадали в один блок. Модели проверяли на мемах вне обучения.'
    : 'Для сравнения нужно хотя бы две группы мемов с оценками.'
  $('#catalogue').textContent = 'Из ' + num(c.source) + ' изображений выделили ' + num(c.copies) + ' повторов. Групп с копиями — ' +
    num(c.groups) + '. Уникальных мемов — ' + num(c.unique) + ', из них доступны ' + num(c.visible) +
    '. Очищено подписей — ' + num(c.cleaned_captions) + '.'
  if (e.changed_ocr != null) {
    $('#marks').textContent = 'Среди мемов для сравнения моделей очистка текста затронула ' +
      num(e.changed_ocr) + ' из ' + num(e.groups) + '. ' +
      (e.changed_ocr < 30 ? 'Этого мало, чтобы уверенно судить о влиянии водяных знаков. ' : '') +
      'Изображения сохранили без изменений.'
  }
  if (agreement) showAgreement(agreement, e.groups)
  if (agreement && weighting) showWeights(weighting, e.groups)
  if (extra) comparison(extra)
  $('#report').hidden = false
  if (['#agreement','#comparison','#weights'].includes(location.hash)) $(location.hash).scrollIntoView()
}

async function refresh() {
  const controller = new AbortController()
  const timer = setTimeout(() => controller.abort(), 8000)
  try {
    const reply = await fetch('/api/team-results', {cache:'no-store',signal:controller.signal})
    if (!reply.ok) throw Error()
    const data = await reply.json()
    progress(data.progress)
    if (data.evaluation) return report(data)
  } catch {
    $('#summary').textContent = 'Не удалось обновить отчёт. Повторим через 10 секунд.'
  } finally {
    clearTimeout(timer)
  }
  setTimeout(refresh,10000)
}
refresh()
