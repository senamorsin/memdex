'use strict'
const $ = selector => document.querySelector(selector)
const num = n => n.toLocaleString('ru-RU')
const percent = (n, total) => total ? (n / total).toLocaleString('ru-RU', {
  style: 'percent', maximumFractionDigits: 1
}) : '—'
const labels = {
  profanity:'Мат', sexual:'Сексуальная тематика', drugs:'Наркотики',
  violence:'Насилие', selfharm:'Самоповреждение', alcohol:'Алкоголь',
  tobacco:'Табак', gambling:'Азартные игры', hate:'Ненависть к группам людей',
  marker:'Исходная отметка 18+', age_marker:'Возрастная пометка',
  previous_hold:'Ранее отправлены на проверку', visual:'Сигнал визуального классификатора',
  ocr_uncertain:'Низкая уверенность распознавания', ocr_error:'Ошибка распознавания текста',
  visual_missing:'Нет визуальной оценки', visual_judge_error:'Ошибка проверки изображения',
  description_error:'Ошибка описания'
}

function element(tag, text) {
  const node = document.createElement(tag)
  node.textContent = text
  return node
}

function overview(data) {
  $('#overview').textContent = 'Всего в каталоге — ' + num(data.total)
  const buttons = document.querySelectorAll('[data-key]')
  function select(key) {
    for (const button of buttons) button.setAttribute('aria-pressed', button.dataset.key === key)
    $('#examples').hidden = key !== 'visible'
    $('#breakdown').classList.toggle('queue', key === 'review')
    const reasons = $('#reasons')
    reasons.replaceChildren()
    if (key === 'visible') {
      $('#title').textContent = 'Что доступно в поиске'
      $('#context').textContent = 'Карточки прошли автоматические проверки. В галерее отчёта можно открыть допущенные примеры и сообщить об ошибке кнопкой «Скрыть и сообщить».'
      return
    }
    const adult = key === 'adult'
    $('#title').textContent = adult ? 'За что поставлена отметка 18+' : 'Почему нужна дополнительная проверка'
    $('#context').textContent = adult
      ? 'Каждая карточка учтена один раз. Сочетания причин выделены отдельно. Доли рассчитаны среди карточек с отметкой 18+.'
      : 'Одна карточка может попасть в несколько строк. Доли рассчитаны среди всех карточек в очереди. До проверки они скрыты.'
    const counts = adult ? data.adult_groups : data.review_reasons
    for (const [group, count] of Object.entries(counts)) {
      const row = document.createElement('div')
      row.className = 'line'
      const name = group.split('+').map(k => labels[k]).join(' + ')
      const bar = document.createElement('progress')
      bar.setAttribute('aria-hidden', 'true')
      bar.max = data[key]
      bar.value = count
      row.append(element('span', name), bar, element('b', num(count)), element('span', percent(count, data[key])))
      reasons.append(row)
    }
  }
  for (const button of buttons) {
    const key = button.dataset.key
    button.querySelector('strong').textContent = num(data[key])
    button.lastElementChild.textContent = percent(data[key], data.total)
    button.onclick = () => select(key)
  }
  select('adult')
  $('#report').hidden = false
}

function audit(data) {
  const buttons = document.querySelectorAll('[data-sample]')
  function show(key) {
    for (const button of buttons) button.setAttribute('aria-pressed', button.dataset.sample === key)
    const row = data.ocr_check[key]
    const positive = row.tp + row.fn
    const direct = data.ocr_signals[key].confirmed.tp
    $('#sample-count').textContent = 'В ' + num(positive) + ' из ' + num(row.n) + ' подписей ИИ отметил хотя бы одну тему'
    $('#sample-description').textContent = key === 'random_visible'
      ? 'Случайный отбор из ранее доступных мемов с читаемой надписью.'
      : 'Эти примеры специально отобрали по признакам риска. Долю пропусков здесь нельзя переносить на весь каталог.'
    const counts = $('#audit-counts')
    counts.replaceChildren()
    for (const [label, n] of [['Прямая метка', direct], ['На проверке', row.tp - direct], ['Пропущено', row.fn]]) {
      const tile = document.createElement('div')
      tile.append(element('span', label), element('strong', num(n)))
      counts.append(tile)
    }
    $('#interpretation').textContent = 'Ещё ' + num(row.fp) + ' карточек фильтр скрыл, хотя ИИ не отметил этих тем в тексте. Причиной могли быть изображение или другая тема. По одной надписи нельзя подтвердить ошибку.'
  }
  for (const button of buttons) button.onclick = () => show(button.dataset.sample)
  show('random_visible')
  $('#audit').hidden = false
}

async function read(path) {
  const response = await fetch(path, {cache:'no-store'})
  if (!response.ok) throw Error()
  return response.json()
}

async function load() {
  $('#retry').hidden = true
  $('#status').textContent = 'Сверяем результаты с каталогом…'
  try {
    overview(await read('/api/curator'))
    $('#status').hidden = true
  } catch {
    $('#status').textContent = 'Не удалось проверить данные каталога.'
    $('#retry').hidden = false
    return
  }
  try {
    const data = await read('/api/screening')
    if (data.ocr_check && data.ocr_signals) audit(data)
  } catch {
    $('#status').hidden = false
    $('#status').textContent = 'Проверка надписей временно недоступна.'
    $('#retry').hidden = false
  }
}
$('#retry').onclick = load
load()
