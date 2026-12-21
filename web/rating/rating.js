'use strict'

const $ = selector => document.querySelector(selector)
const votes = [...document.querySelectorAll('[data-vote]')]
let items = [], queue = [], position = 0
let withheld = 0, priorRatings = 0, participant = 0, total = 0
let saving = false, ready = false, retry = null, lastClick = 0, blind = false
const active = () => queue[position]
const rated = item => item.answer && !['skip', 'flag'].includes(item.answer)

// Relative paths keep each participant's requests under their own link.
async function request(path, body) {
  const options = {cache: 'no-store', credentials: 'same-origin'}
  if (body) {
    options.method = 'POST'
    options.headers = {'Content-Type': 'application/json', 'X-Memdex': 'rating'}
    options.body = JSON.stringify(body)
  }
  const controller = typeof AbortController === 'function' && new AbortController()
  if (controller) options.signal = controller.signal
  const timeout = controller && setTimeout(() => controller.abort(), 10000)
  try {
    const response = await fetch('api/' + path, options)
    if (!response.ok) return {status: response.status}
    return {status: response.status, data: await response.json()}
  } finally {
    if (timeout) clearTimeout(timeout)
  }
}

function status(text, pending = false) {
  $('#save span').textContent = text
  $('#save').classList.toggle('wait', pending)
}

function fail(text, action) {
  $('#error span').textContent = text
  $('#error').hidden = false
  retry = action
}

function toggleUnsure(show) {
  $('#extra').hidden = !show
  $('#unsure').setAttribute('aria-expanded', String(show))
}

function previous() {
  let index = position - 1
  while (index >= 0 && queue[index].answer === 'flag') index--
  return index
}

function controls() {
  for (const button of votes) button.disabled = saving || !ready
  $('#flag').disabled = saving || !ready
  $('#zoom').disabled = saving || !ready
  $('#skip').disabled = saving
  $('#next').disabled = saving
  $('#back').disabled = saving || previous() < 0
  $('#unsure').disabled = saving
  $('#toSummary').disabled = saving
  $('#refresh').disabled = saving
  $('#retryImage').disabled = saving
}

function picture() {
  const img = $('#meme')
  ready = false
  controls()
  $('#imageIssue').hidden = true
  img.hidden = true
  img.onload = () => {
    img.hidden = false
    ready = true
    controls()
  }
  img.onerror = () => {
    // Image errors include a 404 if the server hid this card after loading the list.
    $('#missing').hidden = !participant
    $('#refresh').hidden = !participant
    $('#imageIssue').hidden = false
  }
  img.src = 'image/' + encodeURIComponent(active().id)
}

function summary() {
  $('#work').hidden = true
  $('#complete').hidden = false
  const skipped = items.filter(item => item.answer === 'skip').length
  const flagged = items.filter(item => item.answer === 'flag').length
  $('#summary').textContent = 'Оценено ' + (items.filter(rated).length + priorRatings) + ' из ' + (total + priorRatings) +
    ' · Пропущено ' + skipped + (flagged ? ' · Скрыто ' + flagged : '') + (participant ? '' : '. Ответы сохранены.') +
    (withheld ? ' Фильтр скрыл ' + withheld + ' карточек.' : '') +
    (priorRatings ? ' Прежние оценки скрытых карточек учтены.' : '')
  $('#reviewSkips').hidden = !skipped
  $('#revise').hidden = items.every(item => item.answer === 'flag')
  $('#confirm').hidden = !blind
  $('#finish').disabled = false
  $('#meme').removeAttribute('src')
  if (participant) $('#complete h1').focus()
}

function show(index) {
  if (saving || index < 0) return
  position = index
  while (active() && active().answer === 'flag') position++
  $('#error').hidden = true
  window.scrollTo(0, 0)
  if (!active()) return summary()
  $('#complete').hidden = true
  $('#work').hidden = false
  const item = active()
  $('#counter').textContent = 'Мем ' + (items.indexOf(item) + 1) + ' из ' + total
  $('#count').textContent = 'Оценено ' + items.filter(rated).length
  $('#progress').max = total
  const answered = items.filter(row => row.answer).length
  $('#progress').value = answered
  const reviewing = participant && answered === items.length
  $('#toSummary').hidden = !reviewing
  $('#hint').hidden = Boolean(reviewing)
  for (const button of votes) {
    button.setAttribute('aria-pressed', String(item.answer === button.dataset.vote))
  }
  toggleUnsure(Boolean(item.answer && item.answer.endsWith('_unsure')))
  $('#next').hidden = !item.answer
  $('#skip').hidden = item.answer === 'skip'
  $('#next').textContent = item.answer === 'skip' ? 'Оставить пропуск →' : 'Дальше →'
  picture()
}

async function start() {
  $('#work').hidden = true
  $('#complete').hidden = true
  $('#loading').hidden = false
  $('#error').hidden = true
  try {
    const {data} = await request('state')
    if (!data) throw Error()
    if (data.locked) return window.location.replace('/results#transfer')
    items = data.items
    participant = data.participant || 0
    total = data.total || items.length
    withheld = data.withheld || 0
    priorRatings = data.withheld_rated || 0
    if (withheld) $('.guide').textContent = 'После повторной проверки доступно ' + items.length + ' из ' + (items.length + withheld) + ' карточек.'
    blind = Boolean(data.blind)
    if (participant) {
      document.body.classList.add('participant')
      $('.section').textContent = 'Участник ' + participant
      document.title = $('.section').textContent + ' · Разметка мемов · Memdex'
      $('.guide').textContent = 'Актуально — шутка работает и сегодня.'
      $('#instructions .note').textContent = 'Каждый ответ сохраняется на сервере. Можно сделать перерыв и продолжить по этой же ссылке.'
      $('#complete h1').textContent = 'Спасибо за помощь!'
      $('#receipt').hidden = false
    } else if (blind) {
      document.title = 'Проверка на базе · Memdex'
      $('.section').textContent = 'Слепое сравнение'
      $('#blindHint').hidden = false
      $('.guide').textContent = 'Оцени как обычно. Результат сравнения откроется в конце.'
    }
    queue = items
    const index = items.findIndex(item => !item.answer)
    $('#loading').hidden = true
    status(items.some(item => item.answer) ? 'Сохранено' : 'Автосохранение')
    show(index < 0 ? items.length : index)
  } catch (error) {
    $('#loading').hidden = true
    fail('Не удалось загрузить подборку. Проверь подключение и попробуй ещё раз.', start)
  }
}

async function finalize() {
  $('#finish').disabled = true
  $('#error').hidden = true
  try {
    const revisions = {}
    for (const item of items) revisions[item.id] = item.revision
    const response = await request('finalize', revisions)
    if (response.status === 409) return start()
    if (!response.data) throw Error()
    window.location.assign('/results#transfer')
  } catch (error) {
    $('#finish').disabled = false
    fail('Отправить подтверждение не удалось. Ответы сохранены.', finalize)
  }
}

async function vote(answer) {
  const item = active()
  if (!item || saving || (!ready && answer !== 'skip')) return
  if (item.answer === answer) return show(position + 1)
  const firstAnswer = !item.answer
  saving = true
  controls()
  $('#error').hidden = true
  status('Сохраняем…', true)
  try {
    const response = await request('rate', {id: item.id, revision: item.revision, answer})
    if (response.status === 409 || (participant && response.status === 404)) {
      saving = false
      await start()
      return
    }
    if (!response.data) throw Error()
    Object.assign(item, response.data)
    saving = false
    status('Сохранено')
    const finished = participant && firstAnswer && items.every(row => row.answer)
    show(finished ? queue.length : position + 1)
  } catch (error) {
    saving = false
    controls()
    status('Ошибка записи', true)
    fail('Не удалось подтвердить сохранение. Мем остался на месте.', () => vote(answer))
  }
}

$('#retry').onclick = () => {
  $('#error').hidden = true
  if (retry) retry()
}
$('#retryImage').onclick = picture
$('#refresh').onclick = start
$('#toSummary').onclick = summary
$('#finish').onclick = finalize
$('#back').onclick = () => show(previous())
$('#next').onclick = () => show(position + 1)
$('#skip').onclick = () => vote('skip')
$('#flag').onclick = () => vote('flag')
$('#unsure').onclick = () => toggleUnsure($('#extra').hidden)
$('#reviewSkips').onclick = () => {
  queue = items.filter(item => item.answer === 'skip')
  show(0)
}
$('#revise').onclick = () => {
  queue = items
  show(0)
}
for (const button of votes) {
  button.onclick = event => {
    // A double click on a fast connection should not answer the next card too.
    if (event.detail > 1 && Date.now() - lastClick < 260) return
    lastClick = Date.now()
    vote(button.dataset.vote)
  }
}
function openDialog(dialog) {
  if (dialog.showModal) return dialog.showModal()
  dialog.classList.add('fallback')
  dialog.setAttribute('open', '')
  dialog.querySelector('button').focus()
}

function closeDialog(dialog) {
  if (dialog.close) return dialog.close()
  dialog.removeAttribute('open')
  if (dialog.onclose) dialog.onclose()
}

$('#help').onclick = () => openDialog($('#instructions'))
$('#closeHelp').onclick = () => closeDialog($('#instructions'))
$('#zoom').onclick = () => {
  $('#viewer img').src = $('#meme').src
  openDialog($('#viewer'))
}
$('#viewer').onclick = () => closeDialog($('#viewer'))
$('#viewer').onclose = () => $('#viewer img').removeAttribute('src')

document.addEventListener('keydown', event => {
  const fallback = $('dialog.fallback[open]')
  if (fallback && event.key === 'Escape') return closeDialog(fallback)
  if (event.ctrlKey || event.metaKey || event.altKey || event.repeat ||
      $('dialog[open]') || $('#work').hidden || saving) return
  const key = event.key
  if (/^[1-6]$/.test(key) && (key <= '4' || !$('#extra').hidden)) {
    event.preventDefault()
    votes[Number(key) - 1].click()
  } else if (key === 'ArrowLeft') {
    event.preventDefault()
    $('#back').click()
  } else if (key === ' ' || (key === 'ArrowRight' && active().answer)) {
    event.preventDefault()
    $(active().answer ? '#next' : '#skip').click()
  }
})
start()
