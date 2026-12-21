'use strict'

const $ = selector => document.querySelector(selector)
const buttons = [...document.querySelectorAll('[data-answer]')]
let items = [], queue = [], index = 0, saving = false
const current = () => queue[index]
const complete = () => items.every(item => item.answer)

async function request(path, body) {
  const options = {cache:'no-store', signal:AbortSignal.timeout(12000)}
  if (body) {
    options.method = 'POST'
    options.headers = {'Content-Type':'application/json', 'X-Memdex':'rating'}
    options.body = JSON.stringify(body)
  }
  const response = await fetch('/api/' + path, options)
  if (!response.ok) throw response
  return response.json()
}

function status(message, pending=false) {
  $('#save span').textContent = message
  $('#save').classList.toggle('wait', pending)
}

function fail(message, retry) {
  $('#error span').textContent = message
  $('#error').hidden = false
  $('#retry').onclick = retry
}

function previous() {
  let back = index - 1
  while (back >= 0 && queue[back].answer === 'flag') back--
  return back
}

function controls() {
  const ready = !$('#meme').hidden
  $('#zoom').disabled = saving || !ready
  for (const button of buttons) button.disabled = saving || (!ready && button.id !== 'skip')
  $('#back').disabled = saving || previous() < 0
  $('#next').disabled = $('#toSummary').disabled = saving
}

function picture() {
  const image = new Image()
  image.id = 'meme'
  image.alt = 'Мем для оценки'
  image.hidden = true
  $('#meme').replaceWith(image)
  $('#imageIssue').hidden = true
  controls()
  image.onload = () => {
    if (!image.isConnected) return
    image.hidden = false
    controls()
  }
  image.onerror = () => {
    if (image.isConnected) $('#imageIssue').hidden = false
  }
  image.src = '/image/' + encodeURIComponent(current().id)
}

function show(position) {
  if (saving || position < 0) return
  index = position
  while (current()?.answer === 'flag') index++
  if (!current()) return load()
  $('#error').hidden = $('#complete').hidden = true
  $('#work').hidden = false
  const n = items.filter(item => item.answer).length
  $('#counter').textContent = 'Мем ' + (items.indexOf(current()) + 1) + ' из ' + items.length
  $('#count').textContent = 'Пройдено ' + n
  $('#progress').max = items.length
  $('#progress').value = n
  $('#hint').hidden = complete()
  $('#toSummary').hidden = !complete()
  $('#next').hidden = !current().answer
  for (const button of buttons) {
    button.setAttribute('aria-pressed', current().answer === button.dataset.answer)
  }
  picture()
  window.scrollTo(0, 0)
}

function summary(data) {
  const labels = {keep:'Оставить', omit:'Предложить убрать', skip:'Пропущено', flag:'Скрыто'}
  const table = $('#complete tbody')
  table.replaceChildren()
  for (const [key,label] of Object.entries(labels)) {
    const row = table.insertRow()
    const name = document.createElement('th')
    name.scope = 'row'
    name.textContent = label
    row.append(name)
    row.insertCell().textContent = data.bottom[key]
    row.insertCell().textContent = data.control[key]
  }
  $('#reviewSkips').hidden = !items.some(item => item.answer === 'skip')
  $('#revise').hidden = items.every(item => item.answer === 'flag')
  $('#complete').hidden = false
  $('#complete h1').focus()
}

async function load() {
  if (saving) return
  $('#work').hidden = $('#complete').hidden = $('#error').hidden = true
  $('#loading').hidden = false
  $('#meme').removeAttribute('src')
  try {
    const data = await request('state')
    items = queue = data.items
    $('#loading').hidden = true
    status(items.some(item => item.answer) ? 'Сохранено' : 'Автосохранение')
    if (complete()) summary(data.summary)
    else show(items.findIndex(item => !item.answer))
  } catch {
    $('#loading').hidden = true
    fail('Не удалось загрузить подборку.', load)
  }
}

async function vote(answer) {
  if (saving || $('#work').hidden || current().answer === 'flag') return
  const item = current()
  if (item.answer === answer) return show(index + 1)
  const first = !item.answer
  saving = true
  status('Сохраняем…', true)
  $('#error').hidden = true
  if (answer === 'flag') {
    $('#meme').onload = $('#meme').onerror = null
    $('#meme').hidden = true
    $('#meme').removeAttribute('src')
  }
  controls()
  try {
    const result = await request('rate', {id:item.id, answer, revision:item.revision})
    if (result.id !== item.id || result.answer !== answer || !Number.isInteger(result.revision)) throw Error()
    item.answer = answer
    item.revision = result.revision
    saving = false
    status('Сохранено')
    if (first && complete()) return load()
    show(index + 1)
  } catch (error) {
    saving = false
    if ([404,409,410].includes(error.status)) return load()
    status('Ошибка записи', true)
    // Keep a reported card hidden even when the acknowledgement was lost.
    if (answer !== 'flag') controls()
    fail('Не удалось подтвердить сохранение.', () => vote(answer))
  }
}

for (const button of buttons) {
  button.onclick = event => {
    if (event.detail <= 1) vote(button.dataset.answer)
  }
}
$('#back').onclick = () => show(previous())
$('#next').onclick = () => show(index + 1)
$('#refresh').onclick = $('#toSummary').onclick = load
$('#retryImage').onclick = picture
$('#reviewSkips').onclick = () => {
  queue = items.filter(item => item.answer === 'skip')
  show(0)
}
$('#revise').onclick = () => {
  queue = items
  show(0)
}
$('#help').onclick = () => $('#instructions').showModal()
$('#closeHelp').onclick = () => $('#instructions').close()
$('#zoom').onclick = () => {
  $('#viewer img').src = $('#meme').src
  $('#viewer').showModal()
}
$('#viewer').onclick = () => $('#viewer').close()
$('#viewer').onclose = () => $('#viewer img').removeAttribute('src')

document.addEventListener('keydown', event => {
  if (event.ctrlKey || event.metaKey || event.altKey || event.repeat ||
      $('dialog[open]') || $('#work').hidden || saving) return
  if (event.key === ' ' && event.target instanceof HTMLButtonElement) return
  const key = {'1':'[data-answer="keep"]', '2':'[data-answer="omit"]', ' ':'#skip', ArrowLeft:'#back'}[event.key]
  if (key) {
    event.preventDefault()
    $(key).click()
  }
})
load()
