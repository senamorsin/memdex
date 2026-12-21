'use strict'

const $ = selector => document.querySelector(selector)
const params = new URLSearchParams(location.search)
const sourceId = params.get('id')
const description = $('#prompt'), caption = $('#caption'), canvas = $('#canvas')
let local = params.has('mode') ? params.get('mode') === 'local' : !!sourceId
let source, background, selected, statusData, user
let sending = false, refreshing = false, pollTimer, retry, version = 0

async function request(path, options = {}) {
 let response
 try {
  response = await fetch(path, {
   mode:'same-origin', cache:'no-store', referrerPolicy:'origin', signal:AbortSignal.timeout(30000), ...options
  })
 } catch {
  throw new Error('Нет связи с сервером. Проверьте подключение.')
 }
 const data = await response.json().catch(() => null)
 if (response.ok && data) return data
 const message = typeof data?.detail === 'string' ? data.detail : 'Не удалось выполнить запрос.'
 throw Object.assign(new Error(message), {status:response.status})
}

function setMode(mode) {
 local = mode === 'local'
 if (local === !!sourceId) params.delete('mode')
 else params.set('mode', mode)
 history.replaceState(null, '', '/generate' + (params.size ? '?' + params : ''))
 $('input[name="mode"][value="' + mode + '"]').checked = true
 $('#ai-fields').hidden = $('#ai-actions').hidden = $('#model').hidden = local
 $('#local-fields').hidden = $('#local-actions').hidden = !local
 $('#format').hidden = local && !$('[value="auto"]').checked
 $('#art p').textContent = local ? 'Выберите файл или найдите мем в каталоге.' : 'Опишите картинку, выберите стиль и добавьте надпись.'
 if (local) draw()
 preview()
}
for (const input of document.querySelectorAll('[name="mode"]')) {
 input.onchange = () => setMode(input.value)
}
$('#styles').onchange = event => {
 $('#lowres-note').hidden = event.target.value !== 'lowres'
}
for (const dialog of document.querySelectorAll('dialog')) {
 dialog.querySelector('.icon').onclick = () => dialog.close()
 dialog.onclick = event => {
  if (event.target !== dialog) return
  const box = dialog.getBoundingClientRect()
  if (event.clientX < box.left || event.clientX > box.right || event.clientY < box.top || event.clientY > box.bottom) dialog.close()
 }
}
$('#balance').onclick = () => $('#credits').showModal()
$('#refresh').onclick = () => refresh()
if (params.get('q')) $('#return').href = '/?q=' + encodeURIComponent(params.get('q'))

function pending() {
 return ['queued','running'].includes(statusData?.job?.state)
}

function preview() {
 let view = source ? 'source' : 'art'
 if (local) {
  if (background) view = 'canvas'
 } else if ((pending() && !selected) || sending) {
  const job = statusData?.job
  view = 'waiting'
  $('#waiting h2').textContent = sending ? 'Отправляем задание…'
   : job.state === 'queued' ? 'В очереди · впереди ' + job.ahead : 'Рисуем мем…'
 } else if (selected) {
  view = 'result'
  const img = $('#result img'), insert = $('#insert')
  const url = '/api/generation/' + encodeURIComponent(selected.id) + '/result'
  if (img.getAttribute('src') !== url) {
   $('#result p').textContent = 'Загружаем мем…'
   $('.result-links').hidden = true
   img.onload = () => {
    $('#result p').textContent = 'Мем создан нейросетью. Доступен 24 часа после генерации.'
    $('.result-links').hidden = false
   }
   img.onerror = () => {
    $('#result p').textContent = 'Картинка недоступна. Проверьте подключение и срок хранения.'
    img.removeAttribute('src')
   }
   img.src = $('#save-result').href = url
   $('#save-background').href = url + '?background=true'
   insert.hidden = !selected.source_id
   if (selected.source_id) insert.href = '/editor?' + new URLSearchParams({id:selected.source_id, picture:selected.id})
  }
 }
 for (const id of ['source','art','canvas','waiting','result']) $('#' + id).hidden = view !== id
 for (const card of $('#gallery').children) {
  card.setAttribute('aria-pressed', String(view === 'result' && selected.id === card.dataset.id))
 }
}

function captionChanged() {
 $('#count').textContent = caption.value.length + ' / 200'
 if (local) draw()
}
caption.oninput = captionChanged

async function loadSource() {
 $('h1>b').textContent = 'Заменить'
 $('h1 span b').textContent = 'картинку'
 document.title = 'Memdex · Заменить картинку'
 caption.disabled = true
 const note = $('#source-note span')
 note.textContent = 'Читаем надпись…'
 try {
  source = await request('/api/meme/' + encodeURIComponent(sourceId))
  $('#source img').src = source.image
  $('#fragment').href = '/editor?' + new URLSearchParams({id:source.id || sourceId, picture:''})
  $('#fragment').hidden = false
  const text = (source.ocr_raw || '').replace(/\r\n?/g, '\n').replace(/\t/g, ' ')
  // Do not leave half of a surrogate pair at the textarea limit.
  caption.value = text.slice(0, caption.maxLength).replace(/[\uD800-\uDBFF]$/, '')
  note.textContent = text.length > caption.maxLength ? 'Надпись сокращена до 200 знаков.'
   : text.trim() ? 'Проверьте распознанный текст.' : 'Текст не распознан. Введите надпись вручную.'
 } catch {
  note.textContent = 'Исходный мем недоступен. Надпись можно ввести вручную.'
 }
 caption.disabled = false
 captionChanged()
 updateControls()
 preview()
}

const examples = [
 'Енот в очках сидит за ноутбуком, вокруг него гора пустых кружек, за окном рассвет',
 'Кот в деловом костюме с серьёзным видом проводит совещание для трёх резиновых уточек',
 'Очень довольная капибара лежит на маленьком надувном матрасе посреди огромного бассейна',
 'Сонный хомяк в пледе держит будильник размером с себя'
]
let idea = 0
$('#example').onclick = () => {
 description.value = examples[idea++ % examples.length]
 description.focus()
 updateControls()
}
description.oninput = updateControls
function promptValue() {
 return description.value.trim().replace(/\s+/g, ' ')
}

function updateControls() {
 const data = statusData
 const unlimited = !!user && data?.unlimited === true
 const unlocked = unlimited || (user && data?.total > 0)
 const canGenerate = unlimited || (user && data?.remaining > 0)
 const active = sending || pending()
 $('#balance').classList.toggle('unlimited', unlimited)
 $('#balance span').textContent = unlimited ? 'Безлимитные генерации'
  : unlocked ? 'Осталось генераций · ' + data.remaining + ' из ' + data.total : 'Как открыть генерации?'
 $('#credits-title').textContent = unlimited ? 'Безлимитные генерации' : 'Генерации за достижения'
 $('#rewards-info').hidden = $('#credits table').hidden = unlimited
 $('#unlimited-info').hidden = !unlimited
 $('#progress').textContent = user && data ? 'Достижений получено — ' + data.earned + ' из 11.' +
  (unlimited ? '' : data.next ? ' Следующая награда за ' + data.next + ' из 11.' : ' Все награды открыты.') : ''
 const access = data && !canGenerate && !active
 $('#unlock').hidden = !access
 $('#unlock').textContent = user ? 'Открыть достижения' : 'Войти и открыть достижения'
 $('#generate').hidden = !!access
 $('#generate span').textContent = active ? 'Генерация в процессе…' : 'Сгенерировать'
 const length = [...promptValue()].length
 $('#generate').disabled = !!(active || !data?.available || !canGenerate || caption.disabled || length < 3 || refreshing)
 $('#hint').textContent = !data ? (refreshing ? 'Проверяем доступ…' : '')
  : active ? 'Можно обновить страницу. Статус сохранится.'
  : !data.available ? 'Генератор временно недоступен. Можно выбрать готовую картинку.'
  : !unlocked ? 'Первые 3 достижения откроют одну генерацию.'
  : !canGenerate ? (data.next ? 'Следующая награда за ' + data.next + ' из 11 достижений.' : 'Вы использовали все генерации.')
  : length > 0 && length < 3 ? 'Опишите картинку хотя бы тремя символами.'
  : unlimited ? 'Можно создавать по одному мему за раз.' : 'На один мем уходит одна генерация.'
 $('#refresh').hidden = refreshing || sending || (data?.available && !$('#issue').textContent)
}

function gallery(results) {
 const gallery = $('#gallery')
 $('#history').hidden = !results.length
 gallery.replaceChildren()
 for (const item of results) {
  const card = document.createElement('button'), image = new Image(), time = document.createElement('time')
  card.dataset.id = item.id
  image.loading = 'lazy'
  image.alt = 'Открыть сгенерированный мем'
  image.src = '/api/generation/' + encodeURIComponent(item.id) + '/result'
  const date = new Date(item.created_at * 1000)
  time.dateTime = date.toISOString()
  time.textContent = date.toLocaleString('ru-RU', {day:'numeric', month:'short', hour:'2-digit', minute:'2-digit'})
  card.append(image, time)
  card.onclick = () => {
   selected = item
   setMode('generate')
   $('#preview').scrollIntoView({block:'nearest'})
  }
  gallery.append(card)
 }
}

function applyState(data) {
 const old = statusData
 const wasPending = pending()
 statusData = data
 const job = data.job
 const jobChanged = old?.job?.id !== job?.id || old?.job?.state !== job?.state
 if (old && (jobChanged || old.remaining !== data.remaining || old.unlimited !== data.unlimited)) {
  try { localStorage.setItem('memdex:generation:v1', String(Date.now())) } catch {}
 }
 if (jobChanged) {
  if (job && old?.job?.id !== job.id) {
   selected = null
   retry = null
  }
  if (job?.state === 'done' && (wasPending || sending || !sourceId || job.source_id === sourceId)) selected = job
  if (job?.state === 'failed') $('#issue').textContent = job.error || 'Не удалось создать мем. Попробуйте ещё раз.'
 }
 if (selected && !data.results.some(result => result.id === selected.id) && selected.id !== job?.id) selected = null
 if (JSON.stringify(old?.results) !== JSON.stringify(data.results)) gallery(data.results)
 if (pending()) pollTimer = setTimeout(() => refresh(false), 2000)
}

async function refresh(account = true) {
 if (sending && !account) return
 clearTimeout(pollTimer)
 const ticket = ++version
 refreshing = true
 updateControls()
 try {
  const [profile, data] = await Promise.all([account ? request('/api/account') : {user}, request('/api/generation')])
  if (ticket !== version) return
  user = profile.user
  $('#profile span').textContent = user?.username || 'Войти'
  $('#profile').title = user ? 'Достижения · ' + user.username : 'Войти'
  $('#profile').setAttribute('aria-label', $('#profile').title)
  $('#issue').textContent = ''
  applyState(data)
 } catch (error) {
  if (ticket !== version) return
  $('#issue').textContent = error.message
 } finally {
  if (ticket === version) {
   refreshing = false
   updateControls()
   preview()
  }
 }
}

function makeKey() {
 return Array.from(crypto.getRandomValues(new Uint8Array(16)), byte => byte.toString(16).padStart(2, '0')).join('')
}
$('#generate').onclick = async () => {
 const body = JSON.stringify({
  prompt:promptValue(), caption:caption.value,
  style:$('[name="style"]:checked').value, source_id:source ? source.id || sourceId : null
 })
 // If a reply was lost, retrying this exact submission must not spend a second credit.
 if (!retry || retry.body !== body || retry.user !== user.id) retry = {body, user:user.id, key:makeKey()}
 const ticket = ++version
 sending = true
 $('#issue').textContent = ''
 updateControls()
 preview()
 try {
  const data = await request('/api/generation', {
   method:'POST', body,
   headers:{'Content-Type':'application/json','X-Memdex':'1','X-Memdex-User':String(user.id),'Idempotency-Key':retry.key}
  })
  if (ticket !== version) return
  retry = null
  selected = null
  applyState(data)
  if (!local) $('#preview').scrollIntoView({block:'nearest'})
 } catch (error) {
  if (ticket !== version) return
  if (error.status >= 400 && error.status < 500) retry = null
  if (error.status !== 422) await refresh()
  if (!pending()) $('#issue').textContent = error.message
 } finally {
  sending = false
  updateControls()
  preview()
 }
}
window.addEventListener('storage', event => {
 if (event.key === 'memdex:auth:v1') {
  if (user) location.reload()
  else refresh()
 }
})
window.addEventListener('pageshow', event => {
 if (event.persisted) location.reload()
})
document.addEventListener('visibilitychange', () => {
 if (!document.hidden && !sending && !refreshing) refresh()
})

// The local editor sends only explicit catalogue searches, never the chosen file.
let searchVersion = 0, imageVersion = 0
async function search(query) {
 const ticket = ++searchVersion
 $('#catalogue').replaceChildren()
 $('#search-message').textContent = 'Ищем мемы…'
 try {
  const data = await request(query ? '/api/search?k=20&origin=typed&q=' + encodeURIComponent(query) : '/api/info')
  if (ticket !== searchVersion) return
  const items = data.items || data.examples
  $('#search-message').textContent = items.length ? '' : 'Мемов не найдено. Попробуйте другой запрос.'
  for (const item of items) {
   const card = document.createElement('button'), img = new Image()
   img.alt = item.caption || item.ocr_raw || 'Выбрать мем'
   img.loading = 'lazy'
   img.src = item.thumbnail || item.image
   card.append(img)
   card.onclick = () => {
    $('#picker').close()
    loadBackground(item.image)
   }
   $('#catalogue').append(card)
  }
 } catch {
  if (ticket === searchVersion) $('#search-message').textContent = 'Не удалось загрузить каталог. Повторите поиск.'
 }
}
$('#pick-meme').onclick = () => {
 $('#picker').showModal()
 $('#query').focus()
 if (!$('#catalogue').children.length) search($('#query').value.trim())
}
$('#picker form').onsubmit = event => {
 event.preventDefault()
 search($('#query').value.trim())
}
$('#pick-file').onclick = () => $('#file').click()
$('#file').onchange = event => {
 const file = event.target.files[0]
 if (!file) return
 event.target.value = ''
 if (!['image/jpeg','image/webp','image/png'].includes(file.type)) {
  $('#file-message').textContent = 'Выберите файл JPEG, PNG или WebP.'
  return
 }
 const url = URL.createObjectURL(file)
 loadBackground(url).finally(() => URL.revokeObjectURL(url))
}
async function loadBackground(url) {
 const ticket = ++imageVersion
 $('#file-message').textContent = 'Открываем картинку…'
 $('#export').disabled = true
 const img = new Image()
 img.src = url
 try {
  await img.decode()
  if (ticket !== imageVersion) return
  background = img
  const scale = Math.min(1, 2048 / Math.max(img.naturalWidth, img.naturalHeight))
  canvas.width = Math.max(1, Math.round(img.naturalWidth * scale))
  canvas.height = Math.max(1, Math.round(img.naturalHeight * scale))
  draw()
  preview()
  $('#file-message').textContent = scale < 1 ? 'Размер PNG уменьшен до ' + canvas.width + ' × ' + canvas.height + '.' : ''
  if (local) $('#preview').scrollIntoView({block:'nearest'})
 } catch {
  if (ticket === imageVersion) $('#file-message').textContent = 'Не удалось открыть картинку. Выберите другую.'
 } finally {
  if (ticket === imageVersion) $('#export').disabled = !background
 }
}

function wrap(ctx, text, width) {
 const lines = []
 for (const paragraph of text.split('\n')) {
  let line = ''
  for (const word of paragraph.trim().split(/\s+/)) {
   if (line && ctx.measureText(line + ' ' + word).width > width) {
    lines.push(line)
    line = ''
   }
   if (line) line += ' '
   for (const character of word) {
    if (line && ctx.measureText(line + character).width > width) {
     lines.push(line)
     line = ''
    }
    line += character
   }
  }
  lines.push(line)
 }
 return lines
}
function draw() {
 if (!background) return
 const ctx = canvas.getContext('2d'), {width, height} = canvas
 ctx.clearRect(0, 0, width, height)
 ctx.drawImage(background, 0, 0, width, height)
 const text = caption.value.trim(), position = $('[name="position"]:checked').value
 if (!text) return
 const split = position === 'auto' ? text.indexOf('\n') : -1
 const top = split < 0 ? '' : text.slice(0, split)
 const rest = text.slice(split + 1)
 let size = Math.min(width * .085, height * .14), upper, lower, line
 do {
  ctx.font = '850 ' + size + 'px Memdex, Arial, sans-serif'
  line = size * 1.18
  upper = top ? wrap(ctx, top, width * .91) : []
  lower = wrap(ctx, rest, width * .91)
  size *= .93
 } while ((upper.length + lower.length) * line > height * .68 && size > 1)
 ctx.lineJoin = 'round'
 ctx.textAlign = 'center'
 ctx.textBaseline = 'middle'
 ctx.fillStyle = 'white'
 ctx.strokeStyle = 'black'
 ctx.lineWidth = line * .1
 const margin = Math.min(width, height) * .035
 function paint(lines, y) {
  for (const row of lines) {
   ctx.strokeText(row, width / 2, y + line / 2)
   ctx.fillText(row, width / 2, y + line / 2)
   y += line
  }
 }
 paint(upper, margin)
 paint(lower, position === 'top' ? margin : position === 'center' ? (height - lower.length * line) / 2
  : height - margin - lower.length * line)
}
for (const input of document.querySelectorAll('[name="position"]')) input.onchange = () => {
 $('#format').hidden = input.value !== 'auto'
 draw()
}
document.fonts.ready.then(draw)
$('#export').onclick = () => {
 canvas.toBlob(blob => {
  if (!blob) {
   $('#file-message').textContent = 'Не удалось создать PNG. Попробуйте другую картинку.'
   return
  }
  const link = document.createElement('a')
  link.download = 'memdex.png'
  link.href = URL.createObjectURL(blob)
  link.click()
  setTimeout(() => URL.revokeObjectURL(link.href), 30000)
 }, 'image/png')
}

if (sourceId) loadSource()
setMode(local ? 'local' : 'generate')
refresh()
