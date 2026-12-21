'use strict'
const isAdult = () => document.cookie.split('; ').includes('memdex_age=adult')
const initialAge = isAdult()
for (const name of ['focus', 'pageshow']) {
 window.addEventListener(name, () => {
  if (initialAge !== isAdult()) location.reload()
 })
}
let adultResult = false
const $ = selector => document.querySelector(selector)
const params = new URLSearchParams(location.search)
const id = params.get('id')
const stage = $('#stage'), phrase = $('#phrase'), generate = $('#generate')
let selection, start, result, job = params.get('job'), searchVersion = 0

function message(text) {
 $('#message').textContent = text
}

async function request(url, options) {
 const response = await fetch(url, {...options, signal: AbortSignal.timeout(30000)})
 if (!response.ok) {
  const error = await response.json().catch(() => ({}))
  const detail = typeof error.detail === 'string' ? error.detail : 'Не удалось обработать запрос.'
  throw Object.assign(new Error(detail), {status: response.status})
 }
 return response
}

async function choose(query = '') {
 const version = ++searchVersion
 $('#choices').replaceChildren()
 message('Ищем мемы…')
 try {
  const url = query ? '/api/search?k=24&origin=typed&q=' + encodeURIComponent(query) : '/api/info'
  const data = await (await request(url)).json()
  if (version !== searchVersion) return
  const items = data.items || data.examples
  message(items.length ? '' : 'Мемов не найдено. Попробуйте другой запрос.')
  for (const item of items) {
   const link = document.createElement('a')
   link.href = '/editor?id=' + encodeURIComponent(item.id)
   const image = new Image()
   image.alt = item.caption || item.ocr_raw || 'Выбрать мем'
   image.loading = 'lazy'
   image.src = item.image
   link.append(image)
   $('#choices').append(link)
  }
 } catch {
  if (version === searchVersion) message('Не удалось загрузить каталог. Попробуйте ещё раз.')
 }
}
$('form').onsubmit = event => {
 event.preventDefault()
 choose($('#query').value.trim())
}

function validate() {
 generate.disabled = !selection || !phrase.value.trim() || !$('#photo').naturalWidth
}
phrase.oninput = validate
function select(left, top, right, bottom) {
 const width = right - left, height = bottom - top
 selection = width >= .02 && height >= .02 ? {left, top, right, bottom} : null
 $('#box').hidden = !selection
 Object.assign($('#box').style, {
  left: left*100+'%', top: top*100+'%', width: width*100+'%', height: height*100+'%'
 })
 validate()
}
for (const button of document.querySelectorAll('[data-top]')) {
 button.onclick = () => {
  const top = Number(button.dataset.top)
  select(.03, top, .97, top + .25)
 }
}
function point(event) {
 const rect = stage.getBoundingClientRect()
 const clamp = n => Math.min(1, Math.max(0, n))
 return [clamp((event.clientX - rect.left)/rect.width), clamp((event.clientY - rect.top)/rect.height)]
}
stage.onpointerdown = event => {
 if (!event.isPrimary || event.button !== 0 || $('#settings').hidden) return
 stage.setPointerCapture(event.pointerId)
 start = point(event)
}
stage.onpointermove = event => {
 if (!start || !event.isPrimary) return
 const [x, y] = point(event), [a, b] = start
 select(Math.min(x,a), Math.min(y,b), Math.max(x,a), Math.max(y,b))
}
stage.onlostpointercapture = () => { start = null }

function view(name) {
 for (const panel of ['settings','waiting','ready']) $('#'+panel).hidden = panel !== name
 stage.hidden = name === 'ready'
 $('#output').hidden = name !== 'ready'
 $('#change').hidden = name === 'waiting'
 $('#retry').hidden = true
 message('')
}
function setJob(key) {
 job = key
 if (key) params.set('job', key)
 else params.delete('job')
 history.replaceState(null, '', '/editor?' + params)
}
generate.onclick = async () => {
 view('waiting')
 try {
  const response = await request('/api/meme/' + encodeURIComponent(id) + '/edits', {
   method: 'POST', headers: {'Content-Type':'application/json'},
   body: JSON.stringify({text: phrase.value.trim(), ...selection})
  })
  setJob((await response.json()).job)
  poll()
 } catch (error) {
  view('settings')
  message(error.status ? error.message : 'Не удалось отправить задание. Проверьте подключение.')
 }
}
async function poll() {
 $('#retry').hidden = true
 const url = '/api/edits/' + encodeURIComponent(job)
 try {
  const status = await (await request(url)).json()
  if (status.state === 'failed') {
   setJob(null)
   view('settings')
   message('Не удалось заменить текст. Попробуйте ещё раз или обратитесь к администратору.')
  } else if (status.state === 'done') {
   adultResult = status.adult === true
   result = await (await request(url + '/result')).blob()
   $('#download').href = $('#output').src = URL.createObjectURL(result)
   $('#save').disabled = false
   $('#save').textContent = 'Сохранить'
   view('ready')
  } else {
   message(status.state === 'queued' ? 'В очереди. Заданий впереди — ' + status.ahead : 'Меняем надпись…')
   setTimeout(poll, 2000)
  }
 } catch (error) {
  if (error.status === 404) {
   setJob(null)
   view('settings')
   message(error.message)
  } else {
   message('Связь с сервером прервалась.')
   $('#retry').hidden = false
  }
 }
}
$('#retry').onclick = poll
$('#again').onclick = () => {
 URL.revokeObjectURL($('#output').src)
 result = null
 setJob(null)
 view('settings')
 phrase.focus()
}

// Keep generated images separate from catalogue favourites.
function storage(operation) {
 return new Promise((resolve, reject) => {
  const open = indexedDB.open('memdex-editor', 1)
  open.onupgradeneeded = () => open.result.createObjectStore('images', {keyPath:'key'})
  open.onerror = () => reject(open.error)
  open.onsuccess = () => {
   const db = open.result
   const tx = db.transaction('images', 'readwrite')
   const query = operation(tx.objectStore('images'))
   tx.oncomplete = () => resolve(query.result)
   tx.onabort = () => reject(tx.error)
   db.close()
  }
 })
}
async function gallery() {
 try {
  const images = (await storage(store => store.getAll())).filter(row => !row.adult || isAdult())
  for (const img of document.querySelectorAll('#gallery img')) URL.revokeObjectURL(img.src)
  $('#gallery').replaceChildren()
  $('#local').hidden = images.length > 0
  for (const {key, blob} of images.sort((a,b) => b.time - a.time)) {
   const card = document.createElement('div')
   card.className = 'saved'
   card.innerHTML = '<img alt="Сохранённый мем" loading="lazy"><div><a download="memdex.png">Скачать PNG</a><button>Удалить</button></div>'
   card.querySelector('a').href = card.querySelector('img').src = URL.createObjectURL(blob)
   card.querySelector('button').onclick = async () => {
    if (!confirm('Удалить мем из этого браузера?')) return
    try {
     await storage(store => store.delete(key))
     gallery()
    } catch { message('Не удалось удалить мем.') }
   }
   $('#gallery').append(card)
  }
 } catch {
  $('#local').textContent = 'Хранилище браузера недоступно. Результат можно скачать.'
 }
}
$('#save').onclick = async () => {
 $('#save').disabled = true
 const record = {key:job, blob:result, time:Date.now(), adult:adultResult}
 try {
  await storage(store => store.put(record))
  if (job === record.key) $('#save').textContent = 'Сохранено в «Мои мемы»'
  gallery()
 } catch {
  $('#save').disabled = false
  message('Не удалось сохранить в браузере. Скачайте PNG.')
 }
}
gallery()
if (id) {
 $('#picker').hidden = true
 $('#workspace').hidden = false
 $('#photo').onload = validate
 $('#photo').onerror = () => message('Исходный мем недоступен. Выберите другой.')
 $('#photo').src = '/image/' + encodeURIComponent(id)
 if (job) {
  view('waiting')
  poll()
 }
} else choose()
