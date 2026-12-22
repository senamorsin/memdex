'use strict'
const $ = selector => document.querySelector(selector)
const params = new URLSearchParams(location.search)
const id = params.get('id')
if (params.get('q')) $('.links a[href="/"]').href = '/?q=' + encodeURIComponent(params.get('q'))
let pollDelay = 2000
fetch('/api/editor').then(response => response.json()).then(({name, device, remote}) => {
 $('#engine').textContent = name
 $('#remote-note').hidden = !remote
 if (name === 'LaMa') pollDelay = device === 'cuda' ? 200 : 550
}).catch(() => { $('.badge').hidden = true })
const stage = $('#stage'), phrase = $('#phrase'), generate = $('#generate')
let selection, start, result, job = params.get('job'), searchVersion = 0
let current = null, parent = null, previewURL = null
const originalURL = '/image/' + encodeURIComponent(id)
let profile = null
const accountReady = loadAccount()

function accountHeaders() {
 return profile?.user ? {'X-Memdex':'1', 'X-Memdex-User': String(profile.user.id)} : {}
}
async function loadAccount() {
 try {
  const response = await request('/api/account', {cache:'no-store'})
  profile = await response.json()
  $('#editor-profile').hidden = $('#create-link').hidden = false
  $('#whole-picture').hidden = false
  $('#whole-picture').href = '/generate?id=' + encodeURIComponent(id)
  if (profile.user) showProgress(profile.achievements)
  else $('#editor-profile a').textContent = 'Войдите, чтобы получать достижения'
 } catch (error) {
  // The standalone editor has no profiles.
  if (error.status !== 404) message('Профиль недоступен. Обновите страницу для входа.')
 }
}
function showProgress(cards) {
 const earned = cards.filter(c => c.earned)
 const awards = earned.filter(c => !profile.achievements.some(old => old.key === c.key && old.earned))
 profile.achievements = cards
 $('#editor-profile a').textContent = profile.user.username + ' · Достижения ' + earned.length + ' из ' + cards.length
 if (awards.length) $('#editor-profile span').textContent = 'Получено «' + awards.map(c => c.name).join('», «') + '»'
}
async function updateProgress(savedJob) {
 if (!profile?.user) return
 const path = savedJob ? '/api/edits/' + encodeURIComponent(savedJob) + '/saved' : '/api/achievements'
 try {
  const response = await request(path, {method: savedJob ? 'POST' : 'GET', headers: accountHeaders()})
  showProgress((await response.json()).achievements)
  try { localStorage.setItem('memdex:sync:v1', String(Date.now())) } catch {}
 } catch {
  $('#editor-profile span').textContent = 'Не удалось обновить достижения.'
 }
}
window.addEventListener('storage', event => {
 if (event.key === 'memdex:auth:v1') location.reload()
})
window.addEventListener('pageshow', event => {
 if (event.persisted) location.reload()
})

function message(text) {
 $('#message').textContent = text
}

async function request(url, options) {
 const response = await fetch(url, {...options, referrerPolicy:'origin', signal: AbortSignal.timeout(30000)})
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
  const url = query ? '/api/search?k=24&origin=typed&grid=1&q=' + encodeURIComponent(query) : '/api/info'
  const data = await (await request(url)).json()
  if (version !== searchVersion) return
  if (data.offline_search) $('#picker p').textContent = 'Поиск по надписям и описаниям · ' + data.count + ' мемов'
  if (data.demo) {
   $('#picker p').textContent = 'Локальное демо на трёх мемах. Поиск по описанию, например «кот».'
   $('#query').placeholder = 'Например, кот'
  }
  const items = data.items || data.examples
  message(items.length ? '' : 'Мемов не найдено. Попробуйте другой запрос.')
  for (const item of items) {
   const link = document.createElement('a')
   link.href = '/editor?id=' + encodeURIComponent(item.id)
   const image = new Image()
   image.alt = item.caption || item.ocr_raw || 'Выбрать мем'
   image.loading = 'lazy'
   const original = item.image || '/image/' + encodeURIComponent(item.id)
   // Compact grid responses omit both URLs. Standalone editors may only have originals.
   const thumbnail = item.thumbnail || (!item.image && '/thumbnail/' + encodeURIComponent(item.id))
   if (thumbnail) image.addEventListener('error', () => { image.src = original }, {once:true})
   image.src = thumbnail || original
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

let replacing = false, replacement = null, composite = null, imageVersion = 0
let composing = false
const textGuide = $('#edit-guide').textContent, pictureGuide = $('#picture-note').textContent
function validate() {
 generate.disabled = !selection || !phrase.value.trim() || !$('#photo').naturalWidth
 $('#apply-picture').disabled = composing || !selection || !replacement || !$('#photo').naturalWidth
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
 for (const panel of ['settings','waiting','ready','picture-ready']) $('#'+panel).hidden = panel !== name
 stage.hidden = name === 'ready' || name === 'picture-ready'
 $('#output').hidden = !stage.hidden
 $('#change').hidden = name === 'waiting'
 $('#undo').hidden = !current || name === 'waiting' || name === 'picture-ready'
 $('#original').hidden = !parent || name === 'waiting' || name === 'picture-ready'
 $('#resume').hidden = !current || name !== 'settings'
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
  await accountReady
  const response = await request('/api/meme/' + encodeURIComponent(id) + '/edits', {
   method: 'POST', headers: {'Content-Type':'application/json', ...accountHeaders()},
   body: JSON.stringify({text: phrase.value.trim(), parent: current, ...selection})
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
   setJob(current)
   if (!current && status.parent) {
    setJob(status.parent)
    return poll()
   }
   view('settings')
   message('Не удалось заменить текст. Попробуйте ещё раз или обратитесь к администратору.')
  } else if (status.state === 'done') {
   const blob = await (await request(url + '/result')).blob()
   if (previewURL) URL.revokeObjectURL(previewURL)
   result = blob
   current = job
   parent = status.parent || null
   previewURL = URL.createObjectURL(result)
   $('#download').href = $('#output').src = $('#photo').src = previewURL
   $('#save').disabled = false
   $('#save').textContent = 'Сохранить'
   view('ready')
   updateProgress()
  } else {
   message(status.state === 'queued' ? 'В очереди. Заданий впереди — ' + status.ahead : 'Меняем надпись…')
   const delay = status.state === 'queued' ? Math.min(2000, pollDelay * (status.ahead + 1)) : pollDelay
   setTimeout(poll, delay)
  }
 } catch (error) {
  if (error.status === 404) {
   setJob(current)
   view(current ? 'ready' : 'settings')
   message(current ? 'Предыдущая версия уже недоступна. Текущий результат можно скачать.' : error.message)
  } else {
   message('Связь с сервером прервалась.')
   $('#retry').hidden = false
  }
 }
}
$('#retry').onclick = poll
function continueEditing() {
 phrase.value = ''
 select(0, 0, 0, 0)
 view('settings')
}
$('#again').onclick = continueEditing
$('#resume').onclick = () => view('ready')
function resetOriginal() {
 $('#photo').src = originalURL
 if (previewURL) URL.revokeObjectURL(previewURL)
 current = parent = previewURL = result = null
 setJob(null)
 continueEditing()
 message('Восстановлен оригинал.')
}
$('#original').onclick = resetOriginal
$('#undo').onclick = () => {
 if (!parent) return resetOriginal()
 setJob(parent)
 view('waiting')
 poll()
}

// Keep generated images separate from catalogue favourites.
function storage(operation) {
 return new Promise((resolve, reject) => {
  const open = indexedDB.open('memdex-editor' + (profile?.user ? ':' + profile.user.id : ''), 1)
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
  const images = await storage(store => store.getAll())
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
$('#download').addEventListener('click', () => updateProgress(job))
$('#save').onclick = async () => {
 $('#save').disabled = true
 const record = {key:job, blob:result, time:Date.now()}
 try {
  await storage(store => store.put(record))
  if (job === record.key) $('#save').textContent = 'Сохранено в «Мои мемы»'
  updateProgress(record.key)
  gallery()
 } catch {
  $('#save').disabled = false
  message('Не удалось сохранить в браузере. Скачайте PNG.')
 }
}
accountReady.then(gallery)
if (id) {
 $('#picker').hidden = true
 $('#workspace').hidden = false
 $('#photo').onload = validate
 $('#photo').onerror = () => message('Исходный мем недоступен. Выберите другой.')
 $('#photo').src = originalURL
 if (job) {
  view('waiting')
  accountReady.then(poll)
 }
} else choose()

// A local picture can replace a rectangle in the original or the last LaMa
// result. The source stays in this tab, including when a generated PNG is used.
function previewPicture() {
 const box = $('#box'), fit = $('#fit-inside').checked
 box.style.backgroundImage = replacing && replacement ? 'url("' + replacement.src + '")' : ''
 box.style.backgroundSize = fit ? 'contain' : 'cover'
 box.classList.toggle('fitted', !!(replacing && replacement && fit))
 validate()
}
function editMode(picture) {
 replacing = picture
 $('#picture-tab').setAttribute('aria-pressed', picture)
 $('#text-tab').setAttribute('aria-pressed', !picture)
 $('#text-panel').hidden = picture
 $('#picture-panel').hidden = !picture
 $('#edit-heading').textContent = picture ? 'Что заменить?' : 'Где заменить текст?'
 $('#edit-guide').textContent = picture ? 'Обведите фрагмент на меме. Всё за пределами рамки сохранится, включая надписи.' : textGuide
 if (picture && !selection) select(.04, .20, .96, .80)
 previewPicture()
 message('')
}
$('#text-tab').onclick = () => editMode(false)
$('#picture-tab').onclick = () => editMode(true)
$('#fit-inside').onchange = previewPicture
$('#picture-pick').onclick = () => $('#picture-file').click()
async function loadPicture(blob, name, version) {
 if (version !== imageVersion) return
 if (replacement) {
  URL.revokeObjectURL(replacement.src)
  replacement = null
  $('#picture-fit').hidden = true
  $('#picture-pick').textContent = 'Выбрать файл'
  $('#picture-note').textContent = pictureGuide
  previewPicture()
 }
 if (!['image/jpeg','image/webp','image/png'].includes(blob.type) || blob.size > 10 * 1024 * 1024) {
  message('Выберите PNG, JPEG или WebP до 10 МБ.')
  return
 }
 const next = new Image()
 next.src = URL.createObjectURL(blob)
 try {
  await next.decode()
  if (next.naturalWidth * next.naturalHeight > 24000000) throw Error('Too large')
  if (version !== imageVersion) return
  replacement = next
  $('#picture-note').textContent = name
  $('#picture-fit').hidden = false
  $('#picture-pick').textContent = 'Выбрать другой файл'
  message('')
  previewPicture()
 } catch {
  if (version === imageVersion) message('Нужна читаемая картинка до 24 мегапикселей.')
 } finally {
  if (replacement !== next) URL.revokeObjectURL(next.src)
 }
}
$('#picture-file').onchange = event => {
 const file = event.target.files[0]
 event.target.value = ''
 if (file) loadPicture(file, file.name, ++imageVersion)
}
$('#apply-picture').onclick = async () => {
 if (composing || !selection || !replacement) return
 const region = selection, version = imageVersion
 const original = $('#photo'), w = original.naturalWidth, h = original.naturalHeight
 const canvas = document.createElement('canvas')
 canvas.width = w
 canvas.height = h
 const {left, top, right, bottom} = selection
 const x = Math.round(left*w), y = Math.round(top*h)
 const width = Math.round(right*w)-x, height = Math.round(bottom*h)-y
 const fit = $('#fit-inside').checked
 const scale = (fit ? Math.min : Math.max)(width/replacement.naturalWidth, height/replacement.naturalHeight)
 const rw = replacement.naturalWidth*scale, rh = replacement.naturalHeight*scale
 try {
  const ctx = canvas.getContext('2d')
  ctx.drawImage(original, 0, 0)
  ctx.beginPath()
  ctx.rect(x, y, width, height)
  ctx.clip()
  if (fit) {
   ctx.fillStyle = '#fff'
   ctx.fillRect(x, y, width, height)
  }
  ctx.drawImage(replacement, x+(width-rw)/2, y+(height-rh)/2, rw, rh)
  composing = true
  validate()
  const blob = await new Promise(resolve => canvas.toBlob(resolve, 'image/png'))
  if (!blob) throw Error('Canvas failed')
  if (!replacing || $('#settings').hidden || region !== selection ||
      version !== imageVersion || fit !== $('#fit-inside').checked) return
  composite = {blob, key:'picture-' + crypto.getRandomValues(new Uint32Array(4)).join('-'), time:Date.now()}
  $('#picture-download').href = $('#output').src = URL.createObjectURL(blob)
  $('#picture-save').textContent = 'Сохранить в «Мои мемы»'
  $('#picture-save').disabled = false
  view('picture-ready')
 } catch {
  message('Не удалось собрать картинку. Выберите другой файл.')
 } finally {
  canvas.width = canvas.height = 0
  composing = false
  validate()
 }
}
$('#picture-again').onclick = () => {
 URL.revokeObjectURL($('#picture-download').href)
 $('#picture-download').removeAttribute('href')
 composite = null
 if (previewURL) $('#output').src = previewURL
 else $('#output').removeAttribute('src')
 view('settings')
}
$('#picture-save').onclick = async () => {
 const record = composite
 $('#picture-save').disabled = true
 try {
  await accountReady
  await storage(store => store.put(record))
  if (composite === record) $('#picture-save').textContent = 'Сохранено в «Мои мемы»'
  gallery()
 } catch {
  $('#picture-save').disabled = false
  message('Не удалось сохранить в браузере. Скачайте PNG.')
 }
}
if (id && !job && params.has('picture')) {
 editMode(true)
 const key = params.get('picture'), version = ++imageVersion
 if (key) accountReady.then(async () => {
  try {
   const result = await request('/api/generation/' + encodeURIComponent(key) + '/result?background=true')
   await loadPicture(await result.blob(), 'Из генератора Memdex', version)
  } catch {
   if (version === imageVersion) message('Картинка из генератора недоступна. Выберите файл.')
  }
 })
}
