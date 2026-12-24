'use strict'

const $ = selector => document.querySelector(selector)
const params = new URLSearchParams(location.search)
const sourceId = params.get('id')
const description = $('#prompt'), caption = $('#caption'), canvas = $('#canvas')
const topic = $('#topic')
const pose = $('#pose'), poseFromPhoto = $('#pose-from-photo')
const forms = {manual:{prompt:'', caption:''}, idea:{prompt:'', caption:''}}
const styleNames = {
 comic:'Комикс', photo:'Фотореализм', lowres:'Низкое качество', pixel:'Пиксельная графика',
 clay:'Пластилин', watercolor:'Акварель', cutout:'Аппликация', engraving:'Гравюра', retro:'Ретро'
}
let local = false, assisted = false, draftTopic = '', drafting = false
// Keep the generated version separate from the user's editable fields.
let lastIdea, browsingDraftHistory = false
let reference = '', preparingImage = false
let source, background, selected, statusData, user
let sending = false, refreshing = false, pollTimer, retry, version = 0
let retryDelay = 3000
let forge, premiere, seenBy
const reducedMotion = matchMedia('(prefers-reduced-motion: reduce)')
const seenKey = () => 'memdex:forge:seen:' + user.id
function loadFilm() {
 if (!forge) forge = import('./forge/player.js').catch(() => { forge = null })
 return forge
}
function showReplay() {
 $('#forge-option').hidden = !user || $('#generate').hidden || sending || pending() || !filmSeen()
}
function filmSeen() {
 if (seenBy === user.id) return true
 try { return localStorage.getItem(seenKey()) === '1' } catch { return false }
}
function rememberFilm() {
 seenBy = user.id
 try { localStorage.setItem(seenKey(), '1') } catch {}
 $('#forge-replay').checked = false
}
$('#forge-replay').onchange = () => { if ($('#forge-replay').checked) loadFilm() }
function endFilm(focus) {
 premiere = null
 showReplay()
 if (!focus || local) return
 if (pending()) showGame()
 else if (selected) {
  $('#result p').focus({preventScroll:true})
  reveal($('#result'), $('#result img'))
 }
}

async function request(path, options = {}) {
 let response
 try {
  response = await fetch(path, {
   mode:'same-origin', cache:'no-store', referrerPolicy:'origin', signal:AbortSignal.timeout(30000), ...options
  })
 } catch (error) {
  if (error.name === 'TimeoutError') throw new Error('Сервер долго отвечает. Попробуйте ещё раз.')
  throw new Error('Нет связи с сервером. Проверьте подключение.')
 }
 const data = await response.json().catch(() => null)
 if (response.ok && data) return data
 const message = typeof data?.detail === 'string' ? data.detail : 'Не удалось выполнить запрос.'
 throw Object.assign(new Error(message), {status:response.status})
}

function setMode(mode) {
 const toIdea = mode === 'idea'
 // Keep a user's handwritten copy safe while they try a generated draft.
 if (assisted !== toIdea) {
  forms[assisted ? 'idea' : 'manual'] = {
   prompt:description.value, caption:caption.value, pose:pose.value, fromPhoto:poseFromPhoto.checked
  }
  const form = forms[toIdea ? 'idea' : 'manual']
  description.value = form.prompt
  caption.value = form.caption
  pose.value = form.pose || ''
  poseFromPhoto.checked = !!form.fromPhoto
 }
 assisted = toIdea
 local = mode === 'local'
 if (mode === (sourceId ? 'local' : 'generate')) params.delete('mode')
 else params.set('mode', mode)
 history.replaceState(null, '', '/generate' + (params.size ? '?' + params : ''))
 $('input[name="mode"][value="' + mode + '"]').checked = true
 $('#ai-fields').hidden = $('#ai-actions').hidden = local
 $('#idea-fields').hidden = !assisted
 $('#local-fields').hidden = $('#local-actions').hidden = !local
 $('#format').hidden = local && !$('[value="auto"]').checked
 $('#format').textContent = local ? 'Одна строка внизу. Enter разделяет верх и низ.'
  : 'Место для надписи подберём по картинке. Enter разделяет верх и низ.'
 captionChanged()
 updateControls()
 preview()
 if (assisted && drafting) showGame()
}
for (const input of document.querySelectorAll('[name="mode"]')) {
 input.onchange = () => setMode(input.value)
 input.onclick = event => {
  if (event.detail && input.value === 'idea' && !drafting) {
   requestAnimationFrame(() => { if (assisted && !drafting) topic.focus() })
  }
 }
}
function showStyleOptions() {
 const style = $('[name="style"]:checked').value
 $('#lowres-options').hidden = style !== 'lowres'
 $('#style-options').hidden = style !== 'custom'
 $('#random-note').hidden = style !== 'random'
}
$('#styles').onchange = showStyleOptions
function showStrength() {
 const value = $('#lowres-strength').value
 $('#strength').value = value + ' %'
 $('#lowres-strength').style.setProperty('--level', value + '%')
}
$('#lowres-strength').oninput = showStrength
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

function gameFocused() {
 if (!$('#runner').contains(document.activeElement)) return false
 const box = $('#runner-play').getBoundingClientRect()
 return box.top < innerHeight && box.bottom > 0
}

function reveal(...targets) {
 const target = targets.find(el => el.offsetHeight <= innerHeight) || targets.at(-1)
 target.scrollIntoView({block:'nearest'})
}

function showGame() {
 const play = $('#runner-play')
 if (!play.getClientRects().length) return
 // Dismiss the on-screen keyboard and let Space work immediately after Enter.
 play.focus({preventScroll:true})
 reveal($('#waiting'), $('#runner'), play)
}

function preview() {
 let view = source ? 'source' : 'art'
 const waitingForIdea = assisted && drafting
 const waiting = pending() || waitingForIdea
 const showResult = selected && (!waitingForIdea || browsingDraftHistory)
 if (local) {
  if (background) view = 'canvas'
 } else if (sending || (waiting && !showResult)) {
  const job = statusData?.job
  view = 'waiting'
  const message = sending ? 'Отправляем задание…'
   : waitingForIdea ? 'Придумываем мем…'
   : job.state === 'queued' ? 'В очереди · впереди ' + job.ahead
   : job.waiting ? 'Ждём свободную видеокарту…' : 'Рисуем мем…'
  if ($('#waiting h2').textContent !== message) $('#waiting h2').textContent = message
 } else if (selected) {
  view = 'result'
  const img = $('#result img'), insert = $('#insert')
  const url = '/api/generation/' + encodeURIComponent(selected.id) + '/result'
  if (img.getAttribute('src') !== url) {
   $('#result p').textContent = 'Загружаем мем…'
   $('.result-links').hidden = true
   img.onload = () => {
    const style = styleNames[selected?.style]
    $('#result p').textContent = (style ? style + ' · ' : '') + 'Мем создан нейросетью. Доступен 24 часа.'
    $('.result-links').hidden = false
    if (document.activeElement === $('#result p')) reveal($('#result'), img)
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
 $('#model').hidden = local || (waitingForIdea && view === 'waiting')
 $('#back-to-job').hidden = view !== 'result' || !waiting
 $('#back-to-job').textContent = waitingForIdea ? 'Вернуться к игре' : 'К текущей генерации'
 // Overlapping image and draft requests belong to the same uninterrupted run.
 window.memdexRunner?.sync(pending() || drafting, view === 'waiting')
 if (premiere) {
  if (view === 'result' && selected.id !== statusData?.job?.id) premiere.end(false)
  else premiere.update(statusData?.job, view)
 }
 for (const card of $('#gallery').children) {
  card.setAttribute('aria-pressed', String(view === 'result' && selected.id === card.dataset.id))
 }
}
$('#back-to-job').onclick = () => {
 browsingDraftHistory = false
 if (!drafting || !assisted) selected = null
 preview()
 showGame()
}

function captionChanged() {
 $('#count').textContent = caption.value.length + ' / 200'
 if (local) draw()
 else portraitNotice()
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
  forms.manual.caption = text.slice(0, caption.maxLength).replace(/[\uD800-\uDBFF]$/, '')
  if (!assisted) caption.value = forms.manual.caption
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

description.oninput = updateControls
function promptValue() {
 return description.value.trim().replace(/\s+/g, ' ')
}

function needsDraft() {
 return assisted && (!draftTopic || draftTopic !== topic.value.trim())
}

function portraitNotice() {
 const inputs = needsDraft() ? [] : [description.value, caption.value]
 if (assisted) inputs.push(topic.value)
 const show = inputs.some(text => /(?:^|[^\p{L}\p{N}_])соколов(?:а|у|ым|е)?(?![\p{L}\p{N}_])/iu.test(text))
 $('#portrait').hidden = !show
 $('#pose-options').hidden = !show || needsDraft()
 $('#pose-toggle').hidden = !reference
 $('#pose-text').hidden = !!reference && poseFromPhoto.checked
}
poseFromPhoto.onchange = portraitNotice
function poseOptions() {
 if ($('#pose-options').hidden || local) return {}
 if (reference && poseFromPhoto.checked) return {pose_from_reference:true}
 const text = pose.value.trim().replace(/\s+/g, ' ')
 return text ? {pose:text} : {}
}

function postOptions(payload) {
 return {
  method:'POST', body:JSON.stringify(payload),
  headers:{'Content-Type':'application/json','X-Memdex':'1','X-Memdex-User':String(user.id)}
 }
}

topic.oninput = () => {
 $('#idea-error').textContent = ''
 updateControls()
}
for (const message of [$('#idea-note'), $('#idea-error'), $('#result p'), $('#issue')]) {
 message.onkeydown = event => {
  // Keep the feedback in view if the player is still pressing Space.
  if (event.code === 'Space') event.preventDefault()
 }
}
topic.onkeydown = event => {
 if (event.key === 'Enter' && !event.isComposing) {
  event.preventDefault()
  $('#draft').click()
 }
}
for (const button of $('#suggestions').children) button.onclick = () => {
 topic.value = button.textContent
 topic.oninput()
 topic.focus()
}
$('#draft').onclick = async () => {
 const input = topic.value.trim(), owner = user.id
 browsingDraftHistory = false
 drafting = true
 $('#idea-error').textContent = ''
 updateControls()
 preview()
 showGame()
 try {
  const previous = draftTopic === input ? lastIdea : undefined
  const data = await request('/api/generation/idea', {
   ...postOptions({topic:input, previous}), signal:AbortSignal.timeout(50000)
  })
  if (owner !== user?.id || topic.value.trim() !== input) return
  if (typeof data.prompt !== 'string' || typeof data.caption !== 'string' ||
      data.prompt.length > description.maxLength || data.caption.length > caption.maxLength) {
   throw new Error('Не удалось составить черновик. Попробуйте ещё раз.')
  }
  if (draftTopic !== input) {
   forms.idea = {}
   if (assisted) {
    pose.value = ''
    poseFromPhoto.checked = false
   }
  }
  draftTopic = input
  lastIdea = {prompt:data.prompt, caption:data.caption}
  Object.assign(forms.idea, lastIdea)
  if (assisted) {
   description.value = data.prompt
   caption.value = data.caption
   captionChanged()
  }
 } catch (error) {
  $('#idea-error').textContent = error.message
  if (error.status === 401 || error.status === 403 || error.status === 409) await refresh()
 } finally {
  const inGame = assisted && gameFocused()
  drafting = false
  updateControls()
  preview()
  if (inGame && pending()) {
   // The draft form expands above the game while the picture is still rendering.
   showGame()
  } else if (inGame) {
   // A late jump must land on a message, never on a button that starts a request.
   const feedback = $('#idea-error').textContent ? $('#idea-error') : $('#idea-note')
   feedback.focus({preventScroll:true})
   $('#idea-fields').scrollIntoView({block:'nearest'})
  }
 }
}

// This attachment goes only to the final render. Re-encode rather than
// forwarding the original file, its metadata or a local editor background.
async function prepareReference(file) {
 if (!['image/jpeg','image/webp','image/png'].includes(file.type)) throw new Error('Выберите JPEG, PNG или WebP.')
 if (file.size > 20 * 1024 * 1024) throw new Error('Выберите файл до 20 МБ.')
 const image = await createImageBitmap(file)
 try {
  const output = document.createElement('canvas')
  const scale = Math.min(1, 1024 / Math.max(image.width, image.height))
  output.width = Math.max(1, Math.round(image.width * scale))
  output.height = Math.max(1, Math.round(image.height * scale))
  const ctx = output.getContext('2d')
  ctx.fillStyle = '#fff'
  ctx.fillRect(0, 0, output.width, output.height)
  ctx.drawImage(image, 0, 0, output.width, output.height)
  for (const quality of [.91, .8, .65]) {
   const bytes = output.toDataURL('image/jpeg', quality).split(',')[1]
   if (bytes && bytes.length * .75 <= 1024 * 1024) return bytes
  }
  throw new Error('Не удалось сжать файл. Выберите картинку поменьше.')
 } finally {
  image.close()
 }
}
function setReference(bytes, name) {
 reference = bytes
 if (!reference) poseFromPhoto.checked = forms.manual.fromPhoto = forms.idea.fromPhoto = false
 $('#attachment').hidden = !reference
 $('#attachment strong').textContent = name
 $('#attach span').textContent = reference ? 'Заменить фото' : 'Добавить фото'
 if (reference) $('#attachment img').src = 'data:image/jpeg;base64,' + reference
 else $('#attachment img').removeAttribute('src')
 $('#reference-message').textContent = ''
 updateControls()
}
$('#remove-reference').onclick = () => {
 setReference('', '')
 $('#attach').focus()
}
$('#attach').onclick = () => $('#reference').click()
$('#reference').onchange = async event => {
 const file = event.target.files[0]
 if (!file) return
 event.target.value = ''
 preparingImage = true
 $('#reference-message').textContent = 'Готовим картинку…'
 updateControls()
 try {
  setReference(await prepareReference(file), file.name)
 } catch (error) {
  const reason = error.name === 'Error' ? error.message : 'Не удалось прочитать картинку.'
  $('#reference-message').textContent = reference ? reason + ' Оставили прежнее фото.' : reason
 } finally {
  preparingImage = false
  updateControls()
 }
}

function updateControls() {
 const data = statusData
 const unlimited = !!user && data?.unlimited === true
 const unlocked = unlimited || (user && data?.total > 0)
 const canGenerate = unlimited || (user && data?.remaining > 0)
 const active = sending || pending()
 const needsIdea = needsDraft()
 const drafted = assisted && !drafting && !needsIdea && !$('#idea-error').textContent
 $('#studio').toggleAttribute('data-drafting', assisted && drafting)
 $('#studio').toggleAttribute('data-drafted', drafted)
 $('#art h2').textContent = drafted ? 'Идея готова!' : 'Здесь появится мем'
 $('#art p').textContent = local ? 'Выберите файл или найдите мем в каталоге.'
  : drafted ? 'Проверьте сцену и надпись, выберите стиль и нажмите «Сгенерировать».'
  : assisted ? 'Назовите тему, а мы придумаем сцену и надпись. Перед генерацией всё можно изменить.'
  : 'Опишите картинку, выберите стиль и добавьте надпись.'
 $('#scene label').hidden = description.hidden = $('#caption-fields').hidden = $('#styles').hidden = needsIdea
 $('#source-note').hidden = assisted
 $('#privacy').hidden = needsIdea
 $('#suggestions').hidden = !needsIdea || drafting
 $('#attach').disabled = $('#remove-reference').disabled = preparingImage || sending
 topic.readOnly = drafting
 description.readOnly = caption.readOnly = assisted && drafting
 $('#pose-options').disabled = sending || (assisted && drafting)
 $('#draft').disabled = !!(drafting || !canGenerate || !topic.value.trim() || caption.disabled || refreshing || sending)
 $('#draft span').textContent = drafting ? 'Думаем…' : needsIdea ? 'Придумать' : 'Ещё вариант'
 const note = drafting ? 'Придумываем шутку и сцену. Обычно это занимает 15–25 секунд.'
  : needsIdea ? 'Нейросеть придумает абсурдный мем на вашу тему. Не вводите личные данные.'
  : 'Черновик готов. Его можно отредактировать.'
 if ($('#idea-note').textContent !== note) $('#idea-note').textContent = note
 portraitNotice()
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
 $('#generate').hidden = !!access || needsIdea
 showReplay()
 if (!local && canGenerate && data.available && !active && !filmSeen() && !reducedMotion.matches) loadFilm()
 $('#generate span').textContent = active ? 'Генерация в процессе…' : 'Сгенерировать'
 const length = [...promptValue()].length
 $('#generate').disabled = !!(active || !data?.available || !canGenerate || caption.disabled || length < 3 ||
  refreshing || preparingImage || needsIdea || (assisted && drafting))
 $('#hint').textContent = !data ? (refreshing ? 'Проверяем доступ…' : '')
  : active ? 'Можно обновить страницу. Статус сохранится.'
  : !data.available ? 'Генератор временно недоступен. Проверим снова автоматически. Ваш текст останется в форме.'
  : !unlocked ? 'Первые 3 достижения откроют одну генерацию.'
  : !canGenerate ? (data.next ? 'Следующая награда за ' + data.next + ' из 11 достижений.' : 'Вы использовали все генерации.')
  : needsIdea ? ''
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
   browsingDraftHistory = drafting
   selected = item
   if (local) setMode('generate')
   else preview()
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
 if (pending()) {
  const delay = document.hidden ? 5000 : job.state === 'running' && !job.waiting ? 1000 : 2000
  pollTimer = setTimeout(() => refresh(false), delay)
 }
 else if (!data.available && !document.hidden) {
  pollTimer = setTimeout(() => { if (!document.hidden) refresh(!user) }, 10000)
 }
}

async function refresh(account = true) {
 if (sending && !account) return
 clearTimeout(pollTimer)
 const ticket = ++version
 refreshing = true
 updateControls()
 try {
  const tab = !account && user ? {headers:{'X-Memdex-User':String(user.id)}} : {}
  const [profile, data] = await Promise.all([account ? request('/api/account') : {user}, request('/api/generation', tab)])
  if (ticket !== version) return
  if (user && user.id !== profile.user?.id) {
   location.reload()
   return
  }
  user = profile.user
  $('#profile span').textContent = user?.username || 'Войти'
  $('#profile').title = user ? 'Достижения · ' + user.username : 'Войти'
  $('#profile').setAttribute('aria-label', $('#profile').title)
  $('#issue').textContent = ''
  applyState(data)
  retryDelay = 3000
 } catch (error) {
  if (ticket !== version) return
  if (error.status === 409 && !account) {
   location.reload()
   return
  }
  $('#issue').textContent = error.message
  // Retry only status reads. A connection can drop even on the first visit.
  premiere?.end(false)
  if ((!error.status || error.status >= 500) && !document.hidden) {
   $('#issue').textContent += ' Проверим связь автоматически.'
   pollTimer = setTimeout(() => { if (!document.hidden && !sending) refresh() }, retryDelay)
   retryDelay = Math.min(30000, retryDelay * 2)
  }
 } finally {
  if (ticket === version) {
   const finishedGame = !pending() && !(assisted && drafting) && gameFocused()
   refreshing = false
   updateControls()
   preview()
   if (finishedGame && !premiere) {
    const feedback = selected ? $('#result p') : $('#issue')
    feedback.focus()
   }
  }
 }
}

function makeKey() {
 return Array.from(crypto.getRandomValues(new Uint8Array(16)), byte => byte.toString(16).padStart(2, '0')).join('')
}
$('#generate').onclick = async () => {
 const style = $('[name="style"]:checked').value
 const replay = $('#forge-replay').checked
 const movie = !reducedMotion.matches && (replay || !filmSeen()) && loadFilm()
 const origin = $('#generate').getBoundingClientRect()
 const scene = {
  prompt:promptValue(),
  style:styleNames[style] || (style === 'custom' ? $('#custom-style').value.trim() || 'Без стиля' : 'Случайный'),
  reference:reference ? $('#attachment img').cloneNode() : null,
  seed:Math.floor(Math.random() * 1000000)
 }
 const hasText = !!caption.value.trim()
 const options = postOptions({
  prompt:scene.prompt, caption:caption.value,
  style, source_id:source ? source.id || sourceId : null,
  ...(assisted && {topic:draftTopic}),
  ...(reference && {reference}),
  ...poseOptions(),
  ...(style === 'lowres' && {lowres_strength:$('#lowres-strength').valueAsNumber}),
  ...(style === 'custom' && {custom_style:$('#custom-style').value.trim()})
 })
 const body = options.body
 // If a reply was lost, retrying this exact submission must not spend a second credit.
 if (!retry || retry.body !== body || retry.user !== user.id) retry = {body, user:user.id, key:makeKey()}
 const ticket = ++version
 sending = true
 let submitted = false
 $('#issue').textContent = ''
 updateControls()
 preview()
 try {
  options.headers['Idempotency-Key'] = retry.key
  const data = await request('/api/generation', options)
  if (ticket !== version) return
  retry = null
  selected = null
  applyState(data)
  submitted = true
  // The optional film only observes the accepted job. It cannot submit or
  // retry an image request, even if the game restarts or the module fails.
  if (movie) movie.then(player => {
   if (local || statusData?.job?.id !== data.job?.id || (selected && selected.id !== data.job?.id)) return
   if (!player || (!replay && filmSeen())) return endFilm(true)
   premiere = player.start({job:data.job, scene, caption:hasText, origin, onEnd:endFilm, onShow:rememberFilm})
   if (premiere) preview()
   else endFilm(true)
  }).catch(() => premiere ? premiere.end() : endFilm(true))
 } catch (error) {
  if (ticket !== version) return
  if (error.status >= 400 && error.status < 500) retry = null
  if (error.status !== 422) await refresh()
  if (!pending()) $('#issue').textContent = error.message
 } finally {
  sending = false
  updateControls()
  preview()
  if (submitted && !movie && !local && document.activeElement === document.body) {
   if (pending()) showGame()
   else $('#preview').scrollIntoView({block:'nearest'})
  }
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
window.addEventListener('online', () => {
 if (!document.hidden && !sending && !refreshing) refresh()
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
showStyleOptions()
showStrength()
const mode = params.get('mode')
setMode(['generate', 'idea', 'local'].includes(mode) ? mode : sourceId ? 'local' : 'generate')
refresh()
