'use strict'
const $ = selector => document.querySelector(selector)
const grid = $('main section'), dlg = $('#viewer'), input = $('#query')
const account = window.memdexAccount, removeMeme = $('#remove-meme')
let canModerate = false, viewerId = '', moderating = false
let libraryOwner = null, typedResults = [], pendingSave = Promise.resolve()
const importSaved = document.createElement('button')
importSaved.id = 'import-saved'
importSaved.type = 'button'
importSaved.hidden = true
$('#clear-recent').before(importSaved)
const photoPick = $('#photo-pick'), photoFile = $('#photo-file'), photoClear = $('#photo-clear')
const modes = [...document.querySelectorAll('input[name=mode]')], note = $('.toolbar small'), suggestions = [...document.querySelectorAll('.intro nav [data-example]')]
let sirius
const desktopModes = matchMedia('(min-width:1081px) and (pointer:fine)')
let info, seq = 0, items = [], current = 0, saved = [], storageKey, controller
let loaded = 12, showingSaved = false, showingRecent = false, recent = [], recentKey
const resultCount = 100, pageSize = 12
const minGroupSize = 2
const tagId = (key, value) => JSON.stringify([key, value])
const publicCounts = new Map()
let searchResults = [], resultPage = 0, filteredResults = [], searchKey = '', similar = ''
let fastResults = false
let ordering = 'normal', savedRevision = 0, searchStats = null, exposureRevision = 0
const preferences = $('#preferences'), orderList = $('#ordering'), orderNote = $('#order-note')
const orderChoices = [...document.querySelectorAll('input[name=order]')]
let activeTag = null, total = 0, viewURL, libraryDirty = false, libraryIds = []
let photo = null, photoId = ''
const emotion = $('#emotion-filter'), filter = $('#facet-filter')
const facetNames = { emotion: 'Эмоция', topics: 'Тема', format: 'Объём текста', audience: 'Аудитория', templates: 'Шаблон', mood: 'Настроение' }
const formatOrder = ['Без распознанного текста', 'До 5 слов', '6–20 слов', 'Больше 20 слов']
const catalogueLabel = document.createElement('p')
catalogueLabel.className = 'catalogue-label'
catalogueLabel.textContent = 'Во всей коллекции'
$('#detail-facets').before(catalogueLabel)
// Tags keep their stable catalogue keys in URLs and API calls.
const templateTitles = new Map([
 ['Two Buttons','Две кнопки'], ['Drake Hotline Bling','Дрейк выбирает'],
 ['Charlie Conspiracy (Always Sunny in Philidelphia)','Чарли у доски с нитками'],
 ['Panik Kalm Panik','Паника, спокойствие, паника'], ["Gru's Plan",'План Грю'],
 ['Two guys on a bus','Два пассажира автобуса'], ['UNO Draw 25 Cards','UNO — возьми 25 карт'],
 ['Running Away Balloon','Улетающий шарик'], ['Spider Man Triple','Три Человека-паука'],
 ['Two Paths','Две дороги'], ['Laughing Leo','Смеющийся Ди Каприо'],
 ['Tuxedo Winnie The Pooh','Винни-Пух в смокинге'], ['Inhaling Seagull','Кричащая чайка'],
 ['Left Exit 12 Off Ramp','Резкий поворот на съезд'], ['Bike Fall','Палка в колесе'],
 ['Squidward window','Сквидвард у окна'], ['Disaster Girl','Девочка на фоне пожара'],
 ['Anakin Padme 4 Panel','Энакин и Падме'], ['Distracted Boyfriend','Отвлёкшийся парень'],
 ["They're The Same Picture",'Это одна и та же картинка'], ['Roll Safe Think About It','Подумай об этом'],
 ['Waiting Skeleton','Ждущий скелет'], ['Sad Pablo Escobar','Грустный Пабло Эскобар'],
 ["But That's None Of My Business",'Кермит пьёт чай'], ['Trade Offer','Предлагаю обмен'],
 ['Bell Curve','Колоколообразная кривая'], ['Woman Yelling At Cat','Женщина кричит на кота'],
 ['X, X Everywhere','Они повсюду'], ['You Guys are Getting Paid','Вам за это платят?'],
 ['Boardroom Meeting Suggestion','Совещание в офисе'], ['Hide the Pain Harold','Гарольд, скрывающий боль'],
 ['Monkey Puppet','Обезьянка отводит взгляд']
])
const tagTitle = (key, value) => (key === 'templates' && templateTitles.get(value)) || value
const prompts = {
 meaning: ['О чём шутка?', 'снова не выспался', 'сдача лаб', 'дедлайн завтра', 'пришла зарплата',
  'пятница вечером', 'хочу в отпуск', 'забыл пароль', 'я в понедельник', 'план провалился', 'первая пара', 'ночной дожор', 'жду выходных'],
 image: ['Что на картинке?', 'кот в шоке', 'собака за столом', 'два кота на диване', 'утка спит',
  'пёс в очках', 'кот в коробке', 'ёжик в лесу', 'хомяк ест', 'злой гусь', 'енот и пицца', 'кот за ноутбуком', 'грустный пингвин'],
 text: ['Слова с мема', 'как высыпаться', 'я устал', 'где деньги', 'всё хорошо',
  'это фиаско', 'мои полномочия всё', 'я в моменте', 'просто так', 'ты кто такой', 'жизнь удалась', 'спокойной ночи', 'я не понял']
}
let currentExamples
function showExamples(kind, shuffle = false) {
 const choices = prompts[kind].slice(1).filter(text => !shuffle || !suggestions.some(b => b.textContent === text))
 for (const button of suggestions) {
  const index = Math.floor(Math.random() * choices.length)
  button.textContent = choices.splice(index, 1)[0]
 }
 currentExamples = kind
}
$('#shuffle').onclick = () => {
 showExamples(currentExamples, true)
 refreshInput()
}
showExamples('meaning')
let route = 'meaning', searchMode = 'auto', pendingOrigin = 'navigation'

function setMode(requested) {
 // Public URLs describe the user's intent. Keep old links from the comparison page usable.
 const visual = info.mistral ? 'mistral' : info.vision ? 'vision' : 'desc'
 const choices = {
  meaning: ['meaning', 'auto'], image: ['image', visual], text: ['text', 'rrf'],
  base: ['meaning', 'base'], desc: ['meaning', 'desc'],
  bm25: ['text', 'bm25'], ocr: ['text', 'ocr'], rrf: ['text', 'rrf'],
  mistral: ['image', visual]
 }
 if (info.vision) choices.vision = ['image', 'vision']
 for (const key of ['fusion', 'rerank', 'quality']) {
  const name = key === 'fusion' ? 'candidates' : key
  if (info[key]) choices[name] = ['meaning', name]
 }
 route = Object.hasOwn(choices, requested) ? requested : 'meaning'
 const [kind, backend] = choices[route]
 searchMode = backend
 for (const radio of modes) radio.checked = radio.value === kind
 input.placeholder = prompts[kind][0]
 if (currentExamples !== kind) showExamples(kind)
}

// Order is opt-in and separate from the query channel. Quoted and text-only
// searches stay on the original endpoint, including during an experiment.
function isQuote(q) {
 return /"[^"]+"|«[^»]+»|“[^”]+”|„[^“]+“|‘[^’]+’|'[^']+'/.test(q)
}
function setOrdering(url, q, library) {
 const requested = url.searchParams.get('order')
 const enabled = info.personalization && !library && !photoId && !similar
 const feed = enabled && requested === 'feed' && !q
 const eligible = enabled && !feed && ['meaning','image'].includes(route) && !isQuote(q)
 const variant = eligible && route === 'meaning' && saved.length ? window.memdexExperiment?.variant?.() : null
 ordering = 'normal'
 if (feed) ordering = 'feed'
 else if (sirius && eligible && !requested) ordering = 'personal'
 else if (eligible) ordering = variant || (['personal','discover'].includes(requested) ? requested : 'normal')
 // Exact text matches have a fixed order. Keep its place in the desktop toolbar.
 const fixed = enabled && !feed && route === 'text' && !isQuote(q)
 for (const radio of orderChoices) {
  radio.checked = radio.value === ordering
  radio.disabled = fixed
 }
 orderList.hidden = !(eligible || fixed) || !!variant
 preferences.hidden = !enabled || feed
 orderNote.textContent = ''
 if (feed && saved.length) orderNote.textContent = 'По вашему избранному. Уже сохранённые мемы скрыты.'
 else if (ordering === 'personal' && !variant) {
  orderNote.textContent = saved.length ? 'Мемы, похожие на избранные, поднимаются выше.' :
   'Пока порядок обычный. Сохраните мем в избранное, чтобы учесть его в поиске.'
 } else if (ordering === 'discover') {
  orderNote.textContent = 'Больше разных мемов по запросу. Уже сохранённые мемы скрыты.'
 } else if (enabled && !eligible && !feed && ['personal','discover'].includes(requested)) {
  orderNote.textContent = 'Для точного поиска сохраняем обычный порядок.'
 }
 if (sirius && ordering==='personal') orderNote.textContent='Учитываем твой профиль юмора и недавние просмотры.'
 orderNote.hidden = !orderNote.textContent
}
for (const radio of orderChoices) radio.onchange = () => {
 if (!radio.checked || radio.disabled || !info?.personalization || orderList.hidden) return
 const url = new URL(viewURL)
 if (!sirius && radio.value === 'normal') url.searchParams.delete('order')
 else url.searchParams.set('order', radio.value)
 const submitted = url.searchParams.has('q')
 if (submitted) url.searchParams.delete('page')
 const draft = input.value
 navigate(url, submitted ? 'switch' : 'navigation', !submitted)
 input.value = draft
 refreshInput()
}
$('#recommendations').onclick = e => {
 if (!plainClick(e)) return
 e.preventDefault()
 navigate(new URL(e.currentTarget.href))
}
window.addEventListener('memdex:experiment', () => {
 if (!viewURL || !info.personalization || dlg.open || showingSaved || showingRecent ||
     route !== 'meaning' || ordering === 'feed' || photoId || similar) return
 restore()
})

// Store only opaque IDs. Refetch public details before showing a saved or recent meme.
const validId = id => typeof id === 'string' && /^(?:[a-zA-Z0-9]+|ext-[a-f0-9]{64})$/.test(id)
function readIds(key) {
 try {
  const values = JSON.parse(localStorage.getItem(key))
  if (Array.isArray(values)) return [...new Set(values.filter(validId))]
 } catch {}
 return []
}
function writeIds(key, ids) {
 try {
  localStorage.setItem(key, JSON.stringify(ids))
  return true
 } catch {
  window.memdexToast?.('Изменения сохранятся только до закрытия страницы')
  return false
 }
}
// Guest saves predating this feature remain undated. The server owns account dates.
function guestTimes(ids) {
 try {
  const all = JSON.parse(localStorage.getItem(storageKey + ':time'))
  if (all) return Object.fromEntries(ids.filter(id => Number.isSafeInteger(all[id]) && all[id] > 0).map(id => [id, all[id]]))
 } catch {}
 return {}
}
function savedEvent(id, revision = exposureRevision) {
 const detail = revision === exposureRevision ? {id} : {id,stale:true}
 window.dispatchEvent(new CustomEvent('memdex:saved', {detail}))
}
function remember(id) {
 // Opening an item in this list must not change its neighbours while paging through it.
 if (showingRecent || recent[0] === id) return
 recent = [id, ...recent.filter(v => v !== id)].slice(0, 60)
 writeIds(recentKey, recent)
}
function syncSaved() {
 const guest = !sirius && libraryOwner && showingSaved ? guestFavorites() : []
 importSaved.hidden = !guest.length
 importSaved.textContent = 'Скопировать из гостевого избранного · ' + guest.length
 for (const b of document.querySelectorAll('.mark,#like')) {
  const on = saved.includes(b.dataset.id)
  b.setAttribute('aria-pressed', on)
  b.title = on ? 'Убрать из избранного' : 'Добавить в избранное'
  b.setAttribute('aria-label', b.title)
  const label = b.querySelector('span')
  if (label) label.textContent = on ? 'В избранном' : 'В избранное'
 }
}
function updateLibrary(recentChanged = false) {
 if (!recentChanged) savedRevision++
 syncSaved()
 if (recentChanged ? !showingRecent : !showingSaved) return
 if (dlg.open) libraryDirty = true
 else restore('navigation', window.scrollY)
}
function guestFavorites() {
 const existing = new Set(saved)
 return readIds(storageKey).filter(id => !existing.has(id)).slice(0, 5000)
}
function setLibrary({user, favorites, can_moderate}) {
 const changed = libraryOwner !== (user?.id ?? null)
 libraryOwner = user?.id ?? null
 canModerate = !!libraryOwner && can_moderate === true
 syncModeration()
 saved = sirius || user ? favorites : readIds(storageKey)
 recentKey = 'memdex:recent:' + info.scope + (user ? ':' + user.id : '')
 recent = readIds(recentKey)
 if (changed) {
  typedResults = []
  savedRevision++
  searchKey = ''
 }
 return changed
}
window.addEventListener('memdex:account', event => {
 if (!storageKey) return
 const previous = saved
 const changed = setLibrary(event.detail)
 if (changed && libraryOwner && !Object.hasOwn(event.detail, 'can_moderate')) refreshAccount()
 if (changed && (showingSaved || showingRecent || ordering !== 'normal' ||
     (info.personalization && route === 'meaning' && window.memdexExperiment?.variant?.()))) {
  if (dlg.open) {
   endDetail()
   history.replaceState({}, '', viewURL)
  }
  loaded = pageSize
  restore()
 } else if (changed || previous.length !== saved.length || previous.some((id, i) => saved[i] !== id)) {
  updateLibrary()
 }
})
function refreshAccount() {
 account?.refresh().catch(() => window.memdexToast?.('Не удалось обновить профиль'))
}
window.addEventListener('pageshow', event => {
 if (event.persisted && storageKey) refreshAccount()
})
function syncOtherTabs() {
 try { localStorage.setItem('memdex:sync:v1', String(Date.now())) } catch {}
}
// Send mutations in click order and ignore late replies after account changes.
function saveChange(change) {
 const owner = libraryOwner
 pendingSave = pendingSave.then(async () => {
  if (owner !== libraryOwner) return
  const {favorites} = await change()
  if (owner !== libraryOwner) return
  saved = favorites
  updateLibrary()
  syncOtherTabs()
 }).catch(error => {
  if (owner === libraryOwner) window.memdexToast?.(error.status ? error.message : 'Не удалось сохранить избранное')
 })
 return pendingSave
}
importSaved.onclick = async () => {
 if (!libraryOwner) return
 importSaved.disabled = true
 await saveChange(() => account.write('/api/account/import', 'POST', {ids: guestFavorites()}))
 importSaved.disabled = false
}
function toggleSaved(id, undoIndex = null, previousTime = null) {
 if (!validId(id)) return
 if (sirius) return sirius.toggle(id)
 const owner = libraryOwner, revision = exposureRevision
 const offerUndo = (index, time) => window.memdexToast?.('Убрано из избранного', 'Вернуть', () => {
  if (owner === libraryOwner) toggleSaved(id, index, time)
 })
 if (owner) {
  return saveChange(async () => {
   const index = saved.indexOf(id)
   const remove = undoIndex === null && index >= 0
   const data = await account.write('/api/account/favorites/' + encodeURIComponent(id), remove ? 'DELETE' : 'PUT')
   if (libraryOwner === owner) {
    if (remove) offerUndo(index)
    else if (index < 0 && undoIndex === null && data.favorites.includes(id)) savedEvent(id,revision)
   }
   return data
  })
 }
 const index = saved.indexOf(id)
 if (index < 0) saved.splice(undoIndex ?? 0, 0, id)
 else if (undoIndex === null) {
  saved.splice(index, 1)
  offerUndo(index, guestTimes([id])[id])
 }
 if (writeIds(storageKey, saved)) {
  const times = guestTimes(saved)
  if (index < 0 && undoIndex === null) {
   times[id] = Math.floor(Date.now() / 1000)
   savedEvent(id)
  } else if (index < 0 && previousTime) times[id] = previousTime
  writeIds(storageKey + ':time', times)
 }
 updateLibrary()
}
$('#clear-recent').onclick = () => {
 recent = []
 sirius?.clearHistory()
 writeIds(recentKey, recent)
 loaded = pageSize
 restore()
}
window.addEventListener('storage', e => {
 if (!storageKey) return
 if (e.key === 'memdex:sync:v1' && libraryOwner) refreshAccount()
 if (e.key === storageKey || e.key === null) {
  if (libraryOwner) syncSaved()
  else {
   saved = readIds(storageKey)
   updateLibrary()
  }
 }
 if (e.key === recentKey || e.key === null) {
  recent = readIds(recentKey)
  if (showingRecent) updateLibrary(true)
 }
})
async function loadLibrary(limit, signal, reset = false, detailTicket = null) {
 // Keep the grid order while the viewer is open, including not-yet-loaded pages.
 if (reset) libraryIds = [...(showingSaved ? saved : recent)]
 const ids = libraryIds
 const start = reset ? 0 : loaded
 let rows = reset ? [] : [...items]
 const aliases = new Map()
 // Bound concurrent requests when a user returns to a long list.
 for (let offset = start; offset < Math.min(limit, ids.length); offset += pageSize) {
  const chunk = ids.slice(offset, Math.min(offset + pageSize, limit))
  const batch = await Promise.all(chunk.map(async id => {
   try {
    const row = await get('/api/meme/' + encodeURIComponent(id), signal)
    if (row.id !== id) aliases.set(id, row.id)
    return row
   } catch (error) {
    if (error.status === 404) return null
    throw error
   }
  }))
  if (detailTicket !== null && detailTicket !== detailSeq) return
  rows.push(...batch.filter(Boolean))
 }
 signal.throwIfAborted()
 loaded = Math.min(limit, ids.length)
 if (aliases.size) {
  const resolved = [...new Set(ids.map(id => aliases.get(id) || id))]
  loaded = new Set(ids.slice(0, loaded).map(id => aliases.get(id) || id)).size
  libraryIds = resolved
  if (!libraryDirty) {
   if (showingSaved) saved = [...resolved]
   else recent = [...resolved]
   if (!showingSaved) writeIds(recentKey, resolved)
   else if (!libraryOwner && writeIds(storageKey, resolved)) {
    const dates = guestTimes(ids), merged = {}
    for (const id of ids) {
     const key = aliases.get(id) || id
     if (dates[id]) merged[key] = Math.max(merged[key] || 0, dates[id])
    }
    writeIds(storageKey + ':time',merged)
    savedRevision++
   }
  }
 }
 const size = libraryIds.length
 rows = [...new Map(rows.map(row => [row.id, row])).values()]
 total = rows.length + Math.max(0, size - loaded)
 $('#more').hidden = loaded >= size
 $('#clear-recent').hidden = !showingRecent || !size
 if (loaded >= size && !rows.length) {
  note.textContent = ''
  $('#back').hidden = true
  if (size) {
   empty('Мемы больше недоступны', 'Попробуйте найти другие мемы в коллекции.', 'К поиску', returnToSearch)
   return
  }
  const title = showingSaved ? 'Здесь будут избранные мемы' : 'Здесь будут недавние мемы'
  const hint = showingSaved ? 'Нажмите на сердце рядом с мемом, чтобы сохранить его ' + (libraryOwner ? 'в аккаунте.' : 'в этом браузере.') : 'Откройте мем, чтобы он появился в недавних на этом устройстве.'
  empty(title, hint, 'К поиску', returnToSearch)
  return
 }
 note.textContent = rows.length < Math.min(loaded, size) ? 'Часть мемов недоступна' : size + (showingSaved && libraryOwner ? ' · в аккаунте' : ' · в этом браузере')
 render(rows)
}

let detailSeq = 0, dialogOrigin = '', targetIndex = null
function detailEvent(record) {
 viewerId = record?.id || ''
 syncModeration()
 dlg.dispatchEvent(new CustomEvent('memdex:detail', {detail: record}))
}
function syncModeration() {
 removeMeme.hidden = !canModerate || !validId(viewerId)
 removeMeme.disabled = moderating
}
removeMeme.onclick = () => {
 if (!dlg.open || removeMeme.hidden || moderating) return
 const id = viewerId, owner = libraryOwner
 if (window.confirm('Удалить этот мем из каталога? Он исчезнет из поиска и рекомендаций для всех пользователей.')) {
  changeCatalogue(id, owner, false)
 }
}
async function changeCatalogue(id, owner, restoreMeme) {
 if (moderating || !canModerate || libraryOwner !== owner || !validId(id)) return
 moderating = true
 syncModeration()
 try {
  const result = await account.write('/api/catalogue/' + encodeURIComponent(id), restoreMeme ? 'PUT' : 'DELETE')
  if (!result.ok) throw Error()
  // Query, feed, tag pages and libraries must all refetch after a moderation change.
  searchKey = ''
  searchStats = null
  searchResults = []
  typedResults = []
  if (!restoreMeme && dlg.open && viewerId === id) {
   libraryDirty = true
   closeDetail()
  } else restore('navigation',window.scrollY)
  refreshAccount()
  if (restoreMeme) window.memdexToast('Мем возвращён в каталог')
  else window.memdexToast('Мем удалён из каталога для всех', 'Вернуть', () => changeCatalogue(result.id, owner, true), 20000)
 } catch (error) {
  if (error.status === 403) refreshAccount()
  const failure = restoreMeme ? 'Не удалось вернуть мем в каталог' : 'Не удалось удалить мем'
  const message = error.status ? error.message : failure
  if (restoreMeme && canModerate && owner === libraryOwner) {
   window.memdexToast(message, 'Повторить', () => changeCatalogue(id, owner, true), 20000)
  } else window.memdexToast(message)
 } finally {
  moderating = false
  syncModeration()
 }
}
function resetActions() {
 $('#download').removeAttribute('href')
 $('#source').removeAttribute('href')
 $('#like').disabled = $('#similar').disabled = true
 detailEvent(null)
}
function endDetail() {
 detailSeq++
 targetIndex = null
 resetActions()
 if (dlg.open) dlg.close()
 $('.image img').removeAttribute('src')
}
function focusCard(index) {
 const card = grid.querySelectorAll('.card')[index]
 card?.focus({preventScroll:true})
 card?.scrollIntoView({block:'nearest'})
}
function returnToGrid() {
 endDetail()
 if (libraryDirty) restore('navigation', window.scrollY, items[current]?.id)
 else focusCard(current)
}
function closeDetail() {
 if (history.state?.detail) history.back()
 else {
  history.replaceState(history.state, '', viewURL)
  returnToGrid()
 }
}
function setPage(url, page) {
 if (page > 0) url.searchParams.set('page', page + 1)
 else url.searchParams.delete('page')
}
function stepDetail(delta) {
 if (!dlg.open || total < 2) return
 // Accumulate rapid clicks, keys and swipes while a page or a card is loading.
 const from = targetIndex ?? (resultPage * pageSize + current)
 targetIndex = (from + delta + total) % total
 show(targetIndex - resultPage * pageSize)
}
async function show(i, directId = null) {
 if (!items.length && !directId) return
 const ticket = ++detailSeq
 const signal = controller.signal
 resetActions()
 const separate = directId && i === -1
 let row, r, page, tagData
 try {
  if (!separate && (i < 0 || i >= items.length)) {
   const index = (resultPage * pageSize + i + total) % total
   if (showingSaved || showingRecent) {
    // The grid loads favourites progressively. Advance across its last loaded card.
    while (index >= items.length && loaded < libraryIds.length) {
     await loadLibrary(Math.max(loaded + pageSize, index + 1), signal, false, ticket)
     if (ticket !== detailSeq) return
    }
    i = index >= items.length ? 0 : index
   } else {
    page = Math.floor(index / pageSize)
    i = index % pageSize
    if (activeTag) {
     tagData = await fetchTag(activeTag, page, signal)
     if (ticket !== detailSeq) return
    }
    row = tagData ? tagData.items[i] : filteredResults[index]
   }
  }
  if (page === undefined) row = separate ? {id: directId} : items[i]
  if (!row) throw Object.assign(Error('Missing meme'), {status:404})
  // Never rely on cached data to reopen a meme after moderation changes.
  r = await get('/api/meme/' + encodeURIComponent(row.id), signal)
 } catch (error) {
  if (ticket !== detailSeq || error.name === 'AbortError') return
  const unavailable = error.status === 404
  const stepping = targetIndex !== null
  targetIndex = null
  if (stepping && !unavailable && dlg.open) {
   window.memdexToast?.('Не удалось перелистнуть. Попробуйте ещё раз.')
   return show(current)
  }
  if (unavailable && row) {
   const keep = item => item.id !== row.id
   searchResults = searchResults.filter(keep)
   if (filteredResults.length) renderPage()
   else {
    render(items.filter(keep), grid.classList.contains('matches'))
    total = items.length
   }
  }
  if (dlg.open || directId) closeDetail()
  const message = unavailable ? 'Мем больше недоступен' : 'Не удалось загрузить мем'
  if (document.body.classList.contains('home')) window.memdexToast?.(message)
  else note.textContent = message
  return
 }
 if (ticket !== detailSeq || signal.aborted) return
 targetIndex = null
 // Commit the grid, URL and position together only after the target is valid.
 if (page !== undefined) {
  if (tagData) showTagPage(tagData)
  else {
   resultPage = page
   renderPage()
  }
  setPage(viewURL, resultPage)
 }
 current = i
 if (searchMode === 'quality' && row.caption && row.id === r.id) {
  r.caption = row.caption
  r.meaning = row.meaning
 }
 const image = $('.image img')
 // Browsers can keep showing the previous image while a replacement loads.
 if (image.getAttribute('src') !== r.image) image.removeAttribute('src')
 image.alt = r.caption || 'Мем'
 image.src = r.image
 renderFacets($('#detail-facets'), r.facets)
 catalogueLabel.hidden = !$('#detail-facets a')
 $('#modalHeading').textContent = r.meaning ? 'Смысл шутки' : 'Описание'
 $('#meaning').textContent = r.meaning || r.caption || 'Описание отсутствует'
 $('#ocr').textContent = r.ocr_raw || 'Текст не распознан'
 $('#viewer details').open = false
 $('#viewer details').hidden = !r.caption || !r.meaning
 $('#caption').textContent = r.caption || ''
 $('#source').hidden = !/^https?:\/\//i.test(r.source_url)
 if ($('#source').hidden) $('#source').removeAttribute('href')
 else $('#source').href = r.source_url
 $('#download').href = r.image
 $('#edit-meme').href = '/editor?id=' + encodeURIComponent(r.id)
 $('#replace-picture').href = '/generate?id=' + encodeURIComponent(r.id)
 $('#download').download = 'memdex-' + r.id
 $('#position').textContent = separate ? '' : (resultPage * pageSize + current + 1) + ' / ' + total
 $('#prev').hidden = $('#next').hidden = !!separate || total < 2
 $('#like').dataset.id = r.id
 $('#like').disabled = $('#similar').disabled = false
 $('#similar').hidden = !info.similar
 syncSaved()
 remember(r.id)
 sirius?.act('open',r.id)
 // A single history entry for the viewer. Changing cards replaces that entry.
 const url = new URL(viewURL)
 url.searchParams.set('meme', r.id)
 if (!dlg.open && !directId) {
  savePosition()
  dialogOrigin = location.href
  history.pushState({...history.state, detail: dialogOrigin}, '', url)
 } else {
  if (!dlg.open) dialogOrigin = history.state?.detail || ''
  history.replaceState({...history.state, loaded}, '', url)
 }
 if (!dlg.open) dlg.showModal()
 dlg.scrollTop = $('.side').scrollTop = 0
 detailEvent(r)
 if (!directId && !showingRecent && !showingSaved && !activeTag && typedResults.includes(r.id)) {
  recordAction('open', r.id)
 }
}
async function recordAction(action, id) {
 if (sirius) return sirius.act(action,id)
 const owner = libraryOwner
 if (!owner || !validId(id)) return
 try {
  const data = await account.write('/api/achievements/' + action, 'POST', {id})
  if (owner === libraryOwner) account.progress(data.achievements)
 } catch {
  if (owner === libraryOwner) window.memdexToast?.('Не удалось обновить достижения')
 }
}
for (const button of [$('#download'), $('#save-file')]) {
 button.addEventListener('click', () => {
  if (button.hasAttribute('href')) recordAction('download', $('#like').dataset.id)
 })
}
$('#like').onclick = () => toggleSaved($('#like').dataset.id)
$('#similar').onclick = () => findSimilar($('#like').dataset.id)
$('#close').onclick = closeDetail
$('#prev').onclick = () => stepDetail(-1)
$('#next').onclick = () => stepDetail(1)
dlg.onclick = e => { if (e.target === dlg) closeDetail() }
dlg.oncancel = e => { e.preventDefault(); closeDetail() }
document.addEventListener('visibilitychange', () => {
 if (!document.hidden && dlg.open && targetIndex === null) show(current, $('#like').dataset.id)
})
document.addEventListener('keydown', e => {
 if ($('dialog[open]:not(#viewer)')) return
 if (dlg.open) {
  if (e.key === 'ArrowLeft' && !$('#prev').hidden) stepDetail(-1)
  if (e.key === 'ArrowRight' && !$('#next').hidden) stepDetail(1)
 } else if (e.key === '/' && e.target !== input && !e.ctrlKey && !e.metaKey && !showingSaved && !showingRecent) {
  e.preventDefault()
  input.focus()
  input.select()
 }
})

// Keep search results in relevance order. Page changes use the already received response.
function facetValues(facets) {
 if (!facets || typeof facets !== 'object') return []
 const result = []
 for (const [key, label] of Object.entries(facetNames)) {
  if (!Array.isArray(facets[key])) continue
  for (const value of facets[key]) {
   if (key === 'mood' && facets.emotion?.includes(value)) continue
   if (typeof value === 'string' && value.trim()) result.push({key, label, value: value.trim()})
  }
 }
 return result
}
function renderFacets(container, facets) {
 container.replaceChildren()
 for (const tag of facetValues(facets)) {
  if (tag.key === 'format' || (tag.key === 'mood' && facets.emotion?.length)) continue
  const related = publicCounts.get(tagId(tag.key, tag.value)) >= minGroupSize
  const chip = document.createElement(related ? 'a' : 'span')
  const title = tag.label + ' · ' + tagTitle(tag.key, tag.value)
  if (related) {
   chip.href = '/?' + new URLSearchParams(tag.key === 'emotion' ? {emotion: tag.value} : {kind: tag.key, tag: tag.value})
   chip.onclick = e => {
    if (!plainClick(e)) return
    e.preventDefault()
    navigate(new URL(chip.href))
   }
   chip.title = 'Все мемы с этим тегом во всей коллекции'
   chip.setAttribute('aria-label', title + '. ' + chip.title)
  }
  chip.textContent = title + (related ? ' →' : '')
  container.append(chip)
 }
 if (facets?.adult === true) {
  const chip = document.createElement('span')
  chip.textContent = '18+'
  container.append(chip)
 }
 container.hidden = !container.childElementCount
}
const sizeCards = new ResizeObserver(changes => {
 const gap = parseFloat(getComputedStyle(grid).columnGap)
 for (const entry of changes) {
  const tile = entry.target
  if (tile?.parentElement === grid) tile.style.gridRowEnd = 'span ' + Math.ceil((entry.contentRect.height + gap) / 4)
 }
 if (!grid.inert) grid.style.removeProperty('min-height')
})
const viewed = new IntersectionObserver(entries=>{
 for (const {target,intersectionRatio} of entries) {
  clearTimeout(target.viewTimer)
  if (intersectionRatio>=.5) target.viewTimer=setTimeout(()=>{
   if (target.isConnected && !document.hidden && !dlg.open && !document.querySelector('main').hidden)
    sirius.view(target.dataset.id)
  },1000)
 }
},{threshold:.5})
function render(rows, matches = false) {
 viewed.disconnect()
 // Keep the grid tall enough for the current scroll position until the
 // ResizeObserver sets the row spans for the incoming cards.
 if (grid.inert && rows.length) grid.style.minHeight = grid.offsetHeight + 'px'
 else grid.style.removeProperty('min-height')
 items = rows
 sizeCards.disconnect()
 grid.classList.toggle('matches', matches)
 grid.setAttribute('aria-label', matches ? 'Результаты поиска' : 'Мемы')
 const batch = document.createDocumentFragment()
 rows.forEach((r, i) => {
  const tile = document.createElement('div'), mark = document.createElement('button')
  const open = document.createElement('button'), picture = new Image()
  tile.className = 'tile'
  open.className = 'card'
  open.setAttribute('aria-haspopup','dialog')
  picture.alt = r.caption || r.ocr_raw || 'Мем ' + (i + 1)
  picture.loading = 'lazy'
  if (r.width && r.height) {
   picture.width = r.width
   picture.height = r.height
  } else if (r.aspect_ratio > 0) picture.style.aspectRatio = String(r.aspect_ratio)
  if (r.thumbnail) {
   if (r.width > 384) {
    picture.sizes = '(max-width:680px) 46vw, (max-width:1080px) 31vw, 23vw'
    picture.srcset = r.thumbnail + ' 384w, ' + r.thumbnail + '?width=640 640w'
   }
   picture.onerror = () => {
    picture.onerror = null
    picture.removeAttribute('srcset')
    picture.src = r.image
   }
  }
  picture.src = r.thumbnail || r.image
  if (sirius) {picture.dataset.id=r.id;viewed.observe(picture)}
  open.append(picture)
  open.onclick = () => show(i)
  mark.className = 'mark icon'
  mark.innerHTML = '<svg aria-hidden="true"><use href="#heart"/></svg>'
  mark.dataset.id = r.id
  mark.onclick = () => toggleSaved(r.id)
  const actions = document.createElement('div')
  actions.className = 'tile-actions'
  actions.append(mark)
  if (info.similar) {
   const related = document.createElement('button')
   related.className = 'tile-similar'
   related.innerHTML = '<svg aria-hidden="true"><use href="#stack"/></svg>Похожие'
   related.onclick = () => findSimilar(r.id)
   actions.prepend(related)
  }
  tile.append(open, actions)
  const tags = document.createElement('div')
  tags.className = 'facet-list'
  renderFacets(tags, r.facets)
  tile.append(tags)
  batch.append(tile)
  sizeCards.observe(tile)
 })
 grid.replaceChildren(batch)
 grid.inert = false
 filter.disabled = false
 grid.setAttribute('aria-busy', 'false')
 syncSaved()
}

function selectedTag() {
 const params = viewURL.searchParams
 return tagId(params.get('kind'), params.get('tag'))
}
function setEmotions(options, value, counts) {
 emotion.replaceChildren(new Option('Все эмоции', ''))
 for (const t of options.filter(t => t.key === 'emotion')) {
  const title = counts ? t.value + ' · ' + (counts[t.value] ?? 0) : t.value
  emotion.add(new Option(title, t.value))
 }
 if (value && options.some(t => t.key === 'emotion' && t.value === value)) emotion.value = value
 $('#emotions').hidden = emotion.options.length === 1
}
function tagCount(tag) {
 return emotion.value && tag.emotion_counts ? tag.emotion_counts[emotion.value] ?? 0 : tag.count
}
function setTags(options, local) {
 $('#filters label').textContent = local ? 'Среди найденных' : 'По всей коллекции'
 filter.replaceChildren(new Option('Все теги', ''))
 const selected = selectedTag()
 const labels = new Set([...emotion.options].map(t => t.value))
 for (const [key, name] of Object.entries(facetNames)) {
  if (key === 'emotion') continue
  const group = document.createElement('optgroup')
  group.label = name
  const tags = options.filter(t => t.key === key && (t.count >= minGroupSize ||
   (local && tagId(key, t.value) === selected)))
  tags.sort((a,b) => key === 'format' ? formatOrder.indexOf(a.value) - formatOrder.indexOf(b.value) :
   tagTitle(key,a.value).localeCompare(tagTitle(key,b.value), 'ru'))
  for (const t of tags) {
   if (key === 'mood' && labels.has(t.value)) continue
   group.append(new Option(tagTitle(key,t.value) + ' · ' + tagCount(t), tagId(key,t.value)))
  }
  if (group.childElementCount) filter.append(group)
 }
 if (viewURL.searchParams.has('tag') && [...filter.options].some(o => o.value === selected)) filter.value = selected
 $('#filters').hidden = filter.options.length === 1
}
function updateFilters() {
 const tags = new Map()
 for (const row of searchResults) for (const tag of facetValues(row.facets)) {
  const id = tagId(tag.key, tag.value)
  if (!tags.has(id)) tags.set(id, {...tag, count: 0})
  tags.get(id).count++
 }
 // Changing the emotion can leave zero or one matching cards. Keep the chosen tag removable.
 const selected = selectedTag()
 if (viewURL.searchParams.has('tag') && !tags.has(selected)) {
  const tag = info.tag_options?.find(t => tagId(t.key, t.value) === selected)
  if (tag) tags.set(selected, {key:tag.key, value:tag.value, count:0})
 }
 setTags([...tags.values()].filter(t => t.count < searchResults.length || tagId(t.key, t.value) === selected), true)
}
function reportExposure(stats, rows, offset) {
 const ticket = ++exposureRevision, {started, ...detail} = stats
 const eligible = !!info.personalization && !!saved.length && !!stats.query && route === 'meaning' && !isQuote(stats.query) &&
  !photoId && !similar && !activeTag && ['normal','personal'].includes(stats.kind)
 requestAnimationFrame(() => {
  if (ticket !== exposureRevision) return
  const elapsed = started == null ? 0 : performance.now() - started
  window.dispatchEvent(new CustomEvent('memdex:exposure', {detail:{...detail,offset,items:rows,eligible,elapsed}}))
 })
}
function renderPage() {
 filteredResults = searchResults
 if (filter.value) {
  const [key, value] = JSON.parse(filter.value)
  filteredResults = searchResults.filter(row => row.facets?.[key]?.includes(value))
 }
 total = filteredResults.length
 const pages = Math.ceil(total / pageSize)
 resultPage = Math.max(0, Math.min(resultPage, pages - 1))
 const start = resultPage * pageSize
 $('main .toolbar h2').textContent = similar || photoId ? 'Похожие мемы' : ordering === 'feed' ? 'Рекомендации' : 'Результаты'
 $('#fallback').hidden = !fastResults
 note.textContent = total ? (start + 1) + '–' + Math.min(start + pageSize, total) + ' из ' + total : 'Нет совпадений'
 render(filteredResults.slice(start, start + pageSize), true)
 updatePager(pages)
 if (searchStats && !photoId && !similar) {
  reportExposure(searchStats, items, start)
  searchStats = {...searchStats, cached:true, origin:'navigation', started:null}
 }
}
function updatePager(pages) {
 $('#pagination').hidden = pages <= 1
 $('#page-count').textContent = 'Страница ' + (resultPage + 1) + ' из ' + pages
 $('#page-prev').disabled = resultPage === 0
 $('#page-next').disabled = resultPage >= pages - 1
}
function fetchTag(tag, page, signal) {
 if (sirius) return sirius.tagPage(tag,page,pageSize)
 const params = new URLSearchParams({kind: tag.key, value: tag.value, page: page + 1})
 if (tag.emotion_counts && emotion.value) params.set('emotion', emotion.value)
 return get('/api/tag?' + params, signal)
}
function showTagPage(data) {
 total = data.total
 resultPage = data.page - 1
 const first = resultPage * pageSize
 $('.toolbar h2').textContent = tagTitle(activeTag.key, activeTag.value)
 note.textContent = total ? (first + 1) + '–' + (first + data.items.length) + ' из ' + total : 'Нет совпадений'
 render(data.items, true)
 updatePager(Math.ceil(total / pageSize))
 if (!total && emotion.value && activeTag.emotion_counts) {
  empty('Ничего не нашлось', 'Попробуйте другую эмоцию или уберите фильтр.', 'Сбросить эмоцию', () => {
   emotion.value = ''
   emotion.onchange()
  })
 }
}
async function tagGallery(options, signal) {
 setTags(options, false)
 activeTag = options.find(t => tagId(t.key, t.value) === selectedTag())
 if (emotion.value && !activeTag?.emotion_counts) {
  activeTag = options.find(t => t.key === 'emotion' && t.value === emotion.value)
 }
 if (!activeTag) {
  resultPage = 0
  total = 0
  render([])
  return
 }
 const page = Math.max(0, Math.min(resultPage, Math.ceil(tagCount(activeTag) / pageSize) - 1))
 const data = await fetchTag(activeTag, page, signal)
 signal.throwIfAborted()
 showTagPage(data)
}
function resetTags(url) {
 url.searchParams.delete('kind')
 url.searchParams.delete('tag')
 url.searchParams.delete('page')
}
filter.onchange = () => {
 const url = new URL(viewURL)
 resetTags(url)
 if (!url.searchParams.has('q') && !similar && !photoId && ordering !== 'feed' && emotion.value) {
  const tag = info.tag_options.find(t => tagId(t.key, t.value) === filter.value)
  // Old servers can only browse one tag at a time.
  if (filter.value && !tag?.emotion_counts) url.searchParams.delete('emotion')
  else url.searchParams.set('emotion', emotion.value)
 }
 if (filter.value) {
  const [kind, tag] = JSON.parse(filter.value)
  url.searchParams.set('kind', kind)
  url.searchParams.set('tag', tag)
 }
 navigate(url, 'navigation', false, 'toolbar')
}
emotion.onchange = () => {
 const url = new URL(viewURL)
 if (activeTag?.emotion_counts || url.searchParams.has('q') || similar || photoId || ordering === 'feed') url.searchParams.delete('page')
 else resetTags(url)
 if (emotion.value) url.searchParams.set('emotion', emotion.value)
 else url.searchParams.delete('emotion')
 navigate(url, 'navigation', false, 'toolbar')
}
function changePage(delta) {
 const url = new URL(viewURL)
 setPage(url, resultPage + delta)
 navigate(url, 'navigation', false, 'toolbar')
}
$('#page-prev').onclick = () => changePage(-1)
$('#page-next').onclick = () => changePage(1)
function empty(title, text, label, action) {
 render([])
 $('#empty h3').textContent = title
 $('#empty p').textContent = text
 $('#empty button').textContent = label
 $('#empty button').onclick = action
 $('#empty').hidden = false
}
function refreshInput() {
 $('#clear').hidden = !input.value
 $('kbd').hidden = !!input.value
 for (const b of suggestions) {
  if (b.textContent === input.value.trim()) b.setAttribute('aria-current','true')
  else b.removeAttribute('aria-current')
 }
}

// Keep page and filters in the URL. Only transient UI state belongs in history.
history.scrollRestoration = 'manual'
function savePosition() {
 if (!info || dlg.open) return
 history.replaceState({...history.state, top: window.scrollY, loaded}, '')
}
window.addEventListener('pagehide', savePosition)
function plainClick(e) {
 return !e.ctrlKey && !e.shiftKey && !e.metaKey && !e.altKey && e.button === 0
}
function navigate(url, origin = 'navigation', replace = false, position = 0) {
 const draft = input.value
 const keepDraft = position === 'toolbar' && draft !== (url.searchParams.get('q') || '')
 if (url.href !== location.href) {
  savePosition()
  const state = {}
  if (url.hash || url.searchParams.has('similar') || url.searchParams.get('order') === 'feed') {
   const sameList = url.hash && (showingSaved || showingRecent)
   const sameSimilar = !url.hash && !showingSaved && !showingRecent && similar && url.searchParams.get('similar') === similar
   const sameFeed = !url.hash && ordering === 'feed' && url.searchParams.get('order') === 'feed'
   const parent = sameList || sameSimilar || sameFeed ? history.state : null
   state.backTo = parent?.backTo || location.href
   state.steps = (parent?.steps || 0) + (replace ? 0 : 1)
  }
  history[replace ? 'replaceState' : 'pushState'](state, '', url)
 }
 if (dlg.open) endDetail()
 loaded = pageSize
 restore(origin, keepDraft ? 0 : position)
 // Changing a filter or page must not submit or discard an unfinished query.
 if (keepDraft) {
  input.value = draft
  refreshInput()
 }
}
function findSimilar(id) {
 if (!info.similar || !validId(id)) return
 const url = new URL('/', location.origin)
 url.searchParams.set('similar', id)
 navigate(url, 'similar')
}
function returnToSearch() {
 if (history.state?.steps) history.go(-history.state.steps)
 else navigate(new URL($('#back').href))
}
$('#home-link').onclick = e => {
 if (!plainClick(e) || !info) return
 e.preventDefault()
 if ($('main').hidden || !document.body.classList.contains('home')) navigate(new URL('/', location.origin))
 input.focus()
}
for (const link of [$('#favorites'), $('#recent')]) {
 link.onclick = e => {
  if (!plainClick(e)) return
  e.preventDefault()
  const url = new URL(location.href)
  url.hash = link.hash
  navigate(url)
  // Another device may have changed the collection since this page loaded.
  if (link.id === 'favorites' && libraryOwner) pendingSave.then(refreshAccount)
 }
}
$('#back').onclick = e => {
 if (!plainClick(e)) return
 e.preventDefault()
 returnToSearch()
}
// The film is for the first user-initiated semantic query in this tab.
// Following a results link, changing filters or restoring history never plays it.
const motionPreference = matchMedia('(prefers-reduced-motion: reduce)')
let expressReady, filmIntent = 0, openingSearch = false
function loadExpress() {
 return expressReady ||= import('./express/preview.js?v=2').then(preview => {
  preview.enableReplay(() => {
   if (route !== 'meaning' || !searchStats?.query || searchStats.query !== viewURL?.searchParams.get('q') ||
       isQuote(searchStats.query) || resultPage || items.length < 4 || grid.getAttribute('aria-busy') === 'true') return
   return {info, rows:filteredResults, detail:{...searchStats, items, offset:0}}
  })
  return preview
 }).catch(() => { expressReady = null })
}
if (!motionPreference.matches) loadExpress()
async function withSearchFilm(query, origin, runSearch) {
 const intent = ++filmIntent
 if (!info || route !== 'meaning' || !query || isQuote(query) ||
     !['typed','example'].includes(origin) || motionPreference.matches) return runSearch()
 const revision = seq
 // A fast submission may precede the module import. Bound the wait so a
 // missing or stalled animation cannot prevent someone from searching.
 let timer
 const preview = await Promise.race([
  loadExpress(), new Promise(resolve => { timer = setTimeout(resolve, 1800) })
 ])
 clearTimeout(timer)
 if (intent !== filmIntent || revision !== seq) return
 if (!preview?.wantsPlayback()) return runSearch()
 preview.start(query, info, runSearch, () => filteredResults)
}
function go(query = '', origin = 'navigation', replace = false) {
 openingSearch = Boolean(info && query)
 const url = new URL('/', location.origin)
 if (query) url.searchParams.set('q', query)
 if (route !== 'meaning') url.searchParams.set('mode', route)
 const requested = viewURL?.searchParams.get('order')
 if (['personal','discover'].includes(requested) || (sirius && requested==='normal')) url.searchParams.set('order', requested)
 if (emotion.value) url.searchParams.set('emotion', emotion.value)
 return withSearchFilm(query, origin, () => navigate(url, origin, replace))
}
// Keep only the last reduced image in this tab. The URL identifies the search,
// never the user's file. Re-encoding also strips the original EXIF metadata.
function forgetPhoto() {
 if (photo) URL.revokeObjectURL(photo.preview)
 photo = null
 $('#photo-clear img').removeAttribute('src')
}
photoClear.onclick = () => {
 forgetPhoto()
 go('', 'navigation', true)
 photoPick.focus()
}
photoPick.onclick = () => photoFile.click()
photoFile.onchange = async () => {
 const file = photoFile.files[0]
 photoFile.value = ''
 if (!file || !info?.image_upload) return
 if (!['image/jpeg','image/png','image/webp'].includes(file.type) || file.size > 5 * 1024 * 1024) {
  return window.memdexToast('Выберите JPEG, PNG или WebP до 5 МБ.')
 }
 const ticket = seq
 photoPick.disabled = true
 try {
  const bitmap = await createImageBitmap(file)
  const canvas = document.createElement('canvas')
  try {
   const scale = Math.min(1, 96 / Math.max(bitmap.width, bitmap.height))
   canvas.width = Math.max(1, Math.round(bitmap.width * scale))
   canvas.height = Math.max(1, Math.round(bitmap.height * scale))
   const ctx = canvas.getContext('2d')
   ctx.fillStyle = '#fff'
   ctx.fillRect(0, 0, canvas.width, canvas.height)
   ctx.drawImage(bitmap, 0, 0, canvas.width, canvas.height)
  } finally { bitmap.close() }
  const body = await new Promise(resolve => canvas.toBlob(resolve, 'image/jpeg', 0.88))
  if (!body) throw Error('Image encoding failed')
  if (ticket !== seq || dlg.open) return
  forgetPhoto()
  photo = {id: crypto.getRandomValues(new Uint32Array(1))[0].toString(36), body, preview: URL.createObjectURL(body)}
  const url = new URL('/', location.origin)
  url.searchParams.set('photo', photo.id)
  if (emotion.value) url.searchParams.set('emotion', emotion.value)
  navigate(url, 'photo', !!photoId)
 } catch {
  if (ticket === seq) window.memdexToast('Не удалось открыть картинку. Выберите другой файл.')
 } finally { photoPick.disabled = false }
}
async function get(path, signal, body, owner) {
 const headers = owner ? {'X-Memdex':'1', 'X-Memdex-User': String(owner)} : {}
 if (typeof body === 'string') {
  headers['Content-Type'] = 'application/json'
  headers['X-Memdex'] = '1'
 }
 if (sirius) headers['X-Memdex-Adult'] = String(+sirius.adult)
 const reply = await fetch(path, {signal, headers, cache:'no-store', referrerPolicy:'origin', method:body ? 'POST' : 'GET', body})
 if (!reply.ok) throw Object.assign(Error(reply.status), {status:reply.status})
 return reply.json()
}
async function search(q, origin, signal, started) {
 const params = new URLSearchParams({k:resultCount, grid:1})
 if (similar) params.set('id', similar)
 else if (!photoId) {
  params.set('q', q)
  params.set('mode', searchMode)
 }
 if (emotion.value) params.set('emotion', emotion.value)
 const path = (similar ? '/api/similar?' : photoId ? '/api/search/image?' : '/api/search?') + params
 const personalized = ordering !== 'normal'
 const key = personalized ? [path,ordering,libraryOwner,savedRevision,Math.floor(Date.now()/86400000)].join('|') :
  photoId ? path + '#' + photoId : path
 // Paging and filtering should not reissue the same search or log new queries.
 const cached = key === searchKey && origin === 'navigation'
 if (!cached) {
  const owner = ['typed', 'similar', 'photo'].includes(origin) ? libraryOwner : null
  let data
  if (sirius) {
   data = await sirius.results({query:q,field:searchMode,emotion:emotion.value,
    similar,photo:photoId ? photo.body : null,ordering})
  } else if (personalized) {
   const payload = {
    kind:ordering, q, mode:ordering === 'feed' ? 'auto' : searchMode,
    emotion:emotion.value || null, k:resultCount, grid:true, origin
   }
   if (!libraryOwner) {
    payload.saved = saved.slice(0, 50000)
    payload.times = guestTimes(payload.saved)
   }
   data = await get('/api/personalize', signal, JSON.stringify(payload), libraryOwner)
  } else {
   data = photoId ? await get(path, signal, photo.body, owner) : await get(similar ? path : path + '&origin=' + origin, signal, null, owner)
  }
  signal.throwIfAborted()
  typedResults = []
  if (!sirius && owner && owner === libraryOwner) {
   if (data.achievements) {
    account.progress(data.achievements)
    if (origin === 'typed') typedResults = data.items.slice(0, pageSize).map(item => item.id)
   } else refreshAccount()
  }
  searchKey = key
  fastResults = data.fallback === true
  searchStats = {
   kind:ordering, ms:data.ms, fallback:fastResults, query:q, mode:ordering === 'feed' ? 'auto' : searchMode,
   used:data.personalization?.used, applied:data.personalization?.applied
  }
  searchResults = data.items.slice(0, resultCount)
  for (const card of searchResults) {
   if (card.image) continue
   const id = encodeURIComponent(card.id)
   card.image = '/image/' + id
   card.thumbnail = '/thumbnail/' + id
  }
 }
 if (ordering === 'personal' && !orderList.hidden && saved.length && !searchStats.used) {
  orderNote.textContent = 'Для этих сохранений пока нет данных. Показан обычный порядок.'
 }
 searchStats = {...searchStats, origin, started, cached}
 updateFilters()
 renderPage()
 if (total) return
 if (filter.value) {
  empty('С этим тегом ничего не нашлось', 'Попробуйте убрать фильтр.', 'Все теги', () => {
   filter.value = ''
   filter.onchange()
  })
 } else if (ordering === 'feed' && !searchStats.used) {
  orderNote.hidden = true
  $('#back').hidden = true
  empty('Лента по вашему избранному', saved.length ?
   'Пока не удалось подобрать мемы. Попробуйте сохранить другие.' :
   'Нажмите на сердце рядом с понравившимся мемом. Здесь появятся рекомендации.', 'К поиску', returnToSearch)
 } else if (emotion.value) {
  empty('С этой эмоцией ничего не нашлось', 'Попробуйте убрать фильтр.', 'Все эмоции', () => {
   emotion.value = ''
   emotion.onchange()
  })
 } else if (photoId) {
  empty('Похожих мемов пока нет', 'Попробуйте другую картинку.', 'Выбрать картинку', photoPick.onclick)
 } else if (similar) {
  empty('Похожих мемов пока нет', 'Выберите другой мем.', 'Вернуться', returnToSearch)
 } else if (ordering === 'feed') {
  $('#back').hidden = true
  empty('Пока нет новых рекомендаций', 'Попробуйте сохранить ещё несколько мемов.', 'К поиску', returnToSearch)
 } else if (ordering === 'discover') {
  empty('Нет новых мемов по запросу', 'Поищите другую тему или верните в выдачу избранное.', 'Обычный поиск', () => orderChoices[0].click())
 } else if (route === 'meaning') {
  empty('Ничего не нашлось', 'Попробуйте другие слова.', 'Изменить запрос', () => {
   input.focus()
   input.select()
  })
 } else {
  empty('Ничего не нашлось', 'Попробуйте другие слова или смените способ поиска.', 'Искать по смыслу', () => {
   route = 'meaning'
   go(q, 'switch')
  })
 }
}
function restorePosition(top, ticket, focusId) {
 if (top == null) return
 // The masonry layout measures cards in ResizeObserver after rendering.
 requestAnimationFrame(() => requestAnimationFrame(() => {
  if (ticket !== seq) return
  if (focusId && items.length) {
   const index = items.findIndex(row => row.id === focusId)
   focusCard(index < 0 ? Math.min(current, items.length - 1) : index)
  } else if (top !== 'toolbar') window.scrollTo(0, top)
  else if (document.body.classList.contains('home')) window.scrollTo(0, 0)
  else $('.toolbar').scrollIntoView({block:'start'})
 }))
}
async function restore(origin = 'navigation', top = null, focusId = null) {
 openingSearch = false
 if (!info) { pendingOrigin = origin; return }
 exposureRevision++
 window.dispatchEvent(new Event('memdex:results-change'))
 const ticket = ++seq
 controller?.abort()
 controller = new AbortController()
 const signal = controller.signal, url = new URL(location.href)
 const id = url.searchParams.get('meme')
 url.searchParams.delete('meme')
 const sameSearch = viewURL?.search === url.search
 const wasLibrary = showingSaved || showingRecent
 viewURL = url
 const q = (url.searchParams.get('q') || '').trim().slice(0,512)
 setMode(url.searchParams.get('mode'))
 showingSaved = url.hash === '#saved'
 showingRecent = url.hash === '#recent'
 const library = showingSaved || showingRecent
 similar = !library && !q && validId(url.searchParams.get('similar')) ? url.searchParams.get('similar') : ''
 photoId = !library && !q && !similar && info.image_upload ? url.searchParams.get('photo') || '' : ''
 setOrdering(url, q, library)
 photoClear.hidden = !photoId || photo?.id !== photoId
 if (!photoClear.hidden) $('#photo-clear img').src = photo.preview
 const hasQuery = q || similar || photoId || ordering === 'feed'
 if (library || !q) typedResults = []
 filteredResults = []
 activeTag = null
 libraryDirty = false
 libraryIds = []
 resultPage = library ? 0 : Math.max(0, (parseInt(url.searchParams.get('page'), 10) || 1) - 1)
 for (const [selector, active] of [['#favorites', showingSaved], ['#recent', showingRecent]]) {
  if (active) $(selector).setAttribute('aria-current','page')
  else $(selector).removeAttribute('aria-current')
 }
 const options = info.tag_options || []
 const choice = url.searchParams.get('emotion') || (url.searchParams.get('kind') === 'emotion' ? url.searchParams.get('tag') : '')
 const tag = !library && !hasQuery && options.find(t => tagId(t.key, t.value) === selectedTag())
 setEmotions(library ? [] : options, choice, tag?.emotion_counts)
 document.body.className = showingSaved ? 'saved' : showingRecent ? 'recent' : hasQuery || emotion.value || tag ? 'results' : 'home'
 sirius?.display(document.body.classList.contains('home'))
 if (library) $('#home-link').removeAttribute('aria-current')
 else $('#home-link').setAttribute('aria-current', 'page')
 $('#back').href = history.state?.backTo || (library ? url.pathname + url.search : '/')
 $('.intro').hidden = library
 $('#back').hidden = !library && !similar && ordering !== 'feed'
 $('#fallback').hidden = true
 // Keep the previous results in place while the new mode is loading. They
 // must not be clickable once the URL is for a different result set.
 const switching = top === 'mode'
 if (switching) top = null
 // A short or empty result set must still accommodate a partly scrolled header.
 if (switching && window.scrollY) document.body.style.setProperty('--mode-scroll', window.scrollY + 'px')
 else document.body.style.removeProperty('--mode-scroll')
 const retain = switching && q && grid.childElementCount > 0
 $('#empty').hidden = $('#more').hidden = $('#pagination').hidden = $('#clear-recent').hidden = true
 if (!retain) $('#filters').hidden = true
 // Preserve an unfinished query in the hidden input while visiting the library.
 if (!sameSearch || !(library || wasLibrary)) input.value = q
 refreshInput()
 $('.toolbar h2').textContent = showingSaved ? 'Избранное' : showingRecent ? 'Недавние' : similar || photoId ? 'Похожие мемы' : ordering === 'feed' ? 'Рекомендации' : q ? 'Результаты' : 'По тегу'
 if (retain) {
  grid.inert = true
  filter.disabled = true
 } else render([])
 grid.setAttribute('aria-busy', 'true')
 note.textContent = library ? 'Загружаем…' : hasQuery || tag || emotion.value ? 'Ищем…' : ''
 const slow = setTimeout(() => {
  if (ticket === seq && hasQuery && !library) note.textContent = 'Сравниваем мемы…'
 }, 1300)
 const started = performance.now()
 try {
  if (library) await loadLibrary(Math.max(pageSize, loaded), signal, true)
  else if (photoId && photo?.id !== photoId) {
   note.textContent = ''
   empty('Выберите картинку снова', 'После обновления страницы картинка не сохраняется.', 'Выбрать картинку', photoPick.onclick)
  }
  else if (hasQuery) await search(q, origin, signal, started)
  else await tagGallery(options, signal)
  if (ticket !== seq) return
  restorePosition(top, ticket, focusId)
  if (validId(id)) await show(items.findIndex(r => r.id === id), id)
 } catch (error) {
  if (ticket !== seq || error.name === 'AbortError') return
  if (retain) $('#filters').hidden = true
  if (!library && !photoId && !similar && (q || ordering === 'feed')) {
   reportExposure({started, origin, mode:searchMode, query:q, kind:ordering, error:true, fallback:false, cached:false, ms:0}, [], 0)
  }
  note.textContent = ''
  if (ordering !== 'normal' && [401,409].includes(error.status)) {
   refreshAccount()
   empty('Аккаунт изменился','Проверьте его и повторите поиск.','Повторить', () => restore('retry'))
  }
  else if (photoId && [400, 413, 415, 422].includes(error.status)) empty('Не удалось прочитать картинку', 'Попробуйте другой JPEG, PNG или WebP.', 'Выбрать картинку', photoPick.onclick)
  else if (similar && error.status === 404) empty('Мем больше недоступен', 'Выберите другой мем.', 'Вернуться', returnToSearch)
  else empty('Не удалось загрузить мемы','Попробуйте ещё раз.','Повторить', () => restore('retry'))
 } finally { clearTimeout(slow) }
}

$('#more').onclick = async () => {
 const ticket = seq
 $('#more').disabled = true
 try {
  await loadLibrary(loaded + pageSize, controller.signal)
  if (ticket === seq) savePosition()
 } catch (error) {
  if (ticket === seq) note.textContent = 'Не удалось загрузить мемы. Попробуйте ещё раз.'
 } finally {
  $('#more').disabled = false
 }
}
function clearQuery() { go(''); input.focus() }
$('#clear').onclick = clearQuery
input.oninput = refreshInput
input.onkeydown = e => { if (e.key === 'Escape') clearQuery() }
$('.intro form').onsubmit = e => {
 e.preventDefault()
 if (input.value.trim()) { go(input.value.trim(), 'typed'); input.blur() }
 else clearQuery()
}
for (const b of suggestions) b.onclick = () => go(b.textContent, 'example')
for (const radio of modes) radio.onchange = () => {
 if (!radio.checked) return
 const draft = input.value
 route = radio.value
 if (!info) {
  input.placeholder = prompts[route][0]
  showExamples(route)
 }
 // A mode change may repeat the last submitted query, never submit a draft.
 if (photoId || ordering === 'feed') go('', 'switch')
 else {
  const url = new URL(viewURL || location.href)
  if (route === 'meaning') url.searchParams.delete('mode')
  else url.searchParams.set('mode', route)
  const submitted = url.searchParams.has('q')
  if (submitted) url.searchParams.delete('page')
  navigate(url, submitted ? 'switch' : 'navigation', !submitted, desktopModes.matches ? 'mode' : 0)
 }
 input.value = draft
 refreshInput()
}
window.addEventListener('popstate', () => {
 if (!info) return
 if (dlg.open && location.href === dialogOrigin) {
  // Closing a viewer opened on another page keeps the last viewed card visible.
  history.replaceState({...history.state, loaded}, '', viewURL)
  returnToGrid()
  return
 }
 if (dlg.open) endDetail()
 if (sirius) recent = sirius.history.slice(0,60)
 loaded = history.state?.loaded || pageSize
 restore('navigation', history.state?.top || 0)
})
async function start() {
 if (document.documentElement.hasAttribute('data-sirius')) {
  await import('/assets/main.js')
  sirius = await window.startSirius({
   content:$('main'),home:()=>navigate(new URL('/',location.origin)),
   find:q=>{route='meaning';go(q)},similar:findSimilar,open:id=>show(-1,id),remember,
   sync:ids=>{saved=ids;updateLibrary()}
  })
  dlg.addEventListener('memdex:used',e=>sirius.act(e.detail.action,e.detail.id))
  $('#query-notice').hidden=true
  $('#recommendations').hidden=true
 }
 const [metadata, profile] = sirius ? [sirius.metadata,sirius.profile] :
  await Promise.all([get('/api/info'), account?.init()])
 info = metadata
 setMode(new URLSearchParams(location.search).get('mode'))
 $('#compare-feed').hidden = !info.personalization
 $('#create-meme').hidden = $('#editor').hidden = $('#edit-meme').hidden = $('#replace-picture').hidden = !!info.test_instance
 photoPick.hidden = !info.image_upload
 for (const t of info.tag_options || []) publicCounts.set(tagId(t.key, t.value), t.count)
 storageKey = 'memdex:saved:' + info.scope
 setLibrary(profile || {user:null, favorites:[]})
 if (sirius) recent = sirius.history.slice(0,60)
 loaded = history.state?.loaded || pageSize
 const plural = new Intl.PluralRules('ru').select(info.count)
 $('#status').textContent = info.count.toLocaleString('ru') + ' ' + ({one:'мем', few:'мема'}[plural] || 'мемов') + ' в коллекции'
 $('#benchmark').hidden = !info.benchmark_available
 // A recommendations build can still be fetching the profile after search
 // becomes usable. Don't cancel a pending film or replay an active search.
 if (openingSearch || (viewURL && !document.body.classList.contains('home'))) return
 const draft = input.value
 // If the user submitted before /api/info returned, navigate() already
 // recorded the URL. Start the pending search once without pushing it again.
 const initialQuery = new URLSearchParams(location.search).get('q')
 withSearchFilm(initialQuery, pendingOrigin, () => restore(pendingOrigin, history.state?.top || 0))
 if (draft && !location.search) { input.value = draft; refreshInput() }
}
start().catch(error => {
 console.error(error)
 grid.setAttribute('aria-busy', 'false')
 empty('Поиск пока недоступен','Попробуйте обновить страницу.','Обновить', () => location.reload())
})
