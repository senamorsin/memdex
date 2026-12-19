'use strict'
const $ = selector => document.querySelector(selector)
const grid = $('section'), dlg = $('dialog'), input = $('#query')
const modes = [...document.querySelectorAll('input[name=mode]')], note = $('small'), suggestions = [...document.querySelectorAll('nav button')]
let info, seq = 0, items = [], current = 0, saved = [], storageKey, controller
let loaded = 12, showingSaved = false
const resultCount = 100, pageSize = 12
const minGroupSize = 2
const tagId = (key, value) => JSON.stringify([key, value])
const publicCounts = new Map()
let searchResults = [], resultPage = 0, filteredResults = [], browsingTags = false
const facetNames = { audience: 'Аудитория', templates: 'Шаблон', mood: 'Настроение' }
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
 meaning: ['О чём шутка?', 'снова не выспался', 'сдача лаб', 'дедлайн завтра', 'пришла зарплата'],
 image: ['Что на картинке?', 'кот в шоке', 'собака за столом', 'два кота на диване', 'утка спит'],
 text: ['Слова с мема', 'как высыпаться', 'не будите во мне зверя', 'я не могу слушать', 'всё хорошо']
}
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
 suggestions.forEach((b, i) => { b.textContent = prompts[kind][i + 1] })
}

function readSaved() {
 try {
  const values = JSON.parse(localStorage.getItem(storageKey))
  if (Array.isArray(values)) return [...new Set(values.filter(id => typeof id === 'string' && /^[a-z0-9]+$/i.test(id)))]
 } catch {}
 return []
}
function syncSaved() {
 $('#favorites b').textContent = saved.length
 $('#favorites b').hidden = saved.length === 0
 for (const b of document.querySelectorAll('.mark,#like')) {
  const on = saved.includes(b.dataset.id)
  b.setAttribute('aria-pressed', on)
  b.title = on ? 'Убрать из избранного' : 'Добавить в избранное'
  b.setAttribute('aria-label', b.title)
  const label = b.querySelector('span')
  if (label) label.textContent = on ? 'В избранном' : 'В избранное'
 }
}
function toggleSaved(id) {
 const remove = saved.includes(id)
 saved = remove ? saved.filter(v => v !== id) : [id, ...saved]
 try { localStorage.setItem(storageKey, JSON.stringify(saved)) } catch {
  note.textContent = 'Сохранено только до закрытия страницы'
 }
 syncSaved()
 if (showingSaved && !dlg.open) restore()
}
window.addEventListener('storage', e => {
 if (e.key !== storageKey) return
 saved = readSaved()
 syncSaved()
 if (showingSaved && !dlg.open) restore()
})

function show(i) {
 const pageable = !browsingTags && !showingSaved && filteredResults.length > 0
 if (pageable && (i < 0 || i >= items.length)) {
  const index = (resultPage * pageSize + i + filteredResults.length) % filteredResults.length
  resultPage = Math.floor(index / pageSize)
  i = index % pageSize
  renderPage()
 }
 current = (i + items.length) % items.length
 const r = items[current]
 $('.image img').alt = r.caption || 'Мем'
 $('.image img').src = r.image
 renderFacets($('#detail-facets'), r.facets)
 $('#meaning').textContent = r.meaning || r.caption || 'Описание отсутствует'
 $('#ocr').textContent = r.ocr_raw || 'Текст не распознан'
 $('details').open = false
 $('details').hidden = !r.caption || !r.meaning
 $('#caption').textContent = r.caption || ''
 $('#source').hidden = !/^https?:\/\//i.test(r.source_url)
 if (!$('#source').hidden) $('#source').href = r.source_url
 $('#download').href = r.image
 $('#edit-meme').href = '/editor?id=' + encodeURIComponent(r.id)
 $('#download').download = 'memdex-' + r.id
 const total = pageable ? filteredResults.length : items.length
 $('#position').textContent = ((pageable ? resultPage * pageSize : 0) + current + 1) + ' / ' + total
 $('#prev').hidden = $('#next').hidden = total < 2
 $('#like').dataset.id = r.id
 syncSaved()
 if (!dlg.open) dlg.showModal()
 dlg.scrollTop = $('.side').scrollTop = 0
}
$('#like').onclick = () => toggleSaved(items[current].id)
$('#close').onclick = () => dlg.close()
$('#prev').onclick = () => show(current - 1)
$('#next').onclick = () => show(current + 1)
dlg.onclick = e => { if (e.target === dlg) dlg.close() }
dlg.onclose = () => { if (showingSaved) restore() }
document.addEventListener('keydown', e => {
 if (dlg.open) {
  if (e.key === 'ArrowLeft') show(current - 1)
  if (e.key === 'ArrowRight') show(current + 1)
 } else if (e.key === '/' && e.target !== input && !e.ctrlKey && !e.metaKey && !showingSaved) {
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
   if (typeof value === 'string' && value.trim()) result.push({key, label, value: value.trim()})
  }
 }
 return result
}
function renderFacets(container, facets) {
 container.replaceChildren()
 for (const tag of facetValues(facets)) {
  const related = publicCounts.get(tagId(tag.key, tag.value)) >= minGroupSize
  const chip = document.createElement(related ? 'a' : 'span')
  if (related) {
   chip.href = '/?' + new URLSearchParams({kind: tag.key, tag: tag.value})
   chip.title = 'Все мемы с этим тегом'
  }
  chip.textContent = tag.label + ' · ' + tagTitle(tag.key, tag.value)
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
})
function render(rows, matches = false) {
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
  picture.src = r.image
  open.append(picture)
  open.onclick = () => show(i)
  mark.className = 'mark icon'
  mark.innerHTML = '<svg aria-hidden="true"><use href="#heart"/></svg>'
  mark.dataset.id = r.id
  mark.onclick = () => toggleSaved(r.id)
  tile.append(open, mark)
  const tags = document.createElement('div')
  tags.className = 'facet-list'
  renderFacets(tags, r.facets)
  tile.append(tags)
  batch.append(tile)
  sizeCards.observe(tile)
 })
 grid.replaceChildren(batch)
 grid.setAttribute('aria-busy', 'false')
 syncSaved()
}
function updateFilters() {
 const filter = $('#facet-filter'), tags = new Map()
 $('#filters label').textContent = 'В результатах'
 for (const row of searchResults) for (const tag of facetValues(row.facets)) {
  const id = tagId(tag.key, tag.value)
  if (!tags.has(id)) tags.set(id, {label: tag.label + ' · ' + tagTitle(tag.key, tag.value), ids: new Set()})
  tags.get(id).ids.add(row.id)
 }
 filter.replaceChildren(new Option('Все теги', ''))
 for (const [value, group] of [...tags].sort((a,b) => a[1].label.localeCompare(b[1].label, 'ru'))) {
  if (group.ids.size < minGroupSize || group.ids.size === searchResults.length) continue
  filter.add(new Option(group.label + ' · ' + group.ids.size, value))
 }
 $('#filters').hidden = filter.options.length === 1
}
function renderPage() {
 const value = $('#facet-filter').value
 const filtered = value ? searchResults.filter(r => facetValues(r.facets).some(t => JSON.stringify([t.key, t.value]) === value)) : searchResults
 filteredResults = filtered
 const pages = Math.ceil(filtered.length / pageSize)
 resultPage = Math.max(0, Math.min(resultPage, pages - 1))
 const start = resultPage * pageSize
 $('h2').textContent = 'Результаты'
 note.textContent = filtered.length ? (start + 1) + '–' + Math.min(start + pageSize, filtered.length) + ' из ' + filtered.length : 'Нет совпадений'
 render(filtered.slice(start, start + pageSize), true)
 updatePager(pages)
}
function updatePager(pages) {
 $('#pagination').hidden = pages <= 1
 $('#page-count').textContent = 'Страница ' + (resultPage + 1) + ' из ' + pages
 $('#page-prev').disabled = resultPage === 0
 $('#page-next').disabled = resultPage >= pages - 1
}
async function tagGallery(url, signal, ticket) {
 const filter = $('#facet-filter')
 const options = (info.tag_options || []).filter(t => t.count >= minGroupSize)
 $('#filters label').textContent = 'По всей коллекции'
 filter.replaceChildren(new Option('Все теги', ''))
 for (const [key, name] of Object.entries(facetNames)) {
  const group = document.createElement('optgroup')
  group.label = name
  for (const t of options.filter(t => t.key === key).sort((a,b) => tagTitle(key,a.value).localeCompare(tagTitle(key,b.value), 'ru'))) {
   group.append(new Option(tagTitle(key,t.value) + ' · ' + t.count, JSON.stringify([key, t.value])))
  }
  if (group.childElementCount) filter.append(group)
 }
 $('#filters').hidden = !options.length
 const kind = url.searchParams.get('kind'), value = url.searchParams.get('tag')
 // Existing direct links remain valid when a group drops to a single image.
 const selected = info.tag_options?.find(t => t.key === kind && t.value === value)
 if (!selected) { render(info.examples); return }
 if (selected.count >= minGroupSize) filter.value = tagId(kind, value)
 const pages = Math.ceil(selected.count / pageSize)
 const page = Math.min(pages, Math.max(1, parseInt(url.searchParams.get('page'), 10) || 1))
 resultPage = page - 1
 grid.setAttribute('aria-busy', 'true')
 try {
  const data = await get('/api/tag?' + new URLSearchParams({kind, value, page}), signal)
  if (ticket !== seq) return
  const first = resultPage * pageSize
  $('h2').textContent = tagTitle(kind,value)
  note.textContent = (first + 1) + '–' + (first + data.items.length) + ' из ' + data.total
  render(data.items, true)
  updatePager(Math.ceil(data.total / pageSize))
 } catch {
  if (ticket === seq) empty('Не удалось загрузить мемы', 'Попробуйте ещё раз.', 'Повторить', () => restore('retry'))
 }
}
$('#facet-filter').onchange = e => {
 resultPage = 0
 if (!browsingTags) return renderPage()
 if (!e.target.value) return go()
 const [kind, tag] = JSON.parse(e.target.value)
 history.pushState(null, '', '/?' + new URLSearchParams({kind, tag}))
 restore()
}
function changePage(delta) {
 if (browsingTags) {
  const url = new URL(location.href)
  url.searchParams.set('page', resultPage + 1 + delta)
  history.pushState(null, '', url)
  restore()
 } else {
  resultPage += delta
  renderPage()
 }
 $('.toolbar').scrollIntoView({block:'start'})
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
function go(query = '', origin = 'navigation', replace = false) {
 const url = new URL('/', location.origin)
 if (query) url.searchParams.set('q', query)
 if (route !== 'meaning') url.searchParams.set('mode', route)
 if (url.href !== location.href) history[replace ? 'replaceState' : 'pushState'](null, '', url)
 loaded = 12
 restore(origin)
}
async function get(path, signal) {
 const reply = await fetch(path, {signal})
 if (!reply.ok) throw Object.assign(Error(reply.status), {status:reply.status})
 return reply.json()
}
async function restore(origin = 'navigation') {
 if (!info) { pendingOrigin = origin; return }
 const ticket = ++seq
 controller?.abort()
 controller = new AbortController()
 const signal = controller.signal, url = new URL(location.href)
 const q = (url.searchParams.get('q') || '').trim().slice(0,512)
 setMode(url.searchParams.get('mode'))
 showingSaved = url.hash === '#saved'
 browsingTags = !q && !showingSaved
 filteredResults = []
 if (showingSaved) $('#favorites').setAttribute('aria-current','page')
 else $('#favorites').removeAttribute('aria-current')
 document.body.className = showingSaved ? 'saved' : q || url.searchParams.has('tag') ? 'results' : ''
 $('#back').href = url.pathname + url.search
 $('.intro').hidden = showingSaved
 $('#back').hidden = !showingSaved
 $('#empty').hidden = $('#more').hidden = $('#filters').hidden = $('#pagination').hidden = true
 input.value = q
 refreshInput()
 $('h2').textContent = showingSaved ? 'Избранное' : q ? 'Результаты' : 'Подборка'
 note.textContent = ''
 if (showingSaved && saved.length === 0) {
  empty('Здесь будут избранные мемы','Нажмите на сердце рядом с мемом, чтобы сохранить его в этом браузере.','К поиску', () => go(q))
  return
 }
 if (browsingTags) return tagGallery(url, signal, ticket)
 if (!showingSaved || loaded === 12 || grid.classList.contains('matches')) render([])
 grid.setAttribute('aria-busy', 'true')
 note.textContent = showingSaved ? 'Загружаем…' : 'Ищем…'
 const slow = setTimeout(() => {
  if (ticket === seq && !showingSaved) note.textContent = 'Сравниваем мемы…'
 }, 1300)
 try {
  if (showingSaved) {
   const rows = await Promise.all(saved.slice(0,loaded).map(async id => {
    try { return await get('/api/meme/' + encodeURIComponent(id), signal) }
    catch (error) { if (error.status === 404) return null; throw error }
   }))
   if (ticket !== seq) return
   note.textContent = rows.includes(null) ? 'Часть мемов недоступна' : saved.length + ' · в этом браузере'
   render(rows.filter(Boolean))
   $('#more').hidden = loaded >= saved.length
  } else {
   const data = await get('/api/search?' + new URLSearchParams({q,mode:searchMode,k:resultCount,origin}), signal)
   if (ticket !== seq) return
   note.textContent = ''
   if (!data.items.length) {
    if (route === 'meaning') {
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
    return
   }
   searchResults = data.items.slice(0, resultCount)
   resultPage = 0
   updateFilters()
   renderPage()
  }
 } catch {
  if (ticket !== seq) return
  note.textContent = ''
  empty('Не удалось загрузить мемы','Попробуйте ещё раз.','Повторить', () => restore('retry'))
 } finally { clearTimeout(slow) }
}

$('#more').onclick = () => { loaded += 12; restore() }
function clearQuery() { go(''); input.focus() }
$('#clear').onclick = clearQuery
input.oninput = refreshInput
input.onkeydown = e => { if (e.key === 'Escape') clearQuery() }
$('form').onsubmit = e => {
 e.preventDefault()
 if (input.value.trim()) { go(input.value.trim(), 'typed'); input.blur() }
 else clearQuery()
}
for (const b of suggestions) b.onclick = () => go(b.textContent, 'example')
for (const radio of modes) radio.onchange = () => {
 if (!radio.checked || !info) return
 const draft = input.value
 route = radio.value
 if (new URLSearchParams(location.search).has('q')) go(draft.trim(), 'switch')
 else {
  go('', 'switch', true)
  input.value = draft
  refreshInput()
 }
}
window.addEventListener('popstate', () => { loaded = 12; restore() })
window.addEventListener('hashchange', () => {
 if (showingSaved !== (location.hash === '#saved')) restore()
})

async function start() {
 info = await get('/api/info')
 for (const t of info.tag_options || []) publicCounts.set(tagId(t.key, t.value), t.count)
 storageKey = 'memdex:saved:' + info.scope
 saved = readSaved()
 $('#status').textContent = info.count.toLocaleString('ru') + ' мемов'
 $('#status').hidden = false
 $('#benchmark').hidden = !info.benchmark_available
 setMode(new URLSearchParams(location.search).get('mode'))
 const draft = input.value
 restore(pendingOrigin)
 if (draft && !location.search) { input.value = draft; refreshInput() }
}
start().catch(() => {
 grid.setAttribute('aria-busy', 'false')
 empty('Поиск пока недоступен','Попробуйте обновить страницу.','Обновить', () => location.reload())
})
