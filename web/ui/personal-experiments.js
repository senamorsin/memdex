'use strict'

;(() => {
 const by = id => document.getElementById(id)
 const setup = by('pair-form'), fields = setup.elements, area = by('pair-area')
 const vote = by('pair-vote'), outcome = by('pair-outcome'), viewer = by('study-view')
 const study = window.memdexExperiment
 const labels = {personal:'Для меня', discover:'Открытия', feed:'Рекомендации'}
 const controls = {personal:'Обычный поиск', discover:'Поиск без избранного', feed:'Средний профиль'}
 const answers = {left:'Слева', right:'Справа', tie:'Одинаково', skip:'Пропустить'}
 const hints = {
  personal:'Один поиск учитывает избранное, другой сохраняет исходный порядок. Для точных цитат порядок одинаков.',
  discover:'В обеих подборках исключено избранное. Одна из них дополнительно снижает повторы похожих мемов.',
  feed:'В обеих лентах нет сохранённых мемов. Сравним средний профиль с учётом давности и разнообразия.'
 }
 let info, pair, requestNumber = 0, loading

 function showMessage(id, text = '') {
  by(id).textContent = text
  by(id).hidden = !text
 }
 function displaySettings() {
  const kind = fields.kind.value
  by('study-query').hidden = fields.query.disabled = kind === 'feed'
  by('study-hint').textContent = hints[kind]
  by('study-weight').textContent = fields.weight.value + '%'
  by('study-diversity').textContent = fields.diversity.value + '%'
  for (const label of setup.querySelectorAll('[data-for]')) {
   label.hidden = !label.dataset.for.split(' ').includes(kind)
  }
 }
 function guestProfile() {
  const key = 'memdex:saved:' + info.scope
  let ids, dates
  try { ids = JSON.parse(localStorage.getItem(key)) } catch {}
  try { dates = JSON.parse(localStorage.getItem(key + ':time')) } catch {}
  const saved = Array.isArray(ids) ? [...new Set(ids.filter(id => typeof id === 'string' && /^(?:[a-zA-Z0-9]+|ext-[a-f0-9]{64})$/.test(id)))].slice(0,50000) : []
  const times = Object.fromEntries(saved.filter(id => Number.isSafeInteger(dates?.[id]) && dates[id] > 0).map(id => [id,dates[id]]))
  return {saved, times}
 }
 async function library() {
  const response = await fetch('/api/account', {cache:'no-store', referrerPolicy:'origin'})
  if (!response.ok && response.status !== 404) throw Error()
  const profile = response.ok ? await response.json() : {}
  const owner = profile.user?.id, history = owner ? {} : guestProfile()
  const count = (owner ? profile.favorites : history.saved).length
  by('study-library').textContent = (owner ? 'В аккаунте' : 'В этом браузере') + ' · в избранном ' + count
  return {owner, history, count}
 }
 function displayOptIn() {
  const enabled = study.enabled()
  by('study-opt').textContent = enabled ? 'Выйти из теста' : 'Участвовать в тесте'
  by('study-message').textContent = enabled ? 'Участие включено' : 'Участие выключено'
 }
 by('study-opt').onclick = () => {
  try {
   study.enable(!study.enabled())
   displayOptIn()
  } catch { by('study-message').textContent = 'Для участия разрешите сохранение данных в браузере.' }
 }
 window.addEventListener('memdex:experiment',displayOptIn)
 async function init() {
  try {
   const response = await fetch('/api/info', {cache:'no-store'})
   if (!response.ok) throw Error()
   info = await response.json()
   if (!info.personalization) {
    by('study-library').textContent = 'В этом каталоге персонализация недоступна.'
    return
   }
   for (const item of info.tag_options || []) {
    if (item.key === 'emotion') fields.emotion.add(new Option(item.value,item.value))
   }
   by('study-emotion').hidden = fields.emotion.options.length < 2
   await library()
   displayOptIn()
   by('study-opt').disabled = by('pair-fields').disabled = false
  } catch {
   by('study-library').textContent = 'Не удалось подготовить сравнение. Обновите страницу.'
  }
 }
 function tab() {
  const active = location.hash === '#personalization'
  by('models').hidden = by('download').hidden = by('report').hidden = active
  by('personalization').hidden = !active
  document.title = active ? 'Memdex · Персонализация' : 'Memdex · Сравнение моделей'
  for (const link of document.querySelectorAll('.lab-tabs a')) {
   if ((link.hash === '#personalization') === active) link.setAttribute('aria-current','page')
   else link.removeAttribute('aria-current')
  }
  if (active && !loading) loading = init()
  window.scrollTo(0,0)
 }
 async function post(name, body, owner) {
  const headers = {'Content-Type':'application/json','X-Memdex':'1','X-Memdex-Participant':study.id()}
  if (owner) headers['X-Memdex-User'] = String(owner)
  const response = await fetch('/api/personal-study/' + name, {
   method:'POST', cache:'no-store', referrerPolicy:'origin', mode:'same-origin', headers, body:JSON.stringify(body)
  })
  const data = await response.json()
  if (!response.ok) throw Object.assign(new Error(),{detail:typeof data.detail === 'string' ? data.detail : ''})
  return data
 }
 function renderSide(side, cards) {
  const group = by(side + '-memes')
  by('pair-' + side).textContent = answers[side]
  group.replaceChildren()
  if (!cards.length) group.textContent = 'Мемов нет'
  cards.forEach((card,i) => {
   const button = document.createElement('button'), picture = new Image(), pos = document.createElement('span')
   button.type = 'button'
   button.setAttribute('aria-haspopup','dialog')
   button.setAttribute('aria-label', answers[side] + ', мем ' + (i+1) + '. Увеличить')
   const id = encodeURIComponent(card.id), image = '/image/' + id
   picture.alt = 'Мем ' + (i+1)
   picture.src = '/thumbnail/' + id + '?width=640'
   picture.onerror = () => {
    picture.onerror = null
    picture.src = image
   }
   pos.textContent = i+1
   button.append(picture,pos)
   button.onclick = () => {
    const full = viewer.querySelector('img')
    full.alt = answers[side] + ' · мем ' + (i+1)
    full.src = image
    viewer.showModal()
   }
   group.append(button)
  })
 }
 viewer.onclick = e => { if (e.target === viewer || e.target.closest('button')) viewer.close() }

 function poll(name, question, required = false) {
  const group = document.createElement('fieldset'), legend = document.createElement('legend'), choices = document.createElement('div')
  legend.textContent = question
  group.append(legend, choices)
  for (const [value,text] of Object.entries(answers)) {
   const input = document.createElement('input'), label = document.createElement('label')
   input.type = 'radio'
   input.name = name
   input.value = value
   input.required = required
   label.append(input,text)
   choices.append(label)
  }
  return group
 }
 function questions(kind) {
  const extras = document.createElement('details'), summary = document.createElement('summary')
  summary.textContent = 'Ещё вопросы по желанию'
  extras.append(summary)
  if (kind !== 'feed') extras.append(poll('relevance','Где точнее ответ на запрос?'))
  extras.append(poll('diversity','Где больше разных удачных шуток?'))
  by('pair-polls').replaceChildren(poll('choice','Какую подборку вы бы выбрали для себя?',true), extras)
  showMessage('pair-error')
  vote.hidden = false
 }
 const percent = value => Number.isFinite(value) ? value.toLocaleString('ru',{style:'percent',maximumFractionDigits:1}) : '—'
 function reveal(result) {
  vote.hidden = true
  const metrics = result.metrics, leftIsVariant = result.variant === 'left'
  const left = leftIsVariant ? metrics.variant : metrics.control
  const right = leftIsVariant ? metrics.control : metrics.variant
  const variant = labels[pair.kind], control = controls[pair.kind]
  const leftName = leftIsVariant ? variant : control, rightName = leftIsVariant ? control : variant
  by('pair-left').textContent = 'Слева · ' + leftName
  by('pair-right').textContent = 'Справа · ' + rightName
  const decision = {left:'Ваш выбор — слева.',right:'Ваш выбор — справа.',tie:'Обе подборки равноценны.',skip:'Вы пропустили пару.'}
  by('pair-answer').textContent = decision[result.choice] + ' Слева — ' + leftName + ', справа — ' + rightName + '.'
  const body = by('pair-metrics').tBodies[0]
  body.replaceChildren()
  for (const [key,label] of [['diversity','Разнообразие'],['repeat','Повторы шаблонов'],['coverage','Покрытие разметкой']]) {
   const row = body.insertRow()
   for (const text of [label,percent(left[key]),percent(right[key])]) row.insertCell().textContent = text
  }
  const shift = Number.isFinite(metrics.shift) ? metrics.shift.toLocaleString('ru',{maximumFractionDigits:2}) : '—'
  by('pair-shift').textContent = 'Общие мемы в топ-10 — ' + percent(metrics.overlap) + '. Средний сдвиг позиций в топ-20 — ' + shift + '.'
  outcome.hidden = false
 }
 function resetPair() {
  requestNumber++
  area.hidden = outcome.hidden = vote.hidden = true
  pair = null
  showMessage('pair-notice')
  displaySettings()
 }
 setup.oninput = resetPair
 setup.onsubmit = async e => {
  e.preventDefault()
  resetPair()
  const kind = fields.kind.value, q = kind === 'feed' ? '' : fields.query.value.trim()
  if (kind !== 'feed' && !q) {
   fields.query.focus()
   return showMessage('pair-notice','Введите запрос.')
  }
  const ticket = requestNumber
  by('pair-fields').disabled = true
  showMessage('pair-notice','Собираем две подборки…')
  try {
   const {owner,history,count} = await library()
   if (!count && kind !== 'discover') return showMessage('pair-notice','Добавьте хотя бы один мем в избранное на странице поиска.')
   const body = {kind,q,mode:'auto',k:20,grid:true,origin:'api',emotion:fields.emotion.value || null,...history}
   if (kind === 'personal') {
    body.weight = fields.weight.valueAsNumber/100
    body.categories = fields.categories.checked
   } else body.diversity = fields.diversity.valueAsNumber/100
   if (kind === 'feed') body.centers = Number(fields.centers.value)
   const data = await post('pair', body, owner)
   if (ticket !== requestNumber) return
   pair = {id:data.pair,owner,kind}
   renderSide('left', data.left)
   renderSide('right', data.right)
   area.hidden = false
   const notes = []
   if (data.fallback) notes.push('При высокой нагрузке поиск использовал упрощённый алгоритм.')
   if (data.voted) {
    notes.push('Вы уже оценили эту пару.')
    reveal(data.result)
   } else questions(kind)
   showMessage('pair-notice',notes.join(' '))
  } catch (error) {
   showMessage('pair-notice',error.detail || 'Не удалось загрузить выдачи. Попробуйте ещё раз.')
  } finally { by('pair-fields').disabled = false }
 }
 vote.onsubmit = async e => {
  e.preventDefault()
  if (!pair) return
  const submitted = pair, button = vote.querySelector('button')
  const body = {pair:pair.id,...Object.fromEntries(new FormData(vote))}
  button.disabled = by('pair-polls').disabled = true
  showMessage('pair-error')
  try {
   const result = await post('vote', body, submitted.owner)
   if (pair !== submitted) return
   reveal(result)
   outcome.focus()
  } catch (error) {
   if (pair === submitted) showMessage('pair-error',error.detail || 'Не удалось сохранить ответ. Попробуйте ещё раз.')
  } finally { button.disabled = by('pair-polls').disabled = false }
 }
 by('pair-again').onclick = e => {
  e.preventDefault()
  resetPair()
  if (fields.kind.value === 'feed') fields.kind.focus()
  else fields.query.select()
  setup.scrollIntoView({block:'center'})
 }
 window.addEventListener('hashchange', tab)
 window.addEventListener('storage', e => {
  if (!info || !['memdex:auth:v1','memdex:sync:v1','memdex:saved:' + info.scope,null].includes(e.key)) return
  resetPair()
  library().catch(() => showMessage('pair-notice','Обновите страницу.'))
 })
 displaySettings()
 tab()
})()
