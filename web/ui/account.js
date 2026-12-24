'use strict'

;(() => {
 if (document.documentElement.hasAttribute("data-sirius")) return
 const byId = id => document.getElementById(id)
 const account = byId('account'), trophy = byId('achievements'), generate = byId('create-meme')
 const profile = byId('account-dialog'), awards = byId('achievements-dialog')
 const form = byId('account-form'), password = byId('account-password')
 const cards = byId('achievement-cards'), example = byId('achievement-example')
 const picture = example.querySelector('img'), replay = byId('achievement-replay')
 const academic = 'Академик мемных наук', legend = 'Легенда Мемдекса'
 const signal = 'memdex:auth:v1'
 let state = {user:null, favorites:[], achievements:[]}
 let version = 0, rewardVersion = 0, registration = false, openAfterLogin = false
 let selected = '', activating = false, expires = 0, timer

 async function request(url, options = {}) {
  let response
  try {
   response = await fetch(url, {mode:'same-origin', cache:'no-store', referrerPolicy:'origin', ...options})
  } catch {
   throw new Error('Нет связи с сервером. Попробуйте ещё раз.')
  }
  const data = await response.json().catch(() => null)
  if (response.ok && data) return data
  const message = typeof data?.detail === 'string' ? data.detail : 'Не удалось выполнить действие. Попробуйте ещё раз.'
  throw Object.assign(new Error(message), {status:response.status})
 }

 async function write(url, method = 'POST', body = {}) {
  const id = state.user?.id
  const headers = {'Content-Type':'application/json', 'X-Memdex':'1'}
  if (id != null) headers['X-Memdex-User'] = String(id)
  try {
   const result = await request(url, {method, headers, body:JSON.stringify(body)})
   if (state.user?.id !== id) throw new Error('Аккаунт изменился в другой вкладке.')
   return result
  } catch (error) {
   // Never repeat an old action with the credentials of a new account.
   if (error.status === 409 || (id != null && error.status === 401)) await refresh().catch(() => {})
   throw error
  }
 }

 function setAccount(data, emit) {
  const changed = state.user?.id !== data.user?.id
  if (changed) {
   rewardVersion++
   showGenerator({})
   profile.close()
   awards.close()
   cards.replaceChildren()
   byId('achievement-meter').replaceChildren()
   expires = 0
   state.achievements = []
  }
  state = {...data, achievements:state.achievements}
  const name = state.user?.username
  account.querySelector('span').textContent = name || 'Войти'
  account.title = name ? 'Профиль · ' + name : 'Войти'
  account.setAttribute('aria-label', account.title)
  account.hidden = trophy.hidden = false
  progress(data.achievements)
  if (changed && state.user) refreshReward()
  if (emit) window.dispatchEvent(new CustomEvent('memdex:account', {detail:state}))
 }

 async function refresh(emit = true) {
  const ticket = ++version
  const data = await request('/api/account')
  if (ticket === version) setAccount(data, emit)
  return state
 }

 function openFromLink() {
  if (location.hash === '#achievements') {
   history.replaceState(history.state, '', location.pathname + location.search)
   showAwards(false)
  }
 }
 async function init() {
  // The standalone search demo also serves this page without the account API.
  try { await refresh(false) } catch (error) {
   if (error.status !== 404) window.memdexToast?.('Не удалось загрузить аккаунт. Пока доступен гостевой режим.')
   return state
  }
  openFromLink()
  window.addEventListener('hashchange', openFromLink)
  return state
 }
 window.addEventListener('storage', e => {
  if (e.key === signal) refresh().catch(() => {})
  if (e.key === 'memdex:generation:v1') refreshReward()
 })
 window.addEventListener('pageshow', event => {
  if (event.persisted) refreshReward()
 })
 window.addEventListener('focus', refreshReward)
 window.memdexAccount = {init, refresh, write, progress, get user() { return state.user }}

 for (const dialog of [profile, awards]) {
  dialog.querySelector('.account-close').onclick = () => dialog.close()
  dialog.addEventListener('click', e => {
   if (e.target !== dialog) return
   const box = dialog.getBoundingClientRect()
   if (e.clientX < box.left || e.clientX > box.right || e.clientY < box.top || e.clientY > box.bottom) dialog.close()
  })
 }

 function setMode(register) {
  registration = register
  byId('account-login').setAttribute('aria-pressed', !register)
  byId('account-register').setAttribute('aria-pressed', register)
  byId('account-name-help').hidden = byId('account-password-help').hidden = !register
  password.autocomplete = register ? 'new-password' : 'current-password'
  byId('account-submit').textContent = register ? 'Создать аккаунт' : 'Войти'
  byId('account-error').textContent = ''
 }
 function showProfile(fromTrophy = false) {
  openAfterLogin = fromTrophy
  byId('account-heading').textContent = state.user?.username || (fromTrophy ? 'Достижения' : 'Аккаунт Memdex')
  byId('account-guest').hidden = !!state.user
  byId('account-profile').hidden = !state.user
  byId('account-warning').hidden = location.protocol !== 'http:'
  byId('account-intro').textContent = fromTrophy
   ? 'Войдите, чтобы начать задания. За 3 достижения вы получите первую генерацию мема, за 11 — все 10.'
   : 'С аккаунтом избранное и достижения будут доступны и на других устройствах.'
  setMode(false)
  profile.showModal()
  if (!state.user) byId('account-username').focus()
 }
 async function authenticate(action, body) {
  const controls = profile.querySelectorAll('button:not(.account-close),input')
  if (byId('account-submit').disabled) return
  for (const control of controls) control.disabled = true
  byId('account-error').textContent = ''
  try {
   const data = await write('/api/account/' + action, 'POST', body)
   const proceed = profile.open && openAfterLogin && data.user
   version++
   setAccount(data, true)
   try { localStorage.setItem(signal, String(Date.now())) } catch {}
   if (proceed) showAwards(false)
  } catch (error) {
   if (profile.open) {
    byId('account-error').textContent = error.message
    byId('account-error').scrollIntoView({block:'nearest'})
   } else window.memdexToast?.(error.message)
  } finally {
   for (const control of controls) control.disabled = false
  }
 }
 account.onclick = () => showProfile()
 byId('account-login').onclick = () => setMode(false)
 byId('account-register').onclick = () => setMode(true)
 form.onsubmit = e => {
  e.preventDefault()
  authenticate(registration ? 'register' : 'login', {username:byId('account-username').value, password:password.value})
 }
 byId('account-logout').onclick = () => authenticate('logout')
 profile.onclose = () => form.reset()
 byId('account-trophies').onclick = () => {
  profile.close()
  showAwards()
 }

 function progress(list) {
  if (!state.user) list = []
  const previous = state.achievements
  const earned = []
  let firstStep = false
  // Searches, downloads and editor updates may finish out of order.
  state.achievements = list.map(item => {
   const old = previous.find(a => a.key === item.key)
   if (old?.earned || (old?.active && !item.active && !item.earned)) return old
   if (old?.progress > item.progress && item.key !== 'rabbit') return old
   if (item.key === 'double' && old?.progress === 0 && item.progress === 1) firstStep = true
   if (old && item.earned) earned.push(item.name)
   return item
  })
  const memory = state.achievements.find(a => a.key === 'memory')
  if (!memory?.seconds_left) expires = 0
  else if (!expires) expires = Date.now() + memory.seconds_left * 1000

  const count = state.achievements.filter(a => a.earned).length
  const score = count + ' из ' + state.achievements.length
  const rank = count >= 11 ? legend : count >= 8 ? academic : ''
  trophy.querySelector('b').hidden = !state.user
  trophy.querySelector('b').textContent = count
  trophy.title = 'Достижения' + (state.user ? ' · ' + score : '') + (rank ? ' · ' + rank : '')
  trophy.setAttribute('aria-label', trophy.title)
  byId('account-rank').textContent = rank || 'Достижения · ' + score
  byId('achievement-count').textContent = score
  byId('achievement-rank').textContent = rank === legend ? legend : rank
   ? academic + ' · За 11 — «' + legend + '»'
   : 'За 8 достижений — звание «' + academic + '»'
  byId('achievement-guide').textContent = rank === legend
   ? 'Все задания выполнены. Вы раскрыли все четыре секретных достижения!'
   : 'Откройте карточку, чтобы начать задание. Засчитываются только действия после старта.'
  if (awards.open) {
   renderCards()
   if (selected) renderDetail()
  }
  if (earned.length) {
   refreshReward()
   const message = (earned.length === 1 ? 'Получено достижение «' : 'Получены достижения «') + earned.join('», «') + '»'
   const promoted = rank && count - earned.length < (rank === legend ? 11 : 8)
   window.memdexToast?.(promoted ? message + '. Ваше звание — ' + rank + '!' : message)
  } else if (firstStep) window.memdexToast?.('Первый этап пройден! Теперь опишите картинку без слов из подписи.')
 }

 function showGenerator({unlimited, remaining, job, available}) {
  const hasCredit = unlimited || remaining > 0
  let label = 'Создать мем', shortLabel = 'Создать'
  if (!hasCredit && job?.state === 'queued') {
   label = 'Мем в очереди'
   shortLabel = 'В очереди'
  } else if (!hasCredit && job?.state === 'running') {
   label = 'Создаём мем'
   shortLabel = 'Создаём'
  }
  const badge = generate.querySelector('b')
  badge.hidden = !hasCredit
  badge.classList.toggle('unlimited', !!unlimited)
  badge.querySelector('span').textContent = unlimited ? '∞' : remaining || ''
  generate.querySelector('span').textContent = label
  generate.querySelector('.short').textContent = shortLabel
  generate.title = label
  if (hasCredit) generate.title += unlimited ? ' · Безлимитные генерации' : ' · Осталось генераций — ' + remaining
  if (available === false) generate.title += ' · Генератор временно недоступен'
  generate.setAttribute('aria-label', generate.title)
 }

 async function refreshReward() {
  if (!state.user) return
  const ticket = ++rewardVersion, owner = state.user.id
  const balance = byId('achievement-balance'), nextReward = byId('achievement-next')
  balance.textContent = 'Проверяем остаток генераций…'
  nextReward.textContent = ''
  try {
   const headers = {'X-Memdex':'1', 'X-Memdex-User':String(owner)}
   const data = await request('/api/generation', {headers})
   if (ticket !== rewardVersion || state.user?.id !== owner) return
   showGenerator(data)
   const {unlimited, total, remaining, next, available} = data
   balance.textContent = unlimited ? 'Безлимитные генерации мемов'
    : total ? 'Генерации мемов · осталось ' + remaining + ' из ' + total : 'Генерация мемов'
   nextReward.textContent = unlimited ? '' : !total
    ? 'Первая генерация откроется за 3 достижения. За 11 вы получите все 10.'
    : next ? 'Следующая награда — за ' + next + ' достижений.' : 'Вы получили все 10 генераций.'
   if (available === false) nextReward.textContent += ' Генератор временно недоступен.'
  } catch (error) {
   if (ticket !== rewardVersion || state.user?.id !== owner) return
   showGenerator({})
   if (error.status === 401 || error.status === 409) refresh().catch(() => {})
   balance.textContent = 'Не удалось проверить остаток генераций'
   nextReward.textContent = 'Откройте генератор, чтобы попробовать ещё раз.'
  }
 }

 const icons = {agent:'search', forbidden:'letters', memory:'clock', rabbit:'stack', designer:'picture', precision:'expand', double:'sheets'}
 function title(item) {
  return item.secret && !item.earned ? 'Секрет №' + item.key.slice(-1) : item.name
 }
 function status(item) {
  if (item.earned) return 'Получено'
  if (!item.active) return item.secret ? 'Открыть подсказку' : 'Начать задание'
  return item.goal > 1 ? 'В процессе · ' + item.progress + ' из ' + item.goal : 'В процессе'
 }
 function renderCards() {
  const count = state.achievements.filter(a => a.earned).length
  const meter = byId('achievement-meter')
  for (const [index, item] of state.achievements.entries()) {
   // Keep the focused button in place while the account refreshes.
   let card = cards.children[index]
   if (!card) {
    card = byId('achievement-template').content.firstElementChild.cloneNode(true)
    card.dataset.key = item.key
    card.onclick = () => select(item.key)
    cards.append(card)
    meter.append(document.createElement('span'))
   }
   card.classList.toggle('earned', item.earned)
   card.classList.toggle('in-progress', item.active)
   card.querySelector('use').setAttribute('href', '#' + (item.earned ? 'check' : icons[item.key] || 'mystery'))
   card.querySelector('strong').textContent = title(item)
   card.querySelector('small').textContent = status(item)
   meter.children[index].classList.toggle('earned', index < count)
  }
 }
 function showAwards(reload = true) {
  if (!state.user) return showProfile(true)
  selected = ''
  byId('achievement-list').hidden = false
  byId('achievement-detail').hidden = true
  byId('achievement-error').textContent = ''
  renderCards()
  if (!awards.open) awards.showModal()
  if (reload) {
   refreshReward()
   refresh().catch(error => { byId('achievement-error').textContent = error.message })
  }
 }
 trophy.onclick = () => showAwards()

 async function select(key, replaying = false) {
  if (activating) return
  const item = state.achievements.find(a => a.key === key)
  byId('achievement-error').textContent = ''
  if (replaying || (!item.active && !item.earned)) {
   activating = true
   awards.setAttribute('aria-busy','true')
   try {
    const data = await write('/api/achievements/' + encodeURIComponent(key) + '/activate')
    if (key === 'memory') expires = 0
    progress(data.achievements)
   } catch (error) {
    if (awards.open) byId('achievement-error').textContent = error.message
    else window.memdexToast?.(error.message)
    return
   } finally {
    activating = false
    awards.removeAttribute('aria-busy')
   }
  }
  if (!awards.open) return
  selected = key
  byId('achievement-list').hidden = true
  byId('achievement-detail').hidden = false
  renderDetail()
  awards.scrollTop = 0
  byId('achievement-name').focus({preventScroll:true})
 }
 function clearPicture() {
  clearTimeout(timer)
  example.hidden = true
  picture.removeAttribute('src')
 }
 function countdown() {
  clearTimeout(timer)
  const left = expires - Date.now()
  if (left <= 0) {
   clearPicture()
   replay.hidden = false
   return
  }
  byId('achievement-seconds').textContent = Math.ceil(left / 1000) + ' с'
  timer = setTimeout(countdown, left % 1000 || 1000)
 }
 function renderDetail() {
  const item = state.achievements.find(a => a.key === selected)
  const timed = selected === 'memory' && item.active
  byId('achievement-name').textContent = title(item)
  byId('achievement-description').textContent = item.secret && !item.earned ? '' : item.description
  byId('achievement-hint').hidden = !item.hint || item.earned
  byId('achievement-hint').textContent = item.hint || ''
  byId('achievement-progress').textContent = item.earned || item.goal > 1 ? status(item) : ''
  replay.hidden = true
  byId('achievement-seconds').hidden = !timed
  if (item.image && item.active && (!timed || expires > Date.now())) {
   example.hidden = false
   picture.classList.toggle('cropped', selected === 'agent')
   if (picture.getAttribute('src') !== item.image) picture.src = item.image
  } else clearPicture()
  if (timed) countdown()
  const action = byId('achievement-search')
  const editor = selected === 'designer' && item.active
  action.textContent = item.earned ? 'Готово' : editor ? 'Открыть редактор' : 'К поиску'
  action.onclick = () => {
   awards.close()
   if (editor) location.assign('/editor')
   else if (!item.earned) {
    if (byId('query').closest('.intro').hidden) location.assign('/')
    else byId('query').focus()
   }
  }
 }
 replay.onclick = () => select('memory', true)
 byId('achievement-back').onclick = () => {
  const key = selected
  showAwards(false)
  cards.querySelector('[data-key="' + key + '"]').focus()
  clearPicture()
 }
 awards.onclose = () => {
  selected = ''
  clearPicture()
 }
 document.addEventListener('visibilitychange', () => {
  if (awards.open && selected === 'memory' && !example.hidden) countdown()
 })
})()
