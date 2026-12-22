'use strict'

;(() => {
 const participantKey = 'memdex:participant:v1', consentKey = 'memdex:ab:v1', sessionKey = 'memdex:session:v1'
 const timeout = 30 * 60 * 1000
 const valid = value => /^[0-9a-f]{32}$/.test(value)
 const random = () => Array.from(crypto.getRandomValues(new Uint8Array(16)), byte => byte.toString(16).padStart(2,'0')).join('')
 let temporary, current, previous, pending, queue = Promise.resolve()

 // Comparing a pair works without persistent storage. The A/B test requires it.
 function id() {
  try {
   const value = localStorage.getItem(participantKey)
   if (valid(value)) return value
   localStorage.setItem(participantKey, temporary ||= random())
   return localStorage.getItem(participantKey)
  } catch { return temporary ||= random() }
 }
 function enrollment() {
  try {
   const key = localStorage.getItem(consentKey)
   if (valid(key) && valid(localStorage.getItem(participantKey))) return key
  } catch {}
  return null
 }
 const enabled = () => !!enrollment()
 function variant() {
  if (!enabled()) return null
  return parseInt(id().slice(-1),16) % 2 ? 'personal' : 'normal'
 }
 function reset() {
  current = previous = null
  pending?.abort()
  window.dispatchEvent(new Event('memdex:experiment'))
 }
 function enable(on) {
  if (on && enabled()) return
  if (on) {
   id()
   localStorage.setItem(consentKey, random())
   if (!enabled()) throw Error('Нет доступа к хранилищу браузера.')
  } else localStorage.removeItem(consentKey)
  localStorage.removeItem(sessionKey)
  reset()
 }
 window.memdexExperiment = Object.freeze({id, enable, enabled, variant})
 window.addEventListener('storage', e => {
  if (e.key === null || e.key === consentKey || e.key === participantKey) reset()
 })

 // Tabs share 30 minutes of inactivity. Query text never goes to storage or the event endpoint.
 function activeSession(group, now) {
  try {
   const state = JSON.parse(localStorage.getItem(sessionKey))
   if (state?.group === group && valid(state.session) && state.last <= now && now - state.last < timeout) return state.session
  } catch {}
  return null
 }
 function touch(group, session, last) {
  try {
   localStorage.setItem(sessionKey, JSON.stringify({group,session,last}))
   return true
  } catch { return false }
 }

 // Send saves after their own exposure, even if the click beats the first response.
 // A fresh consent token invalidates queued requests after opt-out and re-entry.
 function post(group, body) {
  const participant = id()
  queue = queue.then(async () => {
   if (group !== enrollment() || participant !== id()) return
   pending = new AbortController()
   const timer = setTimeout(() => pending.abort(), 15000)
   try {
    await fetch('/api/personal-study/event', {
     method:'POST', mode:'same-origin', credentials:'omit', referrerPolicy:'no-referrer',
     cache:'no-store', keepalive:true, signal:pending.signal,
     headers:{'Content-Type':'application/json','X-Memdex':'1','X-Memdex-Participant':participant},
     body:JSON.stringify(body)
    })
   } finally {
    clearTimeout(timer)
    pending = null
   }
  }).catch(() => {}) // The study must not interrupt search or saving.
 }
 window.addEventListener('memdex:results-change', () => { current = null })
 window.addEventListener('memdex:exposure', ({detail}) => {
  current = null
  const group = enrollment()
  if (!group || !detail.eligible || detail.kind !== variant()) return
  const now = Date.now(), session = activeSession(group, now) || random()
  if (!touch(group, session, now)) return
  const exposure = random(), items = detail.items.map(item => item.id)
  const query = detail.query.trim().toLocaleLowerCase('ru').replace(/\s+/g,' ')
  const reformulation = detail.origin === 'typed' && previous?.session === session && previous.query !== query
  previous = {session,query}
  current = {group,session,exposure,items}
  post(group, {
   type:'exposure', exposure, session, variant:detail.kind, items, offset:detail.offset,
   elapsed:Number(detail.elapsed) || 0, ms:Number(detail.ms) || 0,
   fallback:!!detail.fallback, cached:!!detail.cached, error:!!detail.error, reformulation
  })
 })
 window.addEventListener('memdex:saved', ({detail}) => {
  if (!current || detail.stale || !current.items.includes(detail.id)) return
  const now = Date.now(), {group,session,exposure} = current
  if (group !== enrollment() || session !== activeSession(group, now) || !touch(group, session, now)) return
  post(group, {type:'save', exposure, item:detail.id})
 })
})()
