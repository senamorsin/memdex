'use strict'

// One contribution per distinct meme. Missing labels get their own denominator.
function humorPortrait({traits, rows}, actions) {
 const weights = new Map()
 for (const [weight, ids] of actions) {
  for (const id of ids) {
   if (Object.hasOwn(rows, id)) weights.set(id, Math.max(weight, weights.get(id) || 0))
  }
 }
 const scores = traits.map((_, i) => {
  let sum = 0, total = 0
  for (const [id, w] of weights) {
   const value = rows[id][i]
   if (value == null) continue
   sum += value * w
   total += w
  }
  return total ? sum / total : null
 })
 return {scores, count:weights.size}
}

window.setupPortrait = function(info, library) {
 const {traits, rows} = info.humor
 const root = 'memdex:humor:v1:' + info.scope
 const active = root + ':active'
 let user = '1'
 try {
  const current = sessionStorage.getItem(active) || localStorage.getItem(active)
  if (['1','2','3'].includes(current)) user = current
  sessionStorage.setItem(active, user)
 } catch {}
 const suffix = user === '1' ? '' : ':local-' + user
 const key = action => root + ':' + user + ':' + action
 const rules = [
  ['recent', 0.25, 'Открытие в недавних'],
  ['similar', 1, 'Поиск похожих'],
  ['copy', 2, 'Копирование'],
  ['download', 3, 'Нажатие «Скачать»'],
  ['share', 4, 'Отправка через «Поделиться»'],
  ['saved', 5, 'В избранном']
 ]
 function track(action, id) {
  if (!Object.hasOwn(rows, id)) return
  const ids = readIds(key(action))
  if (!ids.includes(id)) writeIds(key(action), [...ids, id])
 }
 function chart(scores) {
  const box = document.createElement('div')
  box.className = 'humor-bars'
  traits.forEach((trait, i) => {
   const value = scores[i]
   const row = document.createElement('div')
   const name = document.createElement('span')
   name.textContent = trait
   const bar = document.createElement('meter')
   bar.min = 0
   bar.max = 1
   bar.value = value ?? 0
   bar.setAttribute('aria-label', trait)
   bar.hidden = value == null
   const label = document.createElement('b')
   label.textContent = value == null ? '?' : value.toFixed(2).replace('.', ',')
   row.append(name, bar, label)
   box.append(row)
  })
  return box
 }
 const viewer = document.querySelector('#viewer')
 const card = document.createElement('details')
 card.className = 'humor-card'
 card.innerHTML = '<summary>Портрет мема · 12 признаков</summary><small>Оценки ИИ от 0 до 1. Знак «?» означает, что не хватает контекста.</small>'
 viewer.querySelector('#caption').closest('details').after(card)
 viewer.addEventListener('memdex:detail', ({detail}) => {
  card.open = false
  card.hidden = !detail || !Object.hasOwn(rows, detail.id)
  card.querySelector('.humor-bars')?.remove()
  if (!card.hidden) card.append(chart(rows[detail.id]))
 })
 viewer.addEventListener('memdex:used', ({detail}) => track(detail.action, detail.id))
 const button = document.createElement('button')
 button.id = 'humor-profile'
 button.textContent = 'Портрет · ' + user
 button.setAttribute('aria-haspopup', 'dialog')
 document.querySelector('header').after(button)
 const dialog = document.createElement('dialog')
 dialog.id = 'humor-dialog'
 dialog.setAttribute('aria-label', 'Портрет юмора')
 dialog.innerHTML = `
  <div class="humor-head"><h2>Портрет юмора</h2><button class="icon" aria-label="Закрыть">✕</button></div>
  <label>Профиль в этом браузере <select aria-label="Профиль">
   <option value="1">Участник 1</option><option value="2">Участник 2</option><option value="3">Участник 3</option>
  </select></label>
  <p class="humor-count"></p>
  <div class="humor-scores"></div>
  <details><summary>Как считаются оценки</summary>
   <p>У каждого мема учитывается одно самое весомое действие. Удаление из избранного снимает его вес. Учитываем до 60 недавних открытий. Очистка недавних убирает их вклад.</p>
   <div class="humor-rules"></div>
   <p>Для каждого признака складываем оценки, умноженные на вес, и делим на сумму весов. Пропуски исключаем. Профиль описывает выбранные мемы и пока не меняет порядок выдачи.</p>
  </details>
  <small>История и избранное разделены по профилям и доступны всем, кто пользуется этим браузером. При переключении откроется главная.</small>`
 document.body.append(dialog)
 dialog.querySelector('button').onclick = () => dialog.close()
 const select = dialog.querySelector('select')
 select.value = user
 select.onchange = () => {
  try {
   sessionStorage.setItem(active, select.value)
   localStorage.setItem(active, select.value)
   location.replace('/')
  } catch {
   select.value = user
   dialog.querySelector('.humor-count').textContent = 'Для смены профиля разрешите хранение данных сайта.'
  }
 }
 button.onclick = () => {
  const data = library()
  const list = dialog.querySelector('.humor-rules')
  list.replaceChildren()
  const actions = rules.map(([action, weight, label]) => {
   const ids = (data[action] || readIds(key(action))).filter(id => Object.hasOwn(rows, id))
   const line = document.createElement('div')
   line.textContent = label + ' (' + ids.length + ')'
   const w = document.createElement('b')
   w.textContent = '× ' + weight.toLocaleString('ru')
   line.append(w)
   list.append(line)
   return [weight, ids]
  })
  const {count, scores} = humorPortrait(info.humor, actions)
  dialog.querySelector('.humor-count').textContent = count
   ? 'Учтено мемов — ' + count + ' из ' + info.count + '. ' + (count < 5 ? 'Пока мало данных.' : 'Шкала от 0 до 1. Пропуск — «?».')
   : 'Откройте мем или добавьте его в избранное, чтобы увидеть свои оценки.'
  dialog.querySelector('.humor-scores').replaceChildren(...(count ? [chart(scores)] : []))
  dialog.showModal()
 }
 return {suffix, track}
}
