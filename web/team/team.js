'use strict'

const $ = selector => document.querySelector(selector)
const format = value => value.toLocaleString('ru-RU')
const share = $('#share')
const address = $('#address')
const rows = new Map()
const networks = {
  lan: 'Подключите устройства к одной сети Wi-Fi с ноутбуком.',
  local: 'Ссылки работают только на этом ноутбуке.',
  internet: 'Участники могут открыть ссылки через интернет.'
}

function showCode(number) {
  $('#shareTitle').textContent = 'Участник ' + number
  $('#help').textContent = 'Наведи камеру телефона на QR-код.'
  const image = new Image()
  image.alt = 'QR-код участника ' + number
  image.onerror = () => {
    if (!image.isConnected) return
    image.remove()
    $('#help').textContent = 'QR-код не загрузился. Закрой окно и скопируй ссылку.'
  }
  $('#code').replaceChildren(image)
  image.src = '/qr/' + number + '.png'
  share.showModal()
}

$('#close').onclick = () => share.close()
share.onclose = () => {
  $('#code').replaceChildren()
  address.value = ''
  address.hidden = true
}
address.onclick = () => address.select()

async function copyLink(number, url) {
  if (navigator.clipboard?.writeText) {
    try {
      await navigator.clipboard.writeText(url)
      return true
    } catch { /* The browser may still allow copying a selected input. */ }
  }
  $('#shareTitle').textContent = 'Ссылка участника ' + number
  $('#help').textContent = 'Скопируй выделенную ссылку вручную.'
  address.value = url
  address.hidden = false
  share.showModal()
  address.focus()
  address.select()
  try {
    if (document.execCommand('copy')) {
      share.close()
      return true
    }
  } catch { /* Leave the selected link available for manual copying. */ }
  return false
}

function createRow(number) {
  const row = $('#participant').content.firstElementChild.cloneNode(true)
  const name = 'Участник ' + number
  row.querySelector('.number').textContent = number
  row.querySelector('progress').setAttribute('aria-label', name + ' · оценено')
  const open = row.querySelector('.open')
  const copy = row.querySelector('.copy')
  let reset
  copy.onclick = async () => {
    if (!await copyLink(number, open.href)) return
    clearTimeout(reset)
    copy.textContent = 'Скопировано ✓'
    reset = setTimeout(() => { copy.textContent = 'Копировать ссылку' }, 2000)
  }
  row.querySelector('.qr').onclick = () => showCode(number)
  $('#people').append(row)
  rows.set(number, row)
  return row
}

function render(data) {
  const people = data.participants
  const count = people.length
  const total = people.reduce((n, p) => n + p.total, 0)
  const rated = people.reduce((n, p) => n + p.rated, 0)
  $('#plan').textContent = count + ' участников и ' + format(data.images) + ' разных мемов. У каждого ' +
    format(data.shared + data.unique) + ' мемов, из них ' + data.shared + ' общих и ' + data.unique + ' своих.'
  $('#network').textContent = networks[data.network] + ' Пока идёт разметка, не закрывай крышку ноутбука и не переводи его в спящий режим.'
  $('#count').textContent = format(rated) + ' из ' + format(total)
  $('#overall').max = total
  $('#overall').value = rated
  for (const p of people) {
    const row = rows.get(p.number) || createRow(p.number)
    const meter = row.querySelector('progress')
    meter.max = p.total
    meter.value = p.rated
    row.querySelector('.line strong').textContent = p.rated + ' из ' + p.total
    row.querySelector('.line span').textContent = 'Пропущено ' + p.skipped + ' · Скрыто ' + p.flagged
    const link = row.querySelector('.open')
    if (link.href !== p.url) link.href = p.url
  }
  $('#summary').hidden = $('#team').hidden = false
}

let timer, pending = false
async function refresh() {
  if (pending) return
  pending = true
  clearTimeout(timer)
  const controller = new AbortController()
  const timeout = setTimeout(() => controller.abort(), 8000)
  try {
    const reply = await fetch('/api/team', {cache:'no-store', signal:controller.signal})
    if (!reply.ok) throw Error()
    render(await reply.json())
    $('#error').hidden = true
    $('#status').textContent = 'Обновлено в ' + new Date().toLocaleTimeString('ru-RU')
  } catch {
    $('#status').textContent = 'Нет связи'
    $('#error').hidden = false
  } finally {
    pending = false
    clearTimeout(timeout)
    timer = setTimeout(refresh, 5000)
  }
}
$('#retry').onclick = refresh
document.addEventListener('visibilitychange', () => { if (!document.hidden) refresh() })
refresh()
