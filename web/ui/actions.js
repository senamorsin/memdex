'use strict'

;(() => {
 const byId = id => document.getElementById(id)
 const viewer = byId('viewer')
 const toast = byId('toast')
 const undo = toast.querySelector('button')
 let timer
 function dismiss() {
  clearTimeout(timer)
  toast.hidden = true
  undo.onclick = null
 }
 function countdown() {
  clearTimeout(timer)
  timer = setTimeout(dismiss, undo.hidden ? 3200 : 8000)
 }
 toast.addEventListener('pointerenter', () => clearTimeout(timer))
 toast.addEventListener('pointerleave', countdown)
 toast.addEventListener('focusin', () => clearTimeout(timer))
 toast.addEventListener('focusout', countdown)
 window.memdexToast = (message, label, action) => {
  // Native modal dialogs make all of their siblings inert.
  const host = viewer.open ? viewer : document.body
  if (toast.parentElement !== host) host.append(toast)
  undo.hidden = !label || typeof action !== 'function'
  undo.textContent = label || ''
  undo.onclick = undo.hidden ? null : () => {
   dismiss()
   action()
  }
  toast.hidden = false
  toast.querySelector('span').textContent = message
  countdown()
 }
 viewer.addEventListener('close', () => {
  if (toast.parentElement === viewer) document.body.append(toast)
 })

 const download = byId('download')
 const copy = byId('copy')
 const share = byId('share')
 const help = byId('file-help')
 const openFile = byId('open-file')
 const saveFile = byId('save-file')
 let version = 0

 function updateActions() {
  version++
  copy.disabled = share.disabled = !download.hasAttribute('href')
  help.hidden = true
  openFile.removeAttribute('href')
  saveFile.removeAttribute('href')
 }
 viewer.addEventListener('memdex:detail', updateActions)
 updateActions()

 function fileHelp(action) {
  openFile.href = saveFile.href = download.href
  saveFile.download = download.download
  help.hidden = false
  help.querySelector('p').textContent = action === 'copy'
   ? 'Скопировать автоматически не удалось. Откройте файл и выберите «Копировать изображение» в меню картинки.'
   : 'Здесь меню отправки недоступно. Скачайте мем и прикрепите его в чате.'
  help.scrollIntoView({block: 'nearest'})
 }

 // The LAN site may be plain HTTP. Never send a localhost URL or use a
 // third-party image host. Only offer the original file from the active card.
 async function readImage(url) {
  const response = await fetch(url, {cache:'no-store', mode:'same-origin'})
  if (!response.ok) throw new Error('Image unavailable')
  const blob = await response.blob()
  if (!/^image\/(jpeg|png|webp|gif)$/.test(blob.type)) throw new Error('Invalid image')
  return blob
 }
 async function asPng(blob) {
  if (blob.type === 'image/png') return blob
  const bitmap = await createImageBitmap(blob)
  const canvas = document.createElement('canvas')
  canvas.width = bitmap.width
  canvas.height = bitmap.height
  try {
   canvas.getContext('2d').drawImage(bitmap, 0, 0)
  } finally { bitmap.close() }
  return new Promise((resolve, reject) => {
   canvas.toBlob(png => png ? resolve(png) : reject(new Error('PNG unavailable')), 'image/png')
  })
 }
 copy.onclick = async () => {
  help.hidden = true
  if (!window.isSecureContext || !navigator.clipboard?.write || !window.ClipboardItem) {
   return fileHelp('copy')
  }
  const ticket = version
  copy.disabled = true
  try {
   // Supply a promise so write() still runs in the original click gesture.
   const png = readImage(download.href).then(asPng)
   await navigator.clipboard.write([new ClipboardItem({'image/png': png})])
   if (ticket === version) window.memdexToast('Картинка скопирована')
  } catch {
   if (ticket === version) fileHelp('copy')
  } finally {
   if (ticket === version) copy.disabled = false
  }
 }
 share.onclick = async () => {
  help.hidden = true
  if (!window.isSecureContext || !navigator.share || !navigator.canShare) return fileHelp('share')
  const ticket = version
  share.disabled = true
  try {
   const blob = await readImage(download.href)
   if (ticket !== version || !viewer.open) return
   const ext = blob.type === 'image/jpeg' ? 'jpg' : blob.type.split('/')[1]
   const files = [new File([blob], 'memdex.' + ext, {type:blob.type})]
   if (!navigator.canShare({files})) return fileHelp('share')
   await navigator.share({files})
  } catch (error) {
   if (ticket === version && error.name !== 'AbortError') fileHelp('share')
  } finally {
   if (ticket === version) share.disabled = false
  }
 }

 // Recognize a deliberate, single-finger horizontal gesture on the image.
 // Let the browser handle vertical scrolling, long presses and pinch zoom.
 const frame = viewer.querySelector('.image')
 let start
 frame.addEventListener('touchstart', event => {
  const touch = event.touches[0]
  start = event.touches.length === 1 && (window.visualViewport?.scale || 1) <= 1
   ? {x:touch.clientX, y:touch.clientY, time:event.timeStamp} : null
 }, {passive:true})
 frame.addEventListener('touchcancel', () => { start = null })
 frame.addEventListener('touchend', event => {
  const point = start
  start = null
  if (!point || event.touches.length || event.timeStamp - point.time > 700) return
  const touch = event.changedTouches[0]
  const dx = touch.clientX - point.x
  const dy = touch.clientY - point.y
  if (Math.abs(dx) < 52 || Math.abs(dx) < Math.abs(dy) * 1.6) return
  const target = byId(dx < 0 ? 'next' : 'prev')
  if (!target.hidden) target.click()
 }, {passive:true})
})()
