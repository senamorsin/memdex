'use strict'

;(() => {
 const byId = id => document.getElementById(id)
 const viewer = byId('viewer')
 const toast = byId('toast')
 const undo = toast.querySelector('button')
 let timer, duration
 function dismiss() {
  clearTimeout(timer)
  toast.hidden = true
  undo.onclick = null
 }
 function countdown() {
  clearTimeout(timer)
  timer = setTimeout(dismiss, duration)
 }
 toast.addEventListener('pointerenter', () => clearTimeout(timer))
 toast.addEventListener('pointerleave', countdown)
 toast.addEventListener('focusin', () => clearTimeout(timer))
 toast.addEventListener('focusout', countdown)
 window.memdexToast = (message, label, action, undoDuration = 8000) => {
  // Native modal dialogs make all of their siblings inert.
  const host = viewer.open ? viewer : document.body
  if (toast.parentElement !== host) host.append(toast)
  undo.hidden = !label || typeof action !== 'function'
  duration = undo.hidden ? 3200 : undoDuration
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
 const original = viewer.querySelector('.image img')
 // Blink's image-document Copy command writes a bitmap even on LAN HTTP.
 // Gecko may return true for the same command with an empty clipboard.
 const useImageDocument = !window.isSecureContext &&
  /\b(?:Chrome|Chromium|HeadlessChrome)\//.test(navigator.userAgent) &&
  typeof document.execCommand === 'function'
 let version = 0
 let copyFrame, copyURL

 function releaseImageDocument() {
  copyFrame?.remove()
  copyFrame = null
  if (copyURL) URL.revokeObjectURL(copyURL)
  copyURL = null
 }

 async function prepareImageDocument(ticket, url) {
  copy.disabled = true
  try {
   // Reuse the full image already on screen. Never copy a grid thumbnail.
   await original.decode()
   if (ticket !== version || original.currentSrc !== url) return
   const png = await drawPng(original, original.naturalWidth, original.naturalHeight)
   if (ticket !== version || !viewer.open) return
   const frame = document.createElement('iframe')
   frame.title = 'Копирование мема'
   frame.tabIndex = -1
   frame.style.cssText = 'position:absolute;top:0;left:0;width:1px;height:1px;opacity:0;pointer-events:none;border:0'
   copyFrame = frame
   copyURL = URL.createObjectURL(png)
   frame.src = copyURL
   await new Promise(resolve => {
    frame.onload = frame.onerror = resolve
    // The modal dialog makes elements outside it inert.
    viewer.append(frame)
   })
  } catch {
   if (ticket === version) releaseImageDocument()
  } finally {
   if (ticket === version) copy.disabled = false
  }
 }

 function copyImageDocument() {
  const frame = copyFrame
  const doc = frame?.contentDocument
  const image = doc?.querySelector('img')
  if (!viewer.open || !doc || doc.contentType !== 'image/png' ||
      !image?.complete || !image.naturalWidth || original.currentSrc !== download.href) return false
  try {
   // Keep the command synchronous with the click. Selecting an <img> instead
   // would put an HTML fragment on the clipboard, which many chats ignore.
   frame.contentWindow.focus()
   doc.getSelection()?.removeAllRanges()
   return doc.hasFocus() && doc.execCommand('copy')
  } catch {
   return false
  } finally {
   copy.focus({preventScroll:true})
  }
 }

 function updateActions() {
  version++
  releaseImageDocument()
  copy.disabled = share.disabled = !download.hasAttribute('href')
  help.hidden = true
  openFile.removeAttribute('href')
  saveFile.removeAttribute('href')
  if (useImageDocument && !copy.disabled) prepareImageDocument(version, download.href)
 }
 viewer.addEventListener('memdex:detail', updateActions)
 updateActions()

 function fileHelp(action) {
  openFile.href = saveFile.href = download.href
  saveFile.download = download.download
  help.hidden = false
  const copyTip = matchMedia('(pointer:coarse)').matches
   ? 'Нажмите и удерживайте мем. В меню выберите «Копировать изображение».'
   : 'Нажмите правой кнопкой мыши на сам мем и выберите «Копировать изображение».'
  help.querySelector('p').textContent = action === 'copy' ? copyTip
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
 function drawPng(source, width, height) {
  const canvas = document.createElement('canvas')
  canvas.width = width
  canvas.height = height
  canvas.getContext('2d').drawImage(source, 0, 0)
  return new Promise((resolve, reject) => {
   canvas.toBlob(png => png ? resolve(png) : reject(new Error('PNG unavailable')), 'image/png')
  })
 }
 async function asPng(blob) {
  if (blob.type === 'image/png') return blob
  const bitmap = await createImageBitmap(blob)
  try {
   return drawPng(bitmap, bitmap.width, bitmap.height)
  } finally { bitmap.close() }
 }
 function report(action, id) {
  viewer.dispatchEvent(new CustomEvent('memdex:used', {detail:{action, id}}))
 }
 copy.onclick = async () => {
  const id = byId('like').dataset.id
  help.hidden = true
  if (useImageDocument && copyImageDocument()) {
   report('copy', id)
   return window.memdexToast('Картинка скопирована')
  }
  if (!window.isSecureContext || !navigator.clipboard?.write || !window.ClipboardItem) {
   return fileHelp('copy')
  }
  const ticket = version
  copy.disabled = true
  try {
   // Supply a promise so write() still runs in the original click gesture.
   const png = readImage(download.href).then(asPng)
   await navigator.clipboard.write([new ClipboardItem({'image/png': png})])
   report('copy', id)
   if (ticket === version) window.memdexToast('Картинка скопирована')
  } catch {
   if (ticket === version) fileHelp('copy')
  } finally {
   if (ticket === version) copy.disabled = false
  }
 }
 share.onclick = async () => {
  const id = byId('like').dataset.id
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
   report('share', id)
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
