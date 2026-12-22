'use strict'

;(() => {
 const root = document.documentElement
 const mouse = matchMedia('(hover:hover) and (pointer:fine) and (forced-colors:none)')
 const outline = 'M2.5 2.5 15 8Q18 7 22 8L31 4 30 15C39 29 28 33.5 18 33.5S-1 29 5 15Z'
 const eyes = `
  <g fill="#fff" stroke="#191619" stroke-width="1.5">
   <circle cx="11" cy="17" r="5"/><circle cx="24" cy="17" r="5"/>
  </g>
  <circle cx="10" cy="16.5" r="3.1"/><circle cx="23" cy="16.5" r="3.1"/>
  <path stroke="white" stroke-width="2" d="M9 15h.1M22 15h.1"/>`
 const smile = `
  <path d="M15 22h5q-2.5 5-5 0"/>
  <path fill="none" stroke="#191619" stroke-width="1.8" d="M12 25q2 4 5.5-.5Q21 29 23 25"/>`
 const shades = `
  <path d="M3 13h29v3h-2v3h-2v2h-8v-2h-2v-3h-2v3h-2v2H7v-2H5v-3H3z"/>
  <path fill="white" d="M6 15h2v2H6zm2 2h2v2H8zm2-2h2v2h-2zm10 0h2v2h-2zm2 2h2v2h-2zm2-2h2v2h-2z"/>`
 const hearts = `
  <g fill="#ff3867" stroke="#191619" stroke-width="1.5">
   <path id="heart" d="M11 22C-1 14 7 9 11 13C15 9 23 14 11 22Z"/>
   <use href="#heart" x="13"/>
  </g>`
 const pop = `
  <ellipse cx="17.5" cy="26.5" rx="8" ry="6"/>
  <path fill="#ff7491" d="M12 29q5-6 11 0-5.5 4-11 0"/>`

 // The left ear is the native cursor hotspot in every expression.
 function cursor(name, face, fallback) {
  const svg = `<svg xmlns="http://www.w3.org/2000/svg" width="36" height="36" viewBox="0 0 36 36"
    fill="#191619" stroke-linecap="round" stroke-linejoin="round">
   <path d="${outline}" stroke="white" stroke-width="4.8"/>
   <path d="${outline}" stroke="#191619" stroke-width="2" fill="#ffae4f"/>
   <path fill="#ff7584" d="M5.5 6 11 9 7 12ZM28.8 7 28 12 25 10Z"/>
   <path fill="#d87922" d="M14 9 17 8.5 16 13ZM19 8.5 22 9 20 13Z"/>
   <path fill="#fff6e8" d="M5 25Q6 21 12 21L17.5 16 23 21Q30 21 31 25C31 33 5 36 5 25"/>
   ${face}
  </svg>`
  const url = 'data:image/svg+xml,' + encodeURIComponent(svg)
  root.style.setProperty('--cat-' + name, `url("${url}") 2 2, ${fallback}`)
 }
 cursor('idle', eyes + smile, 'auto')
 cursor('cool', shades + smile, 'pointer')
 cursor('love', hearts + smile, 'pointer')
 cursor('pop', eyes + pop, 'auto')

 let timer
 function reset() {
  clearTimeout(timer)
  root.removeAttribute('data-pop')
 }
 window.addEventListener('pointerdown', event => {
  if (!mouse.matches || event.pointerType !== 'mouse' || event.button !== 0) return
  clearTimeout(timer)
  root.setAttribute('data-pop', '')
 }, true)
 window.addEventListener('pointerup', event => {
  if (event.button === 0 && root.hasAttribute('data-pop')) timer = setTimeout(reset, 140)
 }, true)
 window.addEventListener('pointercancel', reset, true)
 window.addEventListener('blur', reset)
})()
